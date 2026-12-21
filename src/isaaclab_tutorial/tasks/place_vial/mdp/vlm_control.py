"""VLM連携 3層ハイブリッド制御の Isaac Lab ActionTerm ラッパー＆後方互換ファサード。

ドメイン実装は以下の各パッケージへ分割されています:
  - ``isaaclab_tutorial.perception``: カメラ幾何（クロップ・ピンホール逆投影）・VLMクライアント
  - ``isaaclab_tutorial.control``: FKテーブル（標準/遠距離分離）・等速軌道生成・動的高さ計算
  - ``isaaclab_tutorial.planning``: 3層ハイブリッド状態機械（Phase 0〜6）

既存の import パス（``isaaclab_tutorial.tasks.place_vial.mdp.vlm_control``）との後方互換を保つため、
主要シンボルおよび旧プライベート名エイリアスを本モジュールから re-export します。
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from isaaclab.envs.mdp.actions.actions_cfg import RelativeJointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import RelativeJointPositionAction
from isaaclab.utils import configclass

from isaaclab_tutorial.control import (
    SO101_ALL_JOINTS,
    TRAJ_MAX_LEAD_RAD,
    TRAJ_MAX_STEP_RAD,
    calibrate_fk_table,
    compute_pregrasp_z,
    compute_safe_lift_z,
    move_arm_approach_ball_joints,
    move_arm_drop_joints,
    move_arm_horizontal_joints,
    move_arm_vertical_joints,
    solve_arm_joints_from_table,
)
from isaaclab_tutorial.perception import (
    BOX_COLOR_LABELS_JA,
    SLOT_OFFSETS,
    SLOT_OFFSETS_BY_SHAPE,
    TARGET_BOX_ALIASES,
    ask_local_vlm_ball_position,
    ask_local_vlm_empty_slot,
    ask_local_vlm_target_box,
    crop_and_annotate_box_image,
    get_overhead_camera_params,
    parse_empty_slot_response,
    resolve_target_box_color,
)
from isaaclab_tutorial.planning import (
    ensure_vlm_state,
    resolve_active_box,
    update_vlm_transport_state,
)

from .task import ball_radius

# 後方互換エイリアス（旧モノリシック構成時代のプライベート名）
_SO101_ALL_JOINTS = SO101_ALL_JOINTS
_TRAJ_MAX_STEP_RAD = TRAJ_MAX_STEP_RAD
_TRAJ_MAX_LEAD_RAD = TRAJ_MAX_LEAD_RAD
_get_overhead_camera_params = get_overhead_camera_params
_crop_and_annotate_box_image = crop_and_annotate_box_image
_parse_empty_slot_response = parse_empty_slot_response
_calibrate_fk_table = calibrate_fk_table
_solve_arm_joints_from_table = solve_arm_joints_from_table
_resolve_active_box = resolve_active_box
_ensure_vlm_state = ensure_vlm_state
_update_vlm_transport_state = update_vlm_transport_state


class VLMGuidedArmAction(RelativeJointPositionAction):
    """ボール真上への接近(Phase 0)と把持後の運搬・投入(Phase 2〜6)は等速軌道追従で制御し、把持(Phase 1)はRLポリシーへ委譲する。"""

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        ensure_vlm_state(self._env)
        ids = slice(None) if env_ids is None else env_ids
        init_q = self._asset.data.joint_pos.torch[ids][:, self._joint_ids]
        self._env._so101_vlm_phase[ids] = 0
        self._env._so101_vlm_phase_timer[ids] = 0
        self._env._so101_vlm_queried[ids] = False
        self._env._so101_vlm_saved_wrist_roll[ids] = -0.8044
        self._env._so101_vlm_target_q[ids] = init_q
        self._env._so101_vlm_cmd_q[ids] = init_q

    def process_actions(self, actions: torch.Tensor) -> None:
        update_vlm_transport_state(self._env)
        # Phase 1 (RL_PICK) のみRLポリシーの行動をそのまま通し、Phase 0 と Phase 2〜6 は関数軌道で制御する
        active = self._env._so101_vlm_phase != 1
        if active.any():
            actions = actions.clone()
            current_q = self._asset.data.joint_pos.torch[:, self._joint_ids]
            target_q = self._env._so101_vlm_target_q
            cmd_q = self._env._so101_vlm_cmd_q

            # 内部目標角 cmd_q を target_q へ一定速度で進め、重力＋静止摩擦に負けない先行角（最大0.20 rad）を確保する
            step_delta = (target_q - cmd_q).clamp(-TRAJ_MAX_STEP_RAD, TRAJ_MAX_STEP_RAD)
            next_cmd_q = (cmd_q + step_delta).clamp(current_q - TRAJ_MAX_LEAD_RAD, current_q + TRAJ_MAX_LEAD_RAD)
            self._env._so101_vlm_cmd_q = torch.where(active.unsqueeze(-1), next_cmd_q, current_q)

            guided_act = (self._env._so101_vlm_cmd_q - current_q) / self._scale
            actions = torch.where(active.unsqueeze(-1), guided_act, actions)
        super().process_actions(actions)

    def apply_actions(self) -> None:
        super().apply_actions()
        ensure_vlm_state(self._env)
        active = self._env._so101_vlm_phase != 1
        if active.any():
            env_ids = active.nonzero(as_tuple=False).squeeze(-1)
            joint_ids = None if self._joint_ids == slice(None) else self._joint_ids
            self._asset.set_joint_position_target_index(
                target=self._env._so101_vlm_cmd_q[env_ids],
                joint_ids=joint_ids,
                env_ids=env_ids,
            )


class VLMGuidedGripperAction(RelativeJointPositionAction):
    """ボール接近中(Phase 0)はプレグラスプ開度を維持し、把持(Phase 1)はRLへ委譲、運搬中(Phase 2〜4)は閉じ続け、Phase 5〜6で開いて放す。"""

    def process_actions(self, actions: torch.Tensor) -> None:
        ensure_vlm_state(self._env)
        phase = self._env._so101_vlm_phase
        active = phase != 1
        if active.any():
            actions = actions.clone()
            current_grip = self._asset.data.joint_pos.torch[:, self._joint_ids]
            # Phase 0 (APPROACH_BALL): 学習時初期開度(30°)以上かつ大径ボール(最大7cm)も挟める開き角を維持
            r = ball_radius(self._env)
            target_pregrasp_grip = torch.clamp(
                math.radians(30.0) + (r - 0.025).clamp_min(0.0) * 18.0,
                min=math.radians(30.0),
                max=math.radians(55.0),
            ).unsqueeze(-1)
            pregrasp_cmd = ((target_pregrasp_grip - current_grip) / self._scale).clamp(-1.0, 1.0)

            # Phase -3 (PURE_LLM 自由制御): 開くときは 45° へ位置制御（115° 全開によるTCPズレ・閉じ遅れを防止）
            free_open = getattr(
                self._env,
                "_so101_vlm_gripper_open",
                torch.ones_like(phase, dtype=torch.bool),
            )
            pure_open_cmd = ((math.radians(52.0) - current_grip) / self._scale).clamp(-1.0, 1.0)
            pure_cmd = torch.where(free_open.unsqueeze(-1), pure_open_cmd, torch.full_like(pure_open_cmd, -1.0))

            # Phase -2 (LOOK_AROUND) / Phase -1 (GO_HOME) / Phase 5 (RELEASE) / Phase 6 (RETRACT) は指を開く (+1.0)
            should_open = (phase < 0) | (phase == 5) | (phase == 6)
            transport_cmd = torch.where(should_open, 1.0, -1.0).unsqueeze(-1)
            transport_cmd = torch.where((phase == -3).unsqueeze(-1), pure_cmd, transport_cmd)

            grip_cmd = torch.where((phase == 0).unsqueeze(-1), pregrasp_cmd, transport_cmd)
            actions = torch.where(active.unsqueeze(-1), grip_cmd, actions)
        super().process_actions(actions)


@configclass
class VLMGuidedArmActionCfg(RelativeJointPositionActionCfg):
    class_type: type = VLMGuidedArmAction


@configclass
class VLMGuidedGripperActionCfg(RelativeJointPositionActionCfg):
    class_type: type = VLMGuidedGripperAction


__all__ = [
    "BOX_COLOR_LABELS_JA",
    "SLOT_OFFSETS",
    "SLOT_OFFSETS_BY_SHAPE",
    "SO101_ALL_JOINTS",
    "TARGET_BOX_ALIASES",
    "TRAJ_MAX_LEAD_RAD",
    "TRAJ_MAX_STEP_RAD",
    "VLMGuidedArmAction",
    "VLMGuidedArmActionCfg",
    "VLMGuidedGripperAction",
    "VLMGuidedGripperActionCfg",
    "ask_local_vlm_ball_position",
    "ask_local_vlm_empty_slot",
    "ask_local_vlm_target_box",
    "calibrate_fk_table",
    "compute_pregrasp_z",
    "compute_safe_lift_z",
    "crop_and_annotate_box_image",
    "ensure_vlm_state",
    "get_overhead_camera_params",
    "move_arm_approach_ball_joints",
    "move_arm_drop_joints",
    "move_arm_horizontal_joints",
    "move_arm_vertical_joints",
    "parse_empty_slot_response",
    "resolve_active_box",
    "resolve_target_box_color",
    "solve_arm_joints_from_table",
    "update_vlm_transport_state",
]
