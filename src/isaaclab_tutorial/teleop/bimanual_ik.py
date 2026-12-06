"""双腕 SO-ARM101 用の両腕独立 IK テレオペコントローラ。

PS5 DualSense の左スティック＝左腕、右スティック＝右腕の同時操作に対応:
- 左スティック / 右スティック: 手先の水平移動（前後 +X / 左右 ±Y）
- L1 + 左スティック / R1 + 右スティック: 手先の高さ（上下 Z）と手首ロール（wrist_roll）
- 十字キー上下 / △・×: 左右それぞれの高さ Z の補助微調整
- L2 / R2: 左右グリッパの連続開閉（押し込むほど閉じる）

Newton / MJWarp・PhysX いずれのバックエンドでも同一に動作するよう、起動時に 1 回だけ
ロボットローカル座標系の FK テーブルを構築し、左右2台で共有して top-k ガウス補間＋ローパスフィルタで
60 Hz の滑らかな絶対目標関節角（12次元）を生成する。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from .protocol import DualSenseState, apply_deadzone

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

SO101_JOINTS: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

# 両爪パッド中心のオフセット（task.py と一致）
_FIXED_FINGERTIP_OFFSET = (-0.01289, -0.00022, -0.0986)
_MOVING_FINGERTIP_OFFSET = (-0.0068, -0.0766, 0.0189)


@dataclass
class TeleopConfig:
    """テレオペ速度・可動範囲・スムージングの調整パラメータ。"""

    xy_speed_mps: float = 0.22  # 水平移動の最大速度 [m/s]
    z_speed_mps: float = 0.18  # 上下移動の最大速度 [m/s]
    roll_speed_radps: float = 1.8  # 手首ロールの最大角速度 [rad/s]
    deadzone: float = 0.10

    # ロボットベース基準ローカル座標での安全ワークスペース [m]
    # (+X が前方, +Y が左, -Y が右, Z が机基準の高さ)
    x_bounds: tuple[float, float] = (0.08, 0.34)
    y_bounds: tuple[float, float] = (-0.28, 0.28)
    z_bounds: tuple[float, float] = (0.042, 0.26)

    # 手首ロール・グリッパの範囲 [rad]
    roll_bounds: tuple[float, float] = (-2.6, 2.6)
    gripper_open_rad: float = math.radians(36.0)
    gripper_closed_rad: float = math.radians(-10.0)

    # 60 Hz での目標関節角ローパスフィルタ係数（1.0=フィルタ無し、0.25〜0.40=滑らか追従）
    joint_smoothing_alpha: float = 0.35

    # IK 補間の近傍数・ガウス幅 [m]
    ik_top_k: int = 8
    ik_sigma_m: float = 0.012

    # ホーム位置（ベース基準ローカル XYZ [m]）
    home_local_xyz: tuple[float, float, float] = (0.20, 0.0, 0.15)
    home_wrist_roll: float = -0.8044


@dataclass
class ArmTargetState:
    """片腕の目標手先状態（ロボットベース基準のローカル座標）。"""

    x: float = 0.20
    y: float = 0.0
    z: float = 0.15
    wrist_roll: float = -0.8044
    gripper_rad: float = math.radians(36.0)

    def as_xyz(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)


def compute_robot_grasp_center_w(env: ManagerBasedRLEnv, robot_name: str) -> torch.Tensor:
    """指定ロボット（``robot_left`` / ``robot_right``）の両爪中心ワールド座標 [N, 3] を計算する。"""
    from isaaclab.utils.math import quat_apply

    robot = env.scene[robot_name]
    fixed_idx = robot.find_bodies("gripper")[0][0]
    moving_idx = robot.find_bodies("moving_jaw_so101_v1")[0][0]
    body_pos = robot.data.body_pos_w.torch
    body_quat = robot.data.body_quat_w.torch
    device = body_pos.device

    fixed_off = torch.tensor(_FIXED_FINGERTIP_OFFSET, device=device).expand(env.num_envs, 3)
    moving_off = torch.tensor(_MOVING_FINGERTIP_OFFSET, device=device).expand(env.num_envs, 3)

    fixed_tip = body_pos[:, fixed_idx] + quat_apply(body_quat[:, fixed_idx], fixed_off)
    moving_tip = body_pos[:, moving_idx] + quat_apply(body_quat[:, moving_idx], moving_off)
    return 0.5 * (fixed_tip + moving_tip)


class BimanualTeleopController:
    """両腕独立の目標位置管理と FK テーブルベース IK を担当するコントローラ。"""

    def __init__(self, cfg: TeleopConfig | None = None) -> None:
        self.cfg = cfg or TeleopConfig()
        self.left = ArmTargetState(
            x=self.cfg.home_local_xyz[0],
            y=self.cfg.home_local_xyz[1],
            z=self.cfg.home_local_xyz[2],
            wrist_roll=self.cfg.home_wrist_roll,
            gripper_rad=self.cfg.gripper_open_rad,
        )
        self.right = ArmTargetState(
            x=self.cfg.home_local_xyz[0],
            y=self.cfg.home_local_xyz[1],
            z=self.cfg.home_local_xyz[2],
            wrist_roll=self.cfg.home_wrist_roll,
            gripper_rad=self.cfg.gripper_open_rad,
        )
        self.paused: bool = False

        # FK キャリブレーション結果（ロボットベース基準のローカル TCP 座標と 5 関節角度）
        self._fk_q_table: torch.Tensor | None = None
        self._fk_tcp_rel_table: torch.Tensor | None = None
        self._smoothed_action: torch.Tensor | None = None
        self._arm_joint_ids: dict[str, list[int]] = {}

    def reset_targets_to_home(self) -> None:
        """両腕の目標手先位置・姿勢・グリッパをホーム状態へ戻す。"""
        for arm in (self.left, self.right):
            arm.x, arm.y, arm.z = self.cfg.home_local_xyz
            arm.wrist_roll = self.cfg.home_wrist_roll
            arm.gripper_rad = self.cfg.gripper_open_rad
        self._smoothed_action = None

    def sync_targets_from_env(self, env: ManagerBasedRLEnv) -> None:
        """現在のシミュレーション上の両腕 TCP 位置を目標値の初期値として同期する。"""
        for arm_state, robot_name in ((self.left, "robot_left"), (self.right, "robot_right")):
            robot = env.scene[robot_name]
            tcp_w = compute_robot_grasp_center_w(env, robot_name)[0]
            base_w = robot.data.root_pos_w.torch[0]
            rel = (tcp_w - base_w).detach().cpu().tolist()
            arm_state.x = self._clamp(rel[0], self.cfg.x_bounds)
            arm_state.y = self._clamp(rel[1], self.cfg.y_bounds)
            arm_state.z = self._clamp(rel[2], self.cfg.z_bounds)

            joint_ids = self._get_joint_ids(env, robot_name)
            q_now = robot.data.joint_pos.torch[0, joint_ids].detach().cpu().tolist()
            arm_state.wrist_roll = self._clamp(q_now[4], self.cfg.roll_bounds)
            arm_state.gripper_rad = q_now[5]
        self._smoothed_action = None

    def update_from_dualsense(self, state: DualSenseState, dt: float) -> None:
        """PS5 DualSense の入力から左右アームの目標位置・手首・グリッパを更新する（純粋計算）。"""
        if self.paused or dt <= 0.0:
            return
        self._update_single_arm(
            arm=self.left,
            stick_x=apply_deadzone(state.lx, self.cfg.deadzone),
            stick_y=apply_deadzone(state.ly, self.cfg.deadzone),
            shift_z_roll=state.l1,
            aux_z=state.dpad_y,
            trigger=state.l2,
            dt=dt,
        )
        self._update_single_arm(
            arm=self.right,
            stick_x=apply_deadzone(state.rx, self.cfg.deadzone),
            stick_y=apply_deadzone(state.ry, self.cfg.deadzone),
            shift_z_roll=state.r1,
            aux_z=state.tri_cross,
            trigger=state.r2,
            dt=dt,
        )

    def _update_single_arm(
        self,
        arm: ArmTargetState,
        stick_x: float,
        stick_y: float,
        shift_z_roll: bool,
        aux_z: int,
        trigger: float,
        dt: float,
    ) -> None:
        if shift_z_roll:
            # L1 / R1 押し中: スティック上下 = 高さ Z、スティック左右 = 手首ロール
            arm.z += stick_y * self.cfg.z_speed_mps * dt
            arm.wrist_roll += -stick_x * self.cfg.roll_speed_radps * dt
        else:
            # 通常時: スティック上下 = 前後 X、スティック左右 = 左右 Y（右倒し = -Y）
            arm.x += stick_y * self.cfg.xy_speed_mps * dt
            arm.y += -stick_x * self.cfg.xy_speed_mps * dt

        if aux_z != 0:
            arm.z += float(aux_z) * self.cfg.z_speed_mps * dt

        arm.x = self._clamp(arm.x, self.cfg.x_bounds)
        arm.y = self._clamp(arm.y, self.cfg.y_bounds)
        arm.z = self._clamp(arm.z, self.cfg.z_bounds)
        arm.wrist_roll = self._clamp(arm.wrist_roll, self.cfg.roll_bounds)

        # トリガー (0.0=開 〜 1.0=閉) をグリッパ角度へ線形マッピング
        t = min(max(float(trigger), 0.0), 1.0)
        arm.gripper_rad = self.cfg.gripper_open_rad + t * (self.cfg.gripper_closed_rad - self.cfg.gripper_open_rad)

    def calibrate_fk_table(self, env: ManagerBasedRLEnv) -> None:
        """``robot_left`` を用いてロボットベース基準の共有 FK テーブルを構築する（起動時 1 回のみ）。"""
        robot = env.scene["robot_left"]
        device = env.device
        all_joint_ids = self._get_joint_ids(env, "robot_left")
        saved_q = robot.data.joint_pos.torch.clone()
        base_w = robot.data.root_pos_w.torch[0].clone()

        pans = torch.linspace(-1.75, 1.75, 31, device=device)
        lifts = torch.linspace(-0.75, 1.05, 16, device=device)
        elbows = torch.linspace(-1.15, 0.55, 14, device=device)
        grid_pan, grid_lift, grid_elbow = torch.meshgrid(pans, lifts, elbows, indexing="ij")
        num_pts = grid_pan.numel()

        q_ordered = torch.zeros((num_pts, 6), device=device)
        q_ordered[:, 0] = grid_pan.reshape(-1)
        q_ordered[:, 1] = grid_lift.reshape(-1)
        q_ordered[:, 2] = grid_elbow.reshape(-1)
        q_ordered[:, 3] = 1.15
        q_ordered[:, 4] = self.cfg.home_wrist_roll
        q_ordered[:, 5] = math.radians(18.0)

        q_sim = torch.zeros_like(q_ordered)
        q_sim[:, all_joint_ids] = q_ordered

        tcp_rel = torch.zeros((num_pts, 3), device=device)
        env_id_0 = torch.zeros(1, dtype=torch.long, device=device)
        for i in range(num_pts):
            robot.write_joint_position_to_sim_index(position=q_sim[i : i + 1], env_ids=env_id_0)
            env.sim.forward()
            tcp_rel[i] = compute_robot_grasp_center_w(env, "robot_left")[0] - base_w

        robot.write_joint_position_to_sim_index(position=saved_q, env_ids=env_id_0)
        env.sim.forward()

        # 机面より下にめり込む姿勢を除外
        valid = tcp_rel[:, 2] >= 0.030
        self._fk_q_table = q_ordered[valid, :5]
        self._fk_tcp_rel_table = tcp_rel[valid]
        print(
            f"[BimanualIK] 共有 FK テーブル構築完了 "
            f"(有効 {len(self._fk_q_table)}/{num_pts} 点, "
            f"Z: {float(self._fk_tcp_rel_table[:, 2].min()):.3f}〜{float(self._fk_tcp_rel_table[:, 2].max()):.3f}m)"
        )

    def solve_single_arm_joints(self, arm: ArmTargetState, device: str | torch.device) -> torch.Tensor:
        """FK テーブル補間で片腕の目標 6 関節角 ``[6]`` を算出する。"""
        if self._fk_q_table is None or self._fk_tcp_rel_table is None:
            raise RuntimeError("FK テーブルが未構築です。先に calibrate_fk_table(env) を呼んでください。")
        target = torch.tensor([arm.x, arm.y, arm.z], dtype=torch.float32, device=device)
        dists = torch.linalg.vector_norm(self._fk_tcp_rel_table - target.unsqueeze(0), dim=-1)
        k = min(self.cfg.ik_top_k, len(self._fk_q_table))
        top_d, top_i = dists.topk(k, largest=False)
        weights = (-top_d / max(self.cfg.ik_sigma_m, 1.0e-4)).softmax(dim=-1)
        q_arm = (self._fk_q_table[top_i] * weights.unsqueeze(-1)).sum(dim=0)
        q_arm[4] = arm.wrist_roll
        q_full = torch.empty(6, dtype=torch.float32, device=device)
        q_full[:5] = q_arm
        q_full[5] = arm.gripper_rad
        return q_full

    def compute_action(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        """現在の両腕目標から 12 次元の絶対目標関節角アクション ``[1, 12]`` を生成する。"""
        if self._fk_q_table is None:
            self.calibrate_fk_table(env)
        q_left = self.solve_single_arm_joints(self.left, env.device)
        q_right = self.solve_single_arm_joints(self.right, env.device)
        raw_action = torch.cat([q_left, q_right], dim=0).unsqueeze(0)

        alpha = min(max(self.cfg.joint_smoothing_alpha, 0.01), 1.0)
        if self._smoothed_action is None:
            self._smoothed_action = raw_action.clone()
        else:
            self._smoothed_action = (1.0 - alpha) * self._smoothed_action + alpha * raw_action
        return self._smoothed_action.clone()

    def _get_joint_ids(self, env: ManagerBasedRLEnv, robot_name: str) -> list[int]:
        if robot_name not in self._arm_joint_ids:
            robot = env.scene[robot_name]
            ids, _ = robot.find_joints(list(SO101_JOINTS), preserve_order=True)
            self._arm_joint_ids[robot_name] = list(ids)
        return self._arm_joint_ids[robot_name]

    @staticmethod
    def _clamp(value: float, bounds: tuple[float, float]) -> float:
        return min(max(value, bounds[0]), bounds[1])
