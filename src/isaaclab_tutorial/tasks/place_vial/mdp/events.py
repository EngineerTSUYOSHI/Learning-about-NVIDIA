"""イベント処理: ボールのランダム配置リセット、および関節・エンコーダのランダマイズ。"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms, quat_from_euler_xyz, subtract_frame_transforms

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _ids(env: ManagerBasedRLEnv, env_ids: torch.Tensor | slice | None) -> torch.Tensor:
    """Event managers pass ``None`` or ``slice(None)`` for all environments."""
    if env_ids is None:
        env_ids = slice(None)
    if isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device)[env_ids]
    return env_ids


class randomize_joint_viscous_friction(ManagerTermBase):
    """Scale passive viscous joint friction per environment, relative to the startup values.

    Isaac Lab randomizes Coulomb friction and armature (``randomize_joint_parameters``) and drive gains
    (``randomize_actuator_gains``) but not viscous friction.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.asset = env.scene[cfg.params["asset_cfg"].name]
        self.default_viscous = self.asset.data.joint_viscous_friction_coeff.torch.clone()

    def __call__(
        self, env: ManagerBasedRLEnv, env_ids: torch.Tensor | None, asset_cfg: SceneEntityCfg, scale_range: tuple
    ) -> None:
        ids = _ids(env, env_ids)
        joint_ids = asset_cfg.joint_ids
        viscous = self.default_viscous[ids][:, joint_ids]
        self.asset.write_joint_friction_coefficient_to_sim_index(
            joint_friction_coeff=self.asset.data.joint_friction_coeff.torch[ids][:, joint_ids],
            joint_viscous_friction_coeff=viscous * torch.empty_like(viscous).uniform_(*scale_range),
            joint_ids=None if joint_ids == slice(None) else joint_ids,
            env_ids=ids,
        )


def randomize_encoder_bias(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None, bound: float = 0.01) -> None:
    """Sample an episode-constant joint calibration error [rad], read by the encoder observations."""
    ids = _ids(env, env_ids)
    if not hasattr(env, "_so101_encoder_bias"):
        env._so101_encoder_bias = torch.zeros(env.num_envs, 6, device=env.device)
    env._so101_encoder_bias[ids] = torch.empty(len(ids), 6, device=env.device).uniform_(-bound, bound)


def compute_mass_for_radius(radius: float, base_mass: float = 0.100, base_radius: float = 0.025) -> float:
    """基準半径 ``base_radius``（既定 2.5cm = 直径5cm）で ``base_mass``（既定 0.100kg = 100g）となる同一密度の質量 [kg] を返す。"""
    return base_mass * (radius / base_radius) ** 3


class randomize_ball_mass_by_size(ManagerTermBase):
    """各環境のボールサイズ（半径）に応じて同一密度の質量 ``base_mass * (r / r0)^3`` を設定する。"""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self.asset = env.scene[self.asset_cfg.name]
        self.default_mass: torch.Tensor | None = None
        self.default_inertia: torch.Tensor | None = None

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | slice | None,
        asset_cfg: SceneEntityCfg,
        base_mass: float = 0.100,
        mass_scale_range: tuple[float, float] = (1.0, 1.0),
    ) -> None:
        from isaaclab_tutorial.tasks.place_vial.config.so101.env_cfg import _ENV_BALL_RADII

        from .task import BALL_RADIUS

        if self.default_mass is None:
            self.default_mass = self.asset.data.body_mass.torch.clone()
        if self.default_inertia is None:
            self.default_inertia = self.asset.data.body_inertia.torch.clone()

        ids = _ids(env, env_ids)
        if len(ids) == 0:
            return

        cfg_radius = getattr(getattr(env, "cfg", None), "_so101_default_object_radius", None)
        if hasattr(env, "_so101_ball_radius"):
            all_radii = env._so101_ball_radius
        elif cfg_radius is not None:
            all_radii = torch.full((env.num_envs,), float(cfg_radius), dtype=torch.float32, device=env.device)
            env._so101_ball_radius = all_radii
        elif len(_ENV_BALL_RADII) == env.num_envs:
            all_radii = torch.tensor(_ENV_BALL_RADII, dtype=torch.float32, device=env.device)
            env._so101_ball_radius = all_radii
        else:
            all_radii = torch.full((env.num_envs,), BALL_RADIUS, dtype=torch.float32, device=env.device)

        body_ids = self.asset_cfg.body_ids
        env_rows = ids[:, None] if not isinstance(body_ids, slice) else ids

        radii = all_radii[ids]
        nominal_masses = base_mass * (radii / BALL_RADIUS).pow(3)
        lo_scale, hi_scale = mass_scale_range
        if hi_scale > lo_scale:
            scales = torch.empty_like(nominal_masses).uniform_(lo_scale, hi_scale)
        else:
            scales = torch.full_like(nominal_masses, lo_scale)
        target_masses = torch.clamp(nominal_masses * scales, min=1e-4)

        default_sub_mass = self.default_mass[env_rows, body_ids]
        new_masses = target_masses.to(device=default_sub_mass.device, dtype=default_sub_mass.dtype).unsqueeze(-1).expand_as(default_sub_mass).clone()
        self.asset.set_masses_index(masses=new_masses, body_ids=body_ids, env_ids=ids)

        ratios = new_masses / torch.clamp(default_sub_mass, min=1e-6)
        new_inertias = self.default_inertia[env_rows, body_ids] * ratios[..., None]
        self.asset.set_inertias_index(inertias=new_inertias, body_ids=body_ids, env_ids=ids)


# --- STEP 1: ボール把持＆持ち上げ用のリセットイベント ---
class reset_ball_step1(ManagerTermBase):
    """ロボットとボールをリセットする。

    * 通常スタート（確率 ``1 - grasp_prob``）: ロボットをホーム姿勢にリセットし、机の上のランダム位置にボールを配置する。
    * 把持スタート（確率 ``grasp_prob``）: 机のすぐ上で爪がボールを挟んだ状態から開始し、持ち上げ動作（リフト）の学習を促進する。

    把持スタートのグリッパー角度は、両爪先端の間隔がボール直径 + ``grip_clearance`` になる角度を
    初回リセット時にFKで求めて使う（固定値だとボールと爪がめり込んで弾き飛ばされるか、隙間が空いて落下するため）。
    行動は「現在角度からの相対目標」なので、リセット時に与えた閉じ方向の目標は最初の1ステップしか効かない。
    以降の保持はポリシー自身がグリッパーを閉じ続けることで行う。
    """

    # キャリブレーションで掃引するグリッパー角度範囲 [rad]（直径50mm前後のボールも十分含む範囲）
    _CALIBRATION_RANGE = (math.radians(-12.0), math.radians(75.0))
    _CALIBRATION_SAMPLES = 64

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        from isaaclab_tutorial.tasks.place_vial.config.so101.env_cfg import (
            _ENV_BALL_RADII,
            WORKSHOP_GRASP_JOINT_POSITION,
            WORKSHOP_INITIAL_JOINT_POSITION,
            WORKSHOP_LIFT_MID_JOINT_POSITION,
        )
        from .task import BALL_RADIUS

        self.default_joint_pos = torch.tensor(WORKSHOP_INITIAL_JOINT_POSITION, device=env.device)
        self.grasp_joint_pos = torch.tensor(WORKSHOP_GRASP_JOINT_POSITION, device=env.device)
        self.lift_mid_joint_pos = torch.tensor(WORKSHOP_LIFT_MID_JOINT_POSITION, device=env.device)
        self.grip_table: tuple[torch.Tensor, torch.Tensor] | None = None
        self.pregrasp_fk_table: tuple[torch.Tensor, torch.Tensor] | None = None
        robot = env.scene["robot"]
        self.all_joint_ids, _ = robot.find_joints(
            ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"],
            preserve_order=True,
        )

        # 環境ごとのボール半径を env._so101_ball_radius に登録（サイズ自動判定の基準になる）
        cfg_radius = getattr(getattr(env, "cfg", None), "_so101_default_object_radius", None)
        if cfg_radius is not None:
            env._so101_ball_radius = torch.full((env.num_envs,), float(cfg_radius), dtype=torch.float32, device=env.device)
        elif len(_ENV_BALL_RADII) == env.num_envs:
            env._so101_ball_radius = torch.tensor(_ENV_BALL_RADII, dtype=torch.float32, device=env.device)
        else:
            env._so101_ball_radius = torch.full((env.num_envs,), BALL_RADIUS, dtype=torch.float32, device=env.device)

    def _calibrate_grip_table(self, env: ManagerBasedRLEnv, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """グリッパー角度と両爪先端間隔の対応テーブル（ソート済み）をFKで測定する。"""
        from .task import fingertip_positions_w

        robot = env.scene["robot"]
        angles = torch.linspace(*self._CALIBRATION_RANGE, self._CALIBRATION_SAMPLES, device=env.device)
        gaps = torch.empty_like(angles)
        n = len(ids)
        for start in range(0, len(angles), n):
            chunk = angles[start : start + n]
            k = len(chunk)
            pose = self.grasp_joint_pos.unsqueeze(0).expand(k, -1).clone()
            pose[:, 5] = chunk
            robot.write_joint_position_to_sim_index(position=pose, env_ids=ids[:k])
            env.sim.forward()
            fixed, moving = fingertip_positions_w(env)
            gaps[start : start + k] = torch.linalg.vector_norm(fixed[ids[:k]] - moving[ids[:k]], dim=-1)

        order = torch.argsort(gaps)
        sorted_gaps, sorted_angles = gaps[order], angles[order]
        print(
            f"[reset_ball_step1] 爪間隔キャリブレーション完了: "
            f"間隔 {float(sorted_gaps[0])*1000:.1f}〜{float(sorted_gaps[-1])*1000:.1f} mm "
            f"(角度 {math.degrees(float(sorted_angles[0])):.1f}〜{math.degrees(float(sorted_angles[-1])):.1f} deg)"
        )
        return sorted_gaps, sorted_angles

    def _grip_angles_for_radii(
        self, radii: torch.Tensor, clearance: float
    ) -> torch.Tensor:
        """各環境のボール半径 ``radii`` に対して、爪先端間隔 ``2*r + clearance`` になるグリッパー角度を線形補間で求める。"""
        assert self.grip_table is not None
        sorted_gaps, sorted_angles = self.grip_table
        target_gaps = (2.0 * radii + clearance).clamp(sorted_gaps[0], sorted_gaps[-1])
        idx = torch.searchsorted(sorted_gaps, target_gaps).clamp(1, len(sorted_gaps) - 1)
        g0, g1 = sorted_gaps[idx - 1], sorted_gaps[idx]
        a0, a1 = sorted_angles[idx - 1], sorted_angles[idx]
        denom = (g1 - g0).clamp_min(1.0e-8)
        return a0 + (target_gaps - g0) * (a1 - a0) / denom

    def _calibrate_pregrasp_fk_table(self, env: ManagerBasedRLEnv, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Phase 0（関数接近）と同じ条件（wrist_flex=1.15, wrist_roll=-0.8044）でプレグラスプFKテーブルを構築する。"""
        from isaaclab_tutorial.tasks.place_vial.config.so101.env_cfg import PREGRASP_GRIPPER_POSITION

        from .task import grasp_center_w

        robot = env.scene["robot"]
        device = env.device
        saved_q = robot.data.joint_pos.torch.clone()
        origins = env.scene.env_origins

        pans = torch.linspace(-1.75, 1.75, 25, device=device)
        lifts = torch.linspace(-0.75, 1.15, 14, device=device)
        elbows = torch.linspace(-1.15, 0.55, 12, device=device)
        grid_pan, grid_lift, grid_elbow = torch.meshgrid(pans, lifts, elbows, indexing="ij")
        num_pts = grid_pan.numel()

        q_ordered = torch.zeros((num_pts, 6), device=device)
        q_ordered[:, 0] = grid_pan.reshape(-1)
        q_ordered[:, 1] = grid_lift.reshape(-1)
        q_ordered[:, 2] = grid_elbow.reshape(-1)
        q_ordered[:, 3] = 1.15
        q_ordered[:, 4] = -0.8044
        q_ordered[:, 5] = PREGRASP_GRIPPER_POSITION

        q_sim = torch.zeros_like(q_ordered)
        q_sim[:, self.all_joint_ids] = q_ordered

        tcp_local = torch.zeros((num_pts, 3), device=device)
        n = len(ids)
        for start in range(0, num_pts, n):
            chunk = q_sim[start : start + n]
            k = len(chunk)
            sub_ids = ids[:k]
            robot.write_joint_position_to_sim_index(position=chunk, env_ids=sub_ids)
            env.sim.forward()
            tcp_local[start : start + k] = grasp_center_w(env)[sub_ids] - origins[sub_ids]

        all_ids = torch.arange(env.num_envs, device=device)
        robot.write_joint_position_to_sim_index(position=saved_q, env_ids=all_ids)
        env.sim.forward()

        valid_mask = tcp_local[:, 2] >= 0.055
        q_valid = q_sim[valid_mask]
        tcp_valid = tcp_local[valid_mask]
        print(
            f"[reset_ball_step1] プレグラスプFKテーブル構築完了 "
            f"(有効 {len(q_valid)}/{num_pts}, Z: {float(tcp_valid[:, 2].min()):.3f}〜{float(tcp_valid[:, 2].max()):.3f}m)"
        )
        return q_valid, tcp_valid

    def _solve_pregrasp_joints(
        self, env: ManagerBasedRLEnv, ids: torch.Tensor, target_xyz: torch.Tensor
    ) -> torch.Tensor:
        """FKテーブルから目標プレグラスプ座標 ``target_xyz`` [N, 3] に対応する6関節角度 [N, 6] を算出する。"""
        if self.pregrasp_fk_table is None:
            self.pregrasp_fk_table = self._calibrate_pregrasp_fk_table(env, ids)
        q_table, tcp_table = self.pregrasp_fk_table
        out = torch.empty((len(target_xyz), 6), device=env.device)
        chunk_size = 512
        for start in range(0, len(target_xyz), chunk_size):
            end = min(start + chunk_size, len(target_xyz))
            dists = torch.linalg.vector_norm(
                tcp_table.unsqueeze(0) - target_xyz[start:end].unsqueeze(1), dim=-1
            )
            top_d, top_i = dists.topk(4, largest=False, dim=-1)
            weights = (-top_d / 0.012).softmax(dim=-1)
            out[start:end] = (q_table[top_i] * weights.unsqueeze(-1)).sum(dim=1)
        return out

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | None,
        ball_pos_center: tuple[float, float] = (0.33, 0.08),
        ball_pos_noise: tuple[float, float] = (0.03, 0.04),
        box_pos_center: tuple[float, float] = (0.33, -0.10),
        box_pos_noise: tuple[float, float] = (0.03, 0.04),
        grasp_prob: float = 0.0,
        grip_clearance: float = 0.001,
        grip_squeeze: float = 0.15,
        pregrasp_prob: float = 0.0,
        pregrasp_xy_noise: float = 0.07,
        pregrasp_z_noise: float = 0.025,
        rest_z_offset: float | None = None,
        skip_primary_ball_reset: bool = False,
        multi_part_specs: tuple[tuple[str, float, float, float, float], ...] | None = None,
    ) -> None:
        from .task import (
            ball_lift_min_height,
            ball_pick_target_height,
            ball_radius,
            ball_rest_height,
            fingertip_positions_w,
            grasp_center_w,
        )

        ids = _ids(env, env_ids)
        n = len(ids)
        robot = env.scene["robot"]
        origins = env.scene.env_origins[ids]
        support_h = getattr(env, "_so101_support_height", 0.0)
        h = support_h[ids] if isinstance(support_h, torch.Tensor) else support_h

        # マルチ部品ランダム出現（例: kitting_parts の bolt/nut/peg）または単体実CAD部品の姿勢・半径設定
        chosen_part_idx: torch.Tensor | None = None
        chosen_part_quat: torch.Tensor | None = None
        if multi_part_specs:
            num_parts = len(multi_part_specs)
            part_names = tuple(spec[0] for spec in multi_part_specs)
            if num_parts > 1:
                env._so101_multi_part_names = part_names
                if not hasattr(env, "_so101_active_part_idx"):
                    env._so101_active_part_idx = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
                chosen_part_idx = torch.randint(0, num_parts, (n,), device=env.device)
                env._so101_active_part_idx[ids] = chosen_part_idx
            else:
                chosen_part_idx = torch.zeros(n, dtype=torch.long, device=env.device)

            if not hasattr(env, "_so101_ball_radius"):
                env._so101_ball_radius = torch.full((env.num_envs,), 0.015, device=env.device)

            radii_table = torch.tensor([spec[1] for spec in multi_part_specs], dtype=torch.float32, device=env.device)
            upright_z_table = torch.tensor([spec[2] for spec in multi_part_specs], dtype=torch.float32, device=env.device)
            flat_z_table = torch.tensor([spec[3] for spec in multi_part_specs], dtype=torch.float32, device=env.device)
            flat_prob_table = torch.tensor([spec[4] for spec in multi_part_specs], dtype=torch.float32, device=env.device)

            env._so101_ball_radius[ids] = radii_table[chosen_part_idx]
            lay_flat = torch.rand(n, device=env.device) < flat_prob_table[chosen_part_idx]
            part_z_offset = torch.where(lay_flat, flat_z_table[chosen_part_idx], upright_z_table[chosen_part_idx])

            # ランダム水平回転 (yaw) + 横倒し時 X 軸 90 度回転 (XYZW 順)
            half_yaw = torch.empty(n, device=env.device).uniform_(0.0, math.pi)
            c_y = torch.cos(half_yaw)
            s_y = torch.sin(half_yaw)
            inv_sqrt2 = math.sqrt(0.5)
            q_upright = torch.stack((torch.zeros_like(c_y), torch.zeros_like(c_y), s_y, c_y), dim=-1)
            q_flat = torch.stack((c_y * inv_sqrt2, s_y * inv_sqrt2, s_y * inv_sqrt2, c_y * inv_sqrt2), dim=-1)
            chosen_part_quat = torch.where(lay_flat.unsqueeze(-1), q_flat, q_upright)

            radii = env._so101_ball_radius[ids]
            rest_h = 0.035 + h + part_z_offset
            min_lift_h = rest_h + 0.004
        else:
            radii = ball_radius(env)[ids]
            rest_h = (0.035 + h + float(rest_z_offset)) if rest_z_offset is not None else ball_rest_height(env)[ids]
            min_lift_h = ball_lift_min_height(env)[ids]

        # 0. 箱（box）を先にランダム配置しておく（把持スタート時の箱干渉チェックに使うため）
        box_xy_local = None
        box_size_x = 0.0
        box_size_y = 0.0
        if "box" in env.scene.keys():  # noqa: SIM118
            from .task import box_geometry_params, box_slot_offsets

            _, box_size_x, box_size_y, _, box_wall_t = box_geometry_params(env)

            box_pose = torch.zeros((n, 7), device=env.device)
            bx = torch.empty(n, device=env.device).uniform_(-box_pos_noise[0], box_pos_noise[0])
            by = torch.empty(n, device=env.device).uniform_(-box_pos_noise[1], box_pos_noise[1])
            box_pose[:, 0] = box_pos_center[0] + bx
            box_pose[:, 1] = box_pos_center[1] + by
            box_pose[:, 2] = 0.035 + h
            box_pose[:, 6] = 1.0  # 単位クォータニオン (XYZW: 0, 0, 0, 1)
            box_xy_local = box_pose[:, :2].clone()
            box_pose[:, :3] += origins
            box = env.scene["box"]
            box.write_root_pose_to_sim_index(root_pose=box_pose, env_ids=ids)
            box.write_root_velocity_to_sim_index(root_velocity=torch.zeros((n, 6), device=env.device), env_ids=ids)

            # Lv1検証用（VLMタスク等）: シーンに box_ball_0〜2 が存在する場合のみ、箱形状に応じた4スロットのうち3箇所へ自動配置
            if "box_ball_0" in env.scene.keys():  # noqa: SIM118
                slots = box_pose.new_tensor(box_slot_offsets(env))
                perms = torch.argsort(torch.rand(n, 4, device=env.device), dim=-1)
                zero_vel = torch.zeros((n, 6), device=env.device)
                for slot_idx, name in enumerate(("box_ball_0", "box_ball_1", "box_ball_2")):
                    if name in env.scene.keys():  # noqa: SIM118
                        chosen = slots[perms[:, slot_idx]]
                        b_pose = box_pose.clone()
                        b_pose[:, :2] += chosen
                        b_pose[:, 2] += box_wall_t + radii
                        env.scene[name].write_root_pose_to_sim_index(root_pose=b_pose, env_ids=ids)
                        env.scene[name].write_root_velocity_to_sim_index(root_velocity=zero_vel, env_ids=ids)
                if not hasattr(env, "_so101_empty_slot_offset"):
                    env._so101_empty_slot_offset = torch.zeros((env.num_envs, 2), device=env.device)
                env._so101_empty_slot_offset[ids] = slots[perms[:, 3]]
            else:
                # 空の箱（ナット・ねじトレイ等）の場合は箱中央 (0, 0) を既定投入位置とする
                if not hasattr(env, "_so101_empty_slot_offset"):
                    env._so101_empty_slot_offset = torch.zeros((env.num_envs, 2), device=env.device)
                env._so101_empty_slot_offset[ids] = 0.0

        # 0-b. マルチ箱（3色マルチ箱および任意の複数箱シナリオ）: 各箱を初期位置へ配置し、存在する既存ボールをスロット配置
        from .task import BOX_SHAPES, BOX_WALL_THICKNESS, discover_scene_boxes

        multi_box_names = [b for b in discover_scene_boxes(env) if b != "box"]
        if multi_box_names:
            zero_vel = torch.zeros((n, 6), device=env.device)
            if not hasattr(env, "_so101_multibox_empty_slots"):
                env._so101_multibox_empty_slots = {}
            for box_name in multi_box_names:
                box_entity = env.scene[box_name]
                spawn = box_entity.cfg.spawn
                b_shape = str(getattr(spawn, "shape", "square"))
                b_wall_t = float(getattr(spawn, "wall_thickness", BOX_WALL_THICKNESS))
                slots = torch.tensor(
                    BOX_SHAPES.get(b_shape, BOX_SHAPES["square"])["slots"], dtype=torch.float32, device=env.device
                )

                init_pos = box_entity.cfg.init_state.pos
                b_pose = torch.zeros((n, 7), device=env.device)
                b_pose[:, 0] = float(init_pos[0])
                b_pose[:, 1] = float(init_pos[1])
                b_pose[:, 2] = float(init_pos[2]) + h
                b_pose[:, 6] = 1.0
                b_pose[:, :3] += origins
                box_entity.write_root_pose_to_sim_index(root_pose=b_pose, env_ids=ids)
                box_entity.write_root_velocity_to_sim_index(root_velocity=zero_vel, env_ids=ids)

                color_alias = box_name.removeprefix("box_")
                for slot_key in (box_name, color_alias):
                    if slot_key not in env._so101_multibox_empty_slots:
                        env._so101_multibox_empty_slots[slot_key] = torch.zeros((env.num_envs, 2), device=env.device)

                if f"{box_name}_ball_0" in env.scene.keys():  # noqa: SIM118
                    perms = torch.argsort(torch.rand(n, len(slots), device=env.device), dim=-1)
                    placed_slots = 0
                    for slot_idx in range(min(3, len(slots))):
                        ball_name = f"{box_name}_ball_{slot_idx}"
                        if ball_name in env.scene.keys():  # noqa: SIM118
                            chosen = slots[perms[:, slot_idx]]
                            bb_pose = b_pose.clone()
                            bb_pose[:, :2] += chosen
                            bb_pose[:, 2] += b_wall_t + radii
                            env.scene[ball_name].write_root_pose_to_sim_index(root_pose=bb_pose, env_ids=ids)
                            env.scene[ball_name].write_root_velocity_to_sim_index(root_velocity=zero_vel, env_ids=ids)
                            placed_slots += 1
                    empty_idx = min(placed_slots, len(slots) - 1)
                    empty_xy = slots[perms[:, empty_idx]]
                else:
                    empty_xy = torch.zeros((n, 2), device=env.device)
                env._so101_multibox_empty_slots[box_name][ids] = empty_xy
                env._so101_multibox_empty_slots[color_alias][ids] = empty_xy

        # 各環境を「把持スタート」にするか「通常ホームスタート」にするかを確率 grasp_prob で決定
        is_grasped = torch.rand(n, device=env.device) < grasp_prob
        default_pose = self.default_joint_pos.unsqueeze(0).expand(n, -1)

        # 1. 把持スタート姿勢の生成と妥当性チェック
        grasp_pose = default_pose.clone()
        jaw_center_w = None
        if is_grasped.any():
            if self.grip_table is None:
                self.grip_table = self._calibrate_grip_table(env, ids)

            # 机直上の把持ポーズ〜持ち上げ序盤ポーズの間をランダム補間し、少し関節ノイズを加える
            blend = torch.empty((n, 1), device=env.device).uniform_(0.0, 0.20)
            grasp_pose = torch.lerp(self.grasp_joint_pos.unsqueeze(0), self.lift_mid_joint_pos.unsqueeze(0), blend)
            noise = torch.zeros_like(grasp_pose)
            noise[:, 0].uniform_(-0.40, 0.40)  # shoulder_pan（ボール出現側にも届くよう広めに設定）
            noise[:, 1].uniform_(-0.03, 0.03)  # shoulder_lift
            noise[:, 2].uniform_(-0.03, 0.03)  # elbow_flex
            grasp_pose = grasp_pose + noise
            # 各環境のボール直径＋クリアランスになる角度をテーブルから算出
            grasp_pose[:, 5] = self._grip_angles_for_radii(radii, grip_clearance)

            # FKで爪の位置を確認し、机にめり込む姿勢・最初から目標高さ付近にある姿勢・箱と重なる姿勢は通常スタートへ
            robot.write_joint_position_to_sim_index(
                position=torch.where(is_grasped.unsqueeze(-1), grasp_pose, default_pose), env_ids=ids
            )
            env.sim.forward()
            jaw_center_w = grasp_center_w(env)[ids]
            fixed_w, moving_w = fingertip_positions_w(env)
            lowest_tip = torch.minimum(fixed_w[ids, 2], moving_w[ids, 2]) - origins[:, 2]
            center_xy = jaw_center_w[:, :2] - origins[:, :2]
            center_z = jaw_center_w[:, 2] - origins[:, 2]
            desk_top = 0.035 + h
            target_pick_h = ball_pick_target_height(env)[ids]
            valid = (
                (center_z >= min_lift_h + 0.002)
                & (center_z <= target_pick_h - 0.010)
                & (lowest_tip >= desk_top + 0.002)
            )
            if box_xy_local is not None:
                # 爪・ボールが箱の壁と重ならないよう XY クリアランス（箱半幅 + ボール半径 + 2cm）を確保
                clear_half_x = 0.5 * box_size_x + radii + 0.020
                clear_half_y = 0.5 * box_size_y + radii + 0.020
                in_box_footprint = (
                    ((center_xy[:, 0] - box_xy_local[:, 0]).abs() < clear_half_x)
                    & ((center_xy[:, 1] - box_xy_local[:, 1]).abs() < clear_half_y)
                )
                valid &= ~in_box_footprint
            is_grasped &= valid

        # 2. ボールの机上ランダム位置を先に決定（プレグラスプスタート時の目標XY計算に使用）
        ball_pos = torch.zeros((n, 7), device=env.device)
        u_x = torch.empty(n, device=env.device).uniform_(-ball_pos_noise[0], ball_pos_noise[0])
        u_y = torch.empty(n, device=env.device).uniform_(-ball_pos_noise[1], ball_pos_noise[1])
        ball_pos[:, 0] = ball_pos_center[0] + u_x
        ball_pos[:, 1] = ball_pos_center[1] + u_y
        ball_pos[:, 2] = rest_h
        if chosen_part_quat is not None:
            ball_pos[:, 3:7] = chosen_part_quat
        else:
            ball_pos[:, 6] = 1.0  # 単位クォータニオン (XYZW: 0, 0, 0, 1)
        if jaw_center_w is not None:
            ball_pos[is_grasped, :3] = jaw_center_w[is_grasped] - origins[is_grasped]

        # 2-b. プレグラスプスタート（Phase 0 関数接近＋VLM位置誤差を模擬したボール真上ポーズ）
        base_pose = default_pose
        if pregrasp_prob > 0.0:
            is_pregrasp = (~is_grasped) & (torch.rand(n, device=env.device) < pregrasp_prob)
            if is_pregrasp.any():
                pg_xyz = torch.zeros((n, 3), device=env.device)
                pg_xyz[:, 0] = ball_pos[:, 0] + torch.empty(n, device=env.device).uniform_(
                    -pregrasp_xy_noise, pregrasp_xy_noise
                )
                pg_xyz[:, 1] = ball_pos[:, 1] + torch.empty(n, device=env.device).uniform_(
                    -pregrasp_xy_noise, pregrasp_xy_noise
                )
                pg_z = (0.035 + h + 2.0 * radii + 0.045) + torch.empty(n, device=env.device).uniform_(
                    -pregrasp_z_noise, pregrasp_z_noise
                )
                pg_xyz[:, 2] = pg_z.clamp(min=0.065, max=0.22)
                pg_pose = self._solve_pregrasp_joints(env, ids, pg_xyz)
                base_pose = torch.where(is_pregrasp.unsqueeze(-1), pg_pose, default_pose)

        # 3. ロボット関節角度・目標角度の確定
        joint_pos = torch.where(is_grasped.unsqueeze(-1), grasp_pose, base_pose)
        joint_target = joint_pos.clone()
        # 把持スタートは最初の制御周期だけでも握り込むよう、閉じ方向の目標を与える
        # （相対関節位置アクションのため、2ステップ目以降の握り込みはポリシーの出力で決まる）
        joint_target[:, 5] = torch.where(is_grasped, joint_pos[:, 5] - grip_squeeze, joint_pos[:, 5])

        zeros = torch.zeros_like(joint_pos)
        robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=ids)
        robot.write_joint_velocity_to_sim_index(velocity=zeros, env_ids=ids)
        robot.set_joint_position_target_index(target=joint_target, env_ids=ids)
        robot.set_joint_velocity_target_index(target=zeros, env_ids=ids)

        # 4. ボール（またはマルチ部品）の配置（環境原点のオフセットを適用。part_piles が ball を管理する場合はスキップ）
        if not skip_primary_ball_reset:
            ball_world_pos = ball_pos.clone()
            ball_world_pos[:, :3] += origins
            zero_vel = torch.zeros((n, 6), device=env.device)

            if multi_part_specs and len(multi_part_specs) > 1 and chosen_part_idx is not None:
                # 各環境で選ばれた 1 部品を机上へ配置し、残り 2 部品はロボット背面側の床へ静かに退避する
                for p_i, spec in enumerate(multi_part_specs):
                    ent_name = spec[0]
                    is_active = (chosen_part_idx == p_i).unsqueeze(-1)
                    park_pose = torch.zeros((n, 7), device=env.device)
                    park_pose[:, 0] = -0.30
                    park_pose[:, 1] = -0.20 + 0.20 * p_i
                    park_pose[:, 2] = 0.03
                    park_pose[:, 6] = 1.0
                    park_pose[:, :3] += origins
                    write_pose = torch.where(is_active, ball_world_pos, park_pose)
                    ent = env.scene[ent_name]
                    ent.write_root_pose_to_sim_index(root_pose=write_pose, env_ids=ids)
                    ent.write_root_velocity_to_sim_index(root_velocity=zero_vel, env_ids=ids)
            else:
                ball = env.scene["ball"]
                ball.write_root_pose_to_sim_index(root_pose=ball_world_pos, env_ids=ids)
                ball.write_root_velocity_to_sim_index(root_velocity=zero_vel, env_ids=ids)

        # 4. 追跡フラグの初期化
        # 把持スタートでも grasped は最初から立てない。実際に保持できているかは進捗判定（両爪接触＋浮上が
        # 連続 grasp_steps）に任せる。最初から立てると、取り落とした場合に観測フラグが実態と食い違い、
        # 接近報酬や把持マイルストーンも得られなくなるため。
        for attr, shape, dtype, val in (
            ("_so101_reset_grasped", (env.num_envs,), torch.bool, False),
            ("_so101_reset_lifted", (env.num_envs,), torch.bool, False),
            ("_so101_reset_grasp_start", (env.num_envs,), torch.bool, is_grasped),
            ("_so101_reset_ball_pose", (env.num_envs, 7), torch.float32, ball_pos),
        ):
            if not hasattr(env, attr):
                setattr(env, attr, torch.zeros(shape, device=env.device, dtype=dtype))
            getattr(env, attr)[ids] = val


def reset_extra_worktable_objects(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    object_specs: tuple[tuple[str, tuple[float, float], tuple[float, float], float], ...] = (),
) -> None:
    """シナリオで追加配置された 2 個目以降の机上オブジェクト（``extra_obj_*``）をリセットする。"""
    if not object_specs:
        return
    ids = _ids(env, env_ids)
    n = len(ids)
    if n == 0:
        return
    origins = env.scene.env_origins[ids]
    support_h = getattr(env, "_so101_support_height", 0.0)
    h = support_h[ids] if isinstance(support_h, torch.Tensor) else support_h
    zero_vel = torch.zeros((n, 6), device=env.device)

    for entity_name, center_xy, noise_xy, z_offset in object_specs:
        if entity_name not in env.scene.keys():  # noqa: SIM118
            continue
        pose = torch.zeros((n, 7), device=env.device)
        pose[:, 0] = center_xy[0] + torch.empty(n, device=env.device).uniform_(-noise_xy[0], noise_xy[0])
        pose[:, 1] = center_xy[1] + torch.empty(n, device=env.device).uniform_(-noise_xy[1], noise_xy[1])
        pose[:, 2] = 0.035 + h + z_offset
        pose[:, 6] = 1.0
        pose[:, :3] += origins
        entity = env.scene[entity_name]
        entity.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        entity.write_root_velocity_to_sim_index(root_velocity=zero_vel, env_ids=ids)


def reset_part_piles(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    pile_specs: tuple[tuple, ...] = (),
) -> None:
    """トレー上に部品群（15〜25個等）を初期めり込みゼロの多段グリッドで山積みリセットする。

    各 ``pile_specs`` 要素は ``(entity_names, center_xy, pile_radius, layer_height, base_z[, lay_flat])``。
    ``lay_flat=True``（ペグ等の細長円柱）では、RL 学習姿勢と同じ横倒し（X軸90度回転）＋層ごとの
    井桁（3x2 / 2x3）配置で水平・垂直の初期干渉をゼロにし、底面反発による飛び出しを防ぐ。
    """
    if not pile_specs:
        return
    ids = _ids(env, env_ids)
    n = len(ids)
    if n == 0:
        return
    origins = env.scene.env_origins[ids]
    support_h = getattr(env, "_so101_support_height", 0.0)
    h = support_h[ids] if isinstance(support_h, torch.Tensor) else support_h
    zero_vel = torch.zeros((n, 6), device=env.device)

    # 直立・コンパクト部品用 3x3 グリッド（9個/層 × 3層 = 27枠）
    grid_3x3 = (
        (-1.0, -1.0), (0.0, -1.0), (1.0, -1.0),
        (-1.0,  0.0), (0.0,  0.0), (1.0,  0.0),
        (-1.0,  1.0), (0.0,  1.0), (1.0,  1.0),
    )
    # 横倒し細長部品（長さ50mm×径16mm）用 3x2 / 2x3 井桁グリッド（6個/層）
    # 偶数層: yaw≈0（Y方向に長い）-> X3列(間隔4.4cm)×Y2行(間隔7.2cm)
    grid_flat_even = (
        (-0.044, -0.036), (0.0, -0.036), (0.044, -0.036),
        (-0.044,  0.036), (0.0,  0.036), (0.044,  0.036),
    )
    # 奇数層: yaw≈90°（X方向に長い）-> X2列(間隔7.2cm)×Y3行(間隔4.4cm)
    grid_flat_odd = (
        (-0.036, -0.044), (0.036, -0.044),
        (-0.036,  0.000), (0.036,  0.000),
        (-0.036,  0.044), (0.036,  0.044),
    )
    inv_sqrt2 = math.sqrt(0.5)

    for spec in pile_specs:
        entity_names, center_xy, pile_radius, layer_height, base_z = spec[:5]
        lay_flat = bool(spec[5]) if len(spec) >= 6 else False
        for idx, entity_name in enumerate(entity_names):
            if entity_name not in env.scene.keys():  # noqa: SIM118
                continue
            pose = torch.zeros((n, 7), device=env.device)
            if lay_flat:
                layer = idx // 6
                slot = idx % 6
                odd = (layer % 2) == 1
                ox, oy = grid_flat_odd[slot] if odd else grid_flat_even[slot]
                scale = max(0.85, 1.0 - 0.06 * layer)
                jx = torch.empty(n, device=env.device).uniform_(-0.002, 0.002)
                jy = torch.empty(n, device=env.device).uniform_(-0.002, 0.002)
                pose[:, 0] = center_xy[0] + ox * scale + jx
                pose[:, 1] = center_xy[1] + oy * scale + jy
                pose[:, 2] = base_z + h + layer * layer_height
                # 層ごとに 0° / 90° ± 10° のヨー回転 + X軸90°横倒し（XYZW 順: q_z(yaw) * q_x(pi/2)）
                base_yaw = (0.5 * math.pi) if odd else 0.0
                yaw = base_yaw + torch.empty(n, device=env.device).uniform_(-0.18, 0.18)
                half_yaw = 0.5 * yaw
                c_y = torch.cos(half_yaw)
                s_y = torch.sin(half_yaw)
                pose[:, 3] = c_y * inv_sqrt2
                pose[:, 4] = s_y * inv_sqrt2
                pose[:, 5] = s_y * inv_sqrt2
                pose[:, 6] = c_y * inv_sqrt2
            else:
                layer = idx // 9
                slot = idx % 9
                gx, gy = grid_3x3[slot]
                # 上層ほど中央寄りにして自然な山型にする（各層の間隔を十分確保し初期めり込みを防止）
                layer_scale = max(0.50, 1.0 - 0.22 * layer)
                step_xy = pile_radius * layer_scale
                # 層ごとに少しオフセットして交互に積む
                layer_shift_x = 0.008 * (layer % 2)
                layer_shift_y = -0.008 * (layer % 2)

                jx = torch.empty(n, device=env.device).uniform_(-0.003, 0.003)
                jy = torch.empty(n, device=env.device).uniform_(-0.003, 0.003)
                pose[:, 0] = center_xy[0] + gx * step_xy + layer_shift_x + jx
                pose[:, 1] = center_xy[1] + gy * step_xy + layer_shift_y + jy
                pose[:, 2] = base_z + h + layer * layer_height
                # ランダムなヨー回転（XYZW 順: 0, 0, sin(yaw/2), cos(yaw/2)）
                half_yaw = torch.empty(n, device=env.device).uniform_(0.0, math.pi)
                pose[:, 5] = torch.sin(half_yaw)
                pose[:, 6] = torch.cos(half_yaw)
            pose[:, :3] += origins

            entity = env.scene[entity_name]
            entity.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
            entity.write_root_velocity_to_sim_index(root_velocity=zero_vel, env_ids=ids)


class randomize_wrist_camera_mount(ManagerTermBase):
    """Offset the wrist camera from its nominal mount by a per-episode translation [m] and rotation [rad]."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.nominal_position = self.nominal_orientation = None

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | None,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg,
        position_range: float,
        rotation_range: float,
    ) -> None:
        ids = _ids(env, env_ids)
        camera = env.scene.sensors[sensor_cfg.name]
        robot = env.scene[asset_cfg.name]
        env.sim.forward()
        carrier_position = robot.data.body_pos_w.torch[:, asset_cfg.body_ids[0]]
        carrier_orientation = robot.data.body_quat_w.torch[:, asset_cfg.body_ids[0]]
        if self.nominal_position is None:
            self.nominal_position, self.nominal_orientation = subtract_frame_transforms(
                carrier_position, carrier_orientation, camera.data.pos_w.torch, camera.data.quat_w_ros.torch
            )
        translation = torch.empty(len(ids), 3, device=env.device).uniform_(-position_range, position_range)
        rotation = quat_from_euler_xyz(*torch.empty_like(translation).uniform_(-rotation_range, rotation_range).T)
        local_position, local_orientation = combine_frame_transforms(
            self.nominal_position[ids], self.nominal_orientation[ids], translation, rotation
        )
        position, orientation = combine_frame_transforms(
            carrier_position[ids], carrier_orientation[ids], local_position, local_orientation
        )
        camera.set_world_poses(position, orientation, env_ids=ids, convention="ros")
        camera.reset(env_ids=ids)
