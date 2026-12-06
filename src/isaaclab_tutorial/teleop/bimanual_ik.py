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

    xy_speed_mps: float = 0.24  # 水平移動の最大速度 [m/s]
    z_speed_mps: float = 0.20  # 上下移動の最大速度 [m/s]
    roll_speed_radps: float = 2.0  # 手首ロールの最大角速度 [rad/s]
    deadzone: float = 0.10

    # ロボットベース基準ローカル座標のワークスペース [m]
    # 実機 SO-ARM101 のフル可動域をカバーする広めの既定値（起動時の FK キャリブレーションで実測範囲へ自動同期）
    x_bounds: tuple[float, float] = (-0.36, 0.44)
    y_bounds: tuple[float, float] = (-0.44, 0.44)
    z_bounds: tuple[float, float] = (0.030, 0.48)

    # 手首ロール・グリッパの範囲 [rad]（SO-ARM101 実機キャリブレーション値に準拠）
    roll_bounds: tuple[float, float] = (-2.7438, 2.8412)
    gripper_open_rad: float = math.radians(100.0)
    gripper_closed_rad: float = math.radians(-12.5)

    # 60 Hz での目標関節角ローパスフィルタ係数（1.0=フィルタ無し、0.25〜0.40=滑らか追従）
    joint_smoothing_alpha: float = 0.35

    # IK 補間の近傍数・ガウス幅 [m]・姿勢連続性重み・自然な下向き把持姿勢の優先重み
    ik_top_k: int = 8
    ik_sigma_m: float = 0.008
    ik_continuity_weight: float = 0.006
    ik_branch_radius_rad: float = 0.65
    ik_downward_weight: float = 0.015
    ik_preferred_jaw_z: float = -0.85  # -1.0=真下向き, 0.0=水平前向き, +1.0=真上向き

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

        # FK キャリブレーション結果（pan=0 断面テーブル＋厳密 Z 軸回転モデルで実機フル可動域をカバー）
        self._fk_q3_table: torch.Tensor | None = None  # [M, 3]: (shoulder_lift, elbow_flex, wrist_flex)
        self._fk_rx_table: torch.Tensor | None = None  # [M]: pan=0 時の (tcp_x - pan_axis_x)
        self._fk_ry_table: torch.Tensor | None = None  # [M]: pan=0 時の (tcp_y - pan_axis_y)
        self._fk_z_table: torch.Tensor | None = None  # [M]: pan=0 時の tcp_z
        self._fk_alpha0_table: torch.Tensor | None = None  # [M]: atan2(ry, rx)
        self._fk_jaw_dir_z: torch.Tensor | None = None  # [M]: 爪先方向ベクトルの Z 成分（-1=真下, +1=真上）
        self._pan_axis_xy: tuple[float, float] = (0.0, 0.0)
        self._pan_sign: float = -1.0
        self._joint_limits_min: torch.Tensor | None = None  # [6]
        self._joint_limits_max: torch.Tensor | None = None  # [6]
        self._last_arm_q4: dict[str, torch.Tensor] = {}
        self._smoothed_action: torch.Tensor | None = None
        self._arm_joint_ids: dict[str, list[int]] = {}

    def reset_targets_to_home(self) -> None:
        """両腕の目標手先位置・姿勢・グリッパをホーム状態へ戻す。"""
        for arm in (self.left, self.right):
            arm.x, arm.y, arm.z = self.cfg.home_local_xyz
            arm.wrist_roll = self.cfg.home_wrist_roll
            arm.gripper_rad = self.cfg.gripper_open_rad
        self._last_arm_q4.clear()
        self._smoothed_action = None

    def sync_targets_from_env(self, env: ManagerBasedRLEnv) -> None:
        """現在のシミュレーション上の両腕 TCP 位置を目標値の初期値として同期する。"""
        for side, arm_state, robot_name in (("left", self.left, "robot_left"), ("right", self.right, "robot_right")):
            robot = env.scene[robot_name]
            tcp_w = compute_robot_grasp_center_w(env, robot_name)[0]
            base_w = robot.data.root_pos_w.torch[0]
            rel = (tcp_w - base_w).detach().cpu().tolist()
            arm_state.x = self._clamp(rel[0], self.cfg.x_bounds)
            arm_state.y = self._clamp(rel[1], self.cfg.y_bounds)
            arm_state.z = self._clamp(rel[2], self.cfg.z_bounds)

            joint_ids = self._get_joint_ids(env, robot_name)
            q_now_t = robot.data.joint_pos.torch[0, joint_ids].detach().clone()
            q_now = q_now_t.cpu().tolist()
            arm_state.wrist_roll = self._clamp(q_now[4], self.cfg.roll_bounds)
            arm_state.gripper_rad = q_now[5]
            self._last_arm_q4[side] = q_now_t[:4].to(dtype=torch.float32)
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
        """``robot_left`` の実機関節リミット全域を用いて共有 FK テーブルを構築する（起動時 1 回のみ）。

        ``shoulder_pan`` は厳密な Z 軸回転として解析的に扱うことで、
        ``(shoulder_lift, elbow_flex, wrist_flex)`` の全物理可動域を高速かつ高精度にカバーする。
        """
        robot = env.scene["robot_left"]
        device = env.device
        all_joint_ids = self._get_joint_ids(env, "robot_left")
        saved_q = robot.data.joint_pos.torch.clone()
        base_w = robot.data.root_pos_w.torch[0].clone()
        env_id_0 = torch.zeros(1, dtype=torch.long, device=device)

        # 1. シミュレータ（実機 USD 定義）から 6 関節の物理リミットを直接取得
        limits = robot.data.joint_pos_limits.torch[0, all_joint_ids].to(dtype=torch.float32)
        q_min = limits[:, 0].clone()
        q_max = limits[:, 1].clone()
        self._joint_limits_min = q_min
        self._joint_limits_max = q_max
        self.cfg.roll_bounds = (float(q_min[4].item()), float(q_max[4].item()))
        self.cfg.gripper_closed_rad = max(self.cfg.gripper_closed_rad, float(q_min[5].item()))
        self.cfg.gripper_open_rad = min(self.cfg.gripper_open_rad, float(q_max[5].item()))

        # 2. shoulder_pan の回転軸 (x0, y0) と回転符号を 3 点測定で厳密同定
        probe_pts: list[torch.Tensor] = []
        for probe_pan in (-1.0, 0.0, 1.0):
            q_probe = torch.zeros((1, 6), device=device)
            q_probe[0, all_joint_ids[0]] = probe_pan
            q_probe[0, all_joint_ids[1]] = 0.2
            q_probe[0, all_joint_ids[2]] = 0.3
            q_probe[0, all_joint_ids[3]] = 0.5
            q_probe[0, all_joint_ids[4]] = self.cfg.home_wrist_roll
            q_probe[0, all_joint_ids[5]] = math.radians(18.0)
            robot.write_joint_position_to_sim_index(position=q_probe, env_ids=env_id_0)
            env.sim.forward()
            probe_pts.append((compute_robot_grasp_center_w(env, "robot_left")[0] - base_w).detach().cpu())

        p1, p2, p3 = probe_pts[0][:2], probe_pts[1][:2], probe_pts[2][:2]
        mat_a = torch.stack([2.0 * (p2 - p1), 2.0 * (p3 - p2)])
        vec_b = torch.tensor([(p2 @ p2 - p1 @ p1).item(), (p3 @ p3 - p2 @ p2).item()])
        axis_xy = torch.linalg.solve(mat_a, vec_b)
        x0, y0 = float(axis_xy[0].item()), float(axis_xy[1].item())
        v0 = p2 - axis_xy
        v1 = p3 - axis_xy
        rot_ang = math.atan2(float(v0[0] * v1[1] - v0[1] * v1[0]), float(v0[0] * v1[0] + v0[1] * v1[1]))
        self._pan_axis_xy = (x0, y0)
        self._pan_sign = 1.0 if rot_ang >= 0.0 else -1.0

        # 3. pan=0 断面で (shoulder_lift, elbow_flex, wrist_flex) の実機フル可動域を掃引
        lifts = torch.linspace(float(q_min[1].item()), float(q_max[1].item()), 21, device=device)
        elbows = torch.linspace(float(q_min[2].item()), float(q_max[2].item()), 21, device=device)
        wrists = torch.linspace(float(q_min[3].item()), float(q_max[3].item()), 9, device=device)
        grid_lift, grid_elbow, grid_wrist = torch.meshgrid(lifts, elbows, wrists, indexing="ij")
        num_pts = grid_lift.numel()

        q_ordered = torch.zeros((num_pts, 6), device=device)
        q_ordered[:, 0] = 0.0
        q_ordered[:, 1] = grid_lift.reshape(-1)
        q_ordered[:, 2] = grid_elbow.reshape(-1)
        q_ordered[:, 3] = grid_wrist.reshape(-1)
        q_ordered[:, 4] = self.cfg.home_wrist_roll
        q_ordered[:, 5] = math.radians(18.0)

        q_sim = torch.zeros_like(q_ordered)
        q_sim[:, all_joint_ids] = q_ordered

        from isaaclab.utils.math import quat_apply

        fixed_idx = robot.find_bodies("gripper")[0][0]
        local_jaw_axis = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=device)

        tcp_rel = torch.zeros((num_pts, 3), device=device)
        jaw_dir_z = torch.zeros((num_pts,), device=device)
        for i in range(num_pts):
            robot.write_joint_position_to_sim_index(position=q_sim[i : i + 1], env_ids=env_id_0)
            env.sim.forward()
            tcp_rel[i] = compute_robot_grasp_center_w(env, "robot_left")[0] - base_w
            q_grip = robot.data.body_quat_w.torch[0:1, fixed_idx]
            jaw_dir_z[i] = quat_apply(q_grip, local_jaw_axis)[0, 2]

        robot.write_joint_position_to_sim_index(position=saved_q, env_ids=env_id_0)
        env.sim.forward()

        # 机面より下に深くめり込む姿勢のみ除外（机表面 0.035m 付近までは到達可能にする）
        valid = tcp_rel[:, 2] >= 0.028
        valid_tcp = tcp_rel[valid]
        rx = valid_tcp[:, 0] - x0
        ry = valid_tcp[:, 1] - y0
        self._fk_q3_table = q_ordered[valid, 1:4]
        self._fk_rx_table = rx
        self._fk_ry_table = ry
        self._fk_z_table = valid_tcp[:, 2]
        self._fk_alpha0_table = torch.atan2(ry, rx)
        self._fk_jaw_dir_z = jaw_dir_z[valid]

        # 4. 実測の物理到達範囲に合わせてワークスペース境界を自動拡張
        r_max = float(torch.hypot(rx, ry).max().item())
        z_min = float(valid_tcp[:, 2].min().item())
        z_max = float(valid_tcp[:, 2].max().item())
        self.cfg.x_bounds = (x0 - r_max, x0 + r_max)
        self.cfg.y_bounds = (y0 - r_max, y0 + r_max)
        self.cfg.z_bounds = (max(0.030, z_min), z_max)

        print(
            f"[BimanualIK] 実機フル可動域 FK テーブル構築完了 "
            f"(有効 {len(self._fk_q3_table)}/{num_pts} 点, "
            f"水平リーチ最大 {r_max:.3f}m, Z: {z_min:.3f}〜{z_max:.3f}m, "
            f"pan: {math.degrees(float(q_min[0])):.0f}〜{math.degrees(float(q_max[0])):.0f}°, "
            f"lift: {math.degrees(float(q_min[1])):.0f}〜{math.degrees(float(q_max[1])):.0f}°, "
            f"elbow: {math.degrees(float(q_min[2])):.0f}〜{math.degrees(float(q_max[2])):.0f}°, "
            f"wrist_flex: {math.degrees(float(q_min[3])):.0f}〜{math.degrees(float(q_max[3])):.0f}°)"
        )

    def solve_single_arm_joints(
        self,
        arm: ArmTargetState,
        device: str | torch.device,
        prev_q4: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """解析的 pan 回転＋実機フル可動域 FK テーブル補間で片腕の目標 6 関節角 ``[6]`` を算出する。"""
        if (
            self._fk_q3_table is None
            or self._fk_rx_table is None
            or self._fk_ry_table is None
            or self._fk_z_table is None
            or self._fk_alpha0_table is None
            or self._joint_limits_min is None
            or self._joint_limits_max is None
        ):
            raise RuntimeError("FK テーブルが未構築です。先に calibrate_fk_table(env) を呼んでください。")

        x0, y0 = self._pan_axis_xy
        pan_min = float(self._joint_limits_min[0].item())
        pan_max = float(self._joint_limits_max[0].item())

        dx = arm.x - x0
        dy = arm.y - y0
        phi = math.atan2(dy, dx)

        # 各断面点に対して目標 (x, y) 方向へ厳密に向けるための shoulder_pan を一括算出
        delta = torch.atan2(torch.sin(phi - self._fk_alpha0_table), torch.cos(phi - self._fk_alpha0_table))
        pan_cand = (self._pan_sign * delta).clamp(pan_min, pan_max)
        theta = self._pan_sign * pan_cand
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)
        px = x0 + self._fk_rx_table * cos_t - self._fk_ry_table * sin_t
        py = y0 + self._fk_rx_table * sin_t + self._fk_ry_table * cos_t

        pos_dists = torch.sqrt((px - arm.x) ** 2 + (py - arm.y) ** 2 + (self._fk_z_table - arm.z) ** 2)
        q4_cand = torch.cat([pan_cand.unsqueeze(-1), self._fk_q3_table], dim=-1)

        if prev_q4 is not None:
            joint_step = torch.linalg.vector_norm(q4_cand - prev_q4.to(device=device).unsqueeze(0), dim=-1)
            score = pos_dists + self.cfg.ik_continuity_weight * joint_step
        else:
            score = pos_dists

        # 同じ手先位置に到達できる姿勢が複数ある場合、爪が空を向かず自然な下向き把持姿勢を優先する
        if self._fk_jaw_dir_z is not None and self.cfg.ik_downward_weight > 0.0:
            score = score + self.cfg.ik_downward_weight * (self._fk_jaw_dir_z - self.cfg.ik_preferred_jaw_z) ** 2

        # 最適姿勢と同じ姿勢ブランチ内の近傍点だけで滑らかにガウス補間（異なるブランチの平均化を防止）
        best_idx = int(torch.argmin(score).item())
        q4_best = q4_cand[best_idx]
        branch_dist = torch.linalg.vector_norm(q4_cand - q4_best.unsqueeze(0), dim=-1)
        branch_score = score + torch.where(
            branch_dist <= self.cfg.ik_branch_radius_rad,
            torch.zeros_like(score),
            torch.full_like(score, 1.0e3),
        )
        k = min(self.cfg.ik_top_k, len(q4_cand))
        _, top_i = branch_score.topk(k, largest=False)
        top_pos_d = pos_dists[top_i]
        weights = (-(top_pos_d - top_pos_d.min()) / max(self.cfg.ik_sigma_m, 1.0e-4)).softmax(dim=-1)
        q4 = (q4_cand[top_i] * weights.unsqueeze(-1)).sum(dim=0)

        q_full = torch.empty(6, dtype=torch.float32, device=device)
        q_full[:4] = q4
        q_full[4] = arm.wrist_roll
        q_full[5] = arm.gripper_rad
        return torch.clamp(q_full, min=self._joint_limits_min, max=self._joint_limits_max)

    def compute_action(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        """現在の両腕目標から 12 次元の絶対目標関節角アクション ``[1, 12]`` を生成する。"""
        if self._fk_q3_table is None:
            self.calibrate_fk_table(env)
        q_left = self.solve_single_arm_joints(self.left, env.device, prev_q4=self._last_arm_q4.get("left"))
        q_right = self.solve_single_arm_joints(self.right, env.device, prev_q4=self._last_arm_q4.get("right"))
        self._last_arm_q4["left"] = q_left[:4].detach()
        self._last_arm_q4["right"] = q_right[:4].detach()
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
