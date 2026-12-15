"""制御ドメイン: FKテーブル構築（標準/遠距離分離）と等速軌道追従用の目標関節角算出。"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab_tutorial.tasks.place_vial.mdp.task import BOX_HEIGHT, ball_radius, grasp_center_w

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

SO101_ALL_JOINTS: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

# 等速軌道追従パラメータ（重力＋クーロン静止摩擦によるストールを防ぎつつ滑らかに動かす）
TRAJ_MAX_STEP_RAD: float = 0.04
TRAJ_MAX_LEAD_RAD: float = 0.20


def compute_pregrasp_z(env: ManagerBasedRLEnv, clearance: float = 0.045) -> torch.Tensor:
    """AI/幾何計算: 机高さ(0.035) + ボール直径(2*r) + クリアランスからボール真上のプレグラスプ高さを算出する。"""
    r = ball_radius(env)
    return 0.035 + 2.0 * r + clearance


def compute_safe_lift_z(env: ManagerBasedRLEnv, box_height: float = BOX_HEIGHT, margin: float = 0.025) -> torch.Tensor:
    """AI/幾何計算: 机高さ(0.035) + 箱の壁の高さ + ボール半径 + 安全マージンから必要持ち上げ高さを動的算出する。"""
    r = ball_radius(env)
    return 0.035 + box_height + r + margin


def calibrate_fk_table(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """机全域をカバーする5関節角度と両爪中心ローカル座標(XYZ)の対応テーブルをFKで構築する。

    異なる手首角度（``wrist_flex``）のIK解を補間で混ぜないよう、
    標準テーブル（``wrist_flex=1.15``）と遠距離リーチ用テーブル（``wrist_flex=0.75``）を分離して返す。
    """
    robot = env.scene["robot"]
    device = env.device
    saved_q = robot.data.joint_pos.torch.clone()
    all_joint_ids = env._so101_vlm_all_joint_ids

    pans = torch.linspace(-1.75, 1.75, 29, device=device)
    lifts = torch.linspace(-0.75, 1.15, 15, device=device)
    elbows = torch.linspace(-1.15, 0.55, 13, device=device)
    grid_pan, grid_lift, grid_elbow = torch.meshgrid(pans, lifts, elbows, indexing="ij")
    num_pts = grid_pan.numel()

    n = env.num_envs
    all_ids = torch.arange(n, device=device)
    origins = env.scene.env_origins

    def _build_for_wrist(wrist_flex: float) -> tuple[torch.Tensor, torch.Tensor]:
        q_ordered = torch.zeros((num_pts, 6), device=device)
        q_ordered[:, 0] = grid_pan.reshape(-1)
        q_ordered[:, 1] = grid_lift.reshape(-1)
        q_ordered[:, 2] = grid_elbow.reshape(-1)
        q_ordered[:, 3] = wrist_flex
        q_ordered[:, 4] = -0.8044
        q_ordered[:, 5] = math.radians(18.0)

        q_sim = torch.zeros_like(q_ordered)
        q_sim[:, all_joint_ids] = q_ordered

        tcp_local = torch.zeros((num_pts, 3), device=device)
        for start in range(0, num_pts, n):
            chunk = q_sim[start : start + n]
            k = len(chunk)
            robot.write_joint_position_to_sim_index(position=chunk, env_ids=all_ids[:k])
            env.sim.forward()
            tcp_w = grasp_center_w(env)[:k]
            tcp_local[start : start + k] = tcp_w - origins[:k]

        valid_mask = tcp_local[:, 2] >= 0.030
        return q_ordered[valid_mask, :5], tcp_local[valid_mask]

    q_std, tcp_std = _build_for_wrist(1.15)
    q_far, tcp_far = _build_for_wrist(0.75)

    robot.write_joint_position_to_sim_index(position=saved_q, env_ids=all_ids)
    env.sim.forward()

    print(
        f"[VLM制御] アームFKテーブル構築完了 "
        f"(標準={len(q_std)}/{num_pts}, 遠距離={len(q_far)}/{num_pts}, "
        f"Z範囲: {float(tcp_std[:, 2].min()):.3f}〜{float(tcp_std[:, 2].max()):.3f}m)"
    )
    return q_std, tcp_std, q_far, tcp_far


def solve_arm_joints_from_table(
    env: ManagerBasedRLEnv, target_local_xyz: torch.Tensor
) -> torch.Tensor:
    """FKテーブルから目標ローカル座標 ``target_local_xyz`` [N, 3] に対応する5関節角度 [N, 5] を補間算出する。

    標準テーブル（``wrist_flex=1.15``）を優先し、2.5cm以内に届かない遠距離目標のみ
    遠距離テーブル（``wrist_flex=0.75``）へ切り替える（異なる手首角は決して混在補間しない）。
    """
    if env._so101_vlm_fk_table is None:
        env._so101_vlm_fk_table = calibrate_fk_table(env)
    q_std, tcp_std, q_far, tcp_far = env._so101_vlm_fk_table

    dists_std = torch.linalg.vector_norm(tcp_std.unsqueeze(0) - target_local_xyz.unsqueeze(1), dim=-1)
    top_d_std, top_i_std = dists_std.topk(4, largest=False, dim=-1)
    w_std = (-top_d_std / 0.012).softmax(dim=-1)
    q_out_std = (q_std[top_i_std] * w_std.unsqueeze(-1)).sum(dim=1)

    need_far = top_d_std[:, 0] > 0.025
    if not need_far.any():
        return q_out_std

    dists_far = torch.linalg.vector_norm(tcp_far.unsqueeze(0) - target_local_xyz.unsqueeze(1), dim=-1)
    top_d_far, top_i_far = dists_far.topk(4, largest=False, dim=-1)
    w_far = (-top_d_far / 0.012).softmax(dim=-1)
    q_out_far = (q_far[top_i_far] * w_far.unsqueeze(-1)).sum(dim=1)

    use_far = need_far & (top_d_far[:, 0] < top_d_std[:, 0])
    return torch.where(use_far.unsqueeze(-1), q_out_far, q_out_std)


def move_arm_approach_ball_joints(
    env: ManagerBasedRLEnv, ball_xy_local: torch.Tensor, pregrasp_z: torch.Tensor, wrist_roll: torch.Tensor
) -> torch.Tensor:
    """VLMが検出した箱外ボールの真上（プレグラスプ位置）へ移動する5関節角度を算出する。"""
    target_xyz = torch.zeros((env.num_envs, 3), device=env.device)
    target_xyz[:, :2] = ball_xy_local
    target_xyz[:, 2] = pregrasp_z
    q = solve_arm_joints_from_table(env, target_xyz)
    q[:, 4] = wrist_roll
    return q


def move_arm_vertical_joints(
    env: ManagerBasedRLEnv,
    lift_z: torch.Tensor,
    wrist_roll: torch.Tensor,
    lift_xy_local: torch.Tensor | None = None,
) -> torch.Tensor:
    """把持開始時のXY座標を保ったまま、指定された高さ lift_z まで真上に垂直上昇する5関節角度を算出する。"""
    if lift_xy_local is None:
        origins = env.scene.env_origins
        lift_xy_local = (grasp_center_w(env) - origins)[:, :2]
    target_xyz = torch.zeros((env.num_envs, 3), device=env.device)
    target_xyz[:, :2] = lift_xy_local
    target_xyz[:, 2] = lift_z
    q = solve_arm_joints_from_table(env, target_xyz)
    q[:, 4] = wrist_roll
    return q


def move_arm_horizontal_joints(
    env: ManagerBasedRLEnv, target_xy_local: torch.Tensor, lift_z: torch.Tensor, wrist_roll: torch.Tensor
) -> torch.Tensor:
    """安全高さ lift_z を維持したまま、目標XY座標の真上へ水平移動する5関節角度を算出する。"""
    target_xyz = torch.zeros((env.num_envs, 3), device=env.device)
    target_xyz[:, :2] = target_xy_local
    target_xyz[:, 2] = lift_z
    q = solve_arm_joints_from_table(env, target_xyz)
    q[:, 4] = wrist_roll
    return q


def move_arm_drop_joints(
    env: ManagerBasedRLEnv, target_xy_local: torch.Tensor, drop_z: torch.Tensor, wrist_roll: torch.Tensor
) -> torch.Tensor:
    """目標XY座標の上空から、箱の中の投下高さ drop_z まで垂直降下する5関節角度を算出する。"""
    target_xyz = torch.zeros((env.num_envs, 3), device=env.device)
    target_xyz[:, :2] = target_xy_local
    target_xyz[:, 2] = drop_z
    q = solve_arm_joints_from_table(env, target_xyz)
    q[:, 4] = wrist_roll
    return q
