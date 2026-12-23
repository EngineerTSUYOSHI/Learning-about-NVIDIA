"""ボール把持＆箱投入（Pick & Place）の終了判定モジュール。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, TerminationTermCfg

from .progress import ball_place_progress
from .task import (
    ball_height,
    ball_in_box,
    ball_is_holding,
    ball_lift_min_height,
    ball_pick_target_height,
    contact_force,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class ball_lift_success(ManagerTermBase):
    """Ver4: ボールを両爪で把持し、机から目標高さ（+4cm）まで持ち上げて安定静止したら成功とする。"""

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.progress = ball_place_progress(env)
        self.max_support_force = torch.zeros(self.num_envs, device=self.device)
        self.support_contact_time = torch.zeros_like(self.max_support_force)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.progress.reset(ids)
        self.max_support_force[ids] = 0.0
        self.support_contact_time[ids] = 0.0
        if hasattr(self._env, "_so101_reset_grasped"):
            grasped = self._env._so101_reset_grasped[ids]
            self.progress.grasped[ids] = grasped
            self.progress.grasp_count[ids] = torch.where(grasped, self.progress.grasp_steps, 0)
            self.progress.lifted[ids] = self._env._so101_reset_lifted[ids]

    def __call__(self, env: ManagerBasedRLEnv, terminate: bool = True) -> torch.Tensor:
        holding = ball_is_holding(env)  # 両爪でボールを挟み、机から浮かせているか
        lifted = holding & (ball_height(env) >= ball_pick_target_height(env))  # 目標高さ（+4cm）に達したか

        success = self.progress.update_pick(holding, lifted, env.episode_length_buf)

        log = env.extras.setdefault("log", {})
        log["Metrics/grasp_rate"] = self.progress.grasped.float().mean()
        log["Metrics/lift_rate"] = self.progress.lifted.float().mean()
        log["Metrics/success_rate"] = success.float().mean()
        if hasattr(env, "_so101_reset_grasp_start"):
            log["Metrics/grasp_start_rate"] = env._so101_reset_grasp_start.float().mean()
        if "fixed_jaw_support" in env.scene.sensors:
            support_force = torch.maximum(
                contact_force(env, "fixed_jaw_support"), contact_force(env, "moving_jaw_support")
            )
            self.max_support_force = torch.maximum(self.max_support_force, support_force)
            self.support_contact_time += (support_force > 1.0).float() * env.step_dt
            log["Safety/peak_jaw_support_force_n"] = self.max_support_force.mean()
            env._so101_terminal_max_support_force = self.max_support_force.clone()
            env._so101_terminal_support_contact_time = self.support_contact_time.clone()

        env._so101_terminal_time_to_success_s = self.progress.time_to_success.float() * env.step_dt
        env._so101_terminal_progress = torch.stack(
            (
                self.progress.grasped,
                self.progress.lifted,
                torch.zeros_like(success, dtype=torch.bool),
                torch.zeros_like(success, dtype=torch.bool),
            ),
            dim=-1,
        )
        if not terminate:
            return torch.zeros_like(success)
        return success


def ball_dropped(env: ManagerBasedRLEnv) -> torch.Tensor:
    """一度持ち上げたボールが箱の外の机（マット）の上まで落ちた場合に終了判定を返す。"""
    fallen = ball_height(env) < ball_lift_min_height(env)
    progress = ball_place_progress(env)
    in_box = ball_in_box(env)
    return progress.lifted & fallen & ~in_box


def active_object_out_of_bound(
    env: ManagerBasedRLEnv,
    in_bound_range: dict[str, tuple[float, float]],
) -> torch.Tensor:
    """現在のアクティブ対象オブジェクト（マルチ部品ランダム学習含む）が範囲外へ出た場合に True を返す。"""
    from .task import ball_grasp_point_w

    pos_local = ball_grasp_point_w(env) - env.scene.env_origins
    out = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    axis_map = {"x": 0, "y": 1, "z": 2}
    for axis_name, (low, high) in in_bound_range.items():
        idx = axis_map[axis_name]
        out |= (pos_local[:, idx] < float(low)) | (pos_local[:, idx] > float(high))
    return out
