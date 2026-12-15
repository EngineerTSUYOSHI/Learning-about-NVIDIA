"""Observation terms: task-specific state features."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from .progress import ball_place_progress
from .task import jaw_contacts

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def joint_target(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Joint-position targets currently sent to the drives [rad]."""
    return env.scene[asset_cfg.name].data.joint_pos_target.torch[:, asset_cfg.joint_ids]


def encoder_joint_pos(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Joint positions as the robot's encoders report them, including the sampled calibration bias [rad]."""
    return env.scene[asset_cfg.name].data.joint_pos.torch[:, asset_cfg.joint_ids] + getattr(
        env, "_so101_encoder_bias", 0.0
    )


def encoder_joint_target(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Joint targets in the same (biased) encoder coordinates as :func:`encoder_joint_pos` [rad]."""
    return joint_target(env, asset_cfg) + getattr(env, "_so101_encoder_bias", 0.0)


def progress_flags(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Ver4: 把持・リフトのマイルストーン達成フラグ（マルコフ性を保つための観測）。"""
    progress = ball_place_progress(env)
    return torch.stack((progress.grasped, progress.lifted), dim=-1).float()


def jaw_contact_flags(env: ManagerBasedRLEnv) -> torch.Tensor:
    """固定爪・可動爪・両爪同時接触の特権観測フラグ（Critic用）。"""
    fixed, moving = jaw_contacts(env)
    return torch.stack((fixed, moving, fixed & moving), dim=-1).float()


class active_object_state_b(ManagerTermBase):
    """現在の把持対象（``env._so101_active_object_name``、既定 ``"ball"``）のロボット基準13次元状態を返す。"""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        from isaaclab_tasks.core.lift.mdp import body_state_b

        self._body_state_b = body_state_b(cfg, env)
        self._cfg_cache: dict[str, SceneEntityCfg] = {}

    def __call__(self, env: ManagerBasedRLEnv, base_asset_cfg: SceneEntityCfg, include_vel: bool = True) -> torch.Tensor:
        active_name = getattr(env, "_so101_active_object_name", "ball")
        if active_name not in self._cfg_cache:
            cfg = SceneEntityCfg(active_name)
            cfg.resolve(env.scene)
            self._cfg_cache[active_name] = cfg
        return self._body_state_b(
            env,
            body_asset_cfg=self._cfg_cache[active_name],
            base_asset_cfg=base_asset_cfg,
            include_vel=include_vel,
        )
