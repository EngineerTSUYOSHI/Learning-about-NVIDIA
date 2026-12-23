"""Observation terms: task-specific state features."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils.images import CameraFrameStack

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
    """現在の把持対象（``env._so101_active_object_name`` または per-env ``_so101_multi_part_names``）のロボット基準13次元状態を返す。"""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        from isaaclab_tasks.core.lift.mdp import body_state_b

        self._body_state_b = body_state_b(cfg, env)
        self._cfg_cache: dict[str, SceneEntityCfg] = {}

    def _get_cfg(self, env: ManagerBasedRLEnv, name: str) -> SceneEntityCfg:
        if name not in self._cfg_cache:
            cfg = SceneEntityCfg(name)
            cfg.resolve(env.scene)
            self._cfg_cache[name] = cfg
        return self._cfg_cache[name]

    def __call__(self, env: ManagerBasedRLEnv, base_asset_cfg: SceneEntityCfg, include_vel: bool = True) -> torch.Tensor:
        part_names = getattr(env, "_so101_multi_part_names", None)
        part_idx = getattr(env, "_so101_active_part_idx", None)
        if part_names is not None and part_idx is not None:
            states = [
                self._body_state_b(
                    env,
                    body_asset_cfg=self._get_cfg(env, name),
                    base_asset_cfg=base_asset_cfg,
                    include_vel=include_vel,
                )
                for name in part_names
            ]
            stacked = torch.stack(states, dim=1)
            env_arange = torch.arange(env.num_envs, device=env.device)
            return stacked[env_arange, part_idx]
        active_name = getattr(env, "_so101_active_object_name", "ball")
        return self._body_state_b(
            env,
            body_asset_cfg=self._get_cfg(env, active_name),
            base_asset_cfg=base_asset_cfg,
            include_vel=include_vel,
        )


def camera_sampling_grid(
    focal_scale: torch.Tensor,
    principal_offset: torch.Tensor,
    radial_distortion: torch.Tensor,
    *,
    input_size: tuple[int, int],
    output_size: tuple[int, int],
    focal_length_pixels: float,
) -> torch.Tensor:
    """``grid_sample`` grid that renders a varied pinhole/Brown-k1 camera from a centred, overscanned pinhole image."""
    height, width = output_size
    source_height, source_width = input_size
    y, x = torch.meshgrid(
        torch.arange(height, device=focal_scale.device, dtype=focal_scale.dtype) + 0.5 - height / 2,
        torch.arange(width, device=focal_scale.device, dtype=focal_scale.dtype) + 0.5 - width / 2,
        indexing="ij",
    )
    pixels = torch.stack((x, y), dim=-1)[None]
    distorted = (pixels - principal_offset[:, None, None]) / (focal_length_pixels * focal_scale[:, None, None])
    undistorted = distorted
    for _ in range(5):
        radius_squared = undistorted.square().sum(-1, keepdim=True)
        undistorted = distorted / (1 + radial_distortion[:, None, None, None] * radius_squared)
    source_pixels = undistorted * focal_length_pixels
    return source_pixels * source_pixels.new_tensor((2 / source_width, 2 / source_height))


class wrist_rgb(ManagerTermBase):
    """Wrist RGB in [0, 1], channel-first, with per-episode camera intrinsics and photometric variation."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        params = cfg.params
        camera = env.scene.sensors[params["sensor_cfg"].name]
        self.input_size = (camera.cfg.height, camera.cfg.width)
        n = self.num_envs
        self.focal_scale = torch.ones(n, 2, device=self.device)
        self.principal_offset = torch.zeros(n, 2, device=self.device)
        self.radial_distortion = torch.zeros(n, device=self.device)
        self.gamma, self.contrast, self.exposure, self.brightness, self.blur = (
            torch.zeros(n, 1, 1, 1, device=self.device) for _ in range(5)
        )
        self.white_balance = torch.zeros(n, 3, 1, 1, device=self.device)
        self.grid = torch.zeros(n, *params["projection_size"], 2, device=self.device)
        self.frames = CameraFrameStack(n, self.device, params.get("history_length", 1), channel_first=True)
        self.reset()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        params = self.cfg.params
        principal = params.get("principal_point_pixels", 0.0)
        for tensor, value_range in (
            (self.focal_scale, params.get("focal_scale_range", (1.0, 1.0))),
            (self.principal_offset, (-principal, principal)),
            (self.radial_distortion, params.get("radial_distortion_range", (0.0, 0.0))),
            (self.gamma, params.get("gamma_range", (1.0, 1.0))),
            (self.contrast, params["contrast_range"]),
            (self.exposure, params["exposure_range"]),
            (self.white_balance, params["white_balance_range"]),
            (self.brightness, params["brightness_range"]),
            (self.blur, params.get("blur_range", (0.0, 0.0))),
        ):
            tensor[ids] = torch.empty_like(tensor[ids]).uniform_(*value_range)
        self.grid[ids] = camera_sampling_grid(
            self.focal_scale[ids],
            self.principal_offset[ids],
            self.radial_distortion[ids],
            input_size=self.input_size,
            output_size=params["projection_size"],
            focal_length_pixels=params["focal_length_pixels"],
        )
        self.frames.reset(env_ids)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        projection_size: tuple[int, int],
        focal_length_pixels: float,
        exposure_range: tuple[float, float],
        contrast_range: tuple[float, float],
        white_balance_range: tuple[float, float],
        brightness_range: tuple[float, float],
        gamma_range: tuple[float, float] = (1.0, 1.0),
        blur_range: tuple[float, float] = (0.0, 0.0),
        focal_scale_range: tuple[float, float] = (1.0, 1.0),
        principal_point_pixels: float = 0.0,
        radial_distortion_range: tuple[float, float] = (0.0, 0.0),
        history_length: int = 1,
    ) -> torch.Tensor:
        image = env.scene.sensors[sensor_cfg.name].data.output["rgb"].torch[..., :3]
        image = image.permute(0, 3, 1, 2).float() / 255.0
        image = torch.nn.functional.grid_sample(image, self.grid, padding_mode="border", align_corners=False)
        if env.cfg.observations.wrist_rgb.enable_corruption:
            blurred = torch.nn.functional.avg_pool2d(image, 3, stride=1, padding=1, count_include_pad=False)
            image = image.lerp(blurred, self.blur).pow(self.gamma)
            image = (image - 0.5) * self.contrast + 0.5
            image = (image * self.exposure * self.white_balance + self.brightness).clamp(0.0, 1.0)
        return self.frames(image.permute(0, 2, 3, 1))
