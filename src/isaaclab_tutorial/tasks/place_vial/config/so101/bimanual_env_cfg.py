"""双腕 SO-ARM101 テレオペ＆デモ収集用の環境設定（60 Hz 動作・3カメラ標準装備）。

既存の単腕タスク（``SO101VialEnvCfg``）には一切影響せず、独立したタスクとして動作する。
- 左右2台の SO-ARM101（``robot_left``, ``robot_right``）を人間の両腕と同じ横並びで配置
- 俯瞰カメラ（``overhead_camera``）＋左右手首カメラ（``left_wrist_camera``, ``right_wrist_camera``）を標準搭載
- 物理 120 Hz / 制御・描画・録画すべて 60 Hz（``decimation=2``, ``render_interval=2``）
- アクション空間は 12 次元の絶対目標関節角 ``[left_q(6), right_q(6)]``（ACT / VLA / LeRobot 互換）
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import TYPE_CHECKING

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim import PinholeCameraCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.configclass import configclass
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tasks.utils.presets import MultiBackendRendererCfg

from isaaclab_tutorial.assets import BALL_USD, DESK_USD
from isaaclab_tutorial.tasks.place_vial import mdp

from .env_cfg import (
    JOINTS,
    SO101_CFG,
    WORKSHOP_INITIAL_JOINT_POSITION,
    BallSpawnCfg,
    OpenBoxSpawnCfg,
    PhysicsCfg,
    _spawn_usd_with_contact_material,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# 双腕ロボットの配置（人間の両腕と同じ向き: +X が前方、+Y が左、-Y が右）
LEFT_ROBOT_POS: tuple[float, float, float] = (0.08, 0.18, 0.0)
RIGHT_ROBOT_POS: tuple[float, float, float] = (0.08, -0.18, 0.0)
ROBOT_BASE_ROT_XYZW: tuple[float, float, float, float] = (0.0, 0.0, 0.7071068, 0.7071068)

# 両腕の中央やや奥に配置する梱包用の箱（外寸 14cm x 14cm x 高さ 5.5cm）
BIMANUAL_BOX_POS: tuple[float, float, float] = (0.31, 0.0, 0.035)
BIMANUAL_BOX_SIZE: float = 0.14
BIMANUAL_BOX_HEIGHT: float = 0.055

# ボール4個のデフォルト初期位置（左腕エリア2個・右腕エリア2個）
BIMANUAL_BALL_NAMES: tuple[str, ...] = ("ball_0", "ball_1", "ball_2", "ball_3")
BIMANUAL_DEFAULT_BALL_XY: tuple[tuple[float, float], ...] = (
    (0.25, 0.22),
    (0.32, 0.17),
    (0.25, -0.22),
    (0.32, -0.17),
)

# テレオペ初期姿勢（少し構えて机上を見やすくしたホーム姿勢）
BIMANUAL_INITIAL_JOINT_POSITION: tuple[float, ...] = (
    0.0,
    -0.65,
    0.35 + math.radians(6.4),
    1.15,
    -0.8044,
    math.radians(30.0),
)

# カメラ共通設定（VLA / ACT 学習向けの 320x240 RGB）
BIMANUAL_CAMERA_WIDTH: int = 320
BIMANUAL_CAMERA_HEIGHT: int = 240
_WRIST_FOCAL_LENGTH: float = 13.6
_WRIST_HORIZONTAL_APERTURE: float = 20.955 * 80 / 64


def _bimanual_renderer_cfg() -> MultiBackendRendererCfg:
    """双腕カメラ用のレンダラ設定を返す。"""
    cfg = MultiBackendRendererCfg()
    cfg.newton_renderer.enable_shadows = True
    cfg.default.enable_shadows = True
    cfg.ovrtx.enable_shadows = True
    return cfg


def reset_bimanual_balls(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice | None,
    jitter_xy: float = 0.025,
) -> None:
    """双腕作業エリア（左右2個ずつ）へボールを配置する。"""
    device = env.device
    if env_ids is None:
        env_ids = slice(None)
    ids = torch.arange(env.num_envs, device=device)[env_ids] if isinstance(env_ids, slice) else env_ids
    origins = env.scene.env_origins[ids]
    n = len(ids)
    ball_z = float(mdp.BALL_REST_HEIGHT)

    for idx, name in enumerate(BIMANUAL_BALL_NAMES):
        if name not in env.scene.rigid_objects:
            continue
        ball = env.scene[name]
        base_x, base_y = BIMANUAL_DEFAULT_BALL_XY[idx]
        pose = torch.zeros((n, 7), device=device)
        pose[:, 0] = origins[:, 0] + base_x
        pose[:, 1] = origins[:, 1] + base_y
        pose[:, 2] = origins[:, 2] + ball_z
        if jitter_xy > 0.0:
            pose[:, 0] += (torch.rand(n, device=device) * 2.0 - 1.0) * jitter_xy
            pose[:, 1] += (torch.rand(n, device=device) * 2.0 - 1.0) * jitter_xy
        # XYZW 単位クォータニオン
        pose[:, 6] = 1.0
        vel = torch.zeros((n, 6), device=device)
        ball.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        ball.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=ids)


def _make_bimanual_robot_cfg(prim_path: str, pos: tuple[float, float, float]):
    return SO101_CFG.replace(
        prim_path=prim_path,
        init_state=SO101_CFG.init_state.replace(
            pos=pos,
            rot=ROBOT_BASE_ROT_XYZW,
            joint_pos=dict(zip(JOINTS, BIMANUAL_INITIAL_JOINT_POSITION, strict=True)),
        ),
        soft_joint_pos_limit_factor=0.98,
    )


# NVIDIA 公式倉庫 USD プリセット
WAREHOUSE_USD_URL: str = f"{ISAAC_NUCLEUS_DIR}/Environments/Simple_Warehouse/warehouse.usd"
WAREHOUSE_FORKLIFTS_USD_URL: str = f"{ISAAC_NUCLEUS_DIR}/Environments/Simple_Warehouse/warehouse_with_forklifts.usd"
DEFAULT_WAREHOUSE_POS: tuple[float, float, float] = (0.0, 0.0, -0.78)


def resolve_warehouse_settings() -> tuple[str | None, tuple[float, float, float], tuple[float, float, float, float]]:
    """環境変数 ``BIMANUAL_WAREHOUSE_USD`` / ``BIMANUAL_WAREHOUSE_POS`` / ``BIMANUAL_WAREHOUSE_YAW_DEG`` を解決する。

    - 未指定 / ``default`` / ``warehouse``: NVIDIA 公式 ``Simple_Warehouse/warehouse.usd``
    - ``forklifts``: NVIDIA 公式 ``Simple_Warehouse/warehouse_with_forklifts.usd``
    - ``none`` / ``off`` / ``0``: 背景なし（最軽量 60 FPS）
    - それ以外: ローカルの独自 USD パス（例: ``local/company_warehouse/scene.usd``）または URL
    """
    raw = os.environ.get("BIMANUAL_WAREHOUSE_USD", "default").strip()
    lower = raw.lower()
    if lower in ("none", "off", "0", "false", ""):
        usd_path: str | None = None
    elif lower in ("default", "warehouse"):
        usd_path = WAREHOUSE_USD_URL
    elif lower in ("forklifts", "warehouse_with_forklifts"):
        usd_path = WAREHOUSE_FORKLIFTS_USD_URL
    elif "://" in raw:
        usd_path = raw
    else:
        p = Path(raw).expanduser()
        usd_path = str(p.resolve()) if p.exists() else str(p)

    pos = DEFAULT_WAREHOUSE_POS
    raw_pos = os.environ.get("BIMANUAL_WAREHOUSE_POS", "").strip()
    if raw_pos:
        parts = [float(tok.strip()) for tok in raw_pos.split(",")]
        if len(parts) != 3:
            raise ValueError(f"BIMANUAL_WAREHOUSE_POS は 'x,y,z' の 3 数値で指定してください: {raw_pos}")
        pos = (parts[0], parts[1], parts[2])

    yaw_deg = float(os.environ.get("BIMANUAL_WAREHOUSE_YAW_DEG", "0.0").strip() or "0.0")
    half_rad = 0.5 * math.radians(yaw_deg)
    rot_xyzw = (0.0, 0.0, math.sin(half_rad), math.cos(half_rad))
    return usd_path, pos, rot_xyzw


def _spawn_visual_only_usd(
    prim_path: str,
    cfg: sim_utils.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
):
    """物理コライダを除去し、見た目専用背景として USD をスポーンする（Newton 物理負荷ゼロ）。"""
    from pxr import Usd, UsdPhysics

    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd

    prim = spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    for child in Usd.PrimRange(prim):
        if child.HasAPI(UsdPhysics.CollisionAPI):
            child.RemoveAPI(UsdPhysics.CollisionAPI)
            child.RemoveAPI(UsdPhysics.MeshCollisionAPI)
            child.RemoveProperty("physics:collisionEnabled")
            child.RemoveProperty("physics:approximation")
        if child.HasAPI(UsdPhysics.RigidBodyAPI):
            child.RemoveAPI(UsdPhysics.RigidBodyAPI)
    return prim


def _make_ball_cfg(prim_path: str, xy: tuple[float, float]) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=BallSpawnCfg(usd_path=str(BALL_USD)),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(xy[0], xy[1], mdp.BALL_REST_HEIGHT),
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
    )


@configclass
class BimanualSO101BaseSceneCfg(InteractiveSceneCfg):
    """カメラ無しの双腕 SO-ARM101 基本シーン設定（軽量デバッグ用）。"""

    robot_left = _make_bimanual_robot_cfg("{ENV_REGEX_NS}/RobotLeft", LEFT_ROBOT_POS)
    robot_right = _make_bimanual_robot_cfg("{ENV_REGEX_NS}/RobotRight", RIGHT_ROBOT_POS)

    box = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Box",
        spawn=OpenBoxSpawnCfg(size=BIMANUAL_BOX_SIZE, height=BIMANUAL_BOX_HEIGHT, wall_thickness=0.006),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=BIMANUAL_BOX_POS,
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
    )

    ball_0 = _make_ball_cfg("{ENV_REGEX_NS}/Ball0", BIMANUAL_DEFAULT_BALL_XY[0])
    ball_1 = _make_ball_cfg("{ENV_REGEX_NS}/Ball1", BIMANUAL_DEFAULT_BALL_XY[1])
    ball_2 = _make_ball_cfg("{ENV_REGEX_NS}/Ball2", BIMANUAL_DEFAULT_BALL_XY[2])
    ball_3 = _make_ball_cfg("{ENV_REGEX_NS}/Ball3", BIMANUAL_DEFAULT_BALL_XY[3])

    desk = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Desk",
        spawn=sim_utils.UsdFileCfg(usd_path=str(DESK_USD), func=_spawn_usd_with_contact_material),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.22, 0.0, 0.032), rot=ROBOT_BASE_ROT_XYZW),
    )

    # 机が倉庫床から浮いて見えないようにする作業台ベース（見た目専用・背景OFF時は自動無効化）
    workbench_base: AssetBaseCfg | None = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/WorkbenchBase",
        spawn=sim_utils.CuboidCfg(
            size=(0.68, 0.90, 0.78),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.18, 0.20, 0.23), roughness=0.75, metallic=0.35),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.22, 0.0, -0.39)),
    )

    # 倉庫・作業場背景（見た目専用・物理コライダ除去済み。環境変数 BIMANUAL_WAREHOUSE_USD で切替可）
    warehouse: AssetBaseCfg | None = AssetBaseCfg(
        prim_path="/World/Warehouse",
        spawn=sim_utils.UsdFileCfg(usd_path=WAREHOUSE_USD_URL, func=_spawn_visual_only_usd),
        init_state=AssetBaseCfg.InitialStateCfg(pos=DEFAULT_WAREHOUSE_POS),
    )

    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=300.0, color=(0.9, 0.9, 0.9)),
    )
    key_light = AssetBaseCfg(
        prim_path="/World/KeyLight",
        spawn=sim_utils.DistantLightCfg(intensity=500.0, color=(0.9, 0.9, 0.9), angle=10.0),
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.32505758, 0.32505758, 0.0, 0.88807383)),
    )


@configclass
class BimanualSO101SceneCfg(BimanualSO101BaseSceneCfg):
    """俯瞰＋左右手首の3カメラを搭載した双腕 SO-ARM101 シーン設定（VLA / ACT 録画用）。"""

    # 机全体と両腕の作業領域を真上からカバーする俯瞰カメラ
    overhead_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/OverheadCamera",
        spawn=PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955),
        offset=CameraCfg.OffsetCfg(
            pos=(0.24, 0.0, 0.72),
            rot=(0.7071068, -0.7071068, 0.0, 0.0),
            convention="ros",
        ),
        data_types=["rgb"],
        width=BIMANUAL_CAMERA_WIDTH,
        height=BIMANUAL_CAMERA_HEIGHT,
        update_period=0.0,
        renderer_cfg=_bimanual_renderer_cfg(),
        background_color=(0.3, 0.3, 0.3),
    )

    left_wrist_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/RobotLeft/gripper/wowrobo_2MP_camera/pinhole",
        spawn=PinholeCameraCfg(focal_length=_WRIST_FOCAL_LENGTH, horizontal_aperture=_WRIST_HORIZONTAL_APERTURE),
        offset=CameraCfg.OffsetCfg(convention="opengl"),
        data_types=["rgb"],
        width=BIMANUAL_CAMERA_WIDTH,
        height=BIMANUAL_CAMERA_HEIGHT,
        update_period=0.0,
        update_latest_camera_pose=True,
        renderer_cfg=_bimanual_renderer_cfg(),
        background_color=(0.3, 0.3, 0.3),
    )

    right_wrist_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/RobotRight/gripper/wowrobo_2MP_camera/pinhole",
        spawn=PinholeCameraCfg(focal_length=_WRIST_FOCAL_LENGTH, horizontal_aperture=_WRIST_HORIZONTAL_APERTURE),
        offset=CameraCfg.OffsetCfg(convention="opengl"),
        data_types=["rgb"],
        width=BIMANUAL_CAMERA_WIDTH,
        height=BIMANUAL_CAMERA_HEIGHT,
        update_period=0.0,
        update_latest_camera_pose=True,
        renderer_cfg=_bimanual_renderer_cfg(),
        background_color=(0.3, 0.3, 0.3),
    )


@configclass
class BimanualActionsCfg:
    """左右各6関節（腕5軸＋グリッパ1軸）の絶対目標関節角アクション（計12次元）。"""

    left_arm_action = JointPositionActionCfg(
        asset_name="robot_left",
        joint_names=JOINTS,
        preserve_order=True,
        scale=1.0,
        use_default_offset=False,
    )
    right_arm_action = JointPositionActionCfg(
        asset_name="robot_right",
        joint_names=JOINTS,
        preserve_order=True,
        scale=1.0,
        use_default_offset=False,
    )


@configclass
class BimanualPolicyObsCfg(ObsGroup):
    """両腕の関節角度・角速度（計24次元）。"""

    left_joint_pos = ObsTerm(func=mdp.joint_pos, params={"asset_cfg": SceneEntityCfg("robot_left", joint_names=JOINTS, preserve_order=True)})
    left_joint_vel = ObsTerm(func=mdp.joint_vel, params={"asset_cfg": SceneEntityCfg("robot_left", joint_names=JOINTS, preserve_order=True)})
    right_joint_pos = ObsTerm(func=mdp.joint_pos, params={"asset_cfg": SceneEntityCfg("robot_right", joint_names=JOINTS, preserve_order=True)})
    right_joint_vel = ObsTerm(func=mdp.joint_vel, params={"asset_cfg": SceneEntityCfg("robot_right", joint_names=JOINTS, preserve_order=True)})

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class BimanualObservationsCfg:
    policy: BimanualPolicyObsCfg = BimanualPolicyObsCfg()


@configclass
class BimanualEventsCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_balls = EventTerm(func=reset_bimanual_balls, mode="reset", params={"jitter_xy": 0.025})


@configclass
class BimanualRewardsCfg:
    """テレオペ・デモ収集専用のため報酬項は空（将来 RL 拡張時にここへ追加）。"""


@configclass
class BimanualTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class BimanualSO101TeleopEnvCfg(ManagerBasedRLEnvCfg):
    """双腕 SO-ARM101 テレオペ＆カメラ録画環境（60 Hz 統一）。"""

    scene: BimanualSO101SceneCfg = BimanualSO101SceneCfg(num_envs=1, env_spacing=1.2, replicate_physics=True)
    actions: BimanualActionsCfg = BimanualActionsCfg()
    observations: BimanualObservationsCfg = BimanualObservationsCfg()
    events: BimanualEventsCfg = BimanualEventsCfg()
    rewards: BimanualRewardsCfg = BimanualRewardsCfg()
    terminations: BimanualTerminationsCfg = BimanualTerminationsCfg()

    def __post_init__(self):
        # 物理 120 Hz / 制御・描画・録画すべて 60 Hz 統一
        self.sim.dt = 1.0 / 120.0
        self.decimation = 2
        self.sim.render_interval = 2
        self.episode_length_s = 120.0
        self.is_finite_horizon = False
        self.sim.physics = PhysicsCfg()
        # 両腕の後方やや上から人間の視点に近く見下ろすビューア初期視点
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(-0.22, 0.0, 0.52), lookat=(0.28, 0.0, 0.08))
        # 環境変数 BIMANUAL_WAREHOUSE_USD / POS / YAW_DEG に応じて背景倉庫を切り替え
        usd_path, pos, rot = resolve_warehouse_settings()
        if usd_path is None:
            self.scene.warehouse = None
            self.scene.workbench_base = None
        else:
            self.scene.warehouse = AssetBaseCfg(
                prim_path="/World/Warehouse",
                spawn=sim_utils.UsdFileCfg(usd_path=usd_path, func=_spawn_visual_only_usd),
                init_state=AssetBaseCfg.InitialStateCfg(pos=pos, rot=rot),
            )

    def play_mode(self):
        super().play_mode()
        self.scene.num_envs = 1


@configclass
class BimanualSO101TeleopNoCamEnvCfg(BimanualSO101TeleopEnvCfg):
    """カメラ無し軽量版（操作感テスト・デバッグ用）。"""

    scene: BimanualSO101BaseSceneCfg = BimanualSO101BaseSceneCfg(num_envs=1, env_spacing=1.2, replicate_physics=True)


__all__ = [
    "BIMANUAL_BALL_NAMES",
    "BIMANUAL_BOX_HEIGHT",
    "BIMANUAL_BOX_POS",
    "BIMANUAL_BOX_SIZE",
    "BIMANUAL_CAMERA_HEIGHT",
    "BIMANUAL_CAMERA_WIDTH",
    "BIMANUAL_DEFAULT_BALL_XY",
    "BIMANUAL_INITIAL_JOINT_POSITION",
    "BimanualSO101TeleopEnvCfg",
    "BimanualSO101TeleopNoCamEnvCfg",
    "LEFT_ROBOT_POS",
    "RIGHT_ROBOT_POS",
    "WORKSHOP_INITIAL_JOINT_POSITION",
]
