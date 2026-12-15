"""単腕 SO-ARM101 実機リーダー連動テレオペ＆デモ収集用の環境設定（60 Hz・2カメラ・絶対関節角）。

実機の SO-ARM101（1台・LeRobot キャリブレーション済み）を手で動かして Sim 上の SO-101 を
リアルタイム同期し、俯瞰＋手首の 2 カメラ映像と 6 軸関節軌道を 60 Hz で録画するための環境。

既存の単腕 RL＋VLM タスク（30 Hz）および双腕テレオペタスク（60 Hz）には影響しない独立タスク:
  - ``IsaacTutorial-SingleArm-SO101-Teleop``（俯瞰＋手首 2 カメラ付き）
  - ``IsaacTutorial-SingleArm-SO101-Teleop-NoCam``（軽量デバッグ用）
"""

from __future__ import annotations

import math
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
from isaaclab.utils.configclass import configclass
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tutorial.assets import BALL_USD, DESK_USD
from isaaclab_tutorial.tasks.place_vial import mdp

from .bimanual_env_cfg import (
    BIMANUAL_CAMERA_HEIGHT,
    BIMANUAL_CAMERA_WIDTH,
    BIMANUAL_INITIAL_JOINT_POSITION,
    ROBOT_BASE_ROT_XYZW,
    _WRIST_FOCAL_LENGTH,
    _WRIST_HORIZONTAL_APERTURE,
    _bimanual_renderer_cfg,
    resolve_warehouse_settings,
)
from .env_cfg import JOINTS, SO101_CFG, BallSpawnCfg, OpenBoxSpawnCfg, PhysicsCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

SINGLE_ARM_ROBOT_POS: tuple[float, float, float] = (0.08, 0.0, 0.0)
SINGLE_ARM_BOX_POS: tuple[float, float, float] = (0.33, -0.10, 0.035)
SINGLE_ARM_BALL_XY: tuple[float, float] = (0.28, 0.08)


def reset_single_arm_teleop_scene(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice | None,
    jitter_xy: float = 0.025,
) -> None:
    """単腕テレオペ用のボールをロボット前方の机上へリセットする。"""
    device = env.device
    if env_ids is None:
        env_ids = slice(None)
    ids = torch.arange(env.num_envs, device=device)[env_ids] if isinstance(env_ids, slice) else env_ids
    origins = env.scene.env_origins[ids]
    n = len(ids)

    if "ball_0" in env.scene.rigid_objects:
        ball = env.scene["ball_0"]
        pose = torch.zeros((n, 7), device=device)
        pose[:, 0] = origins[:, 0] + SINGLE_ARM_BALL_XY[0]
        pose[:, 1] = origins[:, 1] + SINGLE_ARM_BALL_XY[1]
        pose[:, 2] = origins[:, 2] + float(mdp.BALL_REST_HEIGHT)
        if jitter_xy > 0.0:
            pose[:, 0] += (torch.rand(n, device=device) * 2.0 - 1.0) * jitter_xy
            pose[:, 1] += (torch.rand(n, device=device) * 2.0 - 1.0) * jitter_xy
        pose[:, 6] = 1.0
        vel = torch.zeros((n, 6), device=device)
        ball.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        ball.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=ids)


@configclass
class SingleArmSO101TeleopSceneCfg(InteractiveSceneCfg):
    """単腕 SO-ARM101 + 箱 + ボール + 2 カメラ（俯瞰・手首）のシーン設定。"""

    robot = SO101_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=SO101_CFG.init_state.replace(
            pos=SINGLE_ARM_ROBOT_POS,
            rot=ROBOT_BASE_ROT_XYZW,
            joint_pos=dict(zip(JOINTS, BIMANUAL_INITIAL_JOINT_POSITION, strict=True)),
        ),
        soft_joint_pos_limit_factor=0.98,
    )

    desk = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Desk",
        spawn=sim_utils.UsdFileCfg(usd_path=str(DESK_USD)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.35, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0)),
    )

    box = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Box",
        spawn=OpenBoxSpawnCfg(
            shape="square",
            size=0.12,
            size_x=0.12,
            size_y=0.12,
            height=0.05,
            wall_thickness=0.006,
            color=(0.15, 0.55, 0.30),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=SINGLE_ARM_BOX_POS, rot=(0.0, 0.0, 0.0, 1.0)),
    )

    ball_0 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball0",
        spawn=BallSpawnCfg(usd_path=str(BALL_USD)),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(SINGLE_ARM_BALL_XY[0], SINGLE_ARM_BALL_XY[1], float(mdp.BALL_REST_HEIGHT)),
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
    )

    # 俯瞰カメラ（320x240 RGB）
    overhead_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/OverheadCamera",
        spawn=PinholeCameraCfg(focal_length=16.0, horizontal_aperture=20.955),
        offset=CameraCfg.OffsetCfg(
            pos=(0.28, 0.0, 0.65),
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

    # 手首カメラ（実機 WowRobo SO-101 と同じグリッパーマウント位置・320x240 RGB）
    wrist_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/gripper/WristCamera",
        spawn=PinholeCameraCfg(focal_length=_WRIST_FOCAL_LENGTH, horizontal_aperture=_WRIST_HORIZONTAL_APERTURE),
        offset=CameraCfg.OffsetCfg(
            pos=(0.0, 0.044, -0.050),
            rot=(0.0, 0.9961947, -0.0871557, 0.0),
            convention="ros",
        ),
        data_types=["rgb"],
        width=BIMANUAL_CAMERA_WIDTH,
        height=BIMANUAL_CAMERA_HEIGHT,
        update_period=0.0,
        renderer_cfg=_bimanual_renderer_cfg(),
        background_color=(0.3, 0.3, 0.3),
    )

    # 任意の背景倉庫 USD（環境変数 BIMANUAL_WAREHOUSE_USD で切替）
    warehouse: AssetBaseCfg | None = None

    def __post_init__(self):
        super().__post_init__()
        wh_usd, wh_pos, wh_rot = resolve_warehouse_settings()
        if wh_usd:
            self.warehouse = AssetBaseCfg(
                prim_path="/World/Warehouse",
                spawn=sim_utils.UsdFileCfg(usd_path=wh_usd),
                init_state=AssetBaseCfg.InitialStateCfg(pos=wh_pos, rot=wh_rot),
            )


@configclass
class SingleArmSO101TeleopNoCamSceneCfg(SingleArmSO101TeleopSceneCfg):
    """カメラ無しの軽量デバッグ用シーン設定。"""

    overhead_camera = None  # type: ignore[assignment]
    wrist_camera = None  # type: ignore[assignment]


@configclass
class SingleArmActionsCfg:
    """6 次元の絶対目標関節角アクション（実機リーダーアームの 6 関節角をそのまま受け取る）。"""

    arm_action = JointPositionActionCfg(
        asset_name="robot",
        joint_names=JOINTS,
        preserve_order=True,
        scale=1.0,
        use_default_offset=False,
    )


@configclass
class SingleArmObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos, params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINTS)})
        joint_vel = ObsTerm(func=mdp.joint_vel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINTS)})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class SingleArmEventsCfg:
    reset_robot = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
        },
    )
    reset_ball = EventTerm(
        func=reset_single_arm_teleop_scene,
        mode="reset",
        params={"jitter_xy": 0.025},
    )


@configclass
class SingleArmTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class SingleArmRewardsCfg:
    pass


@configclass
class SingleArmSO101TeleopEnvCfg(ManagerBasedRLEnvCfg):
    """実機 SO-ARM101 リーダー連動テレオペ用の単腕 60 Hz 環境設定。"""

    scene: SingleArmSO101TeleopSceneCfg = SingleArmSO101TeleopSceneCfg(
        num_envs=1, env_spacing=1.2, replicate_physics=True
    )
    observations: SingleArmObservationsCfg = SingleArmObservationsCfg()
    actions: SingleArmActionsCfg = SingleArmActionsCfg()
    events: SingleArmEventsCfg = SingleArmEventsCfg()
    rewards: SingleArmRewardsCfg = SingleArmRewardsCfg()
    terminations: SingleArmTerminationsCfg = SingleArmTerminationsCfg()

    def __post_init__(self):
        # 物理 120 Hz / 制御・描画・録画すべて 60 Hz 統一
        self.sim.dt = 1.0 / 120.0
        self.decimation = 2
        self.sim.render_interval = 2
        self.episode_length_s = 120.0
        self.is_finite_horizon = False
        self.sim.physics = PhysicsCfg()
        self.sim.default_visualizer_cfg = VisualizerCfg(
            eye=(-0.22, 0.0, 0.55),
            lookat=(0.28, 0.0, 0.08),
        )


@configclass
class SingleArmSO101TeleopNoCamEnvCfg(SingleArmSO101TeleopEnvCfg):
    """カメラ無しの軽量単腕テレオペ環境設定。"""

    scene: SingleArmSO101TeleopNoCamSceneCfg = SingleArmSO101TeleopNoCamSceneCfg(
        num_envs=1, env_spacing=1.2, replicate_physics=True
    )
