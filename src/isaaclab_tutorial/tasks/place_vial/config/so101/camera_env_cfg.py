"""SO-101 ボール把持タスクの手首カメラ蒸留（Sim2Real 生徒ポリシー）環境設定。

状態ベース教師（``SO101VialEnvCfg`` / ``models/model_latest.pt``）の動作を、
手首カメラ RGB（64x48・2フレーム履歴）＋自己位置情報（関節角・速度・目標・前回行動）のみの生徒モデルへ蒸留する。
``presets=newton_mjwarp,newton_renderer,sim2real`` を指定すると、物理・外観・カメラ配置のランダム化が有効になる。
"""

from __future__ import annotations

import math

from isaaclab.assets import VisualMaterialCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim import PinholeCameraCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg

from isaaclab_tasks.utils import preset
from isaaclab_tasks.utils.presets import MultiBackendRendererCfg

from isaaclab_tutorial.tasks.place_vial import mdp

from .env_cfg import (
    CriticStateGroupCfg,
    EventsCfg,
    PolicyStateGroupCfg,
    Sim2RealEventsCfg,
    SO101SceneCfg,
    SO101VialEnvCfg,
)


def _camera_renderer_cfg() -> MultiBackendRendererCfg:
    """Enable the supported shadow settings on both standalone renderers."""
    cfg = MultiBackendRendererCfg()
    cfg.newton_renderer.enable_shadows = True
    cfg.default.enable_shadows = True
    cfg.ovrtx.enable_shadows = True
    return cfg


# 64 x 48 ポリシー入力のオーバースキャン（80 x 60）をレンダリングし、内部パラメータ揺らぎ時も実ピクセルを参照する
POLICY_IMAGE_SIZE = (48, 64)
_FOCAL_LENGTH = 13.6
_HORIZONTAL_APERTURE = 20.955 * 80 / 64
WRIST_FOCAL_LENGTH_PIXELS = 80 * _FOCAL_LENGTH / _HORIZONTAL_APERTURE


@configclass
class SO101CameraSceneCfg(SO101SceneCfg):
    """手首カメラと色ランダム化用マテリアルハンドルを追加した SO-101 ボール把持シーン。"""

    wrist_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/gripper/wowrobo_2MP_camera/pinhole",
        spawn=PinholeCameraCfg(focal_length=_FOCAL_LENGTH, horizontal_aperture=_HORIZONTAL_APERTURE),
        offset=CameraCfg.OffsetCfg(convention="opengl"),
        data_types=["rgb"],
        width=80,
        height=60,
        update_period=1.0 / 30.0,
        update_latest_camera_pose=True,
        renderer_cfg=_camera_renderer_cfg(),
        background_color=(0.3, 0.3, 0.3),
    )

    robot_visual = VisualMaterialCfg(prim_path="{ENV_REGEX_NS}/Robot/Looks/material_a_d_printed", spawn=None)
    desk_visual = VisualMaterialCfg(prim_path="{ENV_REGEX_NS}/Desk/Looks/Wood", spawn=None)

    def __post_init__(self):
        self.robot.spawn.hide_camera_housing = False


@configclass
class WristImageCfg(ObsGroup):
    """2 フレーム履歴の手首 RGB 観測（エピソード一貫の露光・色温度・内部パラメータ揺らぎ付き）。"""

    image = ObsTerm(
        func=mdp.wrist_rgb,
        params={
            "sensor_cfg": SceneEntityCfg("wrist_camera"),
            "exposure_range": (0.75, 1.25),
            "contrast_range": (0.85, 1.15),
            "white_balance_range": (0.90, 1.10),
            "brightness_range": (-0.05, 0.05),
            "gamma_range": preset(default=(1.0, 1.0), sim2real=(0.85, 1.15)),
            "blur_range": preset(default=(0.0, 0.0), sim2real=(0.0, 0.5)),
            "history_length": 2,
            "projection_size": POLICY_IMAGE_SIZE,
            "focal_length_pixels": WRIST_FOCAL_LENGTH_PIXELS,
            "focal_scale_range": preset(default=(1.0, 1.0), sim2real=(0.95, 1.05)),
            "principal_point_pixels": preset(default=0.0, sim2real=1.5),
            "radial_distortion_range": preset(default=(0.0, 0.0), sim2real=(-0.04, 0.04)),
        },
        noise=UniformNoiseCfg(n_min=-0.025, n_max=0.025),
    )

    def __post_init__(self):
        self.enable_corruption = True


@configclass
class ProprioceptionCfg(ObsGroup):
    """実機ロボットで取得可能な自己位置観測（エンコーダバイアス込み）。"""

    joint_pos = ObsTerm(
        func=mdp.encoder_joint_pos,
        params={"asset_cfg": SceneEntityCfg("robot")},
        noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01),
    )
    joint_vel = ObsTerm(
        func=mdp.joint_vel,
        params={"asset_cfg": SceneEntityCfg("robot")},
        noise=UniformNoiseCfg(n_min=-0.02, n_max=0.02),
    )
    joint_target = ObsTerm(
        func=mdp.encoder_joint_target,
        params={"asset_cfg": SceneEntityCfg("robot")},
        noise=UniformNoiseCfg(n_min=-0.005, n_max=0.005),
    )
    previous_action = ObsTerm(func=mdp.last_action)

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class CameraObservationsCfg:
    """実機展開可能な生徒入力（手首RGB＋関節）と、蒸留ラベル用の状態教師入力（52次元）。"""

    wrist_rgb: WristImageCfg = WristImageCfg()
    proprioception: ProprioceptionCfg = ProprioceptionCfg()
    teacher_state: PolicyStateGroupCfg = PolicyStateGroupCfg()
    critic: CriticStateGroupCfg = CriticStateGroupCfg()


def _color_event(materials: str, color_range) -> EventTerm:
    return EventTerm(
        func=mdp.randomize_visual_material,
        mode="reset",
        params={"materials": SceneEntityCfg(materials), "channels": {"color": color_range}},
    )


@configclass
class CameraSim2RealEventsCfg(Sim2RealEventsCfg):
    """Sim2Real 物理ランダム化に加え、ロボット・机・ボール色および手首カメラ取付誤差をランダム化する。"""

    robot_color = _color_event("robot_visual", ((0.08, 0.04, 0.008), (1.0, 0.85, 0.85)))
    desk_color = _color_event("desk_visual", ((0.025, 0.025, 0.025), (0.60, 0.60, 0.60)))
    camera_mount = EventTerm(
        func=mdp.randomize_wrist_camera_mount,
        mode="reset",
        params={
            "sensor_cfg": SceneEntityCfg("wrist_camera"),
            "asset_cfg": SceneEntityCfg("robot", body_names=["gripper"]),
            "position_range": 0.003,
            "rotation_range": math.radians(3),
        },
    )


@configclass
class SO101BallCameraEnvCfg(SO101VialEnvCfg):
    """手首カメラ RGB＋関節状態からボール把持を行う生徒環境（状態教師から蒸留）。"""

    # EC2 (Tesla T4 / VRAM 15GB) でも安定動作するよう既定 256 環境（CLI の --num_envs で変更可）
    scene: SO101CameraSceneCfg = SO101CameraSceneCfg(num_envs=256, env_spacing=0.9, replicate_physics=True)
    observations: CameraObservationsCfg = CameraObservationsCfg()
    events: EventsCfg = preset(default=EventsCfg(), sim2real=CameraSim2RealEventsCfg())

    def play_mode(self):
        from isaaclab_tutorial.utils import evaluation

        super().play_mode()
        if not evaluation.EXACT_EVALUATION_ACTIVE:
            self.scene.num_envs = min(self.scene.num_envs, 8)


# 旧タスク名との後方互換エイリアス
SO101VialCameraEnvCfg = SO101BallCameraEnvCfg
