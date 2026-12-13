"""ステップC（VLM連携・2カメラハイブリッド制御・Lv1検証）用の環境設定。

既存の学習用環境（``SO101VialEnvCfg``）を継承し、以下を追加している（既存タスクには一切影響しない）：
1. 箱の中に最初から配置される3個の既存ボール（``box_ball_0〜2``）
2. 机全体（箱外ボール＋箱）を真上から見下ろす全体俯瞰カメラ（``overhead_camera``）
3. ハイブリッド制御アクション（``VLMActionsCfg``）:
   - 開始直後に全体俯瞰カメラで「箱外ボールの位置」と「箱の空きスペース」の両方をVLM判定・記憶する。
   - Phase 0: 関数（等速軌道追従）で箱外ボールの真上（プレグラスプ位置）へ移動する。
   - Phase 1: 学習済みRLモデルの行動を通し、真下のボールを掴んで少し浮上させる。
   - Phase 2〜6: 持ち上げ完了後に関数で垂直上昇→空きスロット真上へ水平移動→降下→リリース→退避を行う。

公式CLIでそのまま実行可能:
  uv run isaaclab play --rl_library rsl_rl --task IsaacTutorial-Place-Ball-VLM-SO101 --num_envs 1 --checkpoint /path/to/model.pt presets=newton_mjwarp,newton_renderer
"""

import os

from isaaclab.assets import RigidObjectCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim import PinholeCameraCfg
from isaaclab.utils.configclass import configclass
from isaaclab_tasks.utils import preset
from isaaclab_tasks.utils.presets import MultiBackendRendererCfg

from isaaclab_tutorial.assets import BALL_USD
from isaaclab_tutorial.tasks.place_vial import mdp

from .env_cfg import ARM_JOINTS, BallSpawnCfg, OpenBoxSpawnCfg, SO101SceneCfg, SO101VialEnvCfg


def _overhead_renderer_cfg() -> MultiBackendRendererCfg:
    """俯瞰カメラ用のレンダラ設定を返す。"""
    cfg = MultiBackendRendererCfg()
    cfg.newton_renderer.enable_shadows = True
    cfg.default.enable_shadows = True
    cfg.ovrtx.enable_shadows = True
    return cfg


# 箱の形状設定: "square"（12x12cm） | "rectangle"（前後24x左右7cm） | "circle"（外径15cm）
# 環境変数 SO101_BOX_SHAPE で切り替え可能（例: SO101_BOX_SHAPE=rectangle uv run isaaclab ...）
TARGET_BOX_SHAPE: str = os.environ.get("SO101_BOX_SHAPE", "square")
if TARGET_BOX_SHAPE not in mdp.BOX_SHAPES:
    raise ValueError(f"Unknown SO101_BOX_SHAPE={TARGET_BOX_SHAPE!r}. Choose from {tuple(mdp.BOX_SHAPES)}.")
_BOX_SPEC = mdp.BOX_SHAPES[TARGET_BOX_SHAPE]


@configclass
class SO101VLMSceneCfg(SO101SceneCfg):
    """箱内ボール3個と俯瞰カメラを追加したVLM検証用シーン設定。"""

    # プリミティブ生成の上開き箱（SO101_BOX_SHAPE で square / rectangle / circle を切替）
    box = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Box",
        spawn=OpenBoxSpawnCfg(
            shape=str(_BOX_SPEC["shape"]),
            size=float(_BOX_SPEC["size_x"]),  # type: ignore[arg-type]
            size_x=float(_BOX_SPEC["size_x"]),  # type: ignore[arg-type]
            size_y=float(_BOX_SPEC["size_y"]),  # type: ignore[arg-type]
            height=float(_BOX_SPEC["height"]),  # type: ignore[arg-type]
            wall_thickness=float(_BOX_SPEC["wall_thickness"]),  # type: ignore[arg-type]
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.33, -0.10, 0.035),
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
    )

    # 箱の中に最初から入っている3個のボール（reset_ball_step1 で4スロットのうち3箇所へランダム配置される）
    box_ball_0 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/BoxBall0",
        spawn=BallSpawnCfg(usd_path=str(BALL_USD)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.33, -0.10, 0.066), rot=(0.0, 0.0, 0.0, 1.0)),
    )
    box_ball_1 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/BoxBall1",
        spawn=BallSpawnCfg(usd_path=str(BALL_USD)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.33, -0.10, 0.066), rot=(0.0, 0.0, 0.0, 1.0)),
    )
    box_ball_2 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/BoxBall2",
        spawn=BallSpawnCfg(usd_path=str(BALL_USD)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.33, -0.10, 0.066), rot=(0.0, 0.0, 0.0, 1.0)),
    )

    # 机全体（箱外ボールの可動域全域＋箱）を真上から見下ろす俯瞰カメラ
    # pos=(0.28, 0.0, 0.65) で約 0.72m(Y) x 0.54m(X) をカバー（XYZW順: 画像の上=+X前方, 画像の右=-Y右側）
    overhead_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/OverheadCamera",
        spawn=PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955),
        offset=CameraCfg.OffsetCfg(
            pos=(0.28, 0.0, 0.65),
            rot=(0.7071068, -0.7071068, 0.0, 0.0),
            convention="ros",
        ),
        data_types=["rgb"],
        width=640,
        height=480,
        update_period=0.0,
        renderer_cfg=_overhead_renderer_cfg(),
        background_color=(0.3, 0.3, 0.3),
    )


@configclass
class VLMActionsCfg:
    """VLM認識に基づき、ボール真上への接近(関数)→把持(RL)→箱空きスロットへの運搬・投入(関数)を連携するアクション設定。"""

    arm_action = mdp.VLMGuidedArmActionCfg(
        asset_name="robot",
        joint_names=ARM_JOINTS,
        preserve_order=True,
        scale=preset(
            default=0.033,
            sim2real={
                "shoulder_pan": 0.033,
                "shoulder_lift": 0.12,
                "elbow_flex": 0.07,
                "wrist_flex": 0.033,
                "wrist_roll": 0.033,
            },
        ),
        use_zero_offset=True,
    )
    gripper_action = mdp.VLMGuidedGripperActionCfg(
        asset_name="robot",
        joint_names=["gripper"],
        scale=0.02,
        use_zero_offset=True,
    )


@configclass
class SO101VialVLMEnvCfg(SO101VialEnvCfg):
    """VLMによる空きスロット判断と学習済みモデルの推論検証を行うタスク設定（観測は親の body_state_b をそのまま継承）。"""

    scene: SO101VLMSceneCfg = SO101VLMSceneCfg(num_envs=1, env_spacing=0.9, replicate_physics=True)
    actions: VLMActionsCfg = VLMActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        # VLM検証タスクでは、進捗更新（grasped/lifted）を維持しつつ運搬・投入まで完遂できるよう terminate=False に設定
        self.terminations.success.params = {"terminate": False}
        # 把持・持ち上げ・水平移動・降下・リリース・退避まで完遂できるようエピソード長を30秒に設定
        self.episode_length_s = 30.0

    def play_mode(self):
        super().play_mode()
        self.scene.num_envs = 1
        # 検証時は100%机上スタートから一連の動作を確認する
        self.events.reset_ball.params["grasp_prob"] = 0.0


# --- 箱 Lv5 用: 赤・青・黄の3箱（12cm正方形、左前・正面・右前固定）＋各箱に同色ボール3個 ---
MULTI_BOX_COLORS: dict[str, tuple[float, float, float]] = {
    "red": (0.85, 0.18, 0.18),
    "blue": (0.15, 0.42, 0.90),
    "yellow": (0.92, 0.78, 0.12),
}

# ロボット (0.10, 0.0) 基準で左前・正面・右前に固定配置（各12cm箱、互いに6cm以上の間隔を確保）
MULTI_BOX_FIXED_POS: dict[str, tuple[float, float, float]] = {
    "red": (0.26, 0.18, 0.035),      # 左前
    "blue": (0.36, 0.00, 0.035),     # 正面
    "yellow": (0.26, -0.18, 0.035),  # 右前
}


def _make_colored_box(name: str, color_key: str) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=OpenBoxSpawnCfg(
            shape="square",
            size=0.12,
            size_x=0.12,
            size_y=0.12,
            height=0.05,
            wall_thickness=0.006,
            color=MULTI_BOX_COLORS[color_key],
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=MULTI_BOX_FIXED_POS[color_key],
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
    )


def _make_colored_box_ball(name: str, color_key: str) -> RigidObjectCfg:
    bx, by, _ = MULTI_BOX_FIXED_POS[color_key]
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=BallSpawnCfg(usd_path=str(BALL_USD), color=MULTI_BOX_COLORS[color_key]),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(bx, by, 0.066), rot=(0.0, 0.0, 0.0, 1.0)),
    )


@configclass
class SO101MultiBoxSceneCfg(SO101SceneCfg):
    """箱Lv5用: 赤・青・黄の3箱（12cm正方形・固定配置）＋各箱に同色ボール3個（計9個）＋俯瞰カメラ。"""

    # 3色の箱（左前=赤, 正面=青, 右前=黄）
    box_red = _make_colored_box("BoxRed", "red")
    box_blue = _make_colored_box("BoxBlue", "blue")
    box_yellow = _make_colored_box("BoxYellow", "yellow")

    # 赤箱の既存ボール3個
    box_red_ball_0 = _make_colored_box_ball("BoxRedBall0", "red")
    box_red_ball_1 = _make_colored_box_ball("BoxRedBall1", "red")
    box_red_ball_2 = _make_colored_box_ball("BoxRedBall2", "red")

    # 青箱の既存ボール3個
    box_blue_ball_0 = _make_colored_box_ball("BoxBlueBall0", "blue")
    box_blue_ball_1 = _make_colored_box_ball("BoxBlueBall1", "blue")
    box_blue_ball_2 = _make_colored_box_ball("BoxBlueBall2", "blue")

    # 黄箱の既存ボール3個
    box_yellow_ball_0 = _make_colored_box_ball("BoxYellowBall0", "yellow")
    box_yellow_ball_1 = _make_colored_box_ball("BoxYellowBall1", "yellow")
    box_yellow_ball_2 = _make_colored_box_ball("BoxYellowBall2", "yellow")

    # 3箱＋箱外ボール全体を真上から見下ろす俯瞰カメラ
    overhead_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/OverheadCamera",
        spawn=PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955),
        offset=CameraCfg.OffsetCfg(
            pos=(0.28, 0.0, 0.65),
            rot=(0.7071068, -0.7071068, 0.0, 0.0),
            convention="ros",
        ),
        data_types=["rgb"],
        width=640,
        height=480,
        update_period=0.0,
        renderer_cfg=_overhead_renderer_cfg(),
        background_color=(0.3, 0.3, 0.3),
    )


@configclass
class SO101MultiBoxVLMEnvCfg(SO101VialEnvCfg):
    """箱Lv5用: 赤・青・黄の3箱（各同色ボール3個入り）＋箱外ボール1個をVLM連携で指示箱へ投入する検証環境。"""

    scene: SO101MultiBoxSceneCfg = SO101MultiBoxSceneCfg(num_envs=1, env_spacing=0.9, replicate_physics=True)
    actions: VLMActionsCfg = VLMActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        # 3箱（左前・正面・右前）と干渉しない正面手前に箱外ボール1個を配置（位置は必要に応じて調整可能）
        self.events.reset_ball.params["ball_pos_center"] = (0.23, 0.00)
        self.events.reset_ball.params["ball_pos_noise"] = (0.015, 0.025)
        self.terminations.success.params = {"terminate": False}
        self.episode_length_s = 30.0

    def play_mode(self):
        super().play_mode()
        self.scene.num_envs = 1
        self.events.reset_ball.params["grasp_prob"] = 0.0
