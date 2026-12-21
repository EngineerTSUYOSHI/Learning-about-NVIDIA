"""シナリオ YAML から動的構築する汎用ワークテーブル環境（``SO101WorktableEnvCfg``）。

単箱（正方形・長方形・丸型・任意高さ）、複数色箱、複数色ボール、異形状（立方体・円柱・円錐・三角錐）、
工業部品（六角ナット・六角ボルト／ねじ・独自 CAD USD）をすべて 1 つの環境ファクトリで構築します。
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim import PinholeCameraCfg
from isaaclab.sim.utils import clone
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.configclass import configclass

from isaaclab_tutorial.assets import BALL_USD, DESK_USD
from isaaclab_tutorial.scenarios import WorktableScenarioCfg, load_scenario
from isaaclab_tutorial.tasks.place_vial.mdp.events import reset_extra_worktable_objects
from isaaclab_tutorial.tasks.place_vial.mdp.observations import active_object_state_b

from .env_cfg import (
    BallSpawnCfg,
    OpenBoxSpawnCfg,
    SO101SceneCfg,
    SO101VialEnvCfg,
    _spawn_usd_with_contact_material,
)
from .vlm_env_cfg import VLMActionsCfg, _overhead_renderer_cfg

# NVIDIA 公式倉庫 USD プリセット（単腕ワークテーブルの工場デモ用）
WAREHOUSE_USD_URL: str = f"{ISAAC_NUCLEUS_DIR}/Environments/Simple_Warehouse/warehouse.usd"
WAREHOUSE_FORKLIFTS_USD_URL: str = f"{ISAAC_NUCLEUS_DIR}/Environments/Simple_Warehouse/warehouse_with_forklifts.usd"
_REPO_ROOT = Path(__file__).resolve().parents[5]


def _parse_vec3_env(raw: str, name: str) -> tuple[float, float, float]:
    parts = [float(tok.strip()) for tok in raw.split(",")]
    if len(parts) == 1:
        return (parts[0], parts[0], parts[0])
    if len(parts) != 3:
        raise ValueError(f"{name} は 'x,y,z'（または単一数値）で指定してください: {raw!r}")
    return (parts[0], parts[1], parts[2])


def resolve_worktable_background_settings(
    scenario: WorktableScenarioCfg,
) -> tuple[str | None, tuple[float, float, float], tuple[float, float, float, float], tuple[float, float, float], bool]:
    """背景 USD 設定を解決する（環境変数 ``SO101_BACKGROUND_*`` がシナリオ YAML より優先）。

    Returns:
        ``(usd_path, pos, rot_xyzw, scale, hide_desk)``
    """
    raw_usd = os.environ.get("SO101_BACKGROUND_USD")
    if raw_usd is None:
        raw_usd = scenario.background_usd or ""
    raw_usd = raw_usd.strip()
    lower = raw_usd.lower()

    if lower in ("", "none", "off", "0", "false"):
        usd_path: str | None = None
    elif lower in ("default", "warehouse"):
        usd_path = WAREHOUSE_USD_URL
    elif lower in ("forklifts", "warehouse_with_forklifts"):
        usd_path = WAREHOUSE_FORKLIFTS_USD_URL
    elif "://" in raw_usd:
        usd_path = raw_usd
    else:
        p = Path(raw_usd).expanduser()
        if p.exists():
            usd_path = str(p.resolve())
        elif (_REPO_ROOT / p).exists():
            usd_path = str((_REPO_ROOT / p).resolve())
        else:
            usd_path = str(p)

    raw_pos = os.environ.get("SO101_BACKGROUND_POS", "").strip()
    pos = _parse_vec3_env(raw_pos, "SO101_BACKGROUND_POS") if raw_pos else scenario.background_pos

    raw_yaw = os.environ.get("SO101_BACKGROUND_YAW_DEG", "").strip()
    yaw_deg = float(raw_yaw) if raw_yaw else float(scenario.background_yaw_deg)
    half_rad = 0.5 * math.radians(yaw_deg)
    rot_xyzw = (0.0, 0.0, math.sin(half_rad), math.cos(half_rad))

    raw_scale = os.environ.get("SO101_BACKGROUND_SCALE", "").strip()
    scale = _parse_vec3_env(raw_scale, "SO101_BACKGROUND_SCALE") if raw_scale else scenario.background_scale

    raw_hide = os.environ.get("SO101_HIDE_DESK", "").strip().lower()
    if raw_hide in ("1", "true", "yes", "on"):
        hide_desk = True
    elif raw_hide in ("0", "false", "no", "off"):
        hide_desk = False
    else:
        hide_desk = bool(scenario.hide_desk)

    return usd_path, pos, rot_xyzw, scale, hide_desk


def _spawn_visual_only_usd(
    prim_path: str,
    cfg: sim_utils.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
):
    """物理コライダ・剛体属性を除去し、見た目専用背景として USD をスポーンする（Newton 物理負荷ゼロ）。"""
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


@clone
def _spawn_invisible_desk_with_contact_material(
    prim_path: str,
    cfg: Any,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
):
    """物理コライダ・接触マテリアルを維持しつつ、机の見た目だけを非表示にしてスポーンする。"""
    from pxr import UsdGeom

    prim = _spawn_usd_with_contact_material(
        prim_path, cfg, translation=translation, orientation=orientation, **kwargs
    )
    UsdGeom.Imageable(prim).MakeInvisible()
    return prim


def _make_overhead_camera_cfg() -> CameraCfg:
    return CameraCfg(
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


def _make_wrist_camera_cfg() -> CameraCfg:
    """Pure LLM マルチビュー用の手首カメラ（320x240 RGB）設定を返す。"""
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/gripper/wowrobo_2MP_camera/pinhole",
        spawn=PinholeCameraCfg(focal_length=13.6, horizontal_aperture=20.955 * 80 / 64),
        offset=CameraCfg.OffsetCfg(convention="opengl"),
        data_types=["rgb"],
        width=320,
        height=240,
        update_period=0.0,
        update_latest_camera_pose=True,
        renderer_cfg=_overhead_renderer_cfg(),
        background_color=(0.3, 0.3, 0.3),
    )


def _camel(name: str) -> str:
    return "".join(part.capitalize() for part in name.replace("-", "_").split("_") if part)


def build_worktable_env_cfg(
    scenario: WorktableScenarioCfg,
    *,
    closed_loop: bool = False,
    enable_wrist_camera: bool = False,
) -> SO101VialEnvCfg:
    """``WorktableScenarioCfg`` から汎用ワークテーブル環境設定（``SO101WorktableEnvCfg``）を生成する。

    Args:
        scenario: ワークテーブルシナリオ設定。
        closed_loop: ``True`` の場合、終了条件（``ball_dropped`` / ``ball_out_of_bounds`` / ``time_out``）を
            無効化し、失敗検知とリカバリをクローズドループ・プランナー側へ一本化する。
    """
    primary_obj = scenario.objects[0]
    primary_z = (
        0.035 + primary_obj.rest_z_offset
        if primary_obj.rest_z_offset is not None
        else 0.035 + 0.5 * primary_obj.diameter
    )

    scene_attrs: dict[str, Any] = {}

    # 1. 主対象オブジェクト（既存 RL ポリシーの観測・報酬と互換を保つためエンティティ名は "ball"）
    scene_attrs["ball"] = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        spawn=BallSpawnCfg(
            usd_path=str(primary_obj.usd_path),
            scale=primary_obj.resolved_scale,
            color=primary_obj.rgb,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(primary_obj.pos_center[0], primary_obj.pos_center[1], primary_z),
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
    )

    # 2. 追加の机上オブジェクト（複数色ボール・異形状混在シナリオ用）
    extra_specs: list[tuple[str, tuple[float, float], tuple[float, float], float]] = []
    extra_prim_paths: list[str] = []
    for idx, obj in enumerate(scenario.objects[1:], start=1):
        entity_name = f"extra_obj_{idx}"
        prim_path = f"{{ENV_REGEX_NS}}/ExtraObj{idx}"
        extra_prim_paths.append(prim_path)
        z_offset = obj.rest_z_offset if obj.rest_z_offset is not None else 0.5 * obj.diameter
        scene_attrs[entity_name] = RigidObjectCfg(
            prim_path=prim_path,
            spawn=BallSpawnCfg(
                usd_path=str(obj.usd_path),
                scale=obj.resolved_scale,
                color=obj.rgb,
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=(obj.pos_center[0], obj.pos_center[1], 0.035 + z_offset),
                rot=(0.0, 0.0, 0.0, 1.0),
            ),
        )
        extra_specs.append((entity_name, obj.pos_center, obj.pos_noise, float(z_offset)))

    if extra_prim_paths:
        from isaaclab.sensors import ContactSensorCfg

        # 可動爪の接触センサーフィルタに追加オブジェクト（ExtraObj1...）も含め、どの対象を掴んでも把持検知できるようにする
        scene_attrs["moving_jaw_contact"] = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/moving_jaw_so101_v1",
            filter_prim_paths_expr=["{ENV_REGEX_NS}/Ball", *extra_prim_paths],
            history_length=4,
        )

    # 3. 箱と箱内初期ボール
    single_box = len(scenario.boxes) == 1
    for box in scenario.boxes:
        entity_name = "box" if single_box else box.id
        prim_name = "Box" if single_box else _camel(box.id)
        scene_attrs[entity_name] = RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{prim_name}",
            spawn=OpenBoxSpawnCfg(
                shape=box.shape,
                size=box.size_x,
                size_x=box.size_x,
                size_y=box.size_y,
                height=box.height,
                wall_thickness=box.wall_thickness,
                color=box.rgb,
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=box.pos,
                rot=(0.0, 0.0, 0.0, 1.0),
            ),
        )
        for j in range(box.initial_balls):
            ball_entity = f"{entity_name}_ball_{j}"
            ball_prim = f"{prim_name}Ball{j}"
            scene_attrs[ball_entity] = RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/{ball_prim}",
                spawn=BallSpawnCfg(usd_path=str(BALL_USD), color=box.initial_ball_rgb),
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=(box.pos[0], box.pos[1], box.pos[2] + 0.031),
                    rot=(0.0, 0.0, 0.0, 1.0),
                ),
            )

    # 4. 全体俯瞰カメラ（および Pure LLM 用の手首カメラ）
    scene_attrs["overhead_camera"] = _make_overhead_camera_cfg()
    if enable_wrist_camera:
        scene_attrs["wrist_camera"] = _make_wrist_camera_cfg()

    # 5. 工場・倉庫などの見た目専用背景 USD（物理コライダ除去済み・未指定時は従来通り背景なし）
    bg_usd_path, bg_pos, bg_rot_xyzw, bg_scale, hide_desk = resolve_worktable_background_settings(scenario)
    if bg_usd_path is not None:
        scene_attrs["background"] = AssetBaseCfg(
            prim_path="/World/Background",
            spawn=sim_utils.UsdFileCfg(
                usd_path=bg_usd_path,
                scale=bg_scale,
                func=_spawn_visual_only_usd,
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=bg_pos, rot=bg_rot_xyzw),
        )
    if hide_desk:
        # 工場 USD 側の机と見た目が重ならないよう、物理天板の接触判定だけ残して既存机を非表示化
        scene_attrs["desk"] = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Desk",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(DESK_USD),
                func=_spawn_invisible_desk_with_contact_material,
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.22, 0.0, 0.032), rot=(0.0, 0.0, 0.7071068, 0.7071068)),
        )

    # 動的に @configclass シーンクラスを生成（Isaac Lab の InteractiveSceneCfg はクラス属性からエンティティを収集する）
    scene_cls = configclass(type("DynamicWorktableSceneCfg", (SO101SceneCfg,), scene_attrs))
    scene_cfg = scene_cls(num_envs=1, env_spacing=0.9, replicate_physics=True)

    @configclass
    class DynamicWorktableEnvCfg(SO101VialEnvCfg):
        scene: Any = scene_cfg
        actions: VLMActionsCfg = VLMActionsCfg()

        def __post_init__(self):
            super().__post_init__()
            self.terminations.success.params = {"terminate": False}
            # ワークテーブル検証では落下や机外移動による自動リセットを止め、失敗リカバリをプランナー側で制御する
            self.terminations.ball_dropped = None
            self.terminations.ball_out_of_bounds = None
            self.rewards.ball_lost = None
            if closed_loop:
                self.terminations.time_out = None
            self.episode_length_s = float(scenario.episode_length_s)
            if len(scenario.objects) > 1:
                # 複数オブジェクトシナリオでは実行時に把持対象（ball / extra_obj_1 ...）を動的切替できるようにする
                dyn_ball_obs = ObsTerm(
                    func=active_object_state_b,
                    params={"base_asset_cfg": SceneEntityCfg("robot")},
                )
                self.observations.policy.ball = dyn_ball_obs
                self.observations.critic.ball = dyn_ball_obs

        def play_mode(self):
            super().play_mode()
            self.scene.num_envs = 1
            self.events.reset_ball.params["ball_pos_center"] = primary_obj.pos_center
            self.events.reset_ball.params["ball_pos_noise"] = primary_obj.pos_noise
            self.events.reset_ball.params["grasp_prob"] = 0.0
            if primary_obj.rest_z_offset is not None:
                self.events.reset_ball.params["rest_z_offset"] = primary_obj.rest_z_offset
            if single_box:
                b0 = scenario.boxes[0]
                self.events.reset_ball.params["box_pos_center"] = (b0.pos[0], b0.pos[1])
                self.events.reset_ball.params["box_pos_noise"] = (0.0, 0.0)
            if extra_specs:
                self.events.reset_extra_objects = EventTerm(
                    func=reset_extra_worktable_objects,
                    mode="reset",
                    params={"object_specs": tuple(extra_specs)},
                )

    env_cfg = DynamicWorktableEnvCfg()
    # グローバル _ENV_BALL_RADII を書き換えず、環境設定の属性として既定対象半径を保持する
    env_cfg._so101_default_object_radius = 0.5 * float(primary_obj.diameter)  # type: ignore[attr-defined]
    env_cfg._scenario = scenario  # type: ignore[attr-defined]
    return env_cfg


def SO101WorktableEnvCfg() -> SO101VialEnvCfg:
    """``IsaacTutorial-Worktable-SO101`` タスクのエントリポイント（環境変数 ``SO101_SCENARIO`` で切替）。"""
    scenario_ref = os.environ.get("SO101_SCENARIO", "scenarios/three_color_boxes.yaml")
    scenario = load_scenario(scenario_ref)
    return build_worktable_env_cfg(scenario)
