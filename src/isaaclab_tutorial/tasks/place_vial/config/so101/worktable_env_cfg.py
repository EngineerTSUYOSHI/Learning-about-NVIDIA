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
from isaaclab_tutorial.tasks.place_vial.mdp.events import reset_extra_worktable_objects, reset_part_piles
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


def _ensure_clean_rigid_usd(src_path: str) -> str:
    """Isaac Sim から書き出した部品 USD（defaultPrim 未設定・原点ズレ・ArticulationRootAPI・質量0等）を
    Isaac Lab の ``RigidObjectCfg`` で安全に読めるよう ``/tmp/so101_parts_cache/`` へ正規化キャッシュする。

    元の USD ファイルは一切変更しない。すでに正規化不要な USD はそのまま ``src_path`` を返す。
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

    src = Path(src_path).resolve()
    stage = Usd.Stage.Open(str(src))
    if stage is None:
        return str(src)

    dp = stage.GetDefaultPrim()
    has_articulation = any(p.HasAPI(UsdPhysics.ArticulationRootAPI) for p in stage.Traverse())
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "guide"])
    root_for_bbox = dp if dp else stage.GetPseudoRoot()
    box = bbox_cache.ComputeWorldBound(root_for_bbox).ComputeAlignedBox()
    center = 0.5 * (box.GetMin() + box.GetMax())
    off_origin = math.sqrt(float(center[0]) ** 2 + float(center[1]) ** 2 + float(center[2]) ** 2) > 0.003

    has_zero_mass = False
    found_mass: float | None = None
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.MassAPI):
            m_attr = p.GetAttribute("physics:mass")
            if m_attr and m_attr.HasValue():
                mv = float(m_attr.Get())
                if mv <= 1e-4:
                    has_zero_mass = True
                elif found_mass is None:
                    found_mass = mv

    if dp is not None and not has_articulation and not off_origin and not has_zero_mass:
        return str(src)

    cache_dir = Path("/tmp/so101_parts_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    mtime_ns = src.stat().st_mtime_ns
    out_path = cache_dir / f"{src.stem}_{mtime_ns}_clean.usdc"
    if out_path.is_file():
        return str(out_path)

    # ルート Xform を特定し、defaultPrim + RigidBodyAPI + MassAPI をルートへ集約・幾何中心を (0,0,0) へ補正
    top_xforms = [p for p in stage.GetPseudoRoot().GetChildren() if p.GetTypeName() == "Xform"]
    if not top_xforms:
        return str(src)
    root_prim = top_xforms[0]
    stage.SetDefaultPrim(root_prim)

    # Isaac Lab のスポーン時にルート姿勢は上書きされるため、先にルートの余計な XformOp をクリアしてから幾何中心を計測
    if root_prim.IsA(UsdGeom.Xformable):
        UsdGeom.Xformable(root_prim).ClearXformOpOrder()

    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if p != root_prim and p.HasAPI(UsdPhysics.RigidBodyAPI):
            p.RemoveAPI(UsdPhysics.RigidBodyAPI)
        if p != root_prim and p.HasAPI(UsdPhysics.MassAPI):
            p.RemoveAPI(UsdPhysics.MassAPI)
            p.RemoveProperty("physics:mass")
        if p.GetRelationship("material:binding").IsValid() and not p.HasAPI(UsdShade.MaterialBindingAPI):
            UsdShade.MaterialBindingAPI.Apply(p)

    if not root_prim.HasAPI(UsdPhysics.RigidBodyAPI):
        UsdPhysics.RigidBodyAPI.Apply(root_prim)
    mass_api = UsdPhysics.MassAPI.Apply(root_prim)
    mass_val = found_mass if (found_mass is not None and found_mass > 1e-4) else 0.05
    mass_api.CreateMassAttr(mass_val)
    # 小型部品（特に 8mm ペグ等）の極小慣性 (2e-7) による MJWarp 接触発散を防ぐため安定した最小慣性を設定
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(2.0e-5, 2.0e-5, 2.0e-5))

    bbox_cache2 = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "guide"])
    box2 = bbox_cache2.ComputeWorldBound(root_prim).ComputeAlignedBox()
    center2 = 0.5 * (box2.GetMin() + box2.GetMax())
    if math.sqrt(float(center2[0]) ** 2 + float(center2[1]) ** 2 + float(center2[2]) ** 2) > 1e-4:
        shift = Gf.Vec3d(-float(center2[0]), -float(center2[1]), -float(center2[2]))
        for child in root_prim.GetChildren():
            if child.IsA(UsdGeom.Xformable):
                xf = UsdGeom.Xformable(child)
                ops = xf.GetOrderedXformOps()
                shift_op = xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, opSuffix="centerFix")
                shift_op.Set(shift)
                xf.SetXformOpOrder([shift_op, *ops])

    stage.Export(str(out_path))
    return str(out_path)


def _make_overhead_camera_cfg(pos: tuple[float, float, float] | None = None) -> CameraCfg:
    cam_pos = pos if pos is not None else (0.28, 0.0, 0.65)
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/OverheadCamera",
        spawn=PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955),
        offset=CameraCfg.OffsetCfg(
            pos=cam_pos,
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
    scene_attrs: dict[str, Any] = {}
    extra_specs: list[tuple[str, tuple[float, float], tuple[float, float], float]] = []
    extra_prim_paths: list[str] = []
    pile_specs: list[tuple[tuple[str, ...], tuple[float, float], float, float, float]] = []
    part_type_by_entity: dict[str, str] = {}
    part_radius_by_entity: dict[str, float] = {}
    object_meta_by_entity: dict[str, dict[str, str]] = {}
    has_part_piles = bool(scenario.part_piles)

    _COLOR_JA = {
        "red": "赤",
        "blue": "青",
        "yellow": "黄",
        "green": "緑",
        "orange": "オレンジ",
        "purple": "紫",
        "gray": "グレー",
        "grey": "グレー",
        "white": "白",
        "black": "黒",
    }
    _SHAPE_JA = {
        "ball": "ボール",
        "cube": "立方体",
        "cylinder": "円柱",
        "cone": "円錐",
        "triangular_pyramid": "三角錐",
        "nut": "ナット",
        "screw": "ねじ",
        "bolt": "ボルト",
        "peg": "ペグ",
    }

    def _obj_category_and_meta(obj: Any) -> tuple[str, dict[str, str]]:
        color_str = obj.color.strip().lower() if isinstance(obj.color, str) else ""
        shape_str = str(obj.shape).strip().lower()
        distinct_shapes = {str(o.shape).strip().lower() for o in scenario.objects}
        distinct_colors = {o.color.strip().lower() for o in scenario.objects if isinstance(o.color, str)}
        if len(distinct_shapes) == 1 and len(distinct_colors) > 1 and color_str:
            category = color_str
        elif len(distinct_shapes) > 1 and len(distinct_colors) <= 1:
            category = shape_str
        elif len(distinct_shapes) > 1 and color_str:
            category = f"{color_str}_{shape_str}"
        else:
            category = shape_str if shape_str not in ("ball", "custom_usd") else (color_str or shape_str)
        c_ja = _COLOR_JA.get(color_str, color_str)
        s_ja = _SHAPE_JA.get(shape_str, shape_str)
        label_ja = f"{c_ja}の{s_ja}" if (c_ja and s_ja) else (s_ja or c_ja or obj.id)
        return category, {
            "id": str(obj.id),
            "color": color_str,
            "shape": shape_str,
            "category": category,
            "label_ja": label_ja,
        }

    if scenario.objects:
        primary_obj = scenario.objects[0]
        primary_radius = 0.5 * float(primary_obj.diameter)
        primary_z = (
            0.035 + primary_obj.rest_z_offset
            if primary_obj.rest_z_offset is not None
            else 0.035 + primary_radius
        )
        primary_usd = _ensure_clean_rigid_usd(str(primary_obj.usd_path))
        # 1. 主対象オブジェクト（既存 RL ポリシーの観測・報酬と互換を保つためエンティティ名は "ball"）
        scene_attrs["ball"] = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Ball",
            spawn=BallSpawnCfg(
                usd_path=primary_usd,
                scale=primary_obj.resolved_scale,
                color=primary_obj.rgb,
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=(primary_obj.pos_center[0], primary_obj.pos_center[1], primary_z),
                rot=(0.0, 0.0, 0.0, 1.0),
            ),
        )
        p_cat, p_meta = _obj_category_and_meta(primary_obj)
        part_type_by_entity["ball"] = p_cat
        part_radius_by_entity["ball"] = primary_radius
        object_meta_by_entity["ball"] = p_meta

        # 2. 追加の机上オブジェクト（複数色ボール・異形状混在シナリオ用）
        for idx, obj in enumerate(scenario.objects[1:], start=1):
            entity_name = f"extra_obj_{idx}"
            prim_path = f"{{ENV_REGEX_NS}}/ExtraObj{idx}"
            extra_prim_paths.append(prim_path)
            z_offset = obj.rest_z_offset if obj.rest_z_offset is not None else 0.5 * obj.diameter
            scene_attrs[entity_name] = RigidObjectCfg(
                prim_path=prim_path,
                spawn=BallSpawnCfg(
                    usd_path=_ensure_clean_rigid_usd(str(obj.usd_path)),
                    scale=obj.resolved_scale,
                    color=obj.rgb,
                ),
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=(obj.pos_center[0], obj.pos_center[1], 0.035 + z_offset),
                    rot=(0.0, 0.0, 0.0, 1.0),
                ),
            )
            extra_specs.append((entity_name, obj.pos_center, obj.pos_noise, float(z_offset)))
            o_cat, o_meta = _obj_category_and_meta(obj)
            part_type_by_entity[entity_name] = o_cat
            part_radius_by_entity[entity_name] = 0.5 * float(obj.diameter)
            object_meta_by_entity[entity_name] = o_meta
    else:
        primary_obj = None
        primary_radius = float(scenario.part_piles[0].grasp_radius)

    # 2-b. 部品山積み（part_piles: 例 ボルト25個・ナット25個・ペグ25個）
    ball_assigned = "ball" in scene_attrs
    tray_by_id = {t.id: t for t in scenario.trays}
    for pile in scenario.part_piles:
        clean_usd = _ensure_clean_rigid_usd(str(pile.usd_path))
        tray_wall = tray_by_id[pile.tray_id].wall_thickness if (pile.tray_id and pile.tray_id in tray_by_id) else 0.005
        # 1層目がトレー底面へめり込まないよう、部品半高(rest_z_offset)＋4mmの微小落下クリアランスを確保する
        z_off = float(pile.rest_z_offset) if pile.rest_z_offset is not None else max(0.014, float(pile.grasp_radius))
        base_z = 0.035 + tray_wall + z_off + 0.004
        init_rot = (0.7071068, 0.0, 0.0, 0.7071068) if pile.lay_flat else (0.0, 0.0, 0.0, 1.0)
        per_layer = 6 if pile.lay_flat else 9
        pile_entity_names: list[str] = []
        for idx in range(pile.count):
            if not ball_assigned:
                entity_name = "ball"
                prim_path = "{ENV_REGEX_NS}/Ball"
                ball_assigned = True
            else:
                entity_name = f"part_{pile.id}_{idx:02d}"
                prim_path = f"{{ENV_REGEX_NS}}/Part_{pile.id}_{idx:02d}"
                extra_prim_paths.append(prim_path)
            scene_attrs[entity_name] = RigidObjectCfg(
                prim_path=prim_path,
                spawn=BallSpawnCfg(
                    usd_path=clean_usd,
                    scale=pile.scale,
                    color=pile.rgb,
                ),
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=(pile.center_xy[0], pile.center_xy[1], base_z + (idx // per_layer) * pile.layer_height),
                    rot=init_rot,
                ),
            )
            pile_entity_names.append(entity_name)
            part_type_by_entity[entity_name] = pile.id
            part_radius_by_entity[entity_name] = float(pile.grasp_radius)
            pile_color = pile.color.strip().lower() if isinstance(pile.color, str) else ""
            object_meta_by_entity[entity_name] = {
                "id": entity_name,
                "color": pile_color,
                "shape": str(pile.id),
                "category": str(pile.id),
                "label_ja": str(pile.label_ja or _SHAPE_JA.get(str(pile.id), str(pile.id))),
            }
        pile_specs.append(
            (tuple(pile_entity_names), pile.center_xy, pile.pile_radius, pile.layer_height, base_z, bool(pile.lay_flat))
        )

    if extra_prim_paths:
        from isaaclab.sensors import ContactSensorCfg

        # 可動爪の接触センサーフィルタに追加オブジェクト／山積み部品も含め、どの対象を掴んでも把持検知できるようにする
        filter_exprs = ["{ENV_REGEX_NS}/Ball"]
        if any("/ExtraObj" in p for p in extra_prim_paths):
            filter_exprs.extend(p for p in extra_prim_paths if "/ExtraObj" in p)
        if any("/Part_" in p for p in extra_prim_paths):
            filter_exprs.append("{ENV_REGEX_NS}/Part_.*")
        scene_attrs["moving_jaw_contact"] = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/moving_jaw_so101_v1",
            filter_prim_paths_expr=filter_exprs,
            history_length=4,
        )

    # 3-b. 供給トレー（trays: 低壁トレー・投入先箱とは別管理）
    for tray in scenario.trays:
        tray_prim = _camel(tray.id)
        scene_attrs[tray.id] = RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{tray_prim}",
            spawn=OpenBoxSpawnCfg(
                shape=tray.shape,
                size=tray.size_x,
                size_x=tray.size_x,
                size_y=tray.size_y,
                height=tray.height,
                wall_thickness=tray.wall_thickness,
                color=tray.rgb,
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=tray.pos,
                rot=(0.0, 0.0, 0.0, 1.0),
            ),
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
    scene_attrs["overhead_camera"] = _make_overhead_camera_cfg(scenario.overhead_camera_pos)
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
            if has_part_piles:
                # 75部品の山積み接触が MJWarp で発散せず安定・高速に収束するようソルバ上限と条件数を調整する
                newton_cfg = getattr(self.sim.physics, "newton_mjwarp", None) or getattr(self.sim.physics, "newton", None)
                solver_cfg = getattr(newton_cfg, "solver_cfg", None)
                if solver_cfg is not None:
                    solver_cfg.nconmax = max(int(getattr(solver_cfg, "nconmax", 200)), 1800)
                    solver_cfg.njmax = max(int(getattr(solver_cfg, "njmax", 300)), 1800)
                    solver_cfg.impratio = 1.0
                    solver_cfg.iterations = 25
                    solver_cfg.ls_iterations = 35
                if newton_cfg is not None and hasattr(newton_cfg, "num_substeps"):
                    newton_cfg.num_substeps = 2
            if scenario.total_object_count > 1:
                # 複数オブジェクト／部品山積みシナリオでは実行時に把持対象を動的切替できるようにする
                dyn_ball_obs = ObsTerm(
                    func=active_object_state_b,
                    params={"base_asset_cfg": SceneEntityCfg("robot")},
                )
                self.observations.policy.ball = dyn_ball_obs
                self.observations.critic.ball = dyn_ball_obs

        def play_mode(self):
            super().play_mode()
            self.scene.num_envs = 1
            self.events.reset_ball.params["grasp_prob"] = 0.0
            if primary_obj is not None:
                self.events.reset_ball.params["ball_pos_center"] = primary_obj.pos_center
                self.events.reset_ball.params["ball_pos_noise"] = primary_obj.pos_noise
                if primary_obj.rest_z_offset is not None:
                    self.events.reset_ball.params["rest_z_offset"] = primary_obj.rest_z_offset
            elif has_part_piles:
                self.events.reset_ball.params["skip_primary_ball_reset"] = True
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
            if pile_specs:
                self.events.reset_part_piles = EventTerm(
                    func=reset_part_piles,
                    mode="reset",
                    params={"pile_specs": tuple(pile_specs)},
                )

    env_cfg = DynamicWorktableEnvCfg()
    # グローバル _ENV_BALL_RADII を書き換えず、環境設定の属性として既定対象半径・部品メタデータを保持する
    env_cfg._so101_default_object_radius = primary_radius  # type: ignore[attr-defined]
    env_cfg._so101_part_type_by_entity = part_type_by_entity  # type: ignore[attr-defined]
    env_cfg._so101_part_radius_by_entity = part_radius_by_entity  # type: ignore[attr-defined]
    env_cfg._so101_object_meta_by_entity = object_meta_by_entity  # type: ignore[attr-defined]
    env_cfg._scenario = scenario  # type: ignore[attr-defined]
    return env_cfg


def SO101WorktableEnvCfg() -> SO101VialEnvCfg:
    """``IsaacTutorial-Worktable-SO101`` タスクのエントリポイント（環境変数 ``SO101_SCENARIO`` で切替）。"""
    scenario_ref = os.environ.get("SO101_SCENARIO", "scenarios/three_color_boxes.yaml")
    scenario = load_scenario(scenario_ref)
    return build_worktable_env_cfg(scenario)
