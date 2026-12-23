"""Paths for tracked tutorial assets."""

from __future__ import annotations

import math
from pathlib import Path

ASSET_ROOT = Path(__file__).parent
BALL_USD = ASSET_ROOT / "workshop" / "ball.usda"
CUBE_USD = ASSET_ROOT / "workshop" / "cube.usda"
CYLINDER_USD = ASSET_ROOT / "workshop" / "cylinder.usda"
CONE_USD = ASSET_ROOT / "workshop" / "cone.usda"
TRIANGULAR_PYRAMID_USD = ASSET_ROOT / "workshop" / "triangular_pyramid.usda"
NUT_USD = ASSET_ROOT / "workshop" / "nut.usda"
SCREW_USD = ASSET_ROOT / "workshop" / "screw.usda"
DESK_USD = ASSET_ROOT / "workshop" / "desk.usda"

# Isaac Sim Factory/Forge 由来の実 CAD 部品 USD（キッティングデモ・追加学習用）
BOLT_USD = ASSET_ROOT / "workshop" / "bolt.usd"
NUT_REAL_USD = ASSET_ROOT / "workshop" / "nut.usd"
PEG_USD = ASSET_ROOT / "workshop" / "peg.usd"

# Lv5 異形状＋工業部品（ナット・ねじ）対応: 形状名 -> USD パス
OBJECT_SHAPES: dict[str, Path] = {
    "ball": BALL_USD,
    "cube": CUBE_USD,
    "cylinder": CYLINDER_USD,
    "cone": CONE_USD,
    "triangular_pyramid": TRIANGULAR_PYRAMID_USD,
    "nut": NUT_USD,
    "screw": SCREW_USD,
    "bolt": BOLT_USD,
    "nut_real": NUT_REAL_USD,
    "peg": PEG_USD,
}


def ensure_clean_rigid_usd(src_path: str | Path) -> str:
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

    top_xforms = [p for p in stage.GetPseudoRoot().GetChildren() if p.GetTypeName() == "Xform"]
    if not top_xforms:
        return str(src)
    root_prim = top_xforms[0]
    stage.SetDefaultPrim(root_prim)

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
                shift_op = xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "centerFix")
                shift_op.Set(shift)
                xf.SetXformOpOrder([shift_op, *ops])

    stage.Export(str(out_path))
    return str(out_path)


def validate_assets() -> list[str]:
    """Return missing local asset dependencies without requiring a USD runtime."""
    required = (BALL_USD, CUBE_USD, CYLINDER_USD, CONE_USD, TRIANGULAR_PYRAMID_USD, NUT_USD, SCREW_USD, DESK_USD)
    return [str(path) for path in required if not path.is_file()]
