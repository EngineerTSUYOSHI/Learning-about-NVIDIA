"""Paths for tracked tutorial assets."""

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

# Lv5 異形状＋工業部品（ナット・ねじ）対応: 形状名 -> USD パス
OBJECT_SHAPES: dict[str, Path] = {
    "ball": BALL_USD,
    "cube": CUBE_USD,
    "cylinder": CYLINDER_USD,
    "cone": CONE_USD,
    "triangular_pyramid": TRIANGULAR_PYRAMID_USD,
    "nut": NUT_USD,
    "screw": SCREW_USD,
}


def validate_assets() -> list[str]:
    """Return missing local asset dependencies without requiring a USD runtime."""
    required = (*OBJECT_SHAPES.values(), DESK_USD)
    return [str(path) for path in required if not path.is_file()]
