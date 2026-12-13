"""Paths for tracked tutorial assets."""

from pathlib import Path

ASSET_ROOT = Path(__file__).parent
BALL_USD = ASSET_ROOT / "workshop" / "ball.usda"
DESK_USD = ASSET_ROOT / "workshop" / "desk.usda"


def validate_assets() -> list[str]:
    """Return missing local asset dependencies without requiring a USD runtime."""
    return [str(path) for path in (BALL_USD, DESK_USD) if not path.is_file()]
