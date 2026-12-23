"""宣言的シナリオ定義（YAML/JSON）のスキーマとローダー。"""

from .loader import (
    DEFAULT_SCENARIOS_DIR,
    apply_cli_overrides,
    list_scenarios,
    load_scenario,
    resolve_scenario_path,
)
from .schema import (
    COLOR_PALETTE,
    VALID_BOX_SHAPES,
    BoxScenarioCfg,
    ObjectScenarioCfg,
    PartPileCfg,
    WorktableScenarioCfg,
    resolve_color_rgb,
)

__all__ = [
    "BoxScenarioCfg",
    "COLOR_PALETTE",
    "DEFAULT_SCENARIOS_DIR",
    "ObjectScenarioCfg",
    "PartPileCfg",
    "VALID_BOX_SHAPES",
    "WorktableScenarioCfg",
    "apply_cli_overrides",
    "list_scenarios",
    "load_scenario",
    "resolve_color_rgb",
    "resolve_scenario_path",
]
