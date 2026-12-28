"""ワークテーブル・シナリオ（YAML / JSON）のデータスキーマ定義（純粋 Python・GPU 不要）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

VALID_BOX_SHAPES: tuple[str, ...] = ("square", "rectangle", "circle")

# 色名 → RGB (0.0〜1.0) の標準パレット
COLOR_PALETTE: dict[str, tuple[float, float, float]] = {
    "red": (0.95, 0.08, 0.04),
    "blue": (0.15, 0.42, 0.90),
    "yellow": (1.0, 0.82, 0.03),
    "green": (0.15, 0.55, 0.30),
    "orange": (0.95, 0.45, 0.08),
    "purple": (0.62, 0.28, 0.85),
    "cyan": (0.10, 0.75, 0.85),
    "silver": (0.72, 0.74, 0.78),
    "steel": (0.68, 0.70, 0.75),
    "gray": (0.45, 0.45, 0.48),
    "white": (0.92, 0.92, 0.92),
    "black": (0.12, 0.12, 0.14),
}


def resolve_color_rgb(
    color: str | tuple[float, float, float] | list[float] | None,
) -> tuple[float, float, float] | None:
    """色名（例: ``'red'``）または RGB タプル／リストを ``(r, g, b)`` へ正規化する。"""
    if color is None:
        return None
    if isinstance(color, str):
        key = color.strip().lower()
        if key not in COLOR_PALETTE:
            raise ValueError(f"Unknown color name {color!r}. Choose from {tuple(COLOR_PALETTE)} or pass [r, g, b].")
        return COLOR_PALETTE[key]
    if isinstance(color, (tuple, list)) and len(color) == 3:
        rgb = tuple(float(c) for c in color)
        if any(c < 0.0 or c > 1.0 for c in rgb):
            raise ValueError(f"RGB color components must be within [0.0, 1.0], got {rgb!r}")
        return rgb  # type: ignore[return-value]
    raise ValueError(f"Invalid color specification: {color!r}")


@dataclass
class BoxScenarioCfg:
    """ワークテーブル上に配置する 1 つの箱の仕様。"""

    id: str = "box"
    color: str | tuple[float, float, float] = "green"
    shape: str = "square"
    size_x: float = 0.12
    size_y: float = 0.12
    height: float = 0.05
    wall_thickness: float = 0.006
    pos: tuple[float, float, float] = (0.33, -0.10, 0.035)
    initial_balls: int = 3
    initial_ball_color: str | tuple[float, float, float] | None = None

    @property
    def color_name(self) -> str:
        """色名文字列を返す（RGB 直接指定時は id を返す）。"""
        return self.color.strip().lower() if isinstance(self.color, str) else self.id

    @property
    def rgb(self) -> tuple[float, float, float]:
        resolved = resolve_color_rgb(self.color)
        assert resolved is not None
        return resolved

    @property
    def initial_ball_rgb(self) -> tuple[float, float, float] | None:
        if self.initial_ball_color is not None:
            return resolve_color_rgb(self.initial_ball_color)
        return self.rgb


@dataclass
class ObjectScenarioCfg:
    """ワークテーブル上に配置する把持対象オブジェクトの仕様。"""

    id: str = "ball_1"
    shape: str = "ball"
    usd_path: str | None = None
    color: str | tuple[float, float, float] | None = None
    diameter: float = 0.05
    diameter_range: tuple[float, float] | None = None
    scale: tuple[float, float, float] | None = None
    pos_center: tuple[float, float] = (0.28, 0.04)
    pos_noise: tuple[float, float] = (0.02, 0.03)
    rest_z_offset: float | None = None

    @property
    def rgb(self) -> tuple[float, float, float] | None:
        return resolve_color_rgb(self.color)

    @property
    def resolved_scale(self) -> tuple[float, float, float]:
        """USD スポーン時に適用する XYZ スケールを返す（基準サイズ 5cm = 0.05m）。"""
        if self.scale is not None:
            return self.scale
        s = float(self.diameter) / 0.05
        return (s, s, s)


@dataclass
class PartPileCfg:
    """トレー上に同一部品を山積み（バラ積み）配置する仕様。"""

    id: str
    usd_path: str
    count: int = 25
    label_ja: str = ""
    tray_id: str | None = None
    center_xy: tuple[float, float] = (0.30, 0.00)
    pile_radius: float = 0.055
    layer_height: float = 0.022
    grasp_radius: float = 0.015
    rest_z_offset: float | None = None
    lay_flat: bool = False
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    color: str | tuple[float, float, float] | None = None

    @property
    def rgb(self) -> tuple[float, float, float] | None:
        return resolve_color_rgb(self.color)


@dataclass
class WorktableScenarioCfg:
    """汎用ワークテーブル環境（``SO101WorktableEnvCfg``）を定義するトップレベルシナリオ。"""

    name: str
    description: str = ""
    episode_length_s: float = 30.0
    interactive: bool | None = None
    boxes: list[BoxScenarioCfg] = field(default_factory=list)
    trays: list[BoxScenarioCfg] = field(default_factory=list)
    objects: list[ObjectScenarioCfg] = field(default_factory=list)
    part_piles: list[PartPileCfg] = field(default_factory=list)
    overhead_camera_pos: tuple[float, float, float] | None = None
    source_path: Path | None = None
    # 工場・倉庫などの見た目専用背景 USD 設定（物理コライダは自動除去され、RL/物理には影響しない）
    background_usd: str | None = None
    background_pos: tuple[float, float, float] = (0.0, 0.0, -0.78)
    background_yaw_deg: float = 0.0
    background_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    hide_desk: bool = False

    @property
    def is_multi_box(self) -> bool:
        return len(self.boxes) > 1

    @property
    def total_object_count(self) -> int:
        return len(self.objects) + sum(p.count for p in self.part_piles)

    @property
    def default_interactive(self) -> bool:
        if self.interactive is not None:
            return self.interactive
        return len(self.boxes) > 1 or self.total_object_count > 1
