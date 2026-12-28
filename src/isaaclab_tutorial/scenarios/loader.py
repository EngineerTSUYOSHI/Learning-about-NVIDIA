"""YAML / JSON シナリオファイルの読み込み・バリデーション・CLI 上書き処理。"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from isaaclab_tutorial.assets import OBJECT_SHAPES

from .schema import (
    VALID_BOX_SHAPES,
    BoxScenarioCfg,
    ObjectScenarioCfg,
    PartPileCfg,
    WorktableScenarioCfg,
    resolve_color_rgb,
)

# リポジトリルート（src/isaaclab_tutorial/scenarios/loader.py から 3 階層上）
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SCENARIOS_DIR = REPO_ROOT / "scenarios"

# デフォルトの箱寸法（shape ごとのフォールバック値）
_DEFAULT_BOX_DIMS: dict[str, tuple[float, float, float, float]] = {
    "square": (0.12, 0.12, 0.05, 0.006),
    "rectangle": (0.24, 0.07, 0.05, 0.006),
    "circle": (0.15, 0.15, 0.05, 0.006),
}


def resolve_scenario_path(path_or_name: str | Path) -> Path:
    """シナリオ名またはファイルパスを実在する YAML/JSON パスへ解決する。

    例:
      - ``"scenarios/three_color_boxes.yaml"``
      - ``"three_color_boxes"`` -> ``<repo>/scenarios/three_color_boxes.yaml``
    """
    p = Path(path_or_name)
    if p.is_file():
        return p.resolve()
    # リポジトリルート相対
    rel = REPO_ROOT / p
    if rel.is_file():
        return rel.resolve()
    # scenarios/ 配下の短縮名（拡張子あり／なし）
    for candidate in (
        DEFAULT_SCENARIOS_DIR / p,
        DEFAULT_SCENARIOS_DIR / f"{path_or_name}.yaml",
        DEFAULT_SCENARIOS_DIR / f"{path_or_name}.yml",
        DEFAULT_SCENARIOS_DIR / f"{path_or_name}.json",
    ):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Scenario file not found: {path_or_name!r} (searched CWD, {REPO_ROOT}, and {DEFAULT_SCENARIOS_DIR})"
    )


def list_scenarios(scenarios_dir: Path | None = None) -> list[Path]:
    """利用可能なシナリオファイル（*.yaml / *.yml / *.json）をソートして返す。"""
    root = scenarios_dir or DEFAULT_SCENARIOS_DIR
    if not root.is_dir():
        return []
    paths = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".yaml", ".yml", ".json")]
    return sorted(paths)


def _resolve_usd_path(shape: str, usd_path: str | None) -> str:
    """オブジェクト形状名または明示 ``usd_path`` を実在する USD パス文字列へ解決する。"""
    if usd_path:
        p = Path(usd_path)
        if not p.is_absolute():
            p = (REPO_ROOT / p).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Custom USD asset not found: {usd_path!r} (resolved: {p})")
        return str(p)
    if shape in OBJECT_SHAPES:
        asset_path = OBJECT_SHAPES[shape]
        if not asset_path.is_file():
            raise FileNotFoundError(f"Built-in USD asset missing for shape={shape!r}: {asset_path}")
        return str(asset_path)
    raise ValueError(
        f"Unknown object shape {shape!r} (and no usd_path provided). "
        f"Built-in shapes: {tuple(OBJECT_SHAPES)} or set shape='custom_usd' with usd_path."
    )


def _parse_pos_3d(raw: Any, default_z: float = 0.035) -> tuple[float, float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) not in (2, 3):
        raise ValueError(f"Expected [x, y] or [x, y, z] position, got {raw!r}")
    x, y = float(raw[0]), float(raw[1])
    z = float(raw[2]) if len(raw) == 3 else default_z
    return (x, y, z)


def _parse_box(raw: dict[str, Any], idx: int) -> BoxScenarioCfg:
    shape = str(raw.get("shape", "square")).strip().lower()
    if shape not in VALID_BOX_SHAPES:
        raise ValueError(f"boxes[{idx}].shape={shape!r} is invalid. Choose from {VALID_BOX_SHAPES}.")
    def_sx, def_sy, def_h, def_t = _DEFAULT_BOX_DIMS[shape]
    color = raw.get("color", "green")
    # バリデーション
    resolve_color_rgb(color)
    initial_ball_color = raw.get("initial_ball_color")
    if initial_ball_color is not None:
        resolve_color_rgb(initial_ball_color)
    initial_balls = int(raw.get("initial_balls", 3))
    if not (0 <= initial_balls <= 3):
        raise ValueError(f"boxes[{idx}].initial_balls must be between 0 and 3, got {initial_balls}")

    pos = _parse_pos_3d(raw.get("pos", [0.33, -0.10, 0.035]), default_z=0.035)
    return BoxScenarioCfg(
        id=str(raw.get("id", f"box_{idx}")),
        color=color,
        shape=shape,
        size_x=float(raw.get("size_x", def_sx)),
        size_y=float(raw.get("size_y", def_sy)),
        height=float(raw.get("height", def_h)),
        wall_thickness=float(raw.get("wall_thickness", def_t)),
        pos=pos,
        initial_balls=initial_balls,
        initial_ball_color=initial_ball_color,
    )


def _parse_object(raw: dict[str, Any], idx: int) -> ObjectScenarioCfg:
    shape = str(raw.get("shape", "ball")).strip().lower()
    # "sphere" は "ball" のエイリアスとして許容
    if shape == "sphere":
        shape = "ball"
    usd_path = _resolve_usd_path(shape, raw.get("usd_path"))

    color = raw.get("color")
    if color is not None:
        resolve_color_rgb(color)

    diameter_range: tuple[float, float] | None = None
    if "diameter_range" in raw and raw["diameter_range"] is not None:
        dr = raw["diameter_range"]
        if not isinstance(dr, (list, tuple)) or len(dr) != 2:
            raise ValueError(f"objects[{idx}].diameter_range must be [min, max], got {dr!r}")
        diameter_range = (float(dr[0]), float(dr[1]))
        diameter = float(raw.get("diameter", 0.5 * (diameter_range[0] + diameter_range[1])))
    else:
        diameter = float(raw.get("diameter", 0.05))

    scale: tuple[float, float, float] | None = None
    if "scale" in raw and raw["scale"] is not None:
        sc = raw["scale"]
        if isinstance(sc, (int, float)):
            scale = (float(sc), float(sc), float(sc))
        elif isinstance(sc, (list, tuple)) and len(sc) == 3:
            scale = (float(sc[0]), float(sc[1]), float(sc[2]))
        else:
            raise ValueError(f"objects[{idx}].scale must be float or [sx, sy, sz], got {sc!r}")

    # 位置指定: pos_center / pos_noise または pos_x_range / pos_y_range または pos
    if "pos_x_range" in raw or "pos_y_range" in raw:
        xr = raw.get("pos_x_range", [0.26, 0.30])
        yr = raw.get("pos_y_range", [0.02, 0.06])
        cx = 0.5 * (float(xr[0]) + float(xr[1]))
        cy = 0.5 * (float(yr[0]) + float(yr[1]))
        nx = 0.5 * abs(float(xr[1]) - float(xr[0]))
        ny = 0.5 * abs(float(yr[1]) - float(yr[0]))
        pos_center = (cx, cy)
        pos_noise = (nx, ny)
    elif "pos" in raw and raw["pos"] is not None:
        p = raw["pos"]
        pos_center = (float(p[0]), float(p[1]))
        pn = raw.get("pos_noise", [0.0, 0.0])
        pos_noise = (float(pn[0]), float(pn[1]))
    else:
        pc = raw.get("pos_center", [0.28, 0.04])
        pn = raw.get("pos_noise", [0.02, 0.03])
        pos_center = (float(pc[0]), float(pc[1]))
        pos_noise = (float(pn[0]), float(pn[1]))

    rest_z_offset = float(raw["rest_z_offset"]) if raw.get("rest_z_offset") is not None else None
    return ObjectScenarioCfg(
        id=str(raw.get("id", f"obj_{idx}")),
        shape=shape,
        usd_path=usd_path,
        color=color,
        diameter=diameter,
        diameter_range=diameter_range,
        scale=scale,
        pos_center=pos_center,
        pos_noise=pos_noise,
        rest_z_offset=rest_z_offset,
    )


def _parse_part_pile(raw: dict[str, Any], idx: int, tray_by_id: dict[str, BoxScenarioCfg]) -> PartPileCfg:
    pid = str(raw.get("id", f"pile_{idx}")).strip()
    usd_path = _resolve_usd_path("custom_usd", raw.get("usd_path"))
    count = int(raw.get("count", 25))
    if count < 1:
        raise ValueError(f"part_piles[{idx}].count must be >= 1, got {count}")
    tray_id = str(raw["tray_id"]).strip() if raw.get("tray_id") else None
    if "center_xy" in raw and raw["center_xy"] is not None:
        cxy = raw["center_xy"]
        center_xy = (float(cxy[0]), float(cxy[1]))
    elif tray_id and tray_id in tray_by_id:
        tpos = tray_by_id[tray_id].pos
        center_xy = (float(tpos[0]), float(tpos[1]))
    else:
        center_xy = (0.30, 0.00)

    sc_raw = raw.get("scale", 1.0)
    if isinstance(sc_raw, (int, float)):
        s = float(sc_raw)
        scale = (s, s, s)
    elif isinstance(sc_raw, (list, tuple)) and len(sc_raw) == 3:
        scale = (float(sc_raw[0]), float(sc_raw[1]), float(sc_raw[2]))
    else:
        raise ValueError(f"part_piles[{idx}].scale must be float or [sx, sy, sz], got {sc_raw!r}")

    color = raw.get("color")
    if color is not None:
        resolve_color_rgb(color)

    rest_z_offset = float(raw["rest_z_offset"]) if raw.get("rest_z_offset") is not None else None
    return PartPileCfg(
        id=pid,
        usd_path=usd_path,
        count=count,
        label_ja=str(raw.get("label_ja", pid)),
        tray_id=tray_id,
        center_xy=center_xy,
        pile_radius=float(raw.get("pile_radius", 0.055)),
        layer_height=float(raw.get("layer_height", 0.022)),
        grasp_radius=float(raw.get("grasp_radius", 0.015)),
        rest_z_offset=rest_z_offset,
        lay_flat=bool(raw.get("lay_flat", False)),
        scale=scale,
        color=color,
    )


def load_scenario(path_or_name: str | Path) -> WorktableScenarioCfg:
    """YAML/JSON シナリオファイルを読み込み、バリデーション済み ``WorktableScenarioCfg`` を返す。"""
    path = resolve_scenario_path(path_or_name)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Scenario file must contain a YAML mapping: {path}")

    boxes_raw = data.get("boxes") or []
    trays_raw = data.get("trays") or []
    objects_raw = data.get("objects") or []
    piles_raw = data.get("part_piles") or []
    if not boxes_raw:
        raise ValueError(f"Scenario must define at least one box in 'boxes': {path}")
    if not objects_raw and not piles_raw:
        raise ValueError(f"Scenario must define at least one entry in 'objects' or 'part_piles': {path}")

    boxes = [_parse_box(b, i) for i, b in enumerate(boxes_raw)]
    trays = [_parse_box(t, i) for i, t in enumerate(trays_raw)]
    tray_by_id = {t.id: t for t in trays}
    objects = [_parse_object(o, i) for i, o in enumerate(objects_raw)]
    part_piles = [_parse_part_pile(p, i, tray_by_id) for i, p in enumerate(piles_raw)]

    # 箱 ID の重複チェック
    box_ids = [b.id for b in boxes]
    if len(set(box_ids)) != len(box_ids):
        raise ValueError(f"Duplicate box ids in {path}: {box_ids}")

    cam_pos_raw = data.get("overhead_camera_pos")
    overhead_camera_pos = _parse_pos_3d(cam_pos_raw, default_z=0.65) if cam_pos_raw is not None else None

    bg_usd_raw = data.get("background_usd")
    background_usd: str | None = None
    if bg_usd_raw is not None:
        bg_s = str(bg_usd_raw).strip()
        if bg_s:
            background_usd = bg_s
    bg_pos_raw = data.get("background_pos", [0.0, 0.0, -0.78])
    background_pos = _parse_pos_3d(bg_pos_raw, default_z=-0.78)
    background_yaw_deg = float(data.get("background_yaw_deg", 0.0))
    bg_scale_raw = data.get("background_scale", 1.0)
    if isinstance(bg_scale_raw, (int, float)):
        s = float(bg_scale_raw)
        background_scale = (s, s, s)
    elif isinstance(bg_scale_raw, (list, tuple)) and len(bg_scale_raw) == 3:
        background_scale = (float(bg_scale_raw[0]), float(bg_scale_raw[1]), float(bg_scale_raw[2]))
    else:
        raise ValueError(f"background_scale must be float or [sx, sy, sz], got {bg_scale_raw!r}")
    hide_desk = bool(data.get("hide_desk", False))

    return WorktableScenarioCfg(
        name=str(data.get("name", path.stem)),
        description=str(data.get("description", "")),
        episode_length_s=float(data.get("episode_length_s", 30.0)),
        interactive=data.get("interactive"),
        boxes=boxes,
        trays=trays,
        objects=objects,
        part_piles=part_piles,
        overhead_camera_pos=overhead_camera_pos,
        source_path=path,
        background_usd=background_usd,
        background_pos=background_pos,
        background_yaw_deg=background_yaw_deg,
        background_scale=background_scale,
        hide_desk=hide_desk,
    )


def apply_cli_overrides(
    scenario: WorktableScenarioCfg,
    *,
    box_height: float | None = None,
    object_shape: str | None = None,
    object_diameter: float | None = None,
    background_usd: str | None = None,
    background_pos: tuple[float, float, float] | None = None,
    background_yaw_deg: float | None = None,
    background_scale: tuple[float, float, float] | None = None,
    hide_desk: bool | None = None,
) -> WorktableScenarioCfg:
    """シナリオのディープコピーに対し CLI 引数による一時上書きを適用する。"""
    out = copy.deepcopy(scenario)
    if box_height is not None:
        if box_height <= 0.01:
            raise ValueError(f"box_height must be > 0.01m, got {box_height}")
        for box in out.boxes:
            box.height = float(box_height)
    if object_shape is not None:
        shape = object_shape.strip().lower()
        if shape == "sphere":
            shape = "ball"
        usd_path = _resolve_usd_path(shape, None)
        out.objects[0].shape = shape
        out.objects[0].usd_path = usd_path
    if object_diameter is not None:
        if object_diameter <= 0.005:
            raise ValueError(f"object_diameter must be > 0.005m, got {object_diameter}")
        out.objects[0].diameter = float(object_diameter)
        out.objects[0].scale = None
    if background_usd is not None:
        out.background_usd = background_usd.strip() or None
    if background_pos is not None:
        out.background_pos = (float(background_pos[0]), float(background_pos[1]), float(background_pos[2]))
    if background_yaw_deg is not None:
        out.background_yaw_deg = float(background_yaw_deg)
    if background_scale is not None:
        out.background_scale = (float(background_scale[0]), float(background_scale[1]), float(background_scale[2]))
    if hide_desk is not None:
        out.hide_desk = bool(hide_desk)
    return out
