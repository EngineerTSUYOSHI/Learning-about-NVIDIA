"""CPU-only unit tests for Phase 4 declarative YAML scenarios, schema, loader, and nut/screw USD assets."""

from __future__ import annotations

from pathlib import Path

import pytest

from isaaclab_tutorial.assets import NUT_USD, OBJECT_SHAPES, SCREW_USD, validate_assets
from isaaclab_tutorial.scenarios import (
    apply_cli_overrides,
    list_scenarios,
    load_scenario,
    resolve_color_rgb,
    resolve_scenario_path,
)

EXPECTED_SCENARIOS = {
    "single_box_square",
    "single_box_rect",
    "single_box_circle",
    "three_color_boxes",
    "multi_color_balls",
    "nine_color_balls",
    "shapes_cube",
    "shapes_cylinder",
    "shapes_cone",
    "shapes_triangular_pyramid",
    "mixed_shapes",
    "nut",
    "screw",
}


def test_all_builtin_assets_exist_including_nut_and_screw():
    assert NUT_USD.is_file()
    assert SCREW_USD.is_file()
    assert {"ball", "cube", "cylinder", "cone", "triangular_pyramid", "nut", "screw"} <= set(OBJECT_SHAPES)
    assert validate_assets() == []


def test_list_scenarios_contains_all_expected():
    paths = list_scenarios()
    names = {p.stem for p in paths}
    assert EXPECTED_SCENARIOS <= names


@pytest.mark.parametrize("name", sorted(EXPECTED_SCENARIOS))
def test_every_builtin_scenario_loads_cleanly(name: str):
    sc = load_scenario(name)
    assert sc.name == name
    assert len(sc.boxes) >= 1
    assert len(sc.objects) >= 1
    for obj in sc.objects:
        assert obj.usd_path is not None
        assert Path(obj.usd_path).is_file()
        assert all(s > 0 for s in obj.resolved_scale)
    for box in sc.boxes:
        assert box.shape in ("square", "rectangle", "circle")
        assert 0 <= box.initial_balls <= 3
        assert len(box.rgb) == 3


def test_three_color_boxes_scenario_structure():
    sc = load_scenario("three_color_boxes")
    assert sc.is_multi_box is True
    assert sc.default_interactive is True
    assert [b.id for b in sc.boxes] == ["box_red", "box_blue", "box_yellow"]


def test_multi_color_balls_and_mixed_shapes_have_three_objects():
    sc_balls = load_scenario("multi_color_balls")
    assert len(sc_balls.objects) == 3
    assert [o.color for o in sc_balls.objects] == ["red", "blue", "yellow"]

    sc_mixed = load_scenario("mixed_shapes")
    assert len(sc_mixed.objects) == 3
    assert [o.shape for o in sc_mixed.objects] == ["ball", "cube", "cylinder"]


def test_nut_and_screw_scenarios():
    nut = load_scenario("nut")
    assert nut.objects[0].shape == "nut"
    assert nut.boxes[0].initial_balls == 0
    assert nut.objects[0].rest_z_offset == pytest.approx(0.006)

    screw = load_scenario("screw")
    assert screw.objects[0].shape == "screw"
    assert screw.boxes[0].initial_balls == 0
    assert screw.objects[0].rest_z_offset == pytest.approx(0.011)


def test_cli_overrides_do_not_mutate_original():
    orig = load_scenario("single_box_square")
    overridden = apply_cli_overrides(orig, box_height=0.10, object_shape="nut", object_diameter=0.03)
    assert orig.boxes[0].height == pytest.approx(0.05)
    assert orig.objects[0].shape == "ball"
    assert overridden.boxes[0].height == pytest.approx(0.10)
    assert overridden.objects[0].shape == "nut"
    assert overridden.objects[0].diameter == pytest.approx(0.03)
    assert overridden.objects[0].usd_path == str(NUT_USD)


def test_custom_usd_path_in_yaml(tmp_path: Path):
    dummy_usd = tmp_path / "custom_bolt.usda"
    dummy_usd.write_text("#usda 1.0\n", encoding="utf-8")
    yml = tmp_path / "custom.yaml"
    yml.write_text(
        f"""
name: custom_bolt
boxes:
  - id: box
    color: [0.2, 0.4, 0.6]
    shape: square
    pos: [0.33, -0.10]
    initial_balls: 0
objects:
  - id: bolt_m8
    shape: custom_usd
    usd_path: {dummy_usd}
    scale: [0.5, 0.5, 0.5]
    pos_x_range: [0.22, 0.26]
    pos_y_range: [-0.02, 0.02]
""",
        encoding="utf-8",
    )
    sc = load_scenario(yml)
    assert sc.objects[0].usd_path == str(dummy_usd)
    assert sc.objects[0].resolved_scale == (0.5, 0.5, 0.5)
    assert sc.objects[0].pos_center == pytest.approx((0.24, 0.0))
    assert sc.objects[0].pos_noise == pytest.approx((0.02, 0.02))


def test_validation_errors():
    with pytest.raises(FileNotFoundError):
        resolve_scenario_path("nonexistent_scenario_xyz")
    with pytest.raises(ValueError):
        resolve_color_rgb("unknown_color_name")
    with pytest.raises(ValueError):
        resolve_color_rgb([1.5, 0.0, 0.0])


def test_build_worktable_env_cfg_closed_loop_and_no_global_mutation(tmp_path: Path):
    from isaaclab_tutorial.tasks.place_vial.config.so101.env_cfg import _ENV_BALL_RADII
    from isaaclab_tutorial.tasks.place_vial.config.so101.worktable_env_cfg import build_worktable_env_cfg

    before_radii = list(_ENV_BALL_RADII)
    yml = tmp_path / "two_custom_boxes.yaml"
    yml.write_text(
        """
name: two_custom_boxes
boxes:
  - id: box_green
    color: green
    shape: square
    pos: [0.38, 0.12]
    initial_balls: 0
  - id: box_purple
    color: purple
    shape: circle
    pos: [0.38, -0.12]
    initial_balls: 1
objects:
  - id: obj_1
    shape: ball
    color: blue
    diameter: 0.04
    pos_center: [0.25, 0.0]
""",
        encoding="utf-8",
    )
    sc = load_scenario(yml)
    cfg = build_worktable_env_cfg(sc, closed_loop=True)
    # 1. グローバル _ENV_BALL_RADII を書き換えていないこと
    assert list(_ENV_BALL_RADII) == before_radii
    assert cfg._so101_default_object_radius == pytest.approx(0.02)
    # 2. closed_loop=True で自動リセット終了条件および連動報酬が無効化されていること
    assert cfg.terminations.ball_dropped is None
    assert cfg.terminations.ball_out_of_bounds is None
    assert cfg.terminations.time_out is None
    assert cfg.rewards.ball_lost is None
    # 3. 任意の箱名（box_green / box_purple）がシーン属性に構築されていること
    assert hasattr(cfg.scene, "box_green")
    assert hasattr(cfg.scene, "box_purple")
    assert hasattr(cfg.scene, "box_purple_ball_0")
    assert not hasattr(cfg.scene, "box_green_ball_0")
    assert not hasattr(cfg.scene, "background")


def test_background_usd_scenario_yaml_and_cli_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("SO101_BACKGROUND_USD", raising=False)
    monkeypatch.delenv("SO101_BACKGROUND_POS", raising=False)
    monkeypatch.delenv("SO101_BACKGROUND_YAW_DEG", raising=False)
    monkeypatch.delenv("SO101_BACKGROUND_SCALE", raising=False)
    monkeypatch.delenv("SO101_HIDE_DESK", raising=False)

    dummy_bg = tmp_path / "factory_scene.usd"
    dummy_bg.write_text("#usda 1.0\n", encoding="utf-8")
    yml = tmp_path / "factory.yaml"
    yml.write_text(
        f"""
name: factory_demo
background_usd: {dummy_bg}
background_pos: [0.1, -0.2, -0.75]
background_yaw_deg: 90.0
background_scale: [1.0, 1.0, 1.0]
hide_desk: true
boxes:
  - id: box
    color: green
    shape: square
    pos: [0.33, -0.10]
    initial_balls: 0
objects:
  - id: ball_1
    shape: ball
    color: blue
""",
        encoding="utf-8",
    )
    sc = load_scenario(yml)
    assert sc.background_usd == str(dummy_bg)
    assert sc.background_pos == pytest.approx((0.1, -0.2, -0.75))
    assert sc.background_yaw_deg == pytest.approx(90.0)
    assert sc.background_scale == pytest.approx((1.0, 1.0, 1.0))
    assert sc.hide_desk is True

    overridden = apply_cli_overrides(
        sc,
        background_usd="warehouse",
        background_pos=(0.0, 0.0, -0.8),
        background_yaw_deg=45.0,
        background_scale=(0.5, 0.5, 0.5),
        hide_desk=False,
    )
    assert overridden.background_usd == "warehouse"
    assert overridden.background_pos == pytest.approx((0.0, 0.0, -0.8))
    assert overridden.background_yaw_deg == pytest.approx(45.0)
    assert overridden.background_scale == pytest.approx((0.5, 0.5, 0.5))
    assert overridden.hide_desk is False
    # 元シナリオは変更されないこと
    assert sc.background_usd == str(dummy_bg)
    assert sc.hide_desk is True


def test_build_worktable_env_cfg_with_background_and_hide_desk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from isaaclab_tutorial.tasks.place_vial.config.so101.worktable_env_cfg import (
        WAREHOUSE_USD_URL,
        _spawn_invisible_desk_with_contact_material,
        _spawn_visual_only_usd,
        build_worktable_env_cfg,
    )

    monkeypatch.delenv("SO101_BACKGROUND_USD", raising=False)
    monkeypatch.delenv("SO101_BACKGROUND_POS", raising=False)
    monkeypatch.delenv("SO101_BACKGROUND_YAW_DEG", raising=False)
    monkeypatch.delenv("SO101_BACKGROUND_SCALE", raising=False)
    monkeypatch.delenv("SO101_HIDE_DESK", raising=False)

    sc = apply_cli_overrides(
        load_scenario("single_box_square"),
        background_usd="warehouse",
        background_pos=(0.0, 0.0, -0.78),
        background_yaw_deg=90.0,
        hide_desk=True,
    )
    cfg = build_worktable_env_cfg(sc)
    assert hasattr(cfg.scene, "background")
    assert cfg.scene.background.spawn.usd_path == WAREHOUSE_USD_URL
    assert cfg.scene.background.spawn.func is _spawn_visual_only_usd
    assert cfg.scene.background.init_state.pos == pytest.approx((0.0, 0.0, -0.78))
    assert cfg.scene.desk.spawn.func is _spawn_invisible_desk_with_contact_material


def test_nine_color_balls_scenario_structure_and_env_build():
    import math
    from collections import Counter

    from isaaclab_tutorial.tasks.place_vial.config.so101.worktable_env_cfg import build_worktable_env_cfg

    sc = load_scenario("nine_color_balls")
    assert len(sc.boxes) == 1
    assert sc.boxes[0].shape == "square"
    assert sc.boxes[0].initial_balls == 0
    assert len(sc.objects) == 9
    assert Counter(o.color for o in sc.objects) == {"red": 3, "blue": 3, "yellow": 3}

    # 全ボール同士が非干渉（中心間距離 >= 0.065m）かつ箱からも十分離れていること
    bx, by, _ = sc.boxes[0].pos
    for i, o1 in enumerate(sc.objects):
        x1, y1 = o1.pos_center
        assert max(abs(x1 - bx), abs(y1 - by)) > 0.085
        for o2 in sc.objects[i + 1 :]:
            x2, y2 = o2.pos_center
            assert math.hypot(x1 - x2, y1 - y2) >= 0.065

    cfg = build_worktable_env_cfg(sc, closed_loop=True, enable_wrist_camera=True)
    assert hasattr(cfg.scene, "ball")
    for idx in range(1, 9):
        assert hasattr(cfg.scene, f"extra_obj_{idx}")
    assert hasattr(cfg.scene, "overhead_camera")
    assert hasattr(cfg.scene, "wrist_camera")
    assert Counter(cfg._so101_part_type_by_entity.values()) == {"red": 3, "blue": 3, "yellow": 3}
    assert len(cfg._so101_object_meta_by_entity) == 9
    assert cfg._so101_object_meta_by_entity["ball"]["category"] == "red"


def test_parts_kitting_scenario_structure_and_env_build():
    from isaaclab_tutorial.tasks.place_vial.config.so101.worktable_env_cfg import build_worktable_env_cfg

    sc = load_scenario("parts_kitting")
    assert len(sc.boxes) == 1
    assert sc.boxes[0].initial_balls == 0
    assert len(sc.trays) == 3
    assert [t.id for t in sc.trays] == ["tray_bolt", "tray_nut", "tray_peg"]
    assert all(0.01 <= t.height <= 0.030 and t.size_x == pytest.approx(0.18) for t in sc.trays)
    assert len(sc.part_piles) == 3
    assert [p.count for p in sc.part_piles] == [15, 15, 15]
    assert sc.total_object_count == 45

    cfg = build_worktable_env_cfg(sc, closed_loop=True)
    assert hasattr(cfg.scene, "box")
    assert hasattr(cfg.scene, "tray_bolt")
    assert hasattr(cfg.scene, "tray_nut")
    assert hasattr(cfg.scene, "tray_peg")
    assert hasattr(cfg.scene, "ball")
    assert hasattr(cfg.scene, "part_bolt_14")
    assert hasattr(cfg.scene, "part_nut_00")
    assert hasattr(cfg.scene, "part_nut_14")
    assert hasattr(cfg.scene, "part_peg_00")
    assert hasattr(cfg.scene, "part_peg_14")
    assert len(cfg._so101_part_type_by_entity) == 45
    assert "{ENV_REGEX_NS}/Part_.*" in cfg.scene.moving_jaw_contact.filter_prim_paths_expr
