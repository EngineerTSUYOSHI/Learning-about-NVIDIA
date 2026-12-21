"""Pure LLM Tool-Calling エージェント（Step 2）の CPU 単体テスト。"""

from __future__ import annotations

import pytest

from isaaclab_tutorial.planning.pure_llm_agent import parse_tool_call_response, pixel_norm_to_local_xy


def test_parse_tool_call_single_and_multi():
    single = parse_tool_call_response('{"thought": "開く", "tool": "set_gripper", "args": {"state": "open"}}')
    assert single["thought"] == "開く"
    assert single["calls"] == [{"tool": "set_gripper", "args": {"state": "open"}}]

    multi = parse_tool_call_response(
        '```json\n{"thought": "接近して把持", "calls": ['
        '{"tool": "move_to_pixel", "args": {"u_norm": 500, "v_norm": 500, "z": 0.12}},'
        '{"tool": "set_gripper", "args": {"state": "close"}}'
        ']}\n```'
    )
    assert len(multi["calls"]) == 2
    assert multi["calls"][0]["tool"] == "move_to_pixel"
    assert multi["calls"][1]["tool"] == "set_gripper"

    delta = parse_tool_call_response('{"thought": "微調整", "tool": "move_eef_delta", "args": {"dx": 0.02, "dy": -0.01, "dz": 0.0}}')
    assert delta["calls"] == [{"tool": "move_eef_delta", "args": {"dx": 0.02, "dy": -0.01, "dz": 0.0}}]


def test_parse_tool_call_rejects_unknown_tool():
    with pytest.raises(ValueError):
        parse_tool_call_response('{"tool": "teleport_robot", "args": {}}')
    with pytest.raises(ValueError):
        parse_tool_call_response("not json at all")


def test_pixel_norm_to_local_xy_center_maps_to_cam_xy():
    x, y = pixel_norm_to_local_xy(
        500.0,
        500.0,
        0.06,
        cam_pos=(0.28, 0.0, 0.65),
        focal_length=18.0,
        horizontal_aperture=20.955,
    )
    assert x == pytest.approx(0.28, abs=1e-6)
    assert y == pytest.approx(0.0, abs=1e-6)
