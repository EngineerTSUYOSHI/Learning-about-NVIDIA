"""CPU-only unit tests for VLM hybrid perception, instruction parsing, and geometry helpers.

These tests run without launching Isaac Sim / Newton or requiring a GPU, serving as a fast
regression safety net during refactoring.
"""

from __future__ import annotations

import io
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from isaaclab_tutorial.tasks.place_vial.mdp.task import BOX_HEIGHT, BOX_SHAPES
from isaaclab_tutorial.tasks.place_vial.mdp.vlm_control import (
    SLOT_OFFSETS_BY_SHAPE,
    _crop_and_annotate_box_image,
    _parse_empty_slot_response,
    ask_local_vlm_ball_position,
    ask_local_vlm_empty_slot,
    ask_local_vlm_target_box,
    compute_pregrasp_z,
    compute_safe_lift_z,
    resolve_target_box_color,
)


def _mock_urlopen_json(content_text: str):
    """Return a context-manager mock for ``urllib.request.urlopen`` returning an Ollama chat JSON."""
    body = json.dumps({"message": {"content": content_text}}).encode("utf-8")

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    return _Resp(body)


def _dummy_rgb(height: int = 480, width: int = 640) -> torch.Tensor:
    return torch.zeros((1, height, width, 3), dtype=torch.uint8)


# ---------------------------------------------------------------------------
# 1. Target box color fallback resolution
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("red", "red"),
        ("BLUE", "blue"),
        ("yellow", "yellow"),
        ("赤", "red"),
        ("青", "blue"),
        ("黄", "yellow"),
        ("あか", "red"),
        ("あお", "blue"),
        ("きいろ", "yellow"),
        ("赤い箱に入れて", "red"),
        ("黄色にお願い", "yellow"),
        ("put it in the blue box", "blue"),
        ("", "blue"),
        ("auto", "blue"),
    ],
)
def test_resolve_target_box_color_valid(raw: str, expected: str) -> None:
    assert resolve_target_box_color(raw) == expected


@pytest.mark.parametrize("raw", ["緑", "緑の箱", "あいうえお", "purple"])
def test_resolve_target_box_color_invalid(raw: str) -> None:
    with pytest.raises(ValueError):
        resolve_target_box_color(raw)


# ---------------------------------------------------------------------------
# 2. Empty slot response parsing
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("content", "box_shape", "expected"),
    [
        ('{"empty_slot": "top_left"}', "square", "top_left"),
        ('```json\n{"empty_slot": "bottom_right"}\n```', "square", "bottom_right"),
        ('{"empty_slot": "top_right"}', "circle", "top_right"),
        ("左上ではなく、空いているのは bottom_left です。", "square", "bottom_left"),
        ("Empty quadrant is BR.", "square", "bottom_right"),
        ('{"empty_slot": "2"}', "rectangle", "2"),
        ('{"empty_slot": 4}', "rectangle", "4"),
        ("区画1と3は埋まっていて、空きは 2 です。", "rectangle", "2"),
    ],
)
def test_parse_empty_slot_response_valid(content: str, box_shape: str, expected: str) -> None:
    assert _parse_empty_slot_response(content, box_shape=box_shape) == expected


@pytest.mark.parametrize(
    ("content", "box_shape"),
    [
        ("分かりません", "square"),
        ("empty_slot: center", "square"),
        ("番号がありません", "rectangle"),
        ('{"empty_slot": "9"}', "rectangle"),
    ],
)
def test_parse_empty_slot_response_invalid(content: str, box_shape: str) -> None:
    with pytest.raises(ValueError):
        _parse_empty_slot_response(content, box_shape=box_shape)


# ---------------------------------------------------------------------------
# 3. VLM target box selection (mocked HTTP)
# ---------------------------------------------------------------------------
def test_ask_local_vlm_target_box_selects_color_and_disables_think() -> None:
    captured_payload: dict = {}

    def _fake_urlopen(req, timeout=0):
        captured_payload.update(json.loads(req.data.decode("utf-8")))
        assert timeout >= 60
        return _mock_urlopen_json('```json\n{"target_box": "red", "reason": "一番左は赤い箱です。"}\n```')

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        color, reason = ask_local_vlm_target_box(_dummy_rgb(), instruction="一番左の箱", vlm_model="gemma4:12b")

    assert color == "red"
    assert "赤い箱" in reason
    assert captured_payload["model"] == "gemma4:12b"
    assert captured_payload["think"] is False
    assert captured_payload["options"]["temperature"] == 0.0


def test_ask_local_vlm_target_box_rejects_invalid_instruction() -> None:
    def _fake_urlopen(req, timeout=0):
        return _mock_urlopen_json('{"target_box": "none", "reason": "緑の箱は存在しません。"}')

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        color, reason = ask_local_vlm_target_box(_dummy_rgb(), instruction="緑の箱に入れて")

    assert color is None
    assert "緑" in reason


def test_ask_local_vlm_empty_slot_mocked() -> None:
    def _fake_urlopen(req, timeout=0):
        payload = json.loads(req.data.decode("utf-8"))
        assert payload["think"] is False
        return _mock_urlopen_json('```json\n{"empty_slot": "top_left"}\n```')

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        slot = ask_local_vlm_empty_slot(_dummy_rgb(), box_shape="square", box_color_key="red")
    assert slot == "top_left"


# ---------------------------------------------------------------------------
# 4. Pinhole back-projection & inside-box safety guard
# ---------------------------------------------------------------------------
def test_ask_local_vlm_ball_position_center_and_sign() -> None:
    # Image center (u=320, v=240) must back-project to cam_pos[:2] = (0.28, 0.00)
    def _fake_center(req, timeout=0):
        return _mock_urlopen_json('{"bbox_2d": [300, 220, 340, 260]}')

    with patch("urllib.request.urlopen", side_effect=_fake_center):
        bx, by = ask_local_vlm_ball_position(
            _dummy_rgb(480, 640),
            ball_z=0.060,
            box_local_xy=(0.40, -0.18),
            cam_pos=(0.28, 0.0, 0.65),
        )
    assert bx == pytest.approx(0.28, abs=1e-4)
    assert by == pytest.approx(0.00, abs=1e-4)

    # Top-left pixel (u < 320, v < 240) -> +X (forward), +Y (left)
    def _fake_tl(req, timeout=0):
        return _mock_urlopen_json('{"bbox_2d": [180, 120, 220, 160]}')

    with patch("urllib.request.urlopen", side_effect=_fake_tl):
        bx_tl, by_tl = ask_local_vlm_ball_position(
            _dummy_rgb(480, 640),
            ball_z=0.060,
            box_local_xy=(0.40, -0.18),
            cam_pos=(0.28, 0.0, 0.65),
        )
    assert bx_tl > 0.28
    assert by_tl > 0.0


def test_ask_local_vlm_ball_position_rejects_inside_box() -> None:
    # Ball detected right on top of the box at (0.28, 0.0) must raise ValueError
    def _fake_center(req, timeout=0):
        return _mock_urlopen_json('{"bbox_2d": [300, 220, 340, 260]}')

    with patch("urllib.request.urlopen", side_effect=_fake_center):
        with pytest.raises(ValueError, match="箱内のボール"):
            ask_local_vlm_ball_position(
                _dummy_rgb(480, 640),
                ball_z=0.060,
                box_local_xy=(0.28, 0.0),
                cam_pos=(0.28, 0.0, 0.65),
                exclude_boxes=[
                    ("square", 0.40, 0.18, 0.12, 0.12),
                    ("square", 0.28, 0.00, 0.12, 0.12),
                ],
            )


# ---------------------------------------------------------------------------
# 5. Box crop sizes, slot tables, and dynamic height helpers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("box_shape", "expected_size"),
    [
        ("square", (256, 256)),
        ("circle", (256, 256)),
        ("rectangle", (160, 384)),
    ],
)
def test_crop_and_annotate_box_image_dimensions(box_shape: str, expected_size: tuple[int, int]) -> None:
    img = _crop_and_annotate_box_image(_dummy_rgb(), box_local_xy=(0.33, -0.10), box_shape=box_shape)
    assert img.size == expected_size


def test_slot_tables_match_box_shapes() -> None:
    for shape in ("square", "circle", "rectangle"):
        assert shape in BOX_SHAPES
        assert shape in SLOT_OFFSETS_BY_SHAPE
        assert len(SLOT_OFFSETS_BY_SHAPE[shape]) == 4


def test_dynamic_height_helpers_scale_with_ball_radius() -> None:
    dummy_env = SimpleNamespace(
        num_envs=2,
        device="cpu",
        _so101_ball_radius=torch.tensor([0.010, 0.035], dtype=torch.float32),
    )
    pregrasp_z = compute_pregrasp_z(dummy_env, clearance=0.045)
    lift_z = compute_safe_lift_z(dummy_env, box_height=BOX_HEIGHT, margin=0.025)

    assert pregrasp_z[0].item() == pytest.approx(0.035 + 0.020 + 0.045)
    assert pregrasp_z[1].item() == pytest.approx(0.035 + 0.070 + 0.045)
    assert lift_z[0].item() == pytest.approx(0.035 + BOX_HEIGHT + 0.010 + 0.025)
    assert lift_z[1].item() == pytest.approx(0.035 + BOX_HEIGHT + 0.035 + 0.025)
