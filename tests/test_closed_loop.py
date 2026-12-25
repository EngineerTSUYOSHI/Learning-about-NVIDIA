"""実機互換 Set-of-Mark 知覚・統一 SimpleRobotAgent・PureLLMToolAgent・下位スキルの CPU 単体テスト。"""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from isaaclab_tutorial.perception import (
    BoxSpec,
    annotate_candidates_image,
    ask_vlm_som_step,
    detect_tabletop_candidates,
    find_empty_slot_from_image,
    local_xy_to_pixel,
    parse_plan_step_response,
    parse_som_decision,
    pixel_to_local_xy,
)
from isaaclab_tutorial.planning import (
    ClosedLoopVLMPlanner,
    PureLLMToolAgent,
    RobotSkills,
    SimpleRobotAgent,
    SkillStatus,
    build_tool_schemas,
    parse_tool_call_response,
    pixel_norm_to_local_xy,
)


def _make_synthetic_table_rgb(
    balls: list[tuple[float, float, tuple[int, int, int]]],
    *,
    boxes: list[BoxSpec] = (),
    cam_pos: tuple[float, float, float] = (0.28, 0.0, 0.65),
    focal_length: float = 18.0,
    horizontal_aperture: float = 20.955,
    bg_rgb: tuple[int, int, int] = (135, 135, 135),
    box_wall_rgb: tuple[int, int, int] = (95, 95, 95),
    box_floor_rgb: tuple[int, int, int] = (110, 110, 110),
    width: int = 640,
    height: int = 480,
) -> torch.Tensor:
    """実機カメラ相当の合成俯瞰 RGB 画像（机・箱・色ボール）を生成する。"""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, height), bg_rgb)
    draw = ImageDraw.Draw(img)

    depth_box = max(cam_pos[2] - 0.06, 0.1)
    px_per_m = width / (depth_box * (horizontal_aperture / focal_length))

    for box in boxes:
        bu, bv = local_xy_to_pixel(
            box.local_xy[0],
            box.local_xy[1],
            img_w=width,
            img_h=height,
            object_z=0.06,
            cam_pos=cam_pos,
            focal_length=focal_length,
            horizontal_aperture=horizontal_aperture,
        )
        half_w = 0.5 * box.size_y * px_per_m
        half_h = 0.5 * box.size_x * px_per_m
        draw.rectangle(
            [(bu - half_w, bv - half_h), (bu + half_w, bv + half_h)],
            fill=box_floor_rgb,
            outline=box_wall_rgb,
            width=4,
        )

    for bx, by, rgb_col in balls:
        u, v = local_xy_to_pixel(
            bx,
            by,
            img_w=width,
            img_h=height,
            object_z=0.06,
            cam_pos=cam_pos,
            focal_length=focal_length,
            horizontal_aperture=horizontal_aperture,
        )
        r = 18
        draw.ellipse([(u - r, v - r), (u + r, v + r)], fill=rgb_col)

    arr = np.asarray(img, dtype=np.uint8)
    return torch.from_numpy(arr).unsqueeze(0)


class _FakeSkills:
    """Isaac Lab シミュレータを起動せずに SimpleRobotAgent / PureLLMToolAgent を検証する軽量スタブ。"""

    def __init__(
        self,
        *,
        box_names: tuple[str, ...] = ("box",),
        objects: list[tuple[str, tuple[float, float]]] | None = None,
        pick_outcomes: list[SkillStatus] | None = None,
        place_outcomes: list[SkillStatus] | None = None,
        rgb_frames: list[torch.Tensor] | None = None,
        forbid_sim_truth: bool = False,
    ) -> None:
        self.box_names = box_names
        self._remaining = list(objects) if objects is not None else [("ball", (0.24, 0.10))]
        self._pick_outcomes = list(pick_outcomes or [])
        self._place_outcomes = list(place_outcomes or [])
        self._rgb_frames = list(rgb_frames or [])
        self._forbid_sim_truth = forbid_sim_truth

        self.go_home_calls = 0
        self.look_around_calls = 0
        self.observe_calls = 0
        self.pick_calls: list[tuple[tuple[float, float], bool]] = []
        self.place_calls: list[tuple[str, tuple[float, float]]] = []

        class _FakeScene(dict):
            env_origins = torch.zeros((1, 3))
            sensors: dict = {}

        scene = _FakeScene()
        for idx, bname in enumerate(box_names):
            by = -0.15 if idx == 0 else (-0.15 + idx * 0.16)
            scene[bname] = SimpleNamespace(
                data=SimpleNamespace(root_pos_w=SimpleNamespace(torch=torch.tensor([[0.35, by, 0.035]]))),
                cfg=SimpleNamespace(spawn=SimpleNamespace(shape="square", size=0.12, size_x=0.12, size_y=0.12, height=0.05)),
            )
        self.raw_env = SimpleNamespace(scene=scene, cfg=SimpleNamespace())

    def go_home(self) -> SkillStatus:
        self.go_home_calls += 1
        return SkillStatus(ok=True, reason="at_home", steps=10)

    def look_around(self) -> SkillStatus:
        self.look_around_calls += 1
        return SkillStatus(ok=True, reason="looked_around", steps=10)

    def observe(self) -> torch.Tensor:
        idx = self.observe_calls
        self.observe_calls += 1
        if self._rgb_frames:
            return self._rgb_frames[min(idx, len(self._rgb_frames) - 1)]
        return torch.zeros((1, 480, 640, 3), dtype=torch.uint8)

    def observe_wrist(self) -> torch.Tensor:
        return torch.zeros((1, 240, 320, 3), dtype=torch.uint8)

    def get_eef_pos(self) -> tuple[float, float, float]:
        return (0.20, 0.0, 0.15)

    def pick(self, target_xy: tuple[float, float], *, simulate_drop_once: bool = False) -> SkillStatus:
        self.pick_calls.append((target_xy, simulate_drop_once))
        if self._pick_outcomes:
            return self._pick_outcomes.pop(0)
        if simulate_drop_once:
            return SkillStatus(ok=False, reason="dropped_during_lift", steps=20, details={"object": "ball"})
        return SkillStatus(ok=True, reason="picked", steps=30, details={"object": "ball"})

    def place(self, box_color_or_name: str, slot_offset: tuple[float, float]) -> SkillStatus:
        self.place_calls.append((box_color_or_name, slot_offset))
        if self._place_outcomes:
            return self._place_outcomes.pop(0)
        if self._remaining:
            self._remaining.pop(0)
        return SkillStatus(ok=True, reason="placed", steps=40)

    def move_eef(self, x: float, y: float, z: float, **kwargs) -> SkillStatus:
        return SkillStatus(ok=True, reason="moved", steps=10)

    def move_eef_delta(self, dx: float, dy: float, dz: float, **kwargs) -> SkillStatus:
        return SkillStatus(ok=True, reason="moved", steps=10)

    def set_gripper(self, open_gripper: bool, **kwargs) -> SkillStatus:
        return SkillStatus(ok=True, reason="gripper_set", steps=10)

    def list_remaining_objects_outside_boxes(self) -> list[tuple[str, tuple[float, float]]]:
        if self._forbid_sim_truth:
            raise AssertionError("Sim 真値 API list_remaining_objects_outside_boxes は実機互換パスから呼んではいけません")
        return list(self._remaining)

    def count_objects_in_box_by_category(self, box: str | None = None) -> dict[str, int]:
        if self._forbid_sim_truth:
            raise AssertionError("Sim 真値 API count_objects_in_box_by_category は実機互換パスから呼んではいけません")
        return {}


# ---------------------------------------------------------------------------
# 1. 純 RGB 知覚（Set-of-Mark 候補検出・番号描画・箱空きスロット判定）
# ---------------------------------------------------------------------------


def test_rgb_tabletop_detector_excludes_boxes_and_marks_failed():
    box = BoxSpec(box_id="box", label="tabletop box", local_xy=(0.35, -0.15))
    # 箱外 3 個 + 箱内 1 個を描画
    balls = [
        (0.22, 0.14, (220, 40, 40)),  # 赤（箱外）
        (0.28, 0.06, (40, 80, 230)),  # 青（箱外）
        (0.35, 0.12, (235, 210, 35)),  # 黄（箱外）
        (0.35, -0.15, (220, 40, 40)),  # 赤（箱内 -> 除外されること）
    ]
    rgb = _make_synthetic_table_rgb(balls, boxes=[box])

    cands = detect_tabletop_candidates(rgb, boxes=[box], failed_xy=[(0.28, 0.06)])
    assert len(cands) == 3
    assert [c.item_id for c in cands] == [1, 2, 3]

    # 箱内座標 (0.35, -0.15) は候補に含まれないこと
    for c in cands:
        assert math.hypot(c.local_xy[0] - 0.35, c.local_xy[1] - (-0.15)) > 0.08

    # 青ボール (0.28, 0.06) に近い候補に recently_failed=True が付くこと
    failed_cands = [c for c in cands if c.recently_failed]
    assert len(failed_cands) == 1
    assert math.hypot(failed_cands[0].local_xy[0] - 0.28, failed_cands[0].local_xy[1] - 0.06) < 0.015

    # Set-of-Mark 注釈画像が正常に生成されること
    annotated = annotate_candidates_image(rgb, cands, boxes=[box], failed_xy=[(0.28, 0.06)])
    assert annotated.size == (640, 480)


def test_rgb_find_empty_slot_from_image_square_and_rectangle():
    # 1. 正方形箱: TL/TR/BL を赤ボールで埋め、BR (x=-0.027, y=-0.027) だけ空ける
    sq_box = BoxSpec(box_id="box", label="box", local_xy=(0.35, -0.15), shape="square", size_x=0.12, size_y=0.12)
    balls_sq = [
        (0.35 + 0.027, -0.15 + 0.027, (220, 40, 40)),  # top_left
        (0.35 + 0.027, -0.15 - 0.027, (40, 80, 230)),  # top_right
        (0.35 - 0.027, -0.15 + 0.027, (235, 210, 35)),  # bottom_left
    ]
    rgb_sq = _make_synthetic_table_rgb(balls_sq, boxes=[sq_box])
    slot_key, offset, occ = find_empty_slot_from_image(rgb_sq, sq_box)
    assert slot_key == "bottom_right"
    assert offset == (-0.027, -0.027)
    assert occ["bottom_right"] < occ["top_left"]

    # 2. 長方形箱: スロット 1, 2, 4 を埋め、3 (-0.028, 0.0) だけ空ける
    rect_box = BoxSpec(box_id="box", label="box", local_xy=(0.35, -0.15), shape="rectangle", size_x=0.24, size_y=0.10)
    balls_rect = [
        (0.35 + 0.084, -0.15, (220, 40, 40)),  # 1
        (0.35 + 0.028, -0.15, (40, 80, 230)),  # 2
        (0.35 - 0.084, -0.15, (235, 210, 35)),  # 4
    ]
    rgb_rect = _make_synthetic_table_rgb(balls_rect, boxes=[rect_box])
    slot_key_r, offset_r, occ_r = find_empty_slot_from_image(rgb_rect, rect_box)
    assert slot_key_r == "3"
    assert offset_r == (-0.028, 0.0)
    assert occ_r["3"] < occ_r["1"]


# ---------------------------------------------------------------------------
# 2. 1ターン1回 Set-of-Mark VLM クライアント・パーサ
# ---------------------------------------------------------------------------


def test_parse_som_decision_and_ask_vlm_som_step_native_and_fallback():
    d1 = parse_som_decision(
        '{"action": "pick_and_place", "item_id": 2, "box_id": "box", "reason": "赤いボール[2]"}',
        valid_item_ids=[1, 2, 3],
        available_box_ids=["box"],
    )
    assert d1["action"] == "pick_and_place"
    assert d1["item_id"] == 2
    assert d1["box_id"] == "box"

    d2 = parse_som_decision(
        '{"tool": "finish", "args": {"status": "rejected", "reason": "意味不明な指示"}}',
        valid_item_ids=[1, 2],
        available_box_ids=["box"],
    )
    assert d2["action"] == "rejected"

    # 候補一覧にない item_id / 存在しない箱名は ValueError
    with pytest.raises(ValueError):
        parse_som_decision('{"action": "pick_and_place", "item_id": 9, "box_id": "box"}', valid_item_ids=[1, 2], available_box_ids=["box"])
    with pytest.raises(ValueError):
        parse_som_decision('{"action": "pick_and_place", "item_id": 1, "box_id": "box_green"}', valid_item_ids=[1, 2], available_box_ids=["box_red"])

    # ask_vlm_som_step: ネイティブ tool call 受理＋会話履歴の古い画像トリミング
    from PIL import Image

    pil1 = Image.new("RGB", (64, 48), (120, 120, 120))
    crop1 = Image.new("RGB", (32, 32), (100, 100, 100))
    conv: list[dict[str, object]] = []

    with patch(
        "isaaclab_tutorial.perception.vlm_client.post_vlm_tool_turn",
        side_effect=[
            {"text": "赤を選ぶ", "tool_calls": [{"name": "pick_and_place", "args": {"item_id": 1, "box_id": "box", "reason": "赤[1]"}}]},
            {"text": "完了", "tool_calls": [{"name": "finish", "args": {"status": "done", "reason": "完了"}}]},
        ],
    ):
        r1 = ask_vlm_som_step(
            pil1,
            instruction="赤いボールを1個入れて",
            available_boxes=[("box", "tabletop box")],
            valid_item_ids=[1, 2],
            box_crop_pils=[("box", crop1)],
            conversation=conv,
        )
        r2 = ask_vlm_som_step(
            pil1,
            instruction="赤いボールを1個入れて",
            available_boxes=[("box", "tabletop box")],
            valid_item_ids=[2],
            box_crop_pils=[("box", crop1)],
            conversation=conv,
            max_image_turns=1,
        )
    assert r1["action"] == "pick_and_place" and r1["item_id"] == 1
    assert r2["action"] == "done"
    user_msgs = [m for m in conv if m["role"] == "user"]
    assert len(user_msgs) == 2
    assert user_msgs[0]["images"] == []  # 古いターンの画像はトリミング済み
    assert len(user_msgs[1]["images"]) == 2  # 最新ターンは番号俯瞰＋箱拡大の2枚


# ---------------------------------------------------------------------------
# 3. 統一 SimpleRobotAgent（Sim 真値座標ゼロ・実機互換・失敗×マーク・継続判断）
# ---------------------------------------------------------------------------


def test_simple_robot_agent_real_robot_compatible_zero_sim_truth():
    """Sim 真値 API を一切使わず、純 RGB 画像＋BoxSpec＋1ターン1回 VLM だけで完了できること。"""
    box = BoxSpec(box_id="box", label="tabletop box", local_xy=(0.35, -0.15))
    frame1 = _make_synthetic_table_rgb([(0.22, 0.14, (220, 40, 40)), (0.28, 0.06, (40, 80, 230))], boxes=[box])
    frame2 = _make_synthetic_table_rgb([(0.28, 0.06, (40, 80, 230)), (0.35 + 0.027, -0.15 + 0.027, (220, 40, 40))], boxes=[box])
    frame3 = _make_synthetic_table_rgb(
        [(0.35 + 0.027, -0.15 + 0.027, (220, 40, 40)), (0.35 - 0.027, -0.15 - 0.027, (40, 80, 230))],
        boxes=[box],
    )

    skills = _FakeSkills(box_names=("box",), rgb_frames=[frame1, frame2, frame3], forbid_sim_truth=True)
    agent = SimpleRobotAgent(skills, mock_vlm=False, box_specs=[box])  # type: ignore[arg-type]

    # 3 ターンで赤・青の 2 個投入 → 完了（VLM 呼び出しも計 3 回のみ！）
    vlm_calls: list[dict] = []

    def _fake_som(annotated_pil, **kwargs):
        vlm_calls.append(kwargs)
        step = len(vlm_calls)
        if step == 1:
            return {"action": "pick_and_place", "item_id": kwargs["valid_item_ids"][0], "box_id": "box", "reason": "1個目"}
        if step == 2:
            return {"action": "pick_and_place", "item_id": kwargs["valid_item_ids"][0], "box_id": "box", "reason": "2個目"}
        return {"action": "done", "item_id": None, "box_id": None, "reason": "赤青1個ずつ確認完了"}

    with patch("isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_som_step", side_effect=_fake_som):
        res = agent.run_instruction("赤いボール1個と青いボール1個を箱に入れて")

    assert res.status == "done"
    assert res.completed_placements == 2
    assert len(vlm_calls) == 3
    assert len(skills.pick_calls) == 2
    assert len(skills.place_calls) == 2
    # 1回目と2回目で異なる空きスロットが選ばれていること（RGB画像ベース空きスロット）
    assert skills.place_calls[0][1] != skills.place_calls[1][1]
    assert skills.go_home_calls == 3  # 初回 + 投入1後 + 投入2後（重複なし）


def test_simple_robot_agent_marks_failed_candidate_and_switches():
    """把持失敗した候補に failed_item_ids が付いて次ターン VLM へ通知され、別候補で成功すること。"""
    box = BoxSpec(box_id="box", label="tabletop box", local_xy=(0.35, -0.15))
    frame = _make_synthetic_table_rgb([(0.22, 0.14, (220, 40, 40)), (0.30, 0.08, (220, 40, 40))], boxes=[box])
    skills = _FakeSkills(
        box_names=("box",),
        rgb_frames=[frame, frame, frame],
        pick_outcomes=[
            SkillStatus(ok=False, reason="grasp_timeout"),
            SkillStatus(ok=True, reason="picked", details={"object": "ball"}),
        ],
        forbid_sim_truth=True,
    )
    agent = SimpleRobotAgent(skills, mock_vlm=False, max_retries=2, box_specs=[box])  # type: ignore[arg-type]

    seen_failed_ids: list[list[int]] = []

    def _fake_som(annotated_pil, **kwargs):
        seen_failed_ids.append(list(kwargs["failed_item_ids"]))
        idx = len(seen_failed_ids)
        if idx == 1:
            return {"action": "pick_and_place", "item_id": 1, "box_id": "box", "reason": "1を試す"}
        if idx == 2:
            # 1 が失敗マークされているのを見て 2 に切り替え
            return {"action": "pick_and_place", "item_id": 2, "box_id": "box", "reason": "1は失敗したので2"}
        return {"action": "done", "item_id": None, "box_id": None, "reason": "完了"}

    with patch("isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_som_step", side_effect=_fake_som):
        res = agent.run_instruction("赤いボールを1個箱に入れて")

    assert res.status == "done"
    assert res.retries == 1
    assert seen_failed_ids[0] == []
    assert seen_failed_ids[1] == [1]  # 1回目失敗した候補1が次ターンで明示された
    assert seen_failed_ids[2] == []  # 投入成功後は失敗マークがクリアされた


def test_simple_robot_agent_reject_look_around_no_mock_fallback_and_continue():
    box = BoxSpec(box_id="box", label="tabletop box", local_xy=(0.35, -0.15))
    frame = _make_synthetic_table_rgb([(0.24, 0.10, (220, 40, 40))], boxes=[box])

    # 1. 意味不明指示は即 rejected（pick 0回）
    skills_rej = _FakeSkills(box_names=("box",), rgb_frames=[frame], forbid_sim_truth=True)
    agent_rej = SimpleRobotAgent(skills_rej, mock_vlm=False, box_specs=[box])  # type: ignore[arg-type]
    with patch(
        "isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_som_step",
        return_value={"action": "rejected", "item_id": None, "box_id": None, "reason": "意味不明な指示です"},
    ):
        r_rej = agent_rej.run_instruction("あああああ")
    assert r_rej.status == "rejected"
    assert len(skills_rej.pick_calls) == 0

    # 2. VLM 失敗時はモック自動切替せず max_consecutive_vlm_errors で vlm_error 終了
    skills_err = _FakeSkills(box_names=("box",), rgb_frames=[frame], forbid_sim_truth=True)
    agent_err = SimpleRobotAgent(skills_err, mock_vlm=False, max_consecutive_vlm_errors=2, box_specs=[box])  # type: ignore[arg-type]
    with patch("isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_som_step", side_effect=RuntimeError("offline")):
        r_err = agent_err.run_instruction("赤いボールを入れて")
    assert r_err.status == "vlm_error"
    assert r_err.turns == 2
    assert len(skills_err.pick_calls) == 0

    # 3. look_around 後は go_home を挟まず再観察して投入
    skills_look = _FakeSkills(box_names=("box",), rgb_frames=[frame, frame, frame], forbid_sim_truth=True)
    agent_look = SimpleRobotAgent(skills_look, mock_vlm=False, box_specs=[box])  # type: ignore[arg-type]
    with patch(
        "isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_som_step",
        side_effect=[
            {"action": "look_around", "item_id": None, "box_id": None, "reason": "アーム下を確認"},
            {"action": "pick_and_place", "item_id": 1, "box_id": "box", "reason": "発見"},
            {"action": "done", "item_id": None, "box_id": None, "reason": "完了"},
        ],
    ):
        r_look = agent_look.run_instruction("アームの下のボールを入れて")
    assert r_look.status == "done"
    assert skills_look.look_around_calls == 1
    assert skills_look.go_home_calls == 2  # 初回 + 投入後（look_around直後はスキップ）

    # 4. リトライ上限で on_limit_reached='continue' を選ぶと継続して成功（モック明示実行）
    skills_cont = _FakeSkills(
        box_names=("box",),
        pick_outcomes=[
            SkillStatus(ok=False, reason="grasp_timeout"),
            SkillStatus(ok=False, reason="grasp_timeout"),
            SkillStatus(ok=True, reason="picked", details={"object": "ball"}),
        ],
    )
    prompts: list[dict] = []
    agent_cont = ClosedLoopVLMPlanner(
        skills_cont,
        mock_vlm=True,
        max_retries=1,
        max_placements=1,
        on_limit_reached=lambda info: (prompts.append(info), "continue")[1],
    )  # type: ignore[arg-type]
    r_cont = agent_cont.run_instruction("箱に入れて")
    assert r_cont.status == "done"
    assert len(prompts) == 1 and prompts[0]["kind"] == "retry_limit"
    assert len(skills_cont.pick_calls) == 3


# ---------------------------------------------------------------------------
# 4. Pure LLM ツールエージェント＆レガシーパーサ・下位制御の回帰テスト
# ---------------------------------------------------------------------------


def test_pure_llm_tool_agent_and_schemas():
    base_names = {t["name"] for t in build_tool_schemas(enable_rl_tools=False)}
    rl_names = {t["name"] for t in build_tool_schemas(enable_rl_tools=True)}
    assert "rl_pick" not in base_names
    assert {"move_to_pixel", "move_eef", "set_gripper", "terminate"} <= base_names
    assert {"rl_pick", "place_in_box", "pick_and_place_rl"} <= rl_names

    parsed = parse_tool_call_response(
        '{"thought": "移動", "calls": [{"tool": "move_to_pixel", "args": {"u_norm": 500, "v_norm": 500, "z": 0.12}}]}'
    )
    assert parsed["calls"][0]["tool"] == "move_to_pixel"

    x, y = pixel_norm_to_local_xy(500.0, 500.0, 0.06, cam_pos=(0.28, 0.0, 0.65), focal_length=18.0, horizontal_aperture=20.955)
    assert math.isclose(x, 0.28, abs_tol=1e-6)
    assert math.isclose(y, 0.0, abs_tol=1e-6)

    # 連続 2 回非 JSON 応答で即 vlm_error 終了
    skills = _FakeSkills(box_names=("box",))
    agent = PureLLMToolAgent(skills, mock_vlm=False, max_turns=10, max_consecutive_errors=2)  # type: ignore[arg-type]
    with patch("isaaclab_tutorial.planning.pure_llm_agent.post_vlm_tool_turn", return_value={"text": "わかりません", "tool_calls": []}):
        res = agent.run_instruction("あああ")
    assert res.status == "vlm_error"
    assert res.turns == 2

    # モック実行で完了
    agent_mock = PureLLMToolAgent(skills, mock_vlm=True, max_turns=5)  # type: ignore[arg-type]
    res_mock = agent_mock.run_instruction("箱に入れて")
    assert res_mock.status == "done"


def test_legacy_plan_step_parser_and_pixel_projection_roundtrip():
    u, v = local_xy_to_pixel(0.24, 0.12, img_w=640, img_h=480)
    lx, ly = pixel_to_local_xy(u, v, img_w=640, img_h=480)
    assert math.isclose(lx, 0.24, abs_tol=1e-5)
    assert math.isclose(ly, 0.12, abs_tol=1e-5)

    res = parse_plan_step_response(
        '{"action": "pick_and_place", "target_box": "box_blue", "bbox_2d": [450, 450, 550, 550], "reason": "青箱へ"}',
        ["box_red", "box_blue", "box_yellow"],
        cam_pos=(0.28, 0.0, 0.65),
        focal_length=18.0,
        horizontal_aperture=20.955,
    )
    assert res["action"] == "pick_and_place"
    assert res["target_box"] == "box_blue"


def test_skills_release_at_table_and_phase0_approach_guard():
    from isaaclab_tutorial.planning.vlm_state_machine import update_vlm_transport_state

    # 1. release_at_table は降下中 keep_gripper_closed=True、降下後に開く
    skills = object.__new__(RobotSkills)
    skills.get_eef_pos = lambda: (0.25, 0.10, 0.16)  # type: ignore[method-assign]
    call_log: list[tuple] = []
    skills.move_eef = lambda x, y, z, **kw: (call_log.append(("move_eef", round(z, 3), kw.get("keep_gripper_closed"))), SkillStatus(ok=True, reason="moved", steps=10))[1]  # type: ignore[method-assign]
    skills.set_gripper = lambda open_gripper, **kw: (call_log.append(("set_gripper", open_gripper)), SkillStatus(ok=True, reason="gripper_set", steps=20))[1]  # type: ignore[method-assign]
    assert RobotSkills.release_at_table(skills, (0.24, 0.12)).ok is True
    assert call_log == [("move_eef", 0.095, True), ("set_gripper", True), ("move_eef", 0.16, False)]

    # 2. Phase 0 で接近誤差が大きい場合は timer >= 90 でも Phase 1 へ移らない & pick が approach_timeout を返す
    class _FakeScene(dict):
        env_origins = torch.zeros((1, 3))

    robot = SimpleNamespace(
        find_joints=lambda names, preserve_order=True: (list(range(len(names))), names),
        data=SimpleNamespace(joint_pos=SimpleNamespace(torch=torch.zeros((1, 6)))),
    )
    ball = SimpleNamespace(data=SimpleNamespace(root_pos_w=SimpleNamespace(torch=torch.tensor([[0.28, 0.08, 0.06]]))))
    box = SimpleNamespace(
        data=SimpleNamespace(root_pos_w=SimpleNamespace(torch=torch.tensor([[0.35, -0.15, 0.035]]))),
        cfg=SimpleNamespace(spawn=SimpleNamespace(shape="square", size=0.12, size_x=0.12, size_y=0.12, height=0.05)),
    )
    env = SimpleNamespace(num_envs=1, device="cpu", scene=_FakeScene({"robot": robot, "ball": ball, "box": box}), cfg=SimpleNamespace())
    env._so101_vlm_initialized = True
    env._so101_vlm_external_control = True
    env._so101_vlm_fk_table = (torch.zeros((1, 3)), torch.zeros((1, 4)), torch.zeros((1, 3)), torch.zeros((1, 4)))
    env._so101_vlm_phase = torch.zeros(1, dtype=torch.long)
    env._so101_vlm_phase_timer = torch.tensor([95], dtype=torch.long)
    env._so101_vlm_queried = torch.tensor([True])
    env._so101_vlm_ball_xy = torch.tensor([[0.28, 0.08]])
    env._so101_vlm_slot_offset = torch.zeros((1, 2))
    env._so101_vlm_saved_lift_xy = torch.zeros((1, 2))
    env._so101_vlm_saved_wrist_roll = torch.tensor([-0.8044])
    env._so101_vlm_target_q = torch.zeros((1, 5))
    env._so101_vlm_cmd_q = torch.zeros((1, 5))
    env._so101_vlm_arm_joint_ids = [0, 1, 2, 3, 4]
    env._so101_vlm_all_joint_ids = [0, 1, 2, 3, 4, 5]

    with (
        patch("isaaclab_tutorial.planning.vlm_state_machine.grasp_center_w", return_value=torch.tensor([[0.16, 0.08, 0.135]])),
        patch("isaaclab_tutorial.planning.vlm_state_machine.ball_is_holding", return_value=torch.tensor([False])),
        patch("isaaclab_tutorial.planning.vlm_state_machine.compute_pregrasp_z", return_value=torch.tensor([0.135])),
        patch("isaaclab_tutorial.planning.vlm_state_machine.compute_safe_lift_z", return_value=torch.tensor([0.16])),
        patch("isaaclab_tutorial.planning.vlm_state_machine.move_arm_approach_ball_joints", return_value=torch.zeros((1, 5))),
        patch("isaaclab_tutorial.planning.vlm_state_machine.ball_height", return_value=torch.tensor([0.06])),
        patch("isaaclab_tutorial.planning.vlm_state_machine.ball_lift_min_height", return_value=torch.tensor([0.08])),
    ):
        update_vlm_transport_state(env)
    assert int(env._so101_vlm_phase[0].item()) == 0

    skills_pick = object.__new__(RobotSkills)
    skills_pick.raw_env = env
    env._so101_vlm_phase[:] = 0
    skills_pick.find_nearest_tabletop_object = lambda xy, exclude_in_box=True: ("ball", 0.01)  # type: ignore[method-assign]
    skills_pick._step_once = lambda: True  # type: ignore[method-assign]
    with patch("isaaclab_tutorial.planning.skills.ensure_vlm_state"):
        st = RobotSkills.pick(skills_pick, (0.28, 0.08), approach_timeout=5, grasp_timeout=10, lift_timeout=10)
    assert st.ok is False and st.reason == "approach_timeout"
