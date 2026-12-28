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

    def release_at_table(self, drop_xy: tuple[float, float] | None = None) -> SkillStatus:
        if not hasattr(self, "release_calls"):
            self.release_calls = []
        self.release_calls.append(drop_xy)
        return SkillStatus(ok=True, reason="released_at_table", steps=10)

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
    # 1個目（青）投入後: 青は箱の左上スロットに入り、机上は赤のみ
    frame2 = _make_synthetic_table_rgb([(0.22, 0.14, (220, 40, 40)), (0.35 + 0.027, -0.15 + 0.027, (40, 80, 230))], boxes=[box])
    # 2個目（赤）投入後: 青・赤の 2 個が箱内へ
    frame3 = _make_synthetic_table_rgb(
        [(0.35 + 0.027, -0.15 + 0.027, (40, 80, 230)), (0.35 + 0.027, -0.15 - 0.027, (220, 40, 40))],
        boxes=[box],
    )

    skills = _FakeSkills(box_names=("box",), rgb_frames=[frame1, frame2, frame3], forbid_sim_truth=True)
    agent = SimpleRobotAgent(skills, mock_vlm=False, box_specs=[box], debug_image_path="", plan_once=False)  # type: ignore[arg-type]

    vlm_calls: list[dict] = []

    def _fake_som(annotated_pil, **kwargs):
        vlm_calls.append(kwargs)
        return {"action": "pick_and_place", "item_id": kwargs["valid_item_ids"][0], "box_id": "box", "reason": f"{len(vlm_calls)}個目"}

    with patch("isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_som_step", side_effect=_fake_som):
        res = agent.run_instruction("赤いボール1個と青いボール1個を箱に入れて")

    assert res.status == "done"
    assert res.completed_placements == 2
    assert res.placed_by_color == {"blue": 1, "red": 1}
    # 色別目標（赤1・青1）達成時点で VLM を呼ばずに完了 -> VLM 呼び出しは 2 回のみ
    assert len(vlm_calls) == 2
    # VLM には RGB で推定した候補の色一覧と色別進捗が渡される
    assert vlm_calls[0]["candidate_descriptions"] == ["[1]=blue", "[2]=red"]
    assert "STILL NEEDED={'red': 1}" in vlm_calls[1]["goal_progress_text"]
    assert len(skills.pick_calls) == 2
    assert len(skills.place_calls) == 2
    # 1回目と2回目で異なる空きスロットが選ばれていること（RGB画像ベース空きスロット）
    assert skills.place_calls[0][1] != skills.place_calls[1][1]
    # 初回観察 + 1個目投入後確認（2ターン目で再利用）+ 2個目投入後確認 = 計 3 回
    assert skills.look_around_calls == 3
    assert skills.go_home_calls == 1


def test_simple_robot_agent_marks_failed_candidate_and_switches():
    """把持失敗した候補に failed_item_ids が付いて次ターン VLM へ通知され、別候補で成功すること。"""
    box = BoxSpec(box_id="box", label="tabletop box", local_xy=(0.35, -0.15))
    frame_before = _make_synthetic_table_rgb([(0.22, 0.14, (220, 40, 40)), (0.30, 0.08, (220, 40, 40))], boxes=[box])
    frame_after = _make_synthetic_table_rgb(
        [(0.30, 0.08, (220, 40, 40)), (0.35 + 0.027, -0.15 + 0.027, (220, 40, 40))],
        boxes=[box],
    )
    skills = _FakeSkills(
        box_names=("box",),
        rgb_frames=[frame_before, frame_before, frame_after],
        pick_outcomes=[
            SkillStatus(ok=False, reason="grasp_timeout"),
            SkillStatus(ok=True, reason="picked", details={"object": "ball"}),
        ],
        forbid_sim_truth=True,
    )
    agent = SimpleRobotAgent(skills, mock_vlm=False, max_retries=2, box_specs=[box], debug_image_path="", plan_once=False)  # type: ignore[arg-type]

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
    assert len(seen_failed_ids) == 2  # 赤1個の目標達成で VLM を呼ばずに完了
    assert seen_failed_ids[0] == []
    assert seen_failed_ids[1] == [1]  # 1回目失敗した候補1が次ターンで明示された


def test_simple_robot_agent_reject_look_around_no_mock_fallback_and_continue():
    box = BoxSpec(box_id="box", label="tabletop box", local_xy=(0.35, -0.15))
    frame = _make_synthetic_table_rgb([(0.24, 0.10, (220, 40, 40))], boxes=[box])
    frame_placed = _make_synthetic_table_rgb([(0.35 + 0.027, -0.15 + 0.027, (220, 40, 40))], boxes=[box])

    # 1. 意味不明指示は即 rejected（pick 0回）
    skills_rej = _FakeSkills(box_names=("box",), rgb_frames=[frame], forbid_sim_truth=True)
    agent_rej = SimpleRobotAgent(skills_rej, mock_vlm=False, box_specs=[box], debug_image_path="")  # type: ignore[arg-type]
    with patch(
        "isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_som_step",
        return_value={"action": "rejected", "item_id": None, "box_id": None, "reason": "意味不明な指示です"},
    ):
        r_rej = agent_rej.run_instruction("あああああ")
    assert r_rej.status == "rejected"
    assert len(skills_rej.pick_calls) == 0

    # 2. VLM 失敗時はモック自動切替せず max_consecutive_vlm_errors で vlm_error 終了
    skills_err = _FakeSkills(box_names=("box",), rgb_frames=[frame], forbid_sim_truth=True)
    agent_err = SimpleRobotAgent(skills_err, mock_vlm=False, max_consecutive_vlm_errors=2, box_specs=[box], debug_image_path="")  # type: ignore[arg-type]
    with patch("isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_som_step", side_effect=RuntimeError("offline")):
        r_err = agent_err.run_instruction("赤いボールを入れて")
    assert r_err.status == "vlm_error"
    assert r_err.turns == 2
    assert len(skills_err.pick_calls) == 0

    # 3. 観察は常にアーム退避姿勢のため、VLM が look_around を返しても追加移動せず再判断 -> 投入 -> 箱内確認 -> 完了
    skills_look = _FakeSkills(box_names=("box",), rgb_frames=[frame, frame, frame_placed], forbid_sim_truth=True)
    agent_look = SimpleRobotAgent(skills_look, mock_vlm=False, box_specs=[box], debug_image_path="")  # type: ignore[arg-type]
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
    assert r_look.completed_placements == 1
    assert skills_look.look_around_calls == 2  # 初回観察 + 投入後の箱内確認観察（VLM の look_around では動かない）
    assert skills_look.go_home_calls == 1  # 終了時のみ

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


# ---------------------------------------------------------------------------
# 5. EC2 実機相当の不具合再現（色間違い・「アイテムが無い」早期終了）への対策
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("srgb", [False, True])
def test_detector_wood_desk_shadows_orange_arm_and_nine_close_balls(srgb):
    """木目机＋影の帯＋照明ムラ＋鏡面ハイライト＋オレンジのアームでも 9 個を別候補・正しい色で検出すること。

    旧実装（RGB ユークリッド距離 > 34）は影を前景とみなして 9 個が巨大な塊に融合し、
    面積上限で黙って捨てられていた（＝机上にあるのに「アイテムが無い」と判断される原因）。
    """
    from realistic_table_render import NINE_BALLS, render_realistic_table

    box = BoxSpec(box_id="box", label="tabletop box", local_xy=(0.35, -0.15))
    rgb = render_realistic_table(NINE_BALLS, srgb=srgb)
    cands = detect_tabletop_candidates(rgb, boxes=[box])
    assert len(cands) == 9
    for bx, by, cname in NINE_BALLS:
        near = [c for c in cands if math.hypot(c.local_xy[0] - bx, c.local_xy[1] - by) < 0.012]
        assert len(near) == 1, (bx, by, cname)
        assert near[0].color_name == cname
    assert sorted(c.color_name for c in cands) == sorted(["red"] * 3 + ["blue"] * 3 + ["yellow"] * 3)
    # 番号バッジは物体中心に描画される
    annotated = annotate_candidates_image(rgb, cands, boxes=[box])
    assert annotated.size == (640, 480)


def test_detector_splits_touching_same_color_but_not_elongated_part():
    from PIL import Image, ImageDraw

    # 1. 接触した同色ボール 2 個（中心間 5cm = 直径）を 2 候補に分割
    rgb = _make_synthetic_table_rgb([(0.28, 0.05, (220, 40, 40)), (0.28, 0.01, (220, 40, 40))])
    cands = detect_tabletop_candidates(rgb)
    assert len(cands) == 2
    assert all(c.color_name == "red" for c in cands)

    # 2. 木目机上の細長い銀色部品（5cm x 1.5cm）は 1 候補のまま
    img = Image.new("RGB", (640, 480), (150, 97, 54))
    draw = ImageDraw.Draw(img)
    u, v = local_xy_to_pixel(0.28, 0.05, img_w=640, img_h=480)
    draw.rectangle([(u - 23, v - 7), (u + 23, v + 7)], fill=(190, 192, 198))
    cands2 = detect_tabletop_candidates(torch.from_numpy(np.asarray(img)).unsqueeze(0))
    assert len(cands2) == 1
    assert cands2[0].color_name in ("silver", "white")


def test_parse_color_goal_counts_and_som_decision_color_fields():
    from isaaclab_tutorial.perception import parse_color_goal_counts

    assert parse_color_goal_counts("赤いボールを4つ箱へ入れて") == {"red": 4}
    assert parse_color_goal_counts("赤いボールを2個と青いボールを2個箱に入れて") == {"red": 2, "blue": 2}
    assert parse_color_goal_counts("赤と青を2個ずつ入れて") == {"red": 2, "blue": 2}
    assert parse_color_goal_counts("黄色いボールを三つ") == {"yellow": 3}
    assert parse_color_goal_counts("青いボールを赤い箱に1個入れて") == {"blue": 1}  # 箱の色は数えない
    assert parse_color_goal_counts("赤以外を4つ入れて") == {}  # 否定表現は VLM に任せる
    assert parse_color_goal_counts("あああ") == {}

    d = parse_som_decision(
        '{"action": "pick_and_place", "item_id": 2, "box_id": "box", "target_color": "赤", "goal_counts": {"赤": 2, "blue": "2"}}',
        valid_item_ids=[1, 2],
        available_box_ids=["box"],
    )
    assert d["target_color"] == "red"
    assert d["goal_counts"] == {"red": 2, "blue": 2}


def test_agent_color_guard_corrects_wrong_color_pick():
    """VLM が目標色と違う番号（黄）を選んでも、RGB 色ガードで同じ色（赤）の候補へ補正されること。"""
    box = BoxSpec(box_id="box", label="tabletop box", local_xy=(0.35, -0.15))
    frame_before = _make_synthetic_table_rgb([(0.28, 0.10, (235, 210, 35)), (0.28, 0.02, (220, 40, 40))], boxes=[box])
    frame_after = _make_synthetic_table_rgb(
        [(0.28, 0.10, (235, 210, 35)), (0.35 + 0.027, -0.15 + 0.027, (220, 40, 40))],
        boxes=[box],
    )
    skills = _FakeSkills(box_names=("box",), rgb_frames=[frame_before, frame_after], forbid_sim_truth=True)
    agent = SimpleRobotAgent(skills, mock_vlm=False, box_specs=[box], debug_image_path="")  # type: ignore[arg-type]
    with patch(
        "isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_som_step",
        return_value={"action": "pick_and_place", "item_id": 1, "box_id": "box", "target_color": "red", "reason": "赤"},
    ):
        res = agent.run_instruction("赤いボールを1個箱に入れて")
    assert res.status == "done"
    assert res.placed_by_color == {"red": 1}
    assert len(skills.pick_calls) == 1
    picked_xy = skills.pick_calls[0][0]
    assert math.hypot(picked_xy[0] - 0.28, picked_xy[1] - 0.02) < 0.012  # 黄(0.28,0.10)ではなく赤を把持


class _DynamicTableSkills(_FakeSkills):
    """把持・投入に応じて机上のボールが実際に減っていく合成カメラ付きスタブ（Sim 真値 API は禁止）。"""

    def __init__(self, balls, box: BoxSpec) -> None:
        super().__init__(box_names=(box.box_id,), forbid_sim_truth=True)
        self.balls = list(balls)
        self.box = box
        self.in_box: list[tuple[float, float, tuple[int, int, int]]] = []
        self._held = None

    def observe(self) -> torch.Tensor:
        self.observe_calls += 1
        return _make_synthetic_table_rgb(self.balls + self.in_box, boxes=[self.box])

    def pick(self, target_xy, *, simulate_drop_once: bool = False) -> SkillStatus:
        self.pick_calls.append((target_xy, simulate_drop_once))
        nearest = min(self.balls, key=lambda b: math.hypot(b[0] - target_xy[0], b[1] - target_xy[1]))
        if math.hypot(nearest[0] - target_xy[0], nearest[1] - target_xy[1]) > 0.03:
            return SkillStatus(ok=False, reason="no_object_near_target")
        self.balls.remove(nearest)
        self._held = nearest
        return SkillStatus(ok=True, reason="picked")

    def place(self, box_color_or_name: str, slot_offset) -> SkillStatus:
        self.place_calls.append((box_color_or_name, slot_offset))
        bx, by = self.box.local_xy
        self.in_box.append((bx + slot_offset[0], by + slot_offset[1], self._held[2]))
        self._held = None
        return SkillStatus(ok=True, reason="placed")


def test_agent_blocks_premature_finish_while_matching_balls_remain():
    """1 個入れた後に VLM が「アイテムが無い」と終了しようとしても、机上に該当色が見えていれば終了させず完遂すること。"""
    box = BoxSpec(box_id="box", label="tabletop box", local_xy=(0.35, -0.15))
    red, blue, yellow = (220, 40, 40), (40, 80, 230), (235, 210, 35)
    balls = [
        (0.21, 0.15, red), (0.21, 0.07, blue), (0.21, -0.01, yellow),
        (0.28, 0.15, blue), (0.28, 0.07, yellow), (0.28, -0.01, red),
        (0.35, 0.15, yellow), (0.35, 0.07, red), (0.35, -0.01, blue),
    ]
    skills = _DynamicTableSkills(balls, box)
    agent = SimpleRobotAgent(skills, mock_vlm=False, box_specs=[box], debug_image_path="", max_turns=20, plan_once=False)  # type: ignore[arg-type]

    calls: list[dict] = []

    def _fake_som(annotated_pil, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            first_red = next(d for d in kwargs["candidate_descriptions"] if d.endswith("=red"))
            return {"action": "pick_and_place", "item_id": int(first_red[1:first_red.index("]")]), "box_id": "box",
                    "target_color": "red", "reason": "赤"}
        return {"action": "rejected", "item_id": None, "box_id": None, "reason": "指示されたアイテムが見つかりません"}

    with patch("isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_som_step", side_effect=_fake_som):
        res = agent.run_instruction("赤いボールを2個と青いボールを2個箱に入れて")

    assert res.status == "done"
    assert res.completed_placements == 4
    assert res.placed_by_color == {"red": 2, "blue": 2}
    assert sorted(b[2] for b in skills.in_box) == sorted([red, red, blue, blue])
    # 早期終了の差し戻しフィードバックが VLM に渡されていること
    assert any("Goal NOT met yet" in str(c.get("turn_feedback")) for c in calls)


# ---------------------------------------------------------------------------
# 6. 投入前後箱内確認・案 A 空きスロット再確認＆任意ユーザ介入・終了後 3 秒描画
# ---------------------------------------------------------------------------


def test_box_inspection_counts_and_full_box_confidence():
    """純 RGB 箱内カウント（0→1→3→4個）と 4/4 満杯時の信頼度（looks_full=True）を検証する。"""
    from isaaclab_tutorial.perception import assess_empty_slot_confidence, count_objects_in_box_from_image

    box = BoxSpec(box_id="box", label="tabletop box", local_xy=(0.35, -0.15), shape="square", size_x=0.12, size_y=0.12)
    bx, by = box.local_xy
    red, blue, yellow = (220, 40, 40), (40, 80, 230), (235, 210, 35)

    # 0個（空箱）
    rgb0 = _make_synthetic_table_rgb([], boxes=[box])
    b0 = count_objects_in_box_from_image(rgb0, box)
    assert b0.total_count == 0
    _, _, occ0 = find_empty_slot_from_image(rgb0, box)
    assert assess_empty_slot_confidence(occ0)["confident"] is True

    # 3個（BR だけ空き -> confident=True）
    rgb3 = _make_synthetic_table_rgb(
        [(bx + 0.027, by + 0.027, red), (bx + 0.027, by - 0.027, blue), (bx - 0.027, by + 0.027, yellow)],
        boxes=[box],
    )
    b3 = count_objects_in_box_from_image(rgb3, box)
    assert b3.total_count == 3
    assert b3.counts_by_color == {"red": 1, "blue": 1, "yellow": 1}
    best3, _, occ3 = find_empty_slot_from_image(rgb3, box)
    assert best3 == "bottom_right"
    assert assess_empty_slot_confidence(occ3)["confident"] is True

    # 4個（4/4 満杯 -> 壁色基準により全スロット高占有、looks_full=True & confident=False）
    rgb4 = _make_synthetic_table_rgb(
        [
            (bx + 0.027, by + 0.027, red),
            (bx + 0.027, by - 0.027, blue),
            (bx - 0.027, by + 0.027, yellow),
            (bx - 0.027, by - 0.027, red),
        ],
        boxes=[box],
    )
    b4 = count_objects_in_box_from_image(rgb4, box)
    assert b4.total_count == 4
    assert b4.counts_by_color["red"] == 2
    _, _, occ4 = find_empty_slot_from_image(rgb4, box)
    c4 = assess_empty_slot_confidence(occ4)
    assert c4["confident"] is False
    assert c4["looks_full"] is True


def test_agent_before_after_box_verify_does_not_increment_when_bounced_out():
    """place() が ok でも箱内の個数が増えなければ（弾き出し等）進捗加算せずリトライし、実際に増えた回だけ加算すること。"""
    box = BoxSpec(box_id="box", label="tabletop box", local_xy=(0.35, -0.15))
    frame_empty = _make_synthetic_table_rgb([(0.24, 0.10, (220, 40, 40))], boxes=[box])
    frame_in_box = _make_synthetic_table_rgb([(0.35 + 0.027, -0.15 + 0.027, (220, 40, 40))], boxes=[box])

    # 1回目投入後も箱が空（弾かれた） -> 進捗 0 のままリトライ -> 2回目投入後に箱内へ（0->1） -> 完了
    skills = _FakeSkills(
        box_names=("box",),
        rgb_frames=[frame_empty, frame_empty, frame_in_box],
        forbid_sim_truth=True,
    )
    agent = SimpleRobotAgent(skills, mock_vlm=False, max_retries=2, box_specs=[box], debug_image_path="", plan_once=False)  # type: ignore[arg-type]

    feedbacks: list[str | None] = []

    def _fake_som(annotated_pil, **kwargs):
        feedbacks.append(kwargs.get("turn_feedback"))
        return {"action": "pick_and_place", "item_id": 1, "box_id": "box", "target_color": "red", "reason": "赤"}

    with patch("isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_som_step", side_effect=_fake_som):
        res = agent.run_instruction("赤いボールを1個箱に入れて")

    assert res.status == "done"
    assert res.completed_placements == 1
    assert res.retries == 1
    assert res.placed_by_color == {"red": 1}
    assert len(skills.place_calls) == 2
    assert any(fb and "did NOT confirm an increase" in fb for fb in feedbacks)


def test_parse_empty_slot_recheck_response_variants():
    from isaaclab_tutorial.perception import parse_empty_slot_recheck_response

    r1 = parse_empty_slot_recheck_response('{"empty_slot": "BR", "confidence": "high", "reason": "右下空き"}')
    assert r1["slot"] == "bottom_right" and r1["confidence"] == "high"

    r2 = parse_empty_slot_recheck_response('{"empty_slot": "none", "confidence": "high", "reason": "満杯"}')
    assert r2["slot"] == "none"

    r3 = parse_empty_slot_recheck_response('{"empty_slot": "uncertain", "confidence": "low", "reason": "影で見えない"}')
    assert r3["slot"] == "uncertain" and r3["confidence"] == "low"

    r4 = parse_empty_slot_recheck_response('{"empty_slot": "3", "confidence": "high"}', box_shape="rectangle")
    assert r4["slot"] == "3"

    r5 = parse_empty_slot_recheck_response("よく分かりません")
    assert r5["slot"] == "uncertain" and r5["confidence"] == "low"


def test_agent_plan_a_slot_recheck_and_user_intervention():
    """案 A: 明確空き時は VLM 再確認なし / 曖昧時は VLM 再確認 / 判断不能時は任意ユーザ介入で指定スロットまたは返却。"""
    box = BoxSpec(box_id="box", label="tabletop box", local_xy=(0.35, -0.15))
    bx, by = box.local_xy
    red, blue, yellow = (220, 40, 40), (40, 80, 230), (235, 210, 35)

    # ケース 1: 空箱（明確に空）では VLM 再確認を一切呼ばない
    frame_clear = _make_synthetic_table_rgb([(0.24, 0.10, red)], boxes=[box])
    frame_clear_after = _make_synthetic_table_rgb([(bx + 0.027, by + 0.027, red)], boxes=[box])
    skills1 = _FakeSkills(box_names=("box",), rgb_frames=[frame_clear, frame_clear_after], forbid_sim_truth=True)
    agent1 = SimpleRobotAgent(skills1, mock_vlm=False, box_specs=[box], debug_image_path="")  # type: ignore[arg-type]
    with (
        patch(
            "isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_som_step",
            return_value={"action": "pick_and_place", "item_id": 1, "box_id": "box", "target_color": "red", "reason": "赤"},
        ),
        patch("isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_recheck_empty_slot") as mock_recheck1,
    ):
        res1 = agent1.run_instruction("赤いボールを1個箱に入れて")
    assert res1.status == "done"
    assert mock_recheck1.call_count == 0

    # ケース 2: RGB 占有率が曖昧（全スロット 0.20 前後）なときは VLM 再確認を呼び、高信頼の VLM 回答を採用
    frame_amb = _make_synthetic_table_rgb([(0.24, 0.10, red)], boxes=[box])
    frame_amb_after = _make_synthetic_table_rgb([(bx - 0.027, by - 0.027, red)], boxes=[box])
    skills2 = _FakeSkills(box_names=("box",), rgb_frames=[frame_amb, frame_amb_after], forbid_sim_truth=True)
    agent2 = SimpleRobotAgent(skills2, mock_vlm=False, box_specs=[box], debug_image_path="")  # type: ignore[arg-type]
    amb_occ = {"top_left": 0.20, "top_right": 0.22, "bottom_left": 0.21, "bottom_right": 0.19}
    with (
        patch(
            "isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_som_step",
            return_value={"action": "pick_and_place", "item_id": 1, "box_id": "box", "target_color": "red", "reason": "赤"},
        ),
        patch(
            "isaaclab_tutorial.planning.closed_loop_planner.find_empty_slot_from_image",
            return_value=("bottom_right", (-0.027, -0.027), amb_occ),
        ),
        patch(
            "isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_recheck_empty_slot",
            return_value={"slot": "bottom_left", "confidence": "high", "reason": "左下が空いている"},
        ) as mock_recheck2,
    ):
        res2 = agent2.run_instruction("赤いボールを1個箱に入れて")
    assert res2.status == "done"
    assert mock_recheck2.call_count == 1
    assert skills2.place_calls[0][1] == (-0.027, 0.027)  # bottom_left が採用された

    # ケース 3: 満杯疑い＋VLM も uncertain -> 任意ユーザ介入（release 選択で机上へ安全返却＆reprompt）
    frame_full = _make_synthetic_table_rgb(
        [
            (0.24, 0.10, red),
            (bx + 0.027, by + 0.027, red),
            (bx + 0.027, by - 0.027, blue),
            (bx - 0.027, by + 0.027, yellow),
            (bx - 0.027, by - 0.027, blue),
        ],
        boxes=[box],
    )
    skills3 = _FakeSkills(box_names=("box",), rgb_frames=[frame_full], forbid_sim_truth=True)
    interventions: list[dict] = []
    agent3 = SimpleRobotAgent(
        skills3,
        mock_vlm=False,
        box_specs=[box],
        debug_image_path="",
        on_slot_uncertain=lambda info: (interventions.append(info), {"action": "release"})[1],
    )  # type: ignore[arg-type]
    with (
        patch(
            "isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_som_step",
            return_value={"action": "pick_and_place", "item_id": 1, "box_id": "box", "target_color": "red", "reason": "赤"},
        ),
        patch(
            "isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_recheck_empty_slot",
            return_value={"slot": "uncertain", "confidence": "low", "reason": "満杯に見える"},
        ),
    ):
        res3 = agent3.run_instruction("赤いボールを1個箱に入れて")
    assert res3.status == "reprompt"
    assert len(interventions) == 1
    assert len(skills3.place_calls) == 0
    assert len(getattr(skills3, "release_calls", [])) == 1


def test_post_finish_hold_and_render_3s():
    """終了後 3 秒描画の RobotSkills.hold_and_render がホーム姿勢維持のままステップ＋描画を回すこと。"""
    render_calls = 0
    step_calls = 0

    class _FakeSim:
        def render(self):
            nonlocal render_calls
            render_calls += 1

    env = SimpleNamespace(sim=_FakeSim(), _so101_vlm_phase=torch.tensor([6], dtype=torch.long))
    skills = object.__new__(RobotSkills)
    skills.raw_env = env

    def _step():
        nonlocal step_calls
        step_calls += 1
        return True

    skills._step_once = _step  # type: ignore[method-assign]
    with patch("isaaclab_tutorial.planning.skills.ensure_vlm_state"):
        st = RobotSkills.hold_and_render(skills, duration_s=0.1, control_hz=30.0)
    assert st.ok is True
    assert int(env._so101_vlm_phase[0].item()) == -1  # ホーム姿勢を維持
    assert step_calls == 3
    assert render_calls == 3


# ---------------------------------------------------------------------------
# 7. 工業部品キッティング（ナット・ボルト・ペグ）トレー検出・カテゴリガード・グレー箱確認
# ---------------------------------------------------------------------------


def _make_parts_kitting_rgb(
    *,
    box: BoxSpec,
    trays: list,
    tray_parts: dict[str, list[tuple[float, float]]],
    in_box_parts: list[tuple[float, float]] = (),
    cam_pos: tuple[float, float, float] = (0.31, 0.0, 0.78),
    focal_length: float = 18.0,
    horizontal_aperture: float = 20.955,
    width: int = 640,
    height: int = 480,
) -> torch.Tensor:
    """parts_kitting.yaml 相当の合成俯瞰画像（木目机＋青/赤/黄トレー＋銀色部品山積み＋グレー箱）。"""
    from PIL import Image, ImageDraw

    # 木目机
    img = Image.new("RGB", (width, height), (145, 95, 55))
    draw = ImageDraw.Draw(img)
    px_per_m = width / ((cam_pos[2] - 0.06) * (horizontal_aperture / focal_length))

    tray_rgb = {
        "blue": ((45, 110, 225), (30, 80, 185)),
        "red": ((230, 45, 35), (185, 30, 22)),
        "yellow": ((245, 205, 25), (200, 165, 18)),
    }
    for tr in trays:
        tu, tv = local_xy_to_pixel(tr.local_xy[0], tr.local_xy[1], img_w=width, img_h=height, cam_pos=cam_pos)
        hw = 0.5 * tr.size_y * px_per_m
        hh = 0.5 * tr.size_x * px_per_m
        wall_c, floor_c = tray_rgb.get(tr.color, ((120, 120, 120), (95, 95, 95)))
        draw.rectangle([(tu - hw, tv - hh), (tu + hw, tv + hh)], fill=floor_c, outline=wall_c, width=4)
        for px, py in tray_parts.get(tr.tray_id, ()):
            u, v = local_xy_to_pixel(px, py, img_w=width, img_h=height, cam_pos=cam_pos)
            draw.ellipse([(u - 10, v - 10), (u + 10, v + 10)], fill=(195, 198, 205))

    # 投入先グレー箱
    bu, bv = local_xy_to_pixel(box.local_xy[0], box.local_xy[1], img_w=width, img_h=height, cam_pos=cam_pos)
    bhw = 0.5 * box.size_y * px_per_m
    bhh = 0.5 * box.size_x * px_per_m
    draw.rectangle([(bu - bhw, bv - bhh), (bu + bhw, bv + bhh)], fill=(118, 118, 124), outline=(105, 105, 110), width=4)
    for px, py in in_box_parts:
        u, v = local_xy_to_pixel(px, py, img_w=width, img_h=height, cam_pos=cam_pos)
        draw.ellipse([(u - 9, v - 9), (u + 9, v + 9)], fill=(198, 200, 208))

    return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).unsqueeze(0)


def test_parts_kitting_tray_detection_and_labels():
    """青/赤/黄トレーが偽候補にならず、各トレー内の銀色部品へ bolt/nut/peg が正しく付与されること。"""
    from isaaclab_tutorial.perception import TraySpec, describe_candidates

    cam_pos = (0.31, 0.0, 0.78)
    box = BoxSpec("box", "tabletop box", (0.25, 0.00), size_x=0.11, size_y=0.11, height=0.045)
    trays = [
        TraySpec("tray_bolt", "bolt", "ボルト", (0.31, 0.20), size_x=0.18, size_y=0.18, height=0.025, color="blue"),
        TraySpec("tray_nut", "nut", "ナット", (0.40, 0.00), size_x=0.18, size_y=0.18, height=0.025, color="red"),
        TraySpec("tray_peg", "peg", "ペグ", (0.31, -0.20), size_x=0.18, size_y=0.18, height=0.025, color="yellow"),
    ]
    tray_parts = {
        "tray_bolt": [(0.31, 0.20), (0.34, 0.23)],
        "tray_nut": [(0.40, 0.00), (0.43, -0.02)],
        "tray_peg": [(0.31, -0.20), (0.28, -0.22)],
    }
    rgb = _make_parts_kitting_rgb(box=box, trays=trays, tray_parts=tray_parts, cam_pos=cam_pos)
    cands = detect_tabletop_candidates(rgb, boxes=[box], trays=trays, cam_pos=cam_pos)

    cats = {c.effective_category for c in cands}
    assert cats == {"bolt", "nut", "peg"}
    # トレーの青・赤・黄が色偽候補として混入していないこと
    assert all(c.tray_id in ("tray_bolt", "tray_nut", "tray_peg") for c in cands)
    desc = describe_candidates(cands)
    assert any("=bolt (in tray_bolt)" in d for d in desc)
    assert any("=nut (in tray_nut)" in d for d in desc)
    assert any("=peg (in tray_peg)" in d for d in desc)

    annotated = annotate_candidates_image(rgb, cands, boxes=[box], trays=trays, cam_pos=cam_pos)
    assert annotated.size == (640, 480)


def test_parse_goal_counts_industrial_parts_and_tray_colors():
    """部品名＋本数・トレー色修飾語除外の決定論パースを確認する。"""
    from isaaclab_tutorial.perception import parse_goal_counts

    avail = ("bolt", "nut", "peg")
    assert parse_goal_counts("ナットを2個、ボルトを1本、ペグを2個入れて", available_categories=avail) == {
        "nut": 2,
        "bolt": 1,
        "peg": 2,
    }
    # トレー色（「赤トレー」「青トレー」）は目標カテゴリに混入しないこと
    assert parse_goal_counts("赤トレーのナットを2個と青トレーのボルトを1個入れて", available_categories=avail) == {
        "nut": 2,
        "bolt": 1,
    }
    assert parse_goal_counts("ナットとボルトを2個ずつ入れて", available_categories=avail) == {"nut": 2, "bolt": 2}
    assert parse_goal_counts("put 2 nuts and 1 bolt", available_categories=avail) == {"nut": 2, "bolt": 1}


def test_agent_parts_kitting_category_guard_and_gray_box_verify():
    """VLM がナット指示でボルトやペグを誤選択・早期終了しても、カテゴリガード＋グレー箱確認で正しく完遂すること。"""
    from isaaclab_tutorial.perception import TraySpec

    cam_pos = (0.31, 0.0, 0.78)
    box = BoxSpec("box", "tabletop box", (0.25, 0.00), size_x=0.11, size_y=0.11, height=0.045)
    trays = [
        TraySpec("tray_bolt", "bolt", "ボルト", (0.31, 0.20), size_x=0.18, size_y=0.18, height=0.025, color="blue"),
        TraySpec("tray_nut", "nut", "ナット", (0.40, 0.00), size_x=0.18, size_y=0.18, height=0.025, color="red"),
        TraySpec("tray_peg", "peg", "ペグ", (0.31, -0.20), size_x=0.18, size_y=0.18, height=0.025, color="yellow"),
    ]

    class _KittingSkills(_FakeSkills):
        def __init__(self) -> None:
            super().__init__(box_names=("box",), forbid_sim_truth=True)
            self.raw_env.scene.sensors = {
                "overhead_camera": SimpleNamespace(
                    cfg=SimpleNamespace(
                        offset=SimpleNamespace(pos=cam_pos),
                        spawn=SimpleNamespace(focal_length=18.0, horizontal_aperture=20.955),
                    )
                )
            }
            self.tray_parts = {
                "tray_bolt": [(0.31, 0.20), (0.34, 0.23)],
                "tray_nut": [(0.40, 0.00), (0.43, -0.02), (0.37, 0.02)],
                "tray_peg": [(0.31, -0.20), (0.28, -0.22)],
            }
            self.in_box_parts: list[tuple[float, float]] = []
            self.picked_trays: list[str] = []

        def observe(self) -> torch.Tensor:
            self.observe_calls += 1
            return _make_parts_kitting_rgb(
                box=box,
                trays=trays,
                tray_parts=self.tray_parts,
                in_box_parts=self.in_box_parts,
                cam_pos=cam_pos,
            )

        def pick(self, target_xy, *, simulate_drop_once: bool = False) -> SkillStatus:
            self.pick_calls.append((target_xy, simulate_drop_once))
            # どのトレーから掴んだかを幾何距離で記録
            nearest_tr = min(trays, key=lambda t: math.hypot(t.local_xy[0] - target_xy[0], t.local_xy[1] - target_xy[1]))
            self.picked_trays.append(nearest_tr.part_type)
            return SkillStatus(ok=True, reason="picked")

        def place(self, box_color_or_name: str, slot_offset) -> SkillStatus:
            self.place_calls.append((box_color_or_name, slot_offset))
            self.in_box_parts.append((box.local_xy[0] + slot_offset[0], box.local_xy[1] + slot_offset[1]))
            return SkillStatus(ok=True, reason="placed")

    skills = _KittingSkills()
    agent = SimpleRobotAgent(
        skills,
        mock_vlm=False,
        box_specs=[box],
        tray_specs=trays,
        debug_image_path="",
        max_turns=15,
    )  # type: ignore[arg-type]

    turn_idx = 0

    def _buggy_vlm(annotated_pil, **kwargs):
        nonlocal turn_idx
        turn_idx += 1
        descs = kwargs["candidate_descriptions"]
        peg_id = int(next(d for d in descs if "=peg" in d).split("]")[0][1:])
        bolt_id = int(next(d for d in descs if "=bolt" in d).split("]")[0][1:])
        # 1ターン目: ナット指示なのにペグを誤指定 -> カテゴリガードがナットへ補正すること
        if turn_idx == 1:
            return {"action": "pick_and_place", "item_id": peg_id, "box_id": "box", "target_color": "nut", "reason": "誤選択"}
        # 2ターン目: まだナットとボルトが必要なのに早期終了しようとする -> 差し戻し
        if turn_idx == 2:
            return {"action": "done", "item_id": None, "box_id": None, "reason": "完了"}
        # 3ターン目: ナットのつもりでボルトを選ぶ（残りに bolt もあるが target_color=nut なのでナットへ補正）
        if turn_idx == 3:
            return {"action": "pick_and_place", "item_id": bolt_id, "box_id": "box", "target_color": "nut", "reason": "誤選択2"}
        # 4ターン目: ボルトの番にペグを誤指定 -> ボルトへ補正
        return {"action": "pick_and_place", "item_id": peg_id, "box_id": "box", "target_color": "bolt", "reason": "誤選択3"}

    with patch("isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_som_step", side_effect=_buggy_vlm):
        res = agent.run_instruction("ナットを2個とボルトを1本箱に入れて")

    assert res.status == "done"
    assert res.completed_placements == 3
    assert res.placed_by_color == {"nut": 2, "bolt": 1}
    assert sorted(skills.picked_trays) == ["bolt", "nut", "nut"]
    assert "peg" not in skills.picked_trays


def test_agent_limit_choice_reset_returns_reset_status():
    """リトライ上限到達時にユーザが 'reset' を選んだ場合、自動終了(failed)せず status='reset' を返すこと。"""
    box = BoxSpec(box_id="box", label="tabletop box", local_xy=(0.35, -0.15))
    frame = _make_synthetic_table_rgb([(0.24, 0.10, (220, 40, 40))], boxes=[box])
    skills = _FakeSkills(
        box_names=("box",),
        rgb_frames=[frame, frame],
        pick_outcomes=[
            SkillStatus(ok=False, reason="grasp_timeout"),
            SkillStatus(ok=False, reason="grasp_timeout"),
        ],
        forbid_sim_truth=True,
    )
    agent = SimpleRobotAgent(
        skills,
        mock_vlm=False,
        max_retries=1,
        box_specs=[box],
        debug_image_path="",
        on_limit_reached=lambda _info: "reset",
    )  # type: ignore[arg-type]
    with patch(
        "isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_som_step",
        return_value={"action": "pick_and_place", "item_id": 1, "box_id": "box", "target_color": "red", "reason": "赤"},
    ):
        res = agent.run_instruction("赤いボールを1個箱に入れて")
    assert res.status == "reset"
    assert res.retries == 2


# ---------------------------------------------------------------------------
# 8. 案 2 (YOLO-World 検出) + 案 3 (初回 VLM プランニング＆前後箱差分) + ペグ横倒しスポーン
# ---------------------------------------------------------------------------


def test_yolo_world_detector_tabletop_trays_and_depth_unprojection():
    """YoloWorldDetector が机上ボール・トレー拡大部品・将来の深度マップ逆投影を正しく処理すること。"""
    from isaaclab_tutorial.perception import (
        RgbTabletopDetector,
        TraySpec,
        YoloWorldDetector,
        create_object_detector,
        unproject_pixel_to_local_xy,
    )

    # 1. ファクトリ切替（rgb / yolo / 不正名）
    assert isinstance(create_object_detector("rgb"), RgbTabletopDetector)
    assert isinstance(create_object_detector("yolo"), YoloWorldDetector)
    with pytest.raises(ValueError):
        create_object_detector("unknown_backend")

    # 2. 机上ボール検出（bbox 中央 RGB で色分類・箱内検出と過大 bbox は除外）
    box = BoxSpec("box", "tabletop box", (0.35, -0.15))
    rgb = _make_synthetic_table_rgb([(0.24, 0.12, (220, 40, 40)), (0.30, 0.04, (40, 80, 230))], boxes=[box])
    u1, v1 = local_xy_to_pixel(0.24, 0.12, img_w=640, img_h=480)
    u2, v2 = local_xy_to_pixel(0.30, 0.04, img_w=640, img_h=480)
    ub, vb = local_xy_to_pixel(0.35, -0.15, img_w=640, img_h=480)

    class _FakeBoxes:
        def __init__(self, xyxy, conf, cls) -> None:
            self.xyxy = xyxy
            self.conf = conf
            self.cls = cls

        def __len__(self) -> int:
            return len(self.xyxy)

    class _FakeYoloModel:
        def __init__(self, dets):
            self._dets = dets
            self.classes: list[str] = []

        def set_classes(self, cls_list):
            self.classes = list(cls_list)

        def predict(self, pil_img, **kwargs):
            xyxy = np.asarray([[d[0], d[1], d[2], d[3]] for d in self._dets], dtype=np.float32)
            confs = np.asarray([d[4] for d in self._dets], dtype=np.float32)
            clss = np.asarray([d[5] for d in self._dets], dtype=np.float32)
            names = {i: c for i, c in enumerate(self.classes)}
            return [SimpleNamespace(boxes=_FakeBoxes(xyxy, confs, clss), names=names)]

    fake_table_model = _FakeYoloModel(
        [
            (u1 - 18, v1 - 18, u1 + 18, v1 + 18, 0.92, 0),  # 赤ボール
            (u2 - 18, v2 - 18, u2 + 18, v2 + 18, 0.88, 0),  # 青ボール
            (ub - 18, vb - 18, ub + 18, vb + 18, 0.95, 0),  # 箱内 -> 除外されること
            (10, 10, 400, 400, 0.99, 0),  # 過大 bbox -> 除外されること
        ]
    )
    det_table = YoloWorldDetector(model=fake_table_model, fallback_to_rgb=False)
    cands = det_table.detect(rgb, boxes=[box], failed_xy=[(0.30, 0.04)])
    assert len(cands) == 2
    assert {c.effective_category for c in cands} == {"red", "blue"}
    assert all(c.source == "yolo_world" for c in cands)
    assert any(c.effective_category == "blue" and c.recently_failed for c in cands)

    # 3. トレー内拡大推論（peg トレー中央に検出 -> category='peg', tray_id='tray_peg'）
    cam_pos = (0.31, 0.0, 0.78)
    tray_peg = TraySpec("tray_peg", "peg", "ペグ", (0.31, -0.20), size_x=0.18, size_y=0.18, height=0.025, color="yellow")
    rgb_kit = _make_parts_kitting_rgb(
        box=BoxSpec("box", "box", (0.25, 0.0), size_x=0.11, size_y=0.11, height=0.045),
        trays=[tray_peg],
        tray_parts={"tray_peg": [(0.31, -0.20)]},
        cam_pos=cam_pos,
    )

    class _FakeTrayYolo:
        def set_classes(self, cls_list):
            self.classes = list(cls_list)

        def predict(self, pil_img, **kwargs):
            w, h = pil_img.size
            cx, cy = w * 0.5, h * 0.5
            xyxy = np.asarray([[cx - 24, cy - 12, cx + 24, cy + 12]], dtype=np.float32)
            boxes_obj = _FakeBoxes(
                xyxy=xyxy,
                conf=np.asarray([0.85], dtype=np.float32),
                cls=np.asarray([0], dtype=np.float32),
            )
            return [SimpleNamespace(boxes=boxes_obj, names={0: "metal pin"})]

    det_tray = YoloWorldDetector(model=_FakeTrayYolo(), fallback_to_rgb=False)
    peg_cands = det_tray.detect(rgb_kit, trays=[tray_peg], cam_pos=cam_pos)
    assert len(peg_cands) == 1
    assert peg_cands[0].effective_category == "peg"
    assert peg_cands[0].tray_id == "tray_peg"
    assert peg_cands[0].source == "yolo_world"
    assert math.hypot(peg_cands[0].local_xy[0] - 0.31, peg_cands[0].local_xy[1] - (-0.20)) < 0.015

    # 4. 将来の案 1（深度マップ）フック: z=0.12m の山積み物体でも視差ゼロで正確に逆投影できること
    true_x, true_y, true_z = 0.31, -0.20, 0.12
    u_tall, v_tall = local_xy_to_pixel(true_x, true_y, img_w=640, img_h=480, object_z=true_z, cam_pos=cam_pos)
    depth_map = np.full((480, 640), cam_pos[2] - true_z, dtype=np.float32)
    est_x, est_y = unproject_pixel_to_local_xy(
        u_tall, v_tall, img_w=640, img_h=480, object_z=0.06, cam_pos=cam_pos, depth_map=depth_map
    )
    assert math.isclose(est_x, true_x, abs_tol=1e-4)
    assert math.isclose(est_y, true_y, abs_tol=1e-4)


def test_box_before_after_diff_cancels_gray_box_shadows_and_detects_silver_peg():
    """グレー箱に濃い壁影があっても、前後画像差分は空箱同士で False・銀ペグ追加で True を返すこと。"""
    from PIL import Image, ImageDraw
    from isaaclab_tutorial.perception import compare_box_before_after

    cam_pos = (0.31, 0.0, 0.78)
    box = BoxSpec("box", "tabletop box", (0.25, 0.0), size_x=0.11, size_y=0.11, height=0.045)

    def _render_shadowed_gray_box(with_peg: bool) -> torch.Tensor:
        img = Image.new("RGB", (640, 480), (145, 95, 55))
        draw = ImageDraw.Draw(img)
        px_per_m = 640.0 / ((cam_pos[2] - 0.06) * (20.955 / 18.0))
        bu, bv = local_xy_to_pixel(box.local_xy[0], box.local_xy[1], img_w=640, img_h=480, cam_pos=cam_pos)
        hw, hh = 0.5 * box.size_y * px_per_m, 0.5 * box.size_x * px_per_m
        draw.rectangle([(bu - hw, bv - hh), (bu + hw, bv + hh)], fill=(118, 118, 124), outline=(100, 100, 106), width=4)
        # 濃い内壁落ち影を箱内に常時描画（静的要素）
        draw.rectangle([(bu - hw + 5, bv + hh - 16), (bu + hw - 5, bv + hh - 5)], fill=(52, 52, 56))
        if with_peg:
            pu, pv = local_xy_to_pixel(box.local_xy[0] + 0.015, box.local_xy[1] - 0.015, img_w=640, img_h=480, cam_pos=cam_pos)
            draw.rectangle([(pu - 14, pv - 5), (pu + 14, pv + 5)], fill=(205, 208, 214))
        return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).unsqueeze(0)

    before = _render_shadowed_gray_box(with_peg=False)
    after_same = _render_shadowed_gray_box(with_peg=False)
    after_added = _render_shadowed_gray_box(with_peg=True)

    d_same = compare_box_before_after(before, after_same, box, cam_pos=cam_pos)
    assert d_same.added_detected is False
    assert d_same.changed_px == 0

    d_added = compare_box_before_after(before, after_added, box, cam_pos=cam_pos)
    assert d_added.added_detected is True
    assert d_added.changed_px >= 25


def test_agent_plan_once_calls_vlm_only_once_for_two_pegs_and_auto_retries():
    """案 3 (plan_once=True): ペグ 2 本指示で VLM 呼び出しは初回 1 回のみ・空箱クロップなし・失敗時も自律切替で完遂。"""
    from isaaclab_tutorial.perception import TraySpec

    cam_pos = (0.31, 0.0, 0.78)
    box = BoxSpec("box", "tabletop box", (0.25, 0.0), size_x=0.11, size_y=0.11, height=0.045)
    trays = [
        TraySpec("tray_bolt", "bolt", "ボルト", (0.31, 0.20), size_x=0.18, size_y=0.18, height=0.025, color="blue"),
        TraySpec("tray_nut", "nut", "ナット", (0.40, 0.00), size_x=0.18, size_y=0.18, height=0.025, color="red"),
        TraySpec("tray_peg", "peg", "ペグ", (0.31, -0.20), size_x=0.18, size_y=0.18, height=0.025, color="yellow"),
    ]

    class _PegKittingSkills(_FakeSkills):
        def __init__(self) -> None:
            super().__init__(
                box_names=("box",),
                pick_outcomes=[
                    SkillStatus(ok=False, reason="grasp_timeout"),  # 1回目失敗 -> 自動切替を検証
                    SkillStatus(ok=True, reason="picked"),
                    SkillStatus(ok=True, reason="picked"),
                ],
                forbid_sim_truth=True,
            )
            self.raw_env.scene.sensors = {
                "overhead_camera": SimpleNamespace(
                    cfg=SimpleNamespace(
                        offset=SimpleNamespace(pos=cam_pos),
                        spawn=SimpleNamespace(focal_length=18.0, horizontal_aperture=20.955),
                    )
                )
            }
            self.in_box_parts: list[tuple[float, float]] = []

        def observe(self) -> torch.Tensor:
            self.observe_calls += 1
            return _make_parts_kitting_rgb(
                box=box,
                trays=trays,
                tray_parts={
                    "tray_bolt": [(0.31, 0.20)],
                    "tray_nut": [(0.40, 0.00)],
                    "tray_peg": [(0.31, -0.20), (0.28, -0.23), (0.34, -0.17)],
                },
                in_box_parts=self.in_box_parts,
                cam_pos=cam_pos,
            )

        def place(self, box_color_or_name: str, slot_offset) -> SkillStatus:
            self.place_calls.append((box_color_or_name, slot_offset))
            self.in_box_parts.append((box.local_xy[0] + slot_offset[0], box.local_xy[1] + slot_offset[1]))
            return SkillStatus(ok=True, reason="placed")

    skills = _PegKittingSkills()
    agent = SimpleRobotAgent(
        skills,
        mock_vlm=False,
        box_specs=[box],
        tray_specs=trays,
        debug_image_path="",
        detector="rgb",
        plan_once=True,
    )  # type: ignore[arg-type]

    vlm_calls: list[dict] = []

    def _one_shot_vlm(annotated_pil, **kwargs):
        vlm_calls.append(kwargs)
        peg_id = int(next(d for d in kwargs["candidate_descriptions"] if "=peg" in d).split("]")[0][1:])
        return {"action": "pick_and_place", "item_id": peg_id, "box_id": "box", "target_color": "peg", "reason": "ペグ"}

    with patch("isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_som_step", side_effect=_one_shot_vlm):
        res = agent.run_instruction("ペグを2つ入れて")

    assert res.status == "done"
    assert res.completed_placements == 2
    assert res.retries == 1
    assert res.placed_by_color == {"peg": 2}
    # 案 3: 初回プランニングの 1 回だけ VLM を呼び、2回目以降は自律実行
    assert len(vlm_calls) == 1
    assert vlm_calls[0]["box_crop_pils"] == []
    # 1回目失敗後、2回目は別座標のペグへ切り替わっていること
    assert math.hypot(
        skills.pick_calls[1][0][0] - skills.pick_calls[0][0][0],
        skills.pick_calls[1][0][1] - skills.pick_calls[0][0][1],
    ) > 0.015


def test_parts_kitting_peg_flat_spawn_zero_penetration():
    """parts_kitting.yaml のペグが横倒し(lay_flat=True)かつ底面めり込みゼロでリセットされること。"""
    from isaaclab_tutorial.scenarios import load_scenario
    from isaaclab_tutorial.tasks.place_vial.mdp.events import reset_part_piles

    sc = load_scenario("scenarios/parts_kitting.yaml")
    piles = {p.id: p for p in sc.part_piles}
    assert piles["peg"].lay_flat is True
    assert piles["peg"].rest_z_offset == pytest.approx(0.009)
    assert piles["bolt"].rest_z_offset == pytest.approx(0.019)
    assert piles["nut"].rest_z_offset == pytest.approx(0.008)

    # reset_part_piles で 15 本のペグが底面 (z=0.040) に一切めり込まず、横倒しクォータニオンで配置されること
    tray_floor_top = 0.035 + 0.005
    peg_base_z = tray_floor_top + piles["peg"].rest_z_offset + 0.004
    recorded_poses: dict[str, torch.Tensor] = {}

    class _FakeEnt:
        def __init__(self, name: str) -> None:
            self.name = name

        def write_root_pose_to_sim_index(self, root_pose: torch.Tensor, env_ids: torch.Tensor) -> None:
            recorded_poses[self.name] = root_pose.clone()

        def write_root_velocity_to_sim_index(self, root_velocity: torch.Tensor, env_ids: torch.Tensor) -> None:
            pass

    names = tuple(f"part_peg_{i:02d}" for i in range(15))

    class _FakeScene(dict):
        env_origins = torch.zeros((1, 3))

    scene = _FakeScene({nm: _FakeEnt(nm) for nm in names})
    env = SimpleNamespace(scene=scene, device="cpu", num_envs=1)

    reset_part_piles(
        env,
        torch.tensor([0]),
        pile_specs=((names, piles["peg"].center_xy, piles["peg"].pile_radius, piles["peg"].layer_height, peg_base_z, True),),
    )
    assert len(recorded_poses) == 15
    for idx, nm in enumerate(names):
        p = recorded_poses[nm][0]
        # 1. トレー内側に収まっていること
        assert abs(float(p[0]) - 0.31) < 0.065
        assert abs(float(p[1]) - (-0.20)) < 0.065
        # 2. 横倒しペグ半径 (8mm) を引いた下端がトレー底面 (0.040m) より上にあること（めり込みゼロ）
        assert float(p[2]) - 0.008 > tray_floor_top
        # 3. 単位クォータニオンかつ X 軸 90°横倒し（qx^2 + qy^2 == 0.5）であること
        q = p[3:7]
        assert float(torch.linalg.vector_norm(q)) == pytest.approx(1.0, abs=1e-4)
        assert float(q[0] ** 2 + q[1] ** 2) == pytest.approx(0.5, abs=1e-4)
        # 4. 同一層内の他ペグと水平干渉していないこと
        layer = idx // 6
        for j in range(layer * 6, idx):
            pj = recorded_poses[names[j]][0]
            assert math.hypot(float(p[0] - pj[0]), float(p[1] - pj[1])) > 0.030


def test_retry_candidate_rotation_and_pick_approach_switching():
    """失敗後に別候補へ確実にローテーションし、同じ候補でも attempt_index に応じて手首角・接近が変わること。"""
    from isaaclab_tutorial.perception import DetectedCandidate, TraySpec

    tray = TraySpec("tray_peg", "peg", "ペグ", (0.31, -0.20), size_x=0.18, size_y=0.18, height=0.025, color="yellow")
    cands = [
        DetectedCandidate(1, 300.0, 200.0, (0.31, -0.20), 100, (190, 190, 195), False, "silver", "peg", "tray_peg", 0.9, "yolo_world"),
        DetectedCandidate(2, 340.0, 240.0, (0.26, -0.24), 100, (190, 190, 195), False, "silver", "peg", "tray_peg", 0.8, "yolo_world"),
    ]

    # 1. 初回は中心に近い [1]、[1] で失敗したら [2]、[2] でも失敗したら [1] へローテーション（1点張り付きなし）
    d0 = SimpleRobotAgent._pick_next_planned_candidate(cands, {"peg": 1}, "box", [tray], failed_xy=[])
    assert d0 is not None and d0["item_id"] == 1
    d1 = SimpleRobotAgent._pick_next_planned_candidate(cands, {"peg": 1}, "box", [tray], failed_xy=[(0.31, -0.20)])
    assert d1 is not None and d1["item_id"] == 2
    d2 = SimpleRobotAgent._pick_next_planned_candidate(
        cands, {"peg": 1}, "box", [tray], failed_xy=[(0.31, -0.20), (0.26, -0.24)]
    )
    assert d2 is not None and d2["item_id"] == 1  # 直前失敗 [2] から遠い [1] へ戻る
    d3 = SimpleRobotAgent._pick_next_planned_candidate(
        cands, {"peg": 1}, "box", [tray], failed_xy=[(0.31, -0.20), (0.26, -0.24), (0.31, -0.20)]
    )
    assert d3 is not None and d3["item_id"] == 2  # 失敗回数最少(1回)の [2] へ戻る

    # 2. RobotSkills.pick が attempt_index=0,1,2,3 で手首角度・微オフセット・接近高さを切り替えること
    class _FakeScene(dict):
        env_origins = torch.zeros((1, 3))

    robot = SimpleNamespace(data=SimpleNamespace(joint_pos=SimpleNamespace(torch=torch.zeros((1, 6)))))
    env = SimpleNamespace(num_envs=1, device="cpu", scene=_FakeScene({"robot": robot}), cfg=SimpleNamespace())
    env._so101_vlm_arm_joint_ids = [0, 1, 2, 3, 4]
    env._so101_vlm_saved_wrist_roll = torch.zeros(1)
    env._so101_vlm_ball_xy = torch.zeros((1, 2))
    env._so101_vlm_queried = torch.zeros(1, dtype=torch.bool)
    env._so101_vlm_phase = torch.zeros(1, dtype=torch.long)
    env._so101_vlm_phase_timer = torch.zeros(1, dtype=torch.long)
    env._so101_vlm_cmd_q = torch.zeros((1, 5))
    env._so101_vlm_target_q = torch.zeros((1, 5))

    sk = object.__new__(RobotSkills)
    sk.raw_env = env
    sk.find_nearest_tabletop_object = lambda xy, exclude_in_box=True: ("ball", 0.01)  # type: ignore[method-assign]
    sk._step_once = lambda: False  # type: ignore[method-assign]

    rolls, xs, clearances = [], [], []
    with (
        patch("isaaclab_tutorial.planning.skills.ensure_vlm_state"),
        patch("isaaclab_tutorial.planning.skills.ball_place_progress", return_value=SimpleNamespace(reset=lambda: None)),
    ):
        for att in range(4):
            RobotSkills.pick(sk, (0.31, -0.20), attempt_index=att)
            rolls.append(round(float(env._so101_vlm_saved_wrist_roll[0].item()), 3))
            xs.append(round(float(env._so101_vlm_ball_xy[0, 0].item()), 3))
            clearances.append(round(float(env._so101_vlm_pregrasp_clearance), 3))

    assert len(set(rolls)) == 4  # 4 パターンすべて異なる手首角度
    assert math.isclose(rolls[1] - rolls[0], 0.5 * math.pi, abs_tol=0.01)  # リトライ1回目は+90°
    assert xs[2] > xs[0] > xs[3]  # リトライ2・3回目で前後微オフセット
    assert clearances[2] < clearances[0]  # 低め接近へ切替


