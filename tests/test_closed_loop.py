"""CPU-only unit tests for Phase 5 closed-loop VLM planning and failure recovery."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from isaaclab_tutorial.perception import ask_local_vlm_plan_step, parse_plan_step_response
from isaaclab_tutorial.planning import ClosedLoopVLMPlanner, SkillStatus


def _mock_urlopen_json(content_text: str):
    body = json.dumps({"message": {"content": content_text}}).encode("utf-8")

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    return _Resp(body)


class _FakeSkills:
    """In-memory stub of RobotSkills for deterministic CPU testing of ClosedLoopVLMPlanner."""

    def __init__(
        self,
        *,
        box_names: tuple[str, ...] = ("box_red", "box_blue", "box_yellow"),
        objects: list[tuple[str, tuple[float, float]]] | None = None,
        pick_outcomes: list[SkillStatus] | None = None,
        place_outcomes: list[SkillStatus] | None = None,
        verify_outcomes: list[bool] | None = None,
    ) -> None:
        self.box_names = box_names
        self.remaining = list(objects or [("ball", (0.24, 0.01))])
        self.pick_outcomes = list(pick_outcomes or [])
        self.place_outcomes = list(place_outcomes or [])
        self.verify_outcomes = list(verify_outcomes or [])
        self.go_home_calls = 0
        self.look_around_calls = 0
        self.observe_calls = 0
        self.box_initial_count = 0
        self.box_capacity = 4
        self.pick_calls: list[tuple[float, float]] = []
        self.place_calls: list[tuple[str | None, tuple[float, float]]] = []
        self.placed_objects: set[str] = set()

        class _FakeScene(dict):
            env_origins = torch.zeros((1, 3))

        scene = _FakeScene({name: object() for name in box_names})
        self.raw_env = SimpleNamespace(scene=scene)

    def count_objects_in_box(self, box_name: str) -> int:
        return self.box_initial_count + len(self.placed_objects)

    def get_box_capacity(self, box_name: str) -> int:
        return self.box_capacity

    def look_around(self, max_steps: int = 60) -> SkillStatus:
        self.look_around_calls += 1
        return SkillStatus(ok=True, reason="looked_around", steps=5)

    def go_home(self, max_steps: int = 55) -> SkillStatus:
        self.go_home_calls += 1
        return SkillStatus(ok=True, reason="at_home", steps=5)

    def observe(self) -> torch.Tensor:
        self.observe_calls += 1
        return torch.zeros((1, 480, 640, 3), dtype=torch.uint8)

    def list_remaining_objects_outside_boxes(self) -> list[tuple[str, tuple[float, float]]]:
        return [(n, xy) for n, xy in self.remaining if n not in self.placed_objects]

    def pick(self, target_xy: tuple[float, float], *, simulate_drop_once: bool = False, **kwargs) -> SkillStatus:
        self.pick_calls.append(target_xy)
        if simulate_drop_once:
            return SkillStatus(ok=False, reason="dropped_during_lift", details={"object": self.remaining[0][0]})
        if self.pick_outcomes:
            return self.pick_outcomes.pop(0)
        rem = self.list_remaining_objects_outside_boxes()
        obj_name = rem[0][0] if rem else "ball"
        return SkillStatus(ok=True, reason="picked", details={"object": obj_name})

    def place(self, box_color_or_name: str | None, slot_offset: tuple[float, float], **kwargs) -> SkillStatus:
        self.place_calls.append((box_color_or_name, slot_offset))
        if self.place_outcomes:
            return self.place_outcomes.pop(0)
        return SkillStatus(ok=True, reason="placed")

    def is_object_in_box(self, object_name: str, box_name: str) -> bool:
        if self.verify_outcomes:
            ok = self.verify_outcomes.pop(0)
        else:
            ok = True
        if ok:
            self.placed_objects.add(object_name)
        return ok


def test_parse_plan_step_pick_done_reject():
    cam = (0.28, 0.0, 0.65)
    # Valid pick_and_place
    res = parse_plan_step_response(
        '```json\n{"action": "pick_and_place", "target_box": "red", "bbox_2d": [450, 450, 550, 550], "reason": "赤箱へ"}\n```',
        ["box_red", "box_blue", "box_yellow"],
        cam_pos=cam,
        focal_length=18.0,
        horizontal_aperture=20.955,
    )
    assert res["action"] == "pick_and_place"
    assert res["target_box"] == "box_red"
    assert res["target_xy"] == pytest.approx((0.28, 0.0), abs=1e-4)

    # Reject
    rej = parse_plan_step_response(
        '{"action": "reject", "target_box": null, "bbox_2d": null, "reason": "緑の箱はありません"}',
        ["box_red", "box_blue", "box_yellow"],
        cam_pos=cam,
        focal_length=18.0,
        horizontal_aperture=20.955,
    )
    assert rej["action"] == "reject"
    assert "緑" in str(rej["reason"])

    # Done
    done = parse_plan_step_response(
        '{"action": "done", "target_box": null, "bbox_2d": null, "reason": "完了"}',
        ["box"],
        cam_pos=cam,
        focal_length=18.0,
        horizontal_aperture=20.955,
    )
    assert done["action"] == "done"


def test_ask_local_vlm_plan_step_disables_think():
    captured = {}

    def fake_urlopen(req, timeout=0):
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return _mock_urlopen_json(
            '{"action": "pick_and_place", "target_box": "box_blue", "bbox_2d": [480, 480, 520, 520], "reason": "青箱"}'
        )

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        res = ask_local_vlm_plan_step(
            torch.zeros((1, 480, 640, 3), dtype=torch.uint8),
            instruction="青い箱に入れて",
            available_boxes=[("box_red", "red"), ("box_blue", "blue")],
            cam_pos=(0.28, 0.0, 0.65),
            focal_length=18.0,
            horizontal_aperture=20.955,
            vlm_model="gemma4:12b",
        )
    assert captured["payload"]["think"] is False
    assert res["action"] == "pick_and_place"
    assert res["target_box"] == "box_blue"


def test_closed_loop_rejects_invalid_instruction():
    skills = _FakeSkills()
    planner = ClosedLoopVLMPlanner(skills, mock_vlm=True)  # type: ignore[arg-type]
    res = planner.run_instruction("緑の箱に入れて")
    assert res.status == "rejected"
    assert res.completed_placements == 0
    assert len(skills.pick_calls) == 0


def test_closed_loop_recovers_after_simulated_drop():
    skills = _FakeSkills()
    planner = ClosedLoopVLMPlanner(skills, mock_vlm=True, max_retries=2, simulate_drop_once=True)  # type: ignore[arg-type]
    with patch.object(planner, "_resolve_slot_offset", return_value=(0.027, -0.027)):
        res = planner.run_instruction("赤い箱に入れて")
    assert res.status == "done"
    assert res.completed_placements == 1
    assert res.retries == 1
    assert len(skills.pick_calls) == 2
    assert skills.observe_calls >= 2


def test_closed_loop_recovers_after_transport_drop_and_fails_at_max_retries():
    skills = _FakeSkills(
        place_outcomes=[
            SkillStatus(ok=False, reason="dropped_during_transport"),
            SkillStatus(ok=False, reason="dropped_during_transport"),
        ]
    )
    planner = ClosedLoopVLMPlanner(skills, mock_vlm=True, max_retries=1)  # type: ignore[arg-type]
    with patch.object(planner, "_resolve_slot_offset", return_value=(0.0, 0.0)):
        res = planner.run_instruction("青い箱に入れて")
    assert res.status == "failed"
    assert res.retries == 2


def test_closed_loop_multi_object_all_instruction():
    skills = _FakeSkills(
        box_names=("box",),
        objects=[("ball", (0.24, 0.08)), ("extra_obj_1", (0.24, 0.00)), ("extra_obj_2", (0.31, 0.05))],
    )
    planner = ClosedLoopVLMPlanner(skills, mock_vlm=True, max_placements=3)  # type: ignore[arg-type]
    with patch.object(planner, "_resolve_slot_offset", return_value=(0.0, 0.0)):
        res = planner.run_instruction("全部箱に入れて")
    assert res.status == "done"
    assert res.completed_placements == 3
    assert len(skills.pick_calls) == 3
    assert len(skills.place_calls) == 3


def test_closed_loop_stops_when_box_is_full():
    skills = _FakeSkills(
        box_names=("box",),
        objects=[("ball", (0.24, 0.08)), ("extra_obj_1", (0.33, 0.07))],
    )
    skills.box_initial_count = 3
    skills.box_capacity = 4
    planner = ClosedLoopVLMPlanner(skills, mock_vlm=True, max_placements=3)  # type: ignore[arg-type]
    with patch.object(planner, "_resolve_slot_offset", return_value=(0.0, 0.0)):
        res = planner.run_instruction("全部箱に入れて")
    assert res.status == "done"
    assert res.completed_placements == 1
    assert "満杯" in res.reason


def test_closed_loop_look_around_reobserves_without_go_home():
    res_look = parse_plan_step_response(
        '{"action": "look_around", "target_box": null, "bbox_2d": null, "reason": "アームの下を確認します"}',
        ["box"],
        cam_pos=(0.28, 0.0, 0.65),
        focal_length=18.0,
        horizontal_aperture=20.955,
    )
    assert res_look["action"] == "look_around"

    skills = _FakeSkills(box_names=("box",))
    planner = ClosedLoopVLMPlanner(
        skills,
        mock_vlm=False,
        validate_goal_with_vlm=False,
        verify_grasp_with_vlm=False,
    )  # type: ignore[arg-type]
    decisions = [
        {"action": "look_around", "target_box": None, "target_xy": None, "reason": "アーム下を確認"},
        {"action": "pick_and_place", "target_box": "box", "target_xy": (0.24, 0.01), "reason": "発見"},
    ]
    with (
        patch("isaaclab_tutorial.planning.closed_loop_planner.get_overhead_camera_params", return_value=((0.28, 0.0, 0.65), 18.0, 20.955)),
        patch("isaaclab_tutorial.planning.closed_loop_planner.resolve_active_box", return_value=("box", None, torch.zeros((1, 3)), ("square", 0.12, 0.12, 0.05), [])),
        patch("isaaclab_tutorial.planning.closed_loop_planner.ask_local_vlm_plan_step", side_effect=decisions),
        patch.object(planner, "_resolve_slot_offset", return_value=(0.027, 0.027)),
    ):
        res = planner.run_instruction("アームの下にある黄色いボールを入れて")
    assert res.status == "done"
    assert skills.look_around_calls == 1
    assert skills.observe_calls == 2
    assert res.completed_placements == 1


def test_discover_scene_boxes_supports_arbitrary_boxes():
    from isaaclab_tutorial.tasks.place_vial.mdp.task import discover_scene_boxes

    class _FakeScene(dict):
        pass

    scenario = SimpleNamespace(boxes=[SimpleNamespace(id="box_green"), SimpleNamespace(id="box_purple")])
    env = SimpleNamespace(
        scene=_FakeScene({"box_green": object(), "box_purple": object(), "box_green_ball_0": object()}),
        cfg=SimpleNamespace(_scenario=scenario),
    )
    assert discover_scene_boxes(env) == ["box_green", "box_purple"]

    # シナリオ無しのレガシーシーンでも任意の box_* を自動検出（*_ball_* は除外）
    legacy_env = SimpleNamespace(
        scene=_FakeScene({"box_orange": object(), "box_red": object(), "box_red_ball_0": object()}),
        cfg=SimpleNamespace(),
    )
    assert discover_scene_boxes(legacy_env) == ["box_red", "box_orange"]


def test_closed_loop_arbitrary_two_boxes_without_env_var_mutation(monkeypatch):
    monkeypatch.delenv("SO101_TARGET_BOX", raising=False)
    skills = _FakeSkills(box_names=("box_green", "box_purple"))
    planner = ClosedLoopVLMPlanner(skills, mock_vlm=True)  # type: ignore[arg-type]
    with patch.object(planner, "_resolve_slot_offset", return_value=(0.0, 0.0)):
        res = planner.run_instruction("put it in box_purple")
    assert res.status == "done"
    assert skills.place_calls == [("box_purple", (0.0, 0.0))]
    import os

    assert "SO101_TARGET_BOX" not in os.environ


def test_pick_rejects_far_target_without_snapping():
    from isaaclab_tutorial.planning import RobotSkills

    skills = object.__new__(RobotSkills)
    skills.raw_env = SimpleNamespace(_so101_vlm_initialized=True)
    skills.find_nearest_tabletop_object = lambda xy: ("extra_obj_1", 0.145)  # type: ignore[method-assign]
    res = RobotSkills.pick(skills, (0.15, 0.02), max_snap_dist=0.085)
    assert res.ok is False
    assert res.reason == "no_object_near_target"
    assert res.details["nearest_object"] == "extra_obj_1"


def test_pick_resets_sticky_progress_flags_for_second_object():
    """2個目以降の pick() 開始時に前回の grasped/lifted フラグと saved_wrist_roll がリセットされることを検証。"""
    from isaaclab_tutorial.planning import RobotSkills
    from isaaclab_tutorial.tasks.place_vial.mdp.progress import ball_place_progress

    class _FakeRobotData:
        joint_pos = SimpleNamespace(torch=torch.zeros((1, 6)))

    class _FakeScene(dict):
        pass

    raw_env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        scene=_FakeScene({"robot": SimpleNamespace(data=_FakeRobotData())}),
        _so101_vlm_initialized=True,
        _so101_vlm_arm_joint_ids=[0, 1, 2, 3, 4],
        _so101_vlm_ball_xy=torch.zeros((1, 2)),
        _so101_vlm_queried=torch.zeros(1, dtype=torch.bool),
        _so101_vlm_phase=torch.zeros(1, dtype=torch.long),
        _so101_vlm_phase_timer=torch.zeros(1, dtype=torch.long),
        _so101_vlm_cmd_q=torch.zeros((1, 5)),
        _so101_vlm_target_q=torch.zeros((1, 5)),
        _so101_vlm_saved_wrist_roll=torch.tensor([1.23]),
    )
    prog = ball_place_progress(raw_env)
    prog.grasped[:] = True
    prog.lifted[:] = True
    prog.success[:] = True

    skills = object.__new__(RobotSkills)
    skills.raw_env = raw_env
    skills.find_nearest_tabletop_object = lambda xy: ("extra_obj_1", 0.02)  # type: ignore[method-assign]
    skills._step_once = lambda: False  # type: ignore[method-assign]  # 初回ステップで即終了させて初期化だけ検証

    res = RobotSkills.pick(skills, (0.28, 0.05))
    assert res.reason == "sim_stopped"
    assert bool(prog.grasped[0].item()) is False
    assert bool(prog.lifted[0].item()) is False
    assert bool(prog.success[0].item()) is False
    assert float(raw_env._so101_vlm_saved_wrist_roll[0].item()) == pytest.approx(-0.8044)


def test_ask_local_vlm_plan_step_multiview_and_multiturn_history():
    captured_payloads: list[dict] = []
    responses = [
        '{"action": "pick_and_place", "target_box": "box", "bbox_2d": [400, 400, 450, 450], "reason": "赤1個目"}',
        '{"action": "pick_and_place", "target_box": "box", "bbox_2d": [500, 400, 550, 450], "reason": "青1個目"}',
        '{"action": "done", "target_box": null, "bbox_2d": null, "reason": "完了"}',
    ]

    def fake_urlopen(req, timeout=0):
        captured_payloads.append(json.loads(req.data.decode("utf-8")))
        return _mock_urlopen_json(responses.pop(0))

    overhead = torch.zeros((1, 480, 640, 3), dtype=torch.uint8)
    wrist = torch.zeros((1, 240, 320, 3), dtype=torch.uint8)
    conv: list[dict[str, object]] = []

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        r1 = ask_local_vlm_plan_step(
            overhead,
            instruction="赤と青を1個ずつ入れて",
            available_boxes=[("box", "tabletop box")],
            cam_pos=(0.28, 0.0, 0.65),
            focal_length=18.0,
            horizontal_aperture=20.955,
            vlm_model="gemma4:12b",
            wrist_rgb_tensor=wrist,
            conversation=conv,
            completed_count=0,
        )
        r2 = ask_local_vlm_plan_step(
            overhead,
            instruction="赤と青を1個ずつ入れて",
            available_boxes=[("box", "tabletop box")],
            cam_pos=(0.28, 0.0, 0.65),
            focal_length=18.0,
            horizontal_aperture=20.955,
            vlm_model="gemma4:12b",
            wrist_rgb_tensor=wrist,
            conversation=conv,
            turn_feedback="Successfully picked and placed 1 object (ball) into box.",
            completed_count=1,
        )
        r3 = ask_local_vlm_plan_step(
            overhead,
            instruction="赤と青を1個ずつ入れて",
            available_boxes=[("box", "tabletop box")],
            cam_pos=(0.28, 0.0, 0.65),
            focal_length=18.0,
            horizontal_aperture=20.955,
            vlm_model="gemma4:12b",
            wrist_rgb_tensor=wrist,
            conversation=conv,
            turn_feedback="Successfully picked and placed 1 object (extra_obj_1) into box.",
            completed_count=2,
        )

    assert r1["action"] == "pick_and_place"
    assert r2["action"] == "pick_and_place"
    assert r3["action"] == "done"
    # Ollama 既定の num_ctx が 24576 (24k) であること
    assert captured_payloads[0]["options"]["num_ctx"] == 24576
    # 1ターン目: system + user(俯瞰 + 指先の2画像) が送られること
    assert len(captured_payloads[0]["messages"]) == 2
    assert captured_payloads[0]["messages"][0]["role"] == "system"
    assert "赤と青を1個ずつ入れて" in captured_payloads[0]["messages"][0]["content"]
    assert captured_payloads[0]["messages"][1]["role"] == "user"
    assert len(captured_payloads[0]["messages"][1]["images"]) == 2
    assert "Image 2 is the wrist/gripper close-up camera" in captured_payloads[0]["messages"][1]["content"]
    # 2ターン目: system 固定 + 前ターンの assistant 応答 + turn_feedback + 元の指示再掲が含まれること
    assert len(captured_payloads[1]["messages"]) == 4
    assert captured_payloads[1]["messages"][0]["role"] == "system"
    assert captured_payloads[1]["messages"][2]["role"] == "assistant"
    assert "Successfully picked and placed 1 object" in captured_payloads[1]["messages"][3]["content"]
    assert "赤と青を1個ずつ入れて" in captured_payloads[1]["messages"][3]["content"]
    # 3ターン目: 既定 max_image_turns=1 により最新ターンのみ画像が保持され、過去ターン画像は削られること
    assert len(captured_payloads[2]["messages"]) == 6
    assert "images" not in captured_payloads[2]["messages"][1]
    assert "images" not in captured_payloads[2]["messages"][3]
    assert len(captured_payloads[2]["messages"][5]["images"]) == 2
    assert "赤と青を1個ずつ入れて" in captured_payloads[2]["messages"][5]["content"]


def test_closed_loop_planner_uses_wrist_camera_and_multiturn_context_for_four_balls():
    skills = _FakeSkills(
        box_names=("box",),
        objects=[
            ("ball", (0.21, 0.15)),
            ("extra_obj_1", (0.21, 0.07)),
            ("extra_obj_2", (0.28, 0.15)),
            ("extra_obj_3", (0.28, -0.01)),
            ("extra_obj_4", (0.35, 0.15)),
        ],
    )
    wrist_calls = 0

    def _observe_wrist() -> torch.Tensor:
        nonlocal wrist_calls
        wrist_calls += 1
        return torch.zeros((1, 240, 320, 3), dtype=torch.uint8)

    skills.observe_wrist = _observe_wrist  # type: ignore[attr-defined]

    captured_calls: list[dict] = []

    def fake_plan_step(rgb, **kwargs):
        idx = len(captured_calls)
        captured_calls.append(
            {
                "has_wrist": kwargs.get("wrist_rgb_tensor") is not None,
                "conv_id": id(kwargs.get("conversation")),
                "turn_feedback": kwargs.get("turn_feedback"),
                "vlm_provider": kwargs.get("vlm_provider"),
                "completed_count": kwargs.get("completed_count"),
            }
        )
        kwargs["conversation"].append({"role": "user", "text": f"turn-{idx}"})
        kwargs["conversation"].append({"role": "assistant", "text": f"reply-{idx}"})
        targets = [(0.21, 0.15), (0.21, 0.07), (0.28, 0.15), (0.28, -0.01)]
        return {
            "action": "pick_and_place",
            "target_box": "box",
            "target_xy": targets[idx],
            "reason": f"{idx + 1}個目の指定色ボール",
        }

    planner = ClosedLoopVLMPlanner(
        skills,
        vlm_provider="gemini",
        mock_vlm=False,
        max_placements=4,
        validate_goal_with_vlm=False,
        verify_grasp_with_vlm=False,
    )  # type: ignore[arg-type]
    with (
        patch(
            "isaaclab_tutorial.planning.closed_loop_planner.get_overhead_camera_params",
            return_value=((0.28, 0.0, 0.65), 18.0, 20.955),
        ),
        patch(
            "isaaclab_tutorial.planning.closed_loop_planner.resolve_active_box",
            return_value=("box", None, torch.zeros((1, 3)), ("square", 0.12, 0.12, 0.05), []),
        ),
        patch("isaaclab_tutorial.planning.closed_loop_planner.ask_local_vlm_plan_step", side_effect=fake_plan_step),
        patch.object(planner, "_resolve_slot_offset", return_value=(0.027, 0.027)),
    ):
        res = planner.run_instruction("赤いボールを2個、青いボールを2個、計4個箱に入れて")

    assert res.status == "done"
    assert res.completed_placements == 4
    assert wrist_calls == 4
    assert len(captured_calls) == 4
    assert all(c["has_wrist"] for c in captured_calls)
    assert all(c["vlm_provider"] == "gemini" for c in captured_calls)
    # 同一 conversation オブジェクトが全ターンで引き継がれていること
    assert len({c["conv_id"] for c in captured_calls}) == 1
    assert captured_calls[0]["turn_feedback"] is None
    assert "Total placements=1" in str(captured_calls[1]["turn_feedback"])
    assert "Total placements=3" in str(captured_calls[3]["turn_feedback"])


def test_unified_tool_agent_rl_hybrid_and_schema_gating():
    from isaaclab_tutorial.planning import UnifiedToolAgent, build_tool_schemas

    base_names = {t["name"] for t in build_tool_schemas(enable_rl_tools=False)}
    rl_names = {t["name"] for t in build_tool_schemas(enable_rl_tools=True)}
    assert "rl_pick" not in base_names
    assert "place_in_box" not in base_names
    assert {"rl_pick", "place_in_box", "pick_and_place_rl", "terminate", "look_around"} <= rl_names

    skills = _FakeSkills(
        box_names=("box",),
        objects=[("ball", (0.21, 0.15)), ("extra_obj_1", (0.28, 0.07))],
    )
    skills.raw_env.scene["box"] = SimpleNamespace(data=SimpleNamespace(root_pos_w=SimpleNamespace(torch=torch.tensor([[0.35, -0.15, 0.035]]))))
    skills.get_eef_pos = lambda: (0.20, 0.0, 0.15)  # type: ignore[attr-defined]
    skills.observe_wrist = lambda: torch.zeros((1, 240, 320, 3), dtype=torch.uint8)  # type: ignore[attr-defined]

    turns = [
        {"text": "まずアーム下を確認", "tool_calls": [{"name": "look_around", "args": {}}]},
        {"text": "1個目をRLで把持", "tool_calls": [{"name": "rl_pick", "args": {"u_norm": 500, "v_norm": 500, "expected_label": "red"}}]},
        {"text": "箱へ投入", "tool_calls": [{"name": "place_in_box", "args": {"box_id": "box"}}]},
        {
            "text": "2個目を一気通貫で投入",
            "tool_calls": [{"name": "pick_and_place_rl", "args": {"u_norm": 500, "v_norm": 500, "box_id": "box", "expected_label": "red"}}],
        },
        {"text": "完了したので終了", "tool_calls": [{"name": "terminate", "args": {"status": "done", "reason": "2個投入完了"}}]},
    ]

    agent = UnifiedToolAgent(
        skills,
        vlm_model="gemma4:26b",
        enable_rl_tools=True,
        max_turns=8,
        validate_goal_with_vlm=False,
        verify_grasp_with_vlm=False,
    )  # type: ignore[arg-type]
    with (
        patch(
            "isaaclab_tutorial.planning.pure_llm_agent.get_overhead_camera_params",
            return_value=((0.28, 0.0, 0.65), 18.0, 20.955),
        ),
        patch("isaaclab_tutorial.planning.pure_llm_agent.post_vlm_tool_turn", side_effect=turns),
        patch.object(agent, "_resolve_slot_offset", return_value=(0.027, 0.027)),
    ):
        res = agent.run_instruction("赤いボールを2個箱に入れて")

    assert res.status == "done"
    assert res.completed_placements == 2
    assert res.turns == 5
    assert skills.look_around_calls == 1
    assert len(skills.pick_calls) == 2
    assert len(skills.place_calls) == 2


def test_goal_tracker_rejects_wrong_color_even_when_total_matches():
    from isaaclab_tutorial.planning import GoalTracker

    tracker = GoalTracker(target_box="box", target_counts={"red": 2, "blue": 2})
    # 赤2・青1・黄1（合計4個だが青が不足、黄が誤投入）→ 完了扱いにならないこと
    ev = tracker.evaluate({"red": 2, "blue": 1, "yellow": 1})
    assert ev["satisfied"] is False
    assert ev["remaining"] == {"blue": 1}
    assert ev["unexpected"] == {"yellow": 1}
    assert tracker.next_needed_label({"red": 2, "blue": 1, "yellow": 1}) == "blue"
    prog = tracker.format_progress_text({"red": 2, "blue": 1, "yellow": 1})
    assert "red=2/2 (DONE)" in prog
    assert "blue=1/2 (need 1 more)" in prog
    assert "yellow=1" in prog

    # 青がもう1個入って赤2・青2になれば完了
    ev_ok = tracker.evaluate({"red": 2, "blue": 2, "yellow": 1})
    assert ev_ok["satisfied"] is True


def test_instruction_goal_parser_rejects_nonsense_unknown_color_and_overstock():
    from isaaclab_tutorial.perception import parse_instruction_goal_response

    inv = {"red": 3, "blue": 3, "yellow": 3}
    caps = {"box": 4}

    # 1. 意味不明指示
    bad = parse_instruction_goal_response(
        '{"executable": false, "target_box": null, "items": [], "reason": "意味不明な指示です"}',
        available_box_ids=["box"],
        available_inventory=inv,
        box_capacity_by_id=caps,
    )
    assert bad["executable"] is False

    # 2. 存在しない色
    purple = parse_instruction_goal_response(
        '{"executable": true, "target_box": "box", "items": [{"label": "purple", "count": 1}], "reason": "紫"}',
        available_box_ids=["box"],
        available_inventory=inv,
        box_capacity_by_id=caps,
    )
    assert purple["executable"] is False
    assert "存在しません" in str(purple["reason"])

    # 3. 在庫超過（赤3個しかないのに赤4個）
    over_stock = parse_instruction_goal_response(
        '{"executable": true, "target_box": "box", "items": [{"label": "red", "count": 4}], "reason": "赤4個"}',
        available_box_ids=["box"],
        available_inventory=inv,
        box_capacity_by_id=caps,
    )
    assert over_stock["executable"] is False
    assert "3 個しかない" in str(over_stock["reason"])

    # 4. 箱容量超過（上限4個なのに赤3+青2=5個）
    over_cap = parse_instruction_goal_response(
        '{"executable": true, "target_box": "box", "items": [{"label": "red", "count": 3}, {"label": "blue", "count": 2}], "reason": "計5個"}',
        available_box_ids=["box"],
        available_inventory=inv,
        box_capacity_by_id=caps,
    )
    assert over_cap["executable"] is False
    assert "収容上限は 4 個" in str(over_cap["reason"])

    # 5. 正常（赤2・青2 = 計4個）
    ok = parse_instruction_goal_response(
        '{"executable": true, "target_box": "box", "items": [{"label": "赤", "count": 2}, {"label": "青", "count": 2}], "reason": "赤2青2"}',
        available_box_ids=["box"],
        available_inventory=inv,
        box_capacity_by_id=caps,
    )
    assert ok["executable"] is True
    assert ok["target_counts"] == {"red": 2, "blue": 2}


def test_closed_loop_post_grasp_visual_verify_releases_wrong_object_and_retries():
    skills = _FakeSkills(
        box_names=("box",),
        objects=[("ball", (0.21, 0.15)), ("extra_obj_1", (0.28, 0.07))],
    )
    skills.raw_env.cfg = SimpleNamespace(_so101_part_type_by_entity={"ball": "yellow", "extra_obj_1": "red"})
    released_at: list[tuple[float, float] | None] = []

    def _release_at_table(drop_xy=None):
        released_at.append(drop_xy)
        return SkillStatus(ok=True, reason="released_at_table")

    skills.release_at_table = _release_at_table  # type: ignore[attr-defined]
    skills.observe_wrist = lambda: torch.zeros((1, 240, 320, 3), dtype=torch.uint8)  # type: ignore[attr-defined]
    skills.get_object_category = lambda n: {"ball": "yellow", "extra_obj_1": "red"}.get(n, n)  # type: ignore[attr-defined]
    skills.inventory_outside_boxes = lambda: {"yellow": 1, "red": 1}  # type: ignore[attr-defined]
    skills.counts_in_box_by_category = lambda b: {"red": 1} if "extra_obj_1" in skills.placed_objects else {}  # type: ignore[attr-defined]
    skills.pick_outcomes = [
        SkillStatus(ok=True, reason="picked", details={"object": "ball"}),
        SkillStatus(ok=True, reason="picked", details={"object": "extra_obj_1"}),
    ]

    parsed_goal = {
        "executable": True,
        "needs_look_around": False,
        "target_box": "box",
        "target_counts": {"red": 1},
        "any_count": None,
        "reason": "赤1個",
    }
    plan_steps = [
        {"action": "pick_and_place", "target_box": "box", "target_xy": (0.21, 0.15), "target_label": "red", "reason": "赤を狙う"},
        {"action": "pick_and_place", "target_box": "box", "target_xy": (0.28, 0.07), "target_label": "red", "reason": "今度こそ赤"},
    ]
    verify_steps = [
        {"holding": True, "match": False, "observed": "yellow", "reason": "黄色を掴んでしまった"},
        {"holding": True, "match": True, "observed": "red", "reason": "赤で一致"},
    ]

    planner = ClosedLoopVLMPlanner(skills, mock_vlm=False, max_retries=2)  # type: ignore[arg-type]
    with (
        patch("isaaclab_tutorial.planning.closed_loop_planner.get_overhead_camera_params", return_value=((0.28, 0.0, 0.65), 18.0, 20.955)),
        patch("isaaclab_tutorial.planning.closed_loop_planner.resolve_active_box", return_value=("box", None, torch.zeros((1, 3)), ("square", 0.12, 0.12, 0.05), [])),
        patch("isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_parse_instruction_goal", return_value=parsed_goal),
        patch("isaaclab_tutorial.planning.closed_loop_planner.ask_local_vlm_plan_step", side_effect=plan_steps),
        patch("isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_verify_held_object", side_effect=verify_steps),
        patch.object(planner, "_resolve_slot_offset", return_value=(0.027, 0.027)),
    ):
        res = planner.run_instruction("赤いボールを1個箱に入れて")

    assert res.status == "done"
    assert res.retries == 1
    assert len(released_at) == 1  # 1回目の誤把持は箱へ運ばず机へ戻した
    assert len(skills.place_calls) == 1  # 正しい赤だけを1回箱へ投入


def test_closed_loop_no_silent_mock_fallback_and_retry_continuation_prompt():
    # 1. モック自動切替しないこと（VLM失敗で vlm_error 終了、pick は一切呼ばれない）
    skills_err = _FakeSkills(box_names=("box",))
    planner_err = ClosedLoopVLMPlanner(skills_err, mock_vlm=False, validate_goal_with_vlm=False)  # type: ignore[arg-type]
    with (
        patch("isaaclab_tutorial.planning.closed_loop_planner.get_overhead_camera_params", return_value=((0.28, 0.0, 0.65), 18.0, 20.955)),
        patch("isaaclab_tutorial.planning.closed_loop_planner.resolve_active_box", return_value=("box", None, torch.zeros((1, 3)), ("square", 0.12, 0.12, 0.05), [])),
        patch("isaaclab_tutorial.planning.closed_loop_planner.ask_local_vlm_plan_step", side_effect=RuntimeError("offline")),
    ):
        res_err = planner_err.run_instruction("ああああ")
    assert res_err.status == "vlm_error"
    assert len(skills_err.pick_calls) == 0

    # 2. リトライ上限到達時に on_limit_reached が 'continue' を返せば継続して成功すること
    skills_cont = _FakeSkills(
        box_names=("box",),
        pick_outcomes=[
            SkillStatus(ok=False, reason="grasp_timeout"),
            SkillStatus(ok=False, reason="grasp_timeout"),
            SkillStatus(ok=True, reason="picked", details={"object": "ball"}),
        ],
    )
    prompt_calls: list[dict] = []

    def _continue_once(info: dict) -> str:
        prompt_calls.append(info)
        return "continue"

    planner_cont = ClosedLoopVLMPlanner(
        skills_cont,
        mock_vlm=True,
        max_retries=1,
        on_limit_reached=_continue_once,
    )  # type: ignore[arg-type]
    with patch.object(planner_cont, "_resolve_slot_offset", return_value=(0.0, 0.0)):
        res_cont = planner_cont.run_instruction("箱に入れて")
    assert res_cont.status == "done"
    assert len(prompt_calls) == 1
    assert prompt_calls[0]["kind"] == "retry_limit"
    assert len(skills_cont.pick_calls) == 3


def test_unified_tool_agent_consecutive_error_cutoff_and_wrong_grasp_recovery():
    from isaaclab_tutorial.planning import UnifiedToolAgent

    skills = _FakeSkills(box_names=("box",), objects=[("ball", (0.21, 0.15))])
    skills.raw_env.scene["box"] = SimpleNamespace(data=SimpleNamespace(root_pos_w=SimpleNamespace(torch=torch.tensor([[0.35, -0.15, 0.035]]))))
    skills.get_eef_pos = lambda: (0.20, 0.0, 0.15)  # type: ignore[attr-defined]
    skills.observe_wrist = lambda: torch.zeros((1, 240, 320, 3), dtype=torch.uint8)  # type: ignore[attr-defined]

    # 連続2回の非JSONテキスト応答で12ターン空転せず即停止すること
    agent = UnifiedToolAgent(
        skills,
        vlm_model="gemma4:26b",
        enable_rl_tools=True,
        max_turns=12,
        validate_goal_with_vlm=False,
        max_consecutive_errors=2,
    )  # type: ignore[arg-type]
    with (
        patch("isaaclab_tutorial.planning.pure_llm_agent.get_overhead_camera_params", return_value=((0.28, 0.0, 0.65), 18.0, 20.955)),
        patch("isaaclab_tutorial.planning.pure_llm_agent.post_vlm_tool_turn", return_value={"text": "わかりません", "tool_calls": []}),
    ):
        res = agent.run_instruction("ああああ")
    assert res.status == "vlm_error"
    assert res.turns == 2

    # 誤把持時に place されず机上戻し＋wrong_object_grasped が返り、満杯ガードも効くこと
    released = []
    skills.release_at_table = lambda xy=None: (released.append(xy), SkillStatus(ok=True, reason="released_at_table"))[1]  # type: ignore[attr-defined]
    agent2 = UnifiedToolAgent(
        skills,
        vlm_model="gemma4:26b",
        enable_rl_tools=True,
        max_turns=4,
        validate_goal_with_vlm=False,
        verify_grasp_with_vlm=True,
    )  # type: ignore[arg-type]
    turns = [
        {
            "text": "赤を掴む",
            "tool_calls": [{"name": "pick_and_place_rl", "args": {"u_norm": 500, "v_norm": 500, "box_id": "box", "expected_label": "red"}}],
        },
        {"text": "中止", "tool_calls": [{"name": "terminate", "args": {"status": "rejected", "reason": "赤が取れない"}}]},
    ]
    with (
        patch("isaaclab_tutorial.planning.pure_llm_agent.get_overhead_camera_params", return_value=((0.28, 0.0, 0.65), 18.0, 20.955)),
        patch("isaaclab_tutorial.planning.pure_llm_agent.post_vlm_tool_turn", side_effect=turns),
        patch(
            "isaaclab_tutorial.planning.pure_llm_agent.ask_vlm_verify_held_object",
            return_value={"holding": True, "match": False, "observed": "blue", "reason": "青を掴んだ"},
        ),
    ):
        res2 = agent2.run_instruction("赤いボールを入れて")
    assert res2.status == "rejected"
    assert len(released) == 1
    assert len(skills.place_calls) == 0
    assert res2.history[0]["reason"] == "wrong_object_grasped"


def test_skills_exclude_in_box_and_balance_slots():
    from isaaclab_tutorial.planning import RobotSkills

    skills = object.__new__(RobotSkills)

    class _FakeScene(dict):
        env_origins = torch.zeros((1, 3))

    def _ent(x: float, y: float, z: float = 0.06):
        return SimpleNamespace(data=SimpleNamespace(root_pos_w=SimpleNamespace(torch=torch.tensor([[x, y, z]]))))

    # ball は箱内 (0.35, -0.15)、extra_obj_1 は箱外 (0.28, 0.07)
    scene = _FakeScene(
        {
            "box": _ent(0.35, -0.15, 0.035),
            "ball": _ent(0.35, -0.15, 0.06),
            "extra_obj_1": _ent(0.28, 0.07, 0.06),
            "extra_obj_2": _ent(0.35 + 0.027, -0.15 + 0.027, 0.06),
            "extra_obj_3": _ent(0.35 + 0.027, -0.15 - 0.027, 0.06),
            "extra_obj_4": _ent(0.35 - 0.027, -0.15 + 0.027, 0.06),
            "extra_obj_5": _ent(0.35 - 0.027, -0.15 - 0.027, 0.06),
            "extra_obj_6": _ent(0.35 + 0.027, -0.15 + 0.027, 0.08),
        }
    )
    skills.raw_env = SimpleNamespace(scene=scene, cfg=SimpleNamespace())
    skills.is_object_in_box = lambda name, box: name != "extra_obj_1"  # type: ignore[method-assign]

    # 箱付近を指しても、箱内オブジェクトを除外して箱外の extra_obj_1 のみが対象になること
    name, _ = RobotSkills.find_nearest_tabletop_object(skills, (0.34, -0.14), exclude_in_box=True)
    assert name == "extra_obj_1"

    # 全4スロット占有済みで (+0.027, +0.027) に2個あるとき、占有数最小のスロットへ分散されること
    slots = ((0.027, 0.027), (0.027, -0.027), (-0.027, 0.027), (-0.027, -0.027))
    chosen = RobotSkills.find_free_slot_offset(skills, "box", slots)
    assert chosen != (0.027, 0.027)


# ---------------------------------------------------------------------------
# レビュー指摘 7 件の回帰テスト
# ---------------------------------------------------------------------------


def test_review_fix1_wrong_target_box_rejected_in_closed_loop_and_tool_agent():
    """指摘#1: 指定外の箱への投入は成功扱いにせず拒否・差し戻しすること。"""
    from isaaclab_tutorial.planning import UnifiedToolAgent

    # 1. ClosedLoopVLMPlanner: 目標は box_red なのに box_blue しか返さない場合、done にならず failed になる
    skills_cl = _FakeSkills(box_names=("box_red", "box_blue"), objects=[("red_ball_1", (0.24, 0.10))])
    skills_cl.list_inventory_outside_boxes = lambda: {"red": 1}  # type: ignore[attr-defined]
    skills_cl.count_objects_in_box_by_category = lambda box=None: {}  # type: ignore[attr-defined]
    skills_cl.get_object_category = lambda name: "red"  # type: ignore[attr-defined]

    parsed_goal = {
        "executable": True,
        "reason": "OK",
        "target_box": "box_red",
        "target_counts": {"red": 1},
        "any_count": None,
        "needs_look_around": False,
    }
    wrong_box_decision = {
        "action": "pick_and_place",
        "target_xy": (0.24, 0.10),
        "target_box": "box_blue",
        "target_label": "red",
        "reason": "青箱へ誤選択",
    }
    planner = ClosedLoopVLMPlanner(skills_cl, mock_vlm=False, max_retries=1, verify_grasp_with_vlm=False)  # type: ignore[arg-type]
    with (
        patch("isaaclab_tutorial.planning.closed_loop_planner.get_overhead_camera_params", return_value=((0.28, 0.0, 0.65), 18.0, 20.955)),
        patch("isaaclab_tutorial.planning.closed_loop_planner.resolve_active_box", return_value=("box_red", None, torch.zeros((1, 3)), ("square", 0.12, 0.12, 0.05), [])),
        patch("isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_parse_instruction_goal", return_value=parsed_goal),
        patch("isaaclab_tutorial.planning.closed_loop_planner.ask_local_vlm_plan_step", return_value=wrong_box_decision),
    ):
        res_cl = planner.run_instruction("赤いボールを1個赤い箱に入れて")
    assert res_cl.status == "failed"
    assert len(skills_cl.pick_calls) == 0
    assert len(skills_cl.place_calls) == 0

    # 2. UnifiedToolAgent: 目標は box_red なのに box_blue を指定した pick_and_place_rl / place_in_box は wrong_target_box
    skills_ta = _FakeSkills(box_names=("box_red", "box_blue"), objects=[("red_ball_1", (0.24, 0.10))])
    skills_ta.raw_env.scene["box_red"] = SimpleNamespace(data=SimpleNamespace(root_pos_w=SimpleNamespace(torch=torch.tensor([[0.35, -0.15, 0.035]]))))
    skills_ta.raw_env.scene["box_blue"] = SimpleNamespace(data=SimpleNamespace(root_pos_w=SimpleNamespace(torch=torch.tensor([[0.35, 0.15, 0.035]]))))
    skills_ta.get_eef_pos = lambda: (0.20, 0.0, 0.15)  # type: ignore[attr-defined]
    skills_ta.observe_wrist = lambda: torch.zeros((1, 240, 320, 3), dtype=torch.uint8)  # type: ignore[attr-defined]
    skills_ta.list_inventory_outside_boxes = lambda: {"red": 1}  # type: ignore[attr-defined]
    skills_ta.count_objects_in_box_by_category = lambda box=None: {}  # type: ignore[attr-defined]
    skills_ta.get_object_category = lambda name: "red"  # type: ignore[attr-defined]

    agent = UnifiedToolAgent(
        skills_ta,
        vlm_model="gemma4:26b",
        enable_rl_tools=True,
        max_turns=3,
        validate_goal_with_vlm=True,
        verify_grasp_with_vlm=False,
    )  # type: ignore[arg-type]
    turns = [
        {
            "text": "青箱へ入れる",
            "tool_calls": [{"name": "pick_and_place_rl", "args": {"u_norm": 500, "v_norm": 500, "box_id": "box_blue"}}],
        },
        {
            "text": "完了",
            "tool_calls": [{"name": "terminate", "args": {"status": "done", "reason": "完了"}}],
        },
        {
            "text": "完了2",
            "tool_calls": [{"name": "terminate", "args": {"status": "done", "reason": "完了"}}],
        },
    ]
    with (
        patch("isaaclab_tutorial.planning.pure_llm_agent.get_overhead_camera_params", return_value=((0.28, 0.0, 0.65), 18.0, 20.955)),
        patch("isaaclab_tutorial.planning.pure_llm_agent.ask_vlm_parse_instruction_goal", return_value=parsed_goal),
        patch("isaaclab_tutorial.planning.pure_llm_agent.post_vlm_tool_turn", side_effect=turns),
    ):
        res_ta = agent.run_instruction("赤いボールを1個赤い箱に入れて")
    assert res_ta.status == "failed"
    assert len(skills_ta.place_calls) == 0
    assert any(h.get("reason") == "wrong_target_box" for h in res_ta.history)


def test_review_fix2_missing_target_label_still_runs_grasp_verification():
    """指摘#2: 複数色が残っていて target_label が欠落していても、把持後視覚確認を省略せず allowed_labels で検査すること。"""
    from isaaclab_tutorial.planning import UnifiedToolAgent

    parsed_goal = {
        "executable": True,
        "reason": "OK",
        "target_box": "box",
        "target_counts": {"red": 1, "blue": 1},
        "any_count": None,
        "needs_look_around": False,
    }

    # 1. ClosedLoopVLMPlanner
    skills_cl = _FakeSkills(
        box_names=("box",),
        objects=[("yellow_ball_1", (0.24, 0.10)), ("red_ball_1", (0.26, 0.10))],
        pick_outcomes=[
            SkillStatus(ok=True, reason="picked", details={"object": "yellow_ball_1"}),
            SkillStatus(ok=True, reason="picked", details={"object": "red_ball_1"}),
        ],
    )
    released_cl: list[object] = []
    skills_cl.observe_wrist = lambda: torch.zeros((1, 240, 320, 3), dtype=torch.uint8)  # type: ignore[attr-defined]
    skills_cl.release_at_table = lambda xy=None: (released_cl.append(xy), SkillStatus(ok=True, reason="released_at_table"))[1]  # type: ignore[attr-defined]
    skills_cl.list_inventory_outside_boxes = lambda: {"red": 1, "blue": 1, "yellow": 1}  # type: ignore[attr-defined]
    skills_cl.count_objects_in_box_by_category = lambda box=None: {}  # type: ignore[attr-defined]
    skills_cl.get_object_category = lambda name: "yellow" if "yellow" in name else "red"  # type: ignore[attr-defined]

    verify_calls_cl: list[dict] = []

    def _fake_verify_cl(**kwargs):
        verify_calls_cl.append(kwargs)
        return {"holding": True, "match": False, "observed": "yellow", "reason": "対象外の黄色"}

    planner = ClosedLoopVLMPlanner(skills_cl, mock_vlm=False, max_retries=0, verify_grasp_with_vlm=True)  # type: ignore[arg-type]
    with (
        patch("isaaclab_tutorial.planning.closed_loop_planner.get_overhead_camera_params", return_value=((0.28, 0.0, 0.65), 18.0, 20.955)),
        patch("isaaclab_tutorial.planning.closed_loop_planner.resolve_active_box", return_value=("box", None, torch.zeros((1, 3)), ("square", 0.12, 0.12, 0.05), [])),
        patch("isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_parse_instruction_goal", return_value=parsed_goal),
        patch(
            "isaaclab_tutorial.planning.closed_loop_planner.ask_local_vlm_plan_step",
            return_value={"action": "pick_and_place", "target_xy": (0.24, 0.10), "target_box": "box", "target_label": None, "reason": "ラベル省略"},
        ),
        patch("isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_verify_held_object", side_effect=_fake_verify_cl),
    ):
        res_cl = planner.run_instruction("赤1個と青1個を箱に入れて")
    assert res_cl.status == "failed"
    assert len(verify_calls_cl) == 1
    assert set(verify_calls_cl[0]["allowed_labels"]) == {"red", "blue"}
    assert len(released_cl) == 1
    assert len(skills_cl.place_calls) == 0

    # 2. UnifiedToolAgent
    skills_ta = _FakeSkills(box_names=("box",), objects=[("yellow_ball_1", (0.24, 0.10))])
    skills_ta.raw_env.scene["box"] = SimpleNamespace(data=SimpleNamespace(root_pos_w=SimpleNamespace(torch=torch.tensor([[0.35, -0.15, 0.035]]))))
    skills_ta.get_eef_pos = lambda: (0.20, 0.0, 0.15)  # type: ignore[attr-defined]
    skills_ta.observe_wrist = lambda: torch.zeros((1, 240, 320, 3), dtype=torch.uint8)  # type: ignore[attr-defined]
    released_ta: list[object] = []
    skills_ta.release_at_table = lambda xy=None: (released_ta.append(xy), SkillStatus(ok=True, reason="released_at_table"))[1]  # type: ignore[attr-defined]
    skills_ta.list_inventory_outside_boxes = lambda: {"red": 1, "blue": 1, "yellow": 1}  # type: ignore[attr-defined]
    skills_ta.count_objects_in_box_by_category = lambda box=None: {}  # type: ignore[attr-defined]
    skills_ta.get_object_category = lambda name: "yellow"  # type: ignore[attr-defined]

    verify_calls_ta: list[dict] = []

    def _fake_verify_ta(**kwargs):
        verify_calls_ta.append(kwargs)
        return {"holding": True, "match": False, "observed": "yellow", "reason": "黄色"}

    agent = UnifiedToolAgent(
        skills_ta,
        vlm_model="gemma4:26b",
        enable_rl_tools=True,
        max_turns=2,
        validate_goal_with_vlm=True,
        verify_grasp_with_vlm=True,
    )  # type: ignore[arg-type]
    turns = [
        {"text": "ラベル省略で把持", "tool_calls": [{"name": "pick_and_place_rl", "args": {"u_norm": 500, "v_norm": 500, "box_id": "box"}}]},
        {"text": "中止", "tool_calls": [{"name": "terminate", "args": {"status": "rejected", "reason": "誤把持"}}]},
    ]
    with (
        patch("isaaclab_tutorial.planning.pure_llm_agent.get_overhead_camera_params", return_value=((0.28, 0.0, 0.65), 18.0, 20.955)),
        patch("isaaclab_tutorial.planning.pure_llm_agent.ask_vlm_parse_instruction_goal", return_value=parsed_goal),
        patch("isaaclab_tutorial.planning.pure_llm_agent.post_vlm_tool_turn", side_effect=turns),
        patch("isaaclab_tutorial.planning.pure_llm_agent.ask_vlm_verify_held_object", side_effect=_fake_verify_ta),
    ):
        res_ta = agent.run_instruction("赤1個と青1個を箱に入れて")
    assert res_ta.status == "rejected"
    assert len(verify_calls_ta) == 1
    assert set(verify_calls_ta[0]["allowed_labels"]) == {"red", "blue"}
    assert len(released_ta) == 1
    assert len(skills_ta.place_calls) == 0


def test_review_fix3_release_at_table_keeps_gripper_closed_during_descent():
    """指摘#3: release_at_table の返却降下中はグリッパーを閉じたまま維持し、降下後に開くこと。"""
    from isaaclab_tutorial.planning import RobotSkills

    skills = object.__new__(RobotSkills)
    skills.get_eef_pos = lambda: (0.25, 0.10, 0.16)  # type: ignore[method-assign]
    call_log: list[tuple] = []

    def _fake_move_eef(x, y, z, *, max_steps=85, tol_m=0.010, refine_iters=3, keep_gripper_closed=None):
        call_log.append(("move_eef", round(x, 3), round(y, 3), round(z, 3), keep_gripper_closed))
        return SkillStatus(ok=True, reason="moved", steps=10)

    def _fake_set_gripper(open_gripper, hold_steps=20):
        call_log.append(("set_gripper", open_gripper, hold_steps))
        return SkillStatus(ok=True, reason="gripper_set", steps=hold_steps)

    skills.move_eef = _fake_move_eef  # type: ignore[method-assign]
    skills.set_gripper = _fake_set_gripper  # type: ignore[method-assign]

    st = RobotSkills.release_at_table(skills, (0.24, 0.12))
    assert st.ok is True
    assert call_log == [
        ("move_eef", 0.24, 0.12, 0.095, True),
        ("set_gripper", True, 20),
        ("move_eef", 0.24, 0.12, 0.16, False),
    ]


def test_review_fix4_goal_parse_error_continue_retries_validation():
    """指摘#4: 指示解析失敗後に continue を選んだ場合、検証を飛ばさず再試行すること。"""
    from isaaclab_tutorial.planning import UnifiedToolAgent

    # 1. ClosedLoopVLMPlanner
    skills_cl = _FakeSkills(box_names=("box",))
    parse_calls_cl = 0

    def _parse_then_reject(*args, **kwargs):
        nonlocal parse_calls_cl
        parse_calls_cl += 1
        if parse_calls_cl == 1:
            raise RuntimeError("transient VLM timeout")
        return {"executable": False, "reason": "意味不明な指示", "target_box": None, "target_counts": {}, "any_count": None, "needs_look_around": False}

    planner = ClosedLoopVLMPlanner(
        skills_cl,
        mock_vlm=False,
        validate_goal_with_vlm=True,
        on_limit_reached=lambda info: "continue",
    )  # type: ignore[arg-type]
    with patch("isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_parse_instruction_goal", side_effect=_parse_then_reject):
        res_cl = planner.run_instruction("あああ")
    assert parse_calls_cl == 2
    assert res_cl.status == "rejected"
    assert len(skills_cl.pick_calls) == 0

    # 2. UnifiedToolAgent
    skills_ta = _FakeSkills(box_names=("box",))
    parse_calls_ta = 0

    def _parse_then_reject_ta(*args, **kwargs):
        nonlocal parse_calls_ta
        parse_calls_ta += 1
        if parse_calls_ta == 1:
            raise RuntimeError("transient VLM timeout")
        return {"executable": False, "reason": "意味不明な指示", "target_box": None, "target_counts": {}, "any_count": None, "needs_look_around": False}

    agent = UnifiedToolAgent(
        skills_ta,
        vlm_model="gemma4:26b",
        enable_rl_tools=True,
        validate_goal_with_vlm=True,
        on_limit_reached=lambda info: "continue",
    )  # type: ignore[arg-type]
    with patch("isaaclab_tutorial.planning.pure_llm_agent.ask_vlm_parse_instruction_goal", side_effect=_parse_then_reject_ta):
        res_ta = agent.run_instruction("あああ")
    assert parse_calls_ta == 2
    assert res_ta.status == "rejected"
    assert len(skills_ta.pick_calls) == 0


def test_review_fix5_parse_grasp_verification_strict_boolean_parsing():
    """指摘#5: 文字列 'false' や holding 欠落を True と誤認しないこと。"""
    from isaaclab_tutorial.perception.vlm_client import (
        parse_grasp_verification_response,
        parse_instruction_goal_response,
    )

    r1 = parse_grasp_verification_response('{"holding": "false", "match": "true", "observed": "red", "reason": "空"}')
    assert r1["holding"] is False
    assert r1["match"] is False

    r2 = parse_grasp_verification_response('{"holding": true, "match": "false", "observed": "blue", "reason": "色違い"}')
    assert r2["holding"] is True
    assert r2["match"] is False

    r3 = parse_grasp_verification_response('{"match": true, "observed": "red", "reason": "holding欠落"}')
    assert r3["holding"] is False
    assert r3["match"] is False

    r4 = parse_grasp_verification_response(
        '{"holding": true, "match": true, "observed": "yellow", "reason": "一致と誤回答"}',
        allowed_labels=["red", "blue"],
    )
    assert r4["holding"] is True
    assert r4["match"] is False

    r5 = parse_grasp_verification_response(
        '{"holding": true, "match": true, "observed": "blue", "reason": "青を把持"}',
        allowed_labels=["red", "blue"],
    )
    assert r5["holding"] is True
    assert r5["match"] is True

    g1 = parse_instruction_goal_response(
        '{"executable": "false", "reason": "対象なし", "target_box": null, "items": [], "needs_look_around": "false"}',
        available_box_ids=["box"],
        available_inventory={"red": 1},
    )
    assert g1["executable"] is False
    assert g1["needs_look_around"] is False


def test_review_fix6_post_grasp_consecutive_vlm_errors_hit_limit():
    """指摘#6: 計画呼び出しが成功しても、把持後確認VLMエラーが連続すれば上限で停止すること。"""
    from isaaclab_tutorial.planning import UnifiedToolAgent

    parsed_goal = {
        "executable": True,
        "reason": "OK",
        "target_box": "box",
        "target_counts": {"red": 1},
        "any_count": None,
        "needs_look_around": False,
    }

    # 1. ClosedLoopVLMPlanner: max_consecutive_vlm_errors=2, max_retries=5 -> 2回目で vlm_error 停止
    skills_cl = _FakeSkills(
        box_names=("box",),
        objects=[("red_ball_1", (0.24, 0.10))],
        pick_outcomes=[
            SkillStatus(ok=True, reason="picked", details={"object": "red_ball_1"}),
            SkillStatus(ok=True, reason="picked", details={"object": "red_ball_1"}),
            SkillStatus(ok=True, reason="picked", details={"object": "red_ball_1"}),
        ],
    )
    skills_cl.observe_wrist = lambda: torch.zeros((1, 240, 320, 3), dtype=torch.uint8)  # type: ignore[attr-defined]
    skills_cl.release_at_table = lambda xy=None: SkillStatus(ok=True, reason="released_at_table")  # type: ignore[attr-defined]
    skills_cl.list_inventory_outside_boxes = lambda: {"red": 1}  # type: ignore[attr-defined]
    skills_cl.count_objects_in_box_by_category = lambda box=None: {}  # type: ignore[attr-defined]

    planner = ClosedLoopVLMPlanner(
        skills_cl,
        mock_vlm=False,
        max_retries=5,
        max_consecutive_vlm_errors=2,
        verify_grasp_with_vlm=True,
    )  # type: ignore[arg-type]
    with (
        patch("isaaclab_tutorial.planning.closed_loop_planner.get_overhead_camera_params", return_value=((0.28, 0.0, 0.65), 18.0, 20.955)),
        patch("isaaclab_tutorial.planning.closed_loop_planner.resolve_active_box", return_value=("box", None, torch.zeros((1, 3)), ("square", 0.12, 0.12, 0.05), [])),
        patch("isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_parse_instruction_goal", return_value=parsed_goal),
        patch(
            "isaaclab_tutorial.planning.closed_loop_planner.ask_local_vlm_plan_step",
            return_value={"action": "pick_and_place", "target_xy": (0.24, 0.10), "target_box": "box", "target_label": "red", "reason": "赤"},
        ),
        patch("isaaclab_tutorial.planning.closed_loop_planner.ask_vlm_verify_held_object", side_effect=RuntimeError("verify offline")),
    ):
        res_cl = planner.run_instruction("赤いボールを1個箱に入れて")
    assert res_cl.status == "vlm_error"
    assert len(skills_cl.pick_calls) == 2

    # 2. UnifiedToolAgent: max_consecutive_errors=2, max_turns=8 -> 2ターン目で vlm_error 停止
    skills_ta = _FakeSkills(
        box_names=("box",),
        objects=[("red_ball_1", (0.24, 0.10))],
        pick_outcomes=[
            SkillStatus(ok=True, reason="picked", details={"object": "red_ball_1"}),
            SkillStatus(ok=True, reason="picked", details={"object": "red_ball_1"}),
            SkillStatus(ok=True, reason="picked", details={"object": "red_ball_1"}),
        ],
    )
    skills_ta.raw_env.scene["box"] = SimpleNamespace(data=SimpleNamespace(root_pos_w=SimpleNamespace(torch=torch.tensor([[0.35, -0.15, 0.035]]))))
    skills_ta.get_eef_pos = lambda: (0.20, 0.0, 0.15)  # type: ignore[attr-defined]
    skills_ta.observe_wrist = lambda: torch.zeros((1, 240, 320, 3), dtype=torch.uint8)  # type: ignore[attr-defined]
    skills_ta.release_at_table = lambda xy=None: SkillStatus(ok=True, reason="released_at_table")  # type: ignore[attr-defined]
    skills_ta.list_inventory_outside_boxes = lambda: {"red": 1}  # type: ignore[attr-defined]
    skills_ta.count_objects_in_box_by_category = lambda box=None: {}  # type: ignore[attr-defined]

    agent = UnifiedToolAgent(
        skills_ta,
        vlm_model="gemma4:26b",
        enable_rl_tools=True,
        max_turns=8,
        max_consecutive_errors=2,
        validate_goal_with_vlm=True,
        verify_grasp_with_vlm=True,
    )  # type: ignore[arg-type]
    with (
        patch("isaaclab_tutorial.planning.pure_llm_agent.get_overhead_camera_params", return_value=((0.28, 0.0, 0.65), 18.0, 20.955)),
        patch("isaaclab_tutorial.planning.pure_llm_agent.ask_vlm_parse_instruction_goal", return_value=parsed_goal),
        patch(
            "isaaclab_tutorial.planning.pure_llm_agent.post_vlm_tool_turn",
            return_value={
                "text": "赤を掴む",
                "tool_calls": [{"name": "pick_and_place_rl", "args": {"u_norm": 500, "v_norm": 500, "box_id": "box", "expected_label": "red"}}],
            },
        ),
        patch("isaaclab_tutorial.planning.pure_llm_agent.ask_vlm_verify_held_object", side_effect=RuntimeError("verify offline")),
    ):
        res_ta = agent.run_instruction("赤いボールを1個箱に入れて")
    assert res_ta.status == "vlm_error"
    assert res_ta.turns == 2
    assert len(skills_ta.pick_calls) == 2


def test_review_fix7_phase0_approach_error_guard_and_approach_timeout():
    """指摘#7: Phase 0 で接近誤差が大きい場合は 90 ステップ超でも Phase 1 へ移らず、pick が approach_timeout を返すこと。"""
    from isaaclab_tutorial.planning import RobotSkills
    from isaaclab_tutorial.planning.vlm_state_machine import update_vlm_transport_state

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
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        scene=_FakeScene({"robot": robot, "ball": ball, "box": box}),
        cfg=SimpleNamespace(),
    )

    # 1. timer=95 でも XY 誤差 0.12m と大きい場合は Phase 0 のまま留まること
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

    # 2. timer=95 で XY/Z 誤差が 0.045m 未満なら Phase 1 へ遷移すること
    env._so101_vlm_phase_timer = torch.tensor([95], dtype=torch.long)
    with (
        patch("isaaclab_tutorial.planning.vlm_state_machine.grasp_center_w", return_value=torch.tensor([[0.26, 0.08, 0.13]])),
        patch("isaaclab_tutorial.planning.vlm_state_machine.ball_is_holding", return_value=torch.tensor([False])),
        patch("isaaclab_tutorial.planning.vlm_state_machine.compute_pregrasp_z", return_value=torch.tensor([0.135])),
        patch("isaaclab_tutorial.planning.vlm_state_machine.compute_safe_lift_z", return_value=torch.tensor([0.16])),
        patch("isaaclab_tutorial.planning.vlm_state_machine.move_arm_approach_ball_joints", return_value=torch.zeros((1, 5))),
        patch("isaaclab_tutorial.planning.vlm_state_machine.ball_height", return_value=torch.tensor([0.06])),
        patch("isaaclab_tutorial.planning.vlm_state_machine.ball_lift_min_height", return_value=torch.tensor([0.08])),
    ):
        update_vlm_transport_state(env)
    assert int(env._so101_vlm_phase[0].item()) == 1

    # 3. RobotSkills.pick が Phase 0 のまま approach_timeout を超えると approach_timeout を返すこと
    skills = object.__new__(RobotSkills)
    skills.raw_env = env
    env._so101_vlm_phase[:] = 0
    skills.find_nearest_tabletop_object = lambda xy, exclude_in_box=True: ("ball", 0.01)  # type: ignore[method-assign]
    skills._step_once = lambda: True  # type: ignore[method-assign]
    with patch("isaaclab_tutorial.planning.skills.ensure_vlm_state"):
        st = RobotSkills.pick(skills, (0.28, 0.08), approach_timeout=5, grasp_timeout=10, lift_timeout=10)
    assert st.ok is False
    assert st.reason == "approach_timeout"
    assert st.steps == 6

