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
    planner = ClosedLoopVLMPlanner(skills, mock_vlm=False)  # type: ignore[arg-type]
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

    planner = ClosedLoopVLMPlanner(skills, vlm_provider="gemini", mock_vlm=False, max_placements=4)  # type: ignore[arg-type]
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
    assert "Total completed placements: 1" in str(captured_calls[1]["turn_feedback"])
    assert "Total completed placements: 3" in str(captured_calls[3]["turn_feedback"])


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
        {"text": "1個目をRLで把持", "tool_calls": [{"name": "rl_pick", "args": {"u_norm": 500, "v_norm": 500}}]},
        {"text": "箱へ投入", "tool_calls": [{"name": "place_in_box", "args": {"box_id": "box"}}]},
        {
            "text": "2個目を一気通貫で投入",
            "tool_calls": [{"name": "pick_and_place_rl", "args": {"u_norm": 500, "v_norm": 500, "box_id": "box"}}],
        },
        {"text": "完了したので終了", "tool_calls": [{"name": "terminate", "args": {"status": "done", "reason": "2個投入完了"}}]},
    ]

    agent = UnifiedToolAgent(skills, vlm_model="gemma4:26b", enable_rl_tools=True, max_turns=8)  # type: ignore[arg-type]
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
