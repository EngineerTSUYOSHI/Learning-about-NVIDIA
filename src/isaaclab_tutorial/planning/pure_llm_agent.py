"""Pure LLM ツール呼び出しロボットエージェント（RL モデルなし・比較検証用）。

RL を使わず、LLM が俯瞰＋手首カメラ画像と手先座標を見ながら
``move_to_pixel`` / ``move_eef`` / ``move_eef_delta`` / ``set_gripper`` / ``go_home`` / ``look_around`` / ``terminate``
を呼び出して直接制御するシンプルなマルチターンループ。

※主軸の VLM + RL 制御（``--closed_loop`` / ``--tool_calling --checkpoint ...``）は
  実機互換 Set-of-Mark 方式の ``SimpleRobotAgent``（``closed_loop_planner.py``）へ一本化済み。
"""

from __future__ import annotations

import base64
import io
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from isaaclab_tutorial.perception import (
    get_overhead_camera_params,
    post_vlm_messages,
    post_vlm_tool_turn,
)
from isaaclab_tutorial.tasks.place_vial.mdp.task import discover_scene_boxes

from .skills import RobotSkills

BASE_TOOLS: tuple[str, ...] = (
    "move_eef",
    "move_eef_delta",
    "move_to_pixel",
    "set_gripper",
    "go_home",
    "look_around",
    "terminate",
    "done",
    "reject",
)

RL_TOOLS: tuple[str, ...] = (
    "rl_pick",
    "place_in_box",
    "pick_and_place_rl",
)

VALID_TOOLS: tuple[str, ...] = BASE_TOOLS + RL_TOOLS


def build_tool_schemas(*, enable_rl_tools: bool = False) -> list[dict[str, object]]:
    """ネイティブ Function Calling（Ollama / Gemini / OpenAI 共通）用のツールスキーマ一覧を返す。"""
    schemas: list[dict[str, object]] = [
        {
            "name": "look_around",
            "description": "Move the robot arm aside to inspect blind spots under/behind the arm.",
            "parameters": {"type": "object", "properties": {}},
        },
        {
            "name": "go_home",
            "description": "Return the robot arm to the home pose and open the gripper.",
            "parameters": {"type": "object", "properties": {}},
        },
        {
            "name": "move_to_pixel",
            "description": "Move the gripper tip to normalized overhead camera (Image 1) pixel (u_norm, v_norm in 0..1000) at height z [m].",
            "parameters": {
                "type": "object",
                "properties": {
                    "u_norm": {"type": "number"},
                    "v_norm": {"type": "number"},
                    "z": {"type": "number"},
                },
                "required": ["u_norm", "v_norm", "z"],
            },
        },
        {
            "name": "move_eef",
            "description": "Move the gripper tip directly to robot-base 3D coordinates (x, y, z) in meters.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "z": {"type": "number"},
                },
                "required": ["x", "y", "z"],
            },
        },
        {
            "name": "move_eef_delta",
            "description": "Fine-adjust the gripper tip by relative offset (dx, dy, dz) in meters.",
            "parameters": {
                "type": "object",
                "properties": {
                    "dx": {"type": "number"},
                    "dy": {"type": "number"},
                    "dz": {"type": "number"},
                },
            },
        },
        {
            "name": "set_gripper",
            "description": "Open or close the gripper jaws.",
            "parameters": {
                "type": "object",
                "properties": {
                    "state": {"type": "string", "enum": ["open", "close"]},
                },
                "required": ["state"],
            },
        },
        {
            "name": "terminate",
            "description": "Finish when all requested objects are placed (status='done') or the instruction is impossible/nonsensical (status='rejected').",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["done", "rejected"]},
                    "reason": {"type": "string"},
                },
                "required": ["status", "reason"],
            },
        },
    ]

    if enable_rl_tools:
        rl_schemas: list[dict[str, object]] = [
            {
                "name": "rl_pick",
                "description": "Grasp and lift the object at Image 1 normalized coordinates (u_norm, v_norm) with RL.",
                "parameters": {
                    "type": "object",
                    "properties": {"u_norm": {"type": "number"}, "v_norm": {"type": "number"}},
                    "required": ["u_norm", "v_norm"],
                },
            },
            {
                "name": "place_in_box",
                "description": "Place the currently held object into box_id.",
                "parameters": {
                    "type": "object",
                    "properties": {"box_id": {"type": "string"}},
                    "required": ["box_id"],
                },
            },
            {
                "name": "pick_and_place_rl",
                "description": "Grasp the object at (u_norm, v_norm) with RL and place it into box_id.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "u_norm": {"type": "number"},
                        "v_norm": {"type": "number"},
                        "box_id": {"type": "string"},
                    },
                    "required": ["u_norm", "v_norm", "box_id"],
                },
            },
        ]
        return rl_schemas + schemas

    return schemas


@dataclass
class PureLLMAgentResult:
    """Pure LLM ツールエージェントの 1 指示あたりの実行結果。"""

    status: str  # "done" | "rejected" | "max_turns" | "vlm_error" | "reprompt" | "stopped"
    reason: str
    turns: int = 0
    tool_calls: int = 0
    completed_placements: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)


def pixel_norm_to_local_xy(
    u_norm: float,
    v_norm: float,
    z: float,
    *,
    cam_pos: tuple[float, float, float],
    focal_length: float,
    horizontal_aperture: float,
    img_w: int = 640,
    img_h: int = 480,
) -> tuple[float, float]:
    """俯瞰画像の正規化座標 ``(u_norm, v_norm)`` (0..1000) と高さ ``z`` [m] から机上ローカル XY [m] を算出する。"""
    u = float(u_norm) / 1000.0 * img_w
    v = float(v_norm) / 1000.0 * img_h
    dz = max(cam_pos[2] - float(z), 0.1)
    fx = (focal_length / horizontal_aperture) * img_w
    dx_cam = (u - 0.5 * img_w) / fx * dz
    dy_cam = (v - 0.5 * img_h) / fx * dz
    return (cam_pos[0] - dy_cam, cam_pos[1] - dx_cam)


def parse_tool_call_response(
    content: str,
    *,
    allowed_tools: tuple[str, ...] = VALID_TOOLS,
) -> dict[str, Any]:
    """LLM の JSON 応答からツール呼び出し（単一または複数ステップ配列）をパースする。"""
    json_match = re.search(r"\{.*\}", content, re.DOTALL)
    if not json_match:
        raise ValueError(f"LLM 応答から JSON を抽出できませんでした: {content!r}")
    data = json.loads(json_match.group(0))
    thought = str(data.get("thought", data.get("reason", ""))).strip()

    raw_calls = data.get("calls")
    if isinstance(raw_calls, list) and raw_calls:
        calls: list[dict[str, Any]] = []
        for item in raw_calls:
            if not isinstance(item, dict):
                continue
            tname = str(item.get("tool", item.get("name", ""))).strip().lower()
            if tname not in allowed_tools:
                raise ValueError(f"不明または未許可のツール名です: {tname!r} (許可: {allowed_tools})")
            targs = item.get("args") if isinstance(item.get("args"), dict) else {}
            calls.append({"tool": tname, "args": targs})
        if not calls:
            raise ValueError(f"有効なツール呼び出しがありません: {data!r}")
        return {"thought": thought, "calls": calls}

    tname = str(data.get("tool", data.get("name", ""))).strip().lower()
    if tname not in allowed_tools:
        raise ValueError(f"不明または未許可のツール名です: {tname!r} (許可: {allowed_tools})")
    targs = data.get("args") if isinstance(data.get("args"), dict) else {}
    if tname in ("done", "reject", "terminate") and "reason" not in targs and thought:
        targs = {**targs, "reason": thought}
    return {"thought": thought, "calls": [{"tool": tname, "args": targs}]}


class PureLLMToolAgent:
    """RL なしで手先移動・グリッパー開閉を直接指示するシンプル Pure LLM エージェント。"""

    def __init__(
        self,
        skills: RobotSkills,
        *,
        vlm_url: str = "http://localhost:11434/api/chat",
        vlm_model: str = "gemma4:12b",
        vlm_provider: str | None = None,
        mock_vlm: bool = False,
        max_turns: int = 12,
        enable_rl_tools: bool = False,
        use_native_tools: bool = True,
        max_image_turns: int = 1,
        max_consecutive_errors: int = 2,
        on_limit_reached: Callable[[dict[str, Any]], str] | None = None,
    ) -> None:
        self.skills = skills
        self.vlm_url = vlm_url
        self.vlm_model = vlm_model
        self.vlm_provider = vlm_provider
        self.mock_vlm = mock_vlm
        self.max_turns = max(1, int(max_turns))
        self.enable_rl_tools = enable_rl_tools
        self.use_native_tools = use_native_tools
        self.max_image_turns = max(1, int(max_image_turns))
        self.max_consecutive_errors = max(1, int(max_consecutive_errors))
        self.on_limit_reached = on_limit_reached

    def _encode_rgb(self, rgb_tensor, *, draw_grid: bool = False, draw_crosshair: bool = False) -> tuple[str, int, int]:
        import numpy as np
        from PIL import Image, ImageDraw

        img_np = rgb_tensor[0, ..., :3].detach().cpu().numpy()
        if img_np.dtype != np.uint8:
            img_np = np.clip(img_np * 255.0, 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(img_np)
        w, h = pil_img.size
        if draw_grid:
            draw = ImageDraw.Draw(pil_img)
            for tick in (200, 400, 500, 600, 800):
                px = int(round(tick / 1000.0 * w))
                py = int(round(tick / 1000.0 * h))
                draw.line([(px, 0), (px, h)], fill=(255, 255, 0), width=1)
                draw.line([(0, py), (w, py)], fill=(255, 255, 0), width=1)
                draw.text((min(px + 2, w - 28), 4), str(tick), fill=(255, 255, 0))
                draw.text((4, min(py + 2, h - 14)), str(tick), fill=(255, 255, 0))
        if draw_crosshair:
            draw = ImageDraw.Draw(pil_img)
            cx, cy = w // 2, h // 2
            draw.line([(cx - 18, cy), (cx + 18, cy)], fill=(255, 60, 60), width=2)
            draw.line([(cx, cy - 18), (cx, cy + 18)], fill=(255, 60, 60), width=2)
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii"), w, h

    def _build_system_prompt(self, instruction: str, box_info: list[str], has_wrist: bool) -> str:
        wrist_note = "Image 2 is the wrist camera (red crosshair = gripper center).\n" if has_wrist else ""
        return (
            "You control an SO-101 robot arm directly via tools (NO RL policy).\n"
            f"Destination boxes: {', '.join(box_info) or 'box'}.\n"
            f"Image 1 is the top-down overhead camera with 0..1000 yellow grid.\n{wrist_note}"
            f'User instruction: "{instruction}"\n'
            "Rules:\n"
            "1. If the instruction is nonsensical or impossible, IMMEDIATELY call terminate(status='rejected', reason='<Japanese>').\n"
            "2. Otherwise move above the target (move_to_pixel z=0.12), refine with move_eef_delta, descend (z=0.055), "
            "set_gripper('close'), lift (z=0.16), move over the box, release, go_home, verify visually, then call terminate(status='done').\n"
            "Respond via tool call or JSON: "
            '{"thought": "<Japanese>", "calls": [{"tool": "<name>", "args": {...}}]}'
        )

    def _decide_next_calls(
        self,
        conversation: list[dict[str, object]],
        schemas: list[dict[str, object]],
        turn: int,
    ) -> dict[str, Any]:
        allowed = BASE_TOOLS
        if self.use_native_tools:
            resp = post_vlm_tool_turn(
                conversation,
                tools=schemas,
                vlm_url=self.vlm_url,
                vlm_model=self.vlm_model,
                vlm_provider=self.vlm_provider,
                timeout=120,
            )
            native_calls = resp.get("tool_calls") or []
            raw_text = str(resp.get("text", "")).strip()
            if native_calls:
                calls = []
                for tc in native_calls:
                    tname = str(tc.get("name", "")).strip().lower()
                    if tname not in allowed:
                        raise ValueError(f"未許可ツール: {tname!r}")
                    calls.append({"tool": tname, "args": dict(tc.get("args") or {})})
                summary = json.dumps({"thought": raw_text, "calls": calls}, ensure_ascii=False)
                print(f"[PureLLM NativeTool turn={turn}] {summary}")
                conversation.append({"role": "assistant", "text": summary})
                return {"thought": raw_text, "calls": calls}
            print(f"[PureLLM 応答 turn={turn}] {raw_text}")
            conversation.append({"role": "assistant", "text": raw_text})
            return parse_tool_call_response(raw_text, allowed_tools=allowed)

        raw_text = post_vlm_messages(
            conversation,
            vlm_url=self.vlm_url,
            vlm_model=self.vlm_model,
            vlm_provider=self.vlm_provider,
            timeout=120,
        )
        print(f"[PureLLM 応答 turn={turn}] {raw_text}")
        conversation.append({"role": "assistant", "text": raw_text})
        return parse_tool_call_response(raw_text, allowed_tools=allowed)

    def _ask_limit_action(self, *, kind: str, reason: str, turns: int, completed: int) -> str:
        if self.on_limit_reached is None:
            return "abort"
        choice = self.on_limit_reached({"kind": kind, "reason": reason, "turns": turns, "completed": completed})
        return str(choice or "abort").strip().lower()

    def _mock_decide(self, turn: int) -> dict[str, Any]:
        env = self.skills.raw_env
        origins = env.scene.env_origins[0]
        box_names = discover_scene_boxes(env)
        bx, by = 0.35, -0.15
        if box_names and box_names[0] in env.scene:
            bp = env.scene[box_names[0]].data.root_pos_w.torch[0] - origins
            bx, by = float(bp[0]), float(bp[1])
        if turn == 1:
            return {
                "thought": "モック: 接近して把持",
                "calls": [
                    {"tool": "set_gripper", "args": {"state": "open"}},
                    {"tool": "move_eef", "args": {"x": 0.25, "y": 0.08, "z": 0.13}},
                    {"tool": "move_eef", "args": {"x": 0.25, "y": 0.08, "z": 0.06}},
                    {"tool": "set_gripper", "args": {"state": "close"}},
                ],
            }
        if turn == 2:
            return {
                "thought": "モック: 箱上へ運んで解放",
                "calls": [
                    {"tool": "move_eef", "args": {"x": bx, "y": by, "z": 0.16}},
                    {"tool": "move_eef", "args": {"x": bx, "y": by, "z": 0.10}},
                    {"tool": "set_gripper", "args": {"state": "open"}},
                    {"tool": "go_home", "args": {}},
                ],
            }
        return {"thought": "モック完了", "calls": [{"tool": "terminate", "args": {"status": "done", "reason": "モック完了"}}]}

    def run_instruction(self, instruction: str) -> PureLLMAgentResult:
        """自然文指示を Pure LLM マルチターンツール呼び出しで実行する。"""
        history: list[dict[str, Any]] = []
        total_tool_calls = 0
        consecutive_errors = 0
        env = self.skills.raw_env
        origins = env.scene.env_origins[0]
        schemas = build_tool_schemas(enable_rl_tools=False)
        cam_pos, focal_length, horizontal_aperture = get_overhead_camera_params(env)

        home_st = self.skills.go_home()
        if not home_st.ok:
            return PureLLMAgentResult(status="stopped", reason=home_st.reason, history=history)

        conversation: list[dict[str, object]] = []
        last_turn_results: list[dict[str, Any]] = []
        turn = 0
        turn_budget = self.max_turns

        while True:
            if turn >= turn_budget:
                msg = f"最大ターン数（{turn_budget}）に達しました。"
                choice = self._ask_limit_action(kind="turn_limit", reason=msg, turns=turn, completed=0)
                if choice == "continue":
                    turn_budget += max(4, self.max_turns // 2)
                elif choice == "reprompt":
                    return PureLLMAgentResult("reprompt", msg, turn, total_tool_calls, 0, history)
                elif choice == "reset":
                    return PureLLMAgentResult("reset", msg, turn, total_tool_calls, 0, history)
                elif choice == "quit":
                    return PureLLMAgentResult("stopped", "ユーザー終了", turn, total_tool_calls, 0, history)
                else:
                    return PureLLMAgentResult("max_turns", msg, turn, total_tool_calls, 0, history)

            turn += 1
            rgb = self.skills.observe()
            img_b64, img_w, img_h = self._encode_rgb(rgb, draw_grid=True)
            images_b64 = [img_b64]
            observe_wrist = getattr(self.skills, "observe_wrist", None)
            wrist_rgb = observe_wrist() if callable(observe_wrist) else None
            if wrist_rgb is not None:
                wrist_b64, _, _ = self._encode_rgb(wrist_rgb, draw_crosshair=True)
                images_b64.append(wrist_b64)
            eef_xyz = self.skills.get_eef_pos()
            gripper_open = bool(getattr(env, "_so101_vlm_gripper_open", [True])[0])

            box_info = []
            for bname in discover_scene_boxes(env):
                if bname in env.scene:
                    bp = env.scene[bname].data.root_pos_w.torch[0] - origins
                    box_info.append(f"{bname}@(x={float(bp[0]):.2f},y={float(bp[1]):.2f})")

            if self.mock_vlm:
                decision = self._mock_decide(turn)
            else:
                if not conversation:
                    conversation.append(
                        {"role": "system", "text": self._build_system_prompt(instruction, box_info, wrist_rgb is not None)}
                    )
                user_text = (
                    f"[Turn {turn}/{turn_budget}] Instruction: \"{instruction}\"\n"
                    f"EEF [m]: x={eef_xyz[0]:.3f}, y={eef_xyz[1]:.3f}, z={eef_xyz[2]:.3f}, "
                    f"gripper={'open' if gripper_open else 'closed'}\n"
                    f"Last results: {json.dumps(last_turn_results, ensure_ascii=False)}"
                )
                conversation.append({"role": "user", "text": user_text, "images": images_b64})
                user_indices = [i for i, m in enumerate(conversation) if m.get("role") == "user"]
                for old_idx in user_indices[: -self.max_image_turns]:
                    conversation[old_idx] = {"role": "user", "text": conversation[old_idx]["text"], "images": []}
                try:
                    decision = self._decide_next_calls(conversation, schemas, turn)
                    consecutive_errors = 0
                except Exception as err:
                    if conversation and conversation[-1].get("role") == "user":
                        conversation.pop()
                    consecutive_errors += 1
                    history.append({"turn": turn, "event": "llm_error", "error": str(err)})
                    last_turn_results = [{"event": "llm_error", "error": str(err)}]
                    if consecutive_errors >= self.max_consecutive_errors:
                        msg = f"LLM 応答エラーが {consecutive_errors} 回連続しました: {err}"
                        choice = self._ask_limit_action(kind="vlm_error", reason=msg, turns=turn, completed=0)
                        if choice == "continue":
                            consecutive_errors = 0
                            turn_budget += 4
                            continue
                        if choice == "reprompt":
                            return PureLLMAgentResult("reprompt", msg, turn, total_tool_calls, 0, history)
                        if choice == "reset":
                            return PureLLMAgentResult("reset", msg, turn, total_tool_calls, 0, history)
                        if choice == "quit":
                            return PureLLMAgentResult("stopped", "ユーザー終了", turn, total_tool_calls, 0, history)
                        return PureLLMAgentResult("vlm_error", msg, turn, total_tool_calls, 0, history)
                    continue

            last_turn_results = []
            for call in decision["calls"]:
                tool = call["tool"]
                args = call.get("args") or {}
                total_tool_calls += 1

                if tool in ("terminate", "done", "reject"):
                    if tool == "terminate":
                        raw_st = str(args.get("status", "done")).strip().lower()
                        final_status = "rejected" if raw_st in ("reject", "rejected") else "done"
                    else:
                        final_status = "rejected" if tool == "reject" else "done"
                    reason = str(args.get("reason", decision.get("thought") or ("実行不可" if final_status == "rejected" else "完了")))
                    history.append({"turn": turn, "tool": tool, "status": final_status, "reason": reason})
                    return PureLLMAgentResult(final_status, reason, turn, total_tool_calls, 0, history)

                if tool == "move_eef":
                    st = self.skills.move_eef(float(args["x"]), float(args["y"]), float(args["z"]))
                elif tool == "move_eef_delta":
                    st = self.skills.move_eef_delta(float(args.get("dx", 0.0)), float(args.get("dy", 0.0)), float(args.get("dz", 0.0)))
                elif tool == "move_to_pixel":
                    z = float(args.get("z", 0.12))
                    tx, ty = pixel_norm_to_local_xy(
                        float(args["u_norm"]),
                        float(args["v_norm"]),
                        z,
                        cam_pos=cam_pos,
                        focal_length=focal_length,
                        horizontal_aperture=horizontal_aperture,
                        img_w=img_w,
                        img_h=img_h,
                    )
                    st = self.skills.move_eef(tx, ty, z)
                elif tool == "set_gripper":
                    st = self.skills.set_gripper(open_gripper=(str(args.get("state", "open")).strip().lower() != "close"))
                elif tool == "go_home":
                    st = self.skills.go_home()
                elif tool == "look_around":
                    st = self.skills.look_around()
                else:
                    continue

                entry = {"turn": turn, "tool": tool, "args": args, "ok": st.ok, "reason": st.reason, "details": st.details}
                history.append(entry)
                last_turn_results.append(entry)
                if st.reason == "sim_stopped":
                    return PureLLMAgentResult("stopped", "sim_stopped", turn, total_tool_calls, 0, history)


UnifiedToolAgent = PureLLMToolAgent
