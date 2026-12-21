"""Pure LLM Tool-Calling ロボットエージェント（Step 2: RL モデル非依存・LLM-as-a-Policy）。

GPT-6 Astra / Gemini Robotics ER の「VLA・RL を使わず汎用 LLM がツール呼び出しで直接ロボットを操作する」
アプローチを、本リポジトリの SO-101 ワークテーブル環境上で検証するためのエージェント実装。

利用可能なツール:
  - ``move_eef(x, y, z)``: ローカル 3D 座標 [m] へ手先を移動
  - ``move_to_pixel(u_norm, v_norm, z)``: 俯瞰画像の正規化ピクセル (0..1000) と高さ z [m] へ移動
  - ``set_gripper(state)``: ``"open"`` または ``"close"`` でグリッパーを開閉
  - ``go_home()``: ホーム姿勢へ退避（視界クリア）
  - ``look_around()``: アームを横へ大きく退避して直下を確認
  - ``done(reason)`` / ``reject(reason)``: タスク完了または実行不可として終了
"""

from __future__ import annotations

import base64
import io
import json
import re
from dataclasses import dataclass, field
from typing import Any

from isaaclab_tutorial.perception import get_overhead_camera_params, post_vlm_messages
from isaaclab_tutorial.tasks.place_vial.mdp.task import discover_scene_boxes

from .skills import RobotSkills

VALID_TOOLS: tuple[str, ...] = (
    "move_eef",
    "move_eef_delta",
    "move_to_pixel",
    "set_gripper",
    "go_home",
    "look_around",
    "done",
    "reject",
)


@dataclass
class PureLLMAgentResult:
    """Pure LLM ツール呼び出しエージェントの 1 指示あたりの実行結果。"""

    status: str  # "done" | "rejected" | "max_turns" | "stopped"
    reason: str
    turns: int = 0
    tool_calls: int = 0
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


def parse_tool_call_response(content: str) -> dict[str, Any]:
    """LLM の JSON 応答からツール呼び出し（単一または複数ステップ配列）をパースする。

    許容形式:
      - ``{"tool": "move_eef", "args": {"x": 0.28, "y": 0.04, "z": 0.12}, "thought": "..."}``
      - ``{"calls": [{"tool": "...", "args": {...}}, ...], "thought": "..."}``
    """
    json_match = re.search(r"\{.*\}", content, re.DOTALL)
    if not json_match:
        raise ValueError(f"Pure LLM 応答から JSON を抽出できませんでした: {content!r}")
    data = json.loads(json_match.group(0))
    thought = str(data.get("thought", data.get("reason", ""))).strip()

    raw_calls = data.get("calls")
    if isinstance(raw_calls, list) and raw_calls:
        calls: list[dict[str, Any]] = []
        for item in raw_calls:
            if not isinstance(item, dict):
                continue
            tname = str(item.get("tool", "")).strip().lower()
            if tname not in VALID_TOOLS:
                raise ValueError(f"不明なツール名です: {tname!r} (許可: {VALID_TOOLS})")
            targs = item.get("args") if isinstance(item.get("args"), dict) else {}
            calls.append({"tool": tname, "args": targs})
        if not calls:
            raise ValueError(f"有効なツール呼び出しがありません: {data!r}")
        return {"thought": thought, "calls": calls}

    tname = str(data.get("tool", "")).strip().lower()
    if tname not in VALID_TOOLS:
        raise ValueError(f"不明なツール名です: {tname!r} (許可: {VALID_TOOLS})")
    targs = data.get("args") if isinstance(data.get("args"), dict) else {}
    if tname in ("done", "reject") and "reason" not in targs and thought:
        targs = {**targs, "reason": thought}
    return {"thought": thought, "calls": [{"tool": tname, "args": targs}]}


class PureLLMToolAgent:
    """RL モデルを使わず、LLM のツール呼び出しループのみでロボットを操作するエージェント。"""

    def __init__(
        self,
        skills: RobotSkills,
        *,
        vlm_url: str = "http://localhost:11434/api/chat",
        vlm_model: str = "gemma4:12b",
        vlm_provider: str | None = None,
        mock_vlm: bool = False,
        max_turns: int = 12,
    ) -> None:
        self.skills = skills
        self.vlm_url = vlm_url
        self.vlm_model = vlm_model
        self.vlm_provider = vlm_provider
        self.mock_vlm = mock_vlm
        self.max_turns = max_turns

    def _encode_rgb(
        self,
        rgb_tensor,
        *,
        draw_grid: bool = False,
        draw_crosshair: bool = False,
    ) -> tuple[str, int, int]:
        import numpy as np
        from PIL import Image, ImageDraw

        img_np = rgb_tensor[0, ..., :3].detach().cpu().numpy()
        if img_np.dtype != np.uint8:
            img_np = np.clip(img_np * 255.0, 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(img_np)
        w, h = pil_img.size
        if draw_grid:
            draw = ImageDraw.Draw(pil_img)
            for val in range(100, 1000, 100):
                px = int(round(val / 1000.0 * w))
                py = int(round(val / 1000.0 * h))
                draw.line([(px, 0), (px, h)], fill=(255, 255, 0), width=1)
                draw.line([(0, py), (w, py)], fill=(255, 255, 0), width=1)
                draw.text((px + 2, 2), str(val), fill=(255, 255, 0))
                draw.text((2, py + 2), str(val), fill=(255, 255, 0))
        if draw_crosshair:
            draw = ImageDraw.Draw(pil_img)
            # 実測キャリブレーション済みの手首カメラ上の爪中心位置 (u≈590, v≈680) に赤十字を描画
            cx, cy = int(round(w * 0.59)), int(round(h * 0.68))
            draw.line([(cx, 0), (cx, h)], fill=(255, 60, 60), width=1)
            draw.line([(0, cy), (w, cy)], fill=(255, 60, 60), width=1)
            r = 16
            draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], outline=(255, 60, 60), width=2)
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii"), w, h

    def _build_initial_manual(self, instruction: str, box_info: list[str], has_wrist_view: bool) -> str:
        """Turn 1 に渡すロボット操作マニュアル（座標軸・寸法・手首カメラ軸対応・ツール仕様）。"""
        wrist_manual = (
            "- Image 2 (Wrist camera): mounted on the gripper looking down at the jaws and tabletop. "
            "A RED CROSSHAIR marks the exact center between the gripper jaws.\n"
            "  - In Image 2: if the target ball appears ABOVE the crosshair, move forward (+dx); BELOW -> (-dx); "
            "LEFT -> (+dy); RIGHT -> (-dy). Adjust in small 0.015~0.03m steps via move_eef_delta until the ball sits inside the red circle.\n"
            if has_wrist_view
            else ""
        )
        return (
            "=== ROBOT OPERATION MANUAL (SO-101 6-DOF ARM, NO RL/VLA) ===\n"
            "1. Coordinate System (meters, robot-base frame):\n"
            "   - +X: forward away from robot base (UP in Image 1)\n"
            "   - -X: backward toward robot base (DOWN in Image 1)\n"
            "   - +Y: robot's left (LEFT in Image 1)\n"
            "   - -Y: robot's right (RIGHT in Image 1)\n"
            "   - +Z: upward, -Z: downward (tabletop surface z=0.035m)\n"
            "2. Physical Dimensions:\n"
            "   - Target ball diameter: ~0.05m (ball center z=0.060m, top z=0.085m)\n"
            "   - Safe hover height above ball: z=0.12m; grasping height (jaws around ball center): z=0.055m\n"
            "   - Safe transport height above boxes: z=0.16m; box release height: z=0.10m\n"
            "   - Workspace bounds: x in [0.14, 0.44], y in [-0.26, 0.26], z in [0.038, 0.28]\n"
            "3. Camera Views:\n"
            "- Image 1 (Overhead camera): top-down view with yellow 0..1000 coordinate grid (u_norm left->right, v_norm top->bottom).\n"
            f"{wrist_manual}"
            f"4. Known Boxes on Table: {', '.join(box_info)}\n"
            "5. Available Tools (return 1 tool or a short sequence in 'calls'):\n"
            '- move_to_pixel: {"u_norm": 0..1000, "v_norm": 0..1000, "z": 0.055..0.24}\n'
            '- move_eef: {"x": 0.14..0.44, "y": -0.26..0.26, "z": 0.055..0.24}\n'
            '- move_eef_delta: {"dx": -0.08..0.08, "dy": -0.08..0.08, "dz": -0.08..0.08}\n'
            '- set_gripper: {"state": "open" | "close"}\n'
            "- go_home: {}\n"
            "- look_around: {}\n"
            '- done: {"reason": "short Japanese summary"}\n'
            '- reject: {"reason": "short Japanese reason"}\n'
            "6. Step-by-Step Procedure:\n"
            "   Step A: Read (u_norm, v_norm) of the target ball OUTSIDE the box from Image 1 yellow grid, open gripper, move_to_pixel(z=0.12).\n"
            "   Step B: Look at Image 2 (red crosshair) & compare with previous turn. Use move_eef_delta(dx, dy, 0) to center the ball in the red circle.\n"
            "   Step C: Once centered, descend to z=0.055 (keeping the same x, y), call set_gripper('close'), then lift to z=0.16.\n"
            "   Step D: Check tool result 'holding': if holding=false, DO NOT repeat the same coordinates—open gripper, lift or go_home, check where the ball shifted, and adjust.\n"
            "   Step E: If holding=true, move above an empty slot in the target box (z=0.16), lower to z=0.10, set_gripper('open'), go_home, visually verify, then call done.\n\n"
            f'User instruction: "{instruction}"\n'
            'Always respond ONLY with JSON: {"thought": "<short Japanese reasoning>", "calls": [{"tool": "<name>", "args": {...}}]}'
        )

    def _build_turn_update(
        self,
        turn: int,
        eef_xyz: tuple[float, float, float],
        gripper_open: bool,
        last_results: list[dict[str, Any]],
    ) -> str:
        res_text = json.dumps(last_results, ensure_ascii=False) if last_results else "[]"
        return (
            f"[Turn {turn}/{self.max_turns} Observation]\n"
            f"Current EEF [m]: x={eef_xyz[0]:.3f}, y={eef_xyz[1]:.3f}, z={eef_xyz[2]:.3f}, "
            f"gripper={'open' if gripper_open else 'closed'}\n"
            f"Previous turn tool results: {res_text}\n"
            "Compare the new images with your previous turn and decide the next tool call(s) in JSON only."
        )

    def _mock_decide(self, turn: int) -> dict[str, Any]:
        """``--mock_vlm`` 用の決定論的ツールシーケンス（オフライン検証用）。"""
        env = self.skills.raw_env
        origins = env.scene.env_origins[0]
        remaining = self.skills.list_remaining_objects_outside_boxes()
        box_names = discover_scene_boxes(env)
        b_pos = env.scene[box_names[0]].data.root_pos_w.torch[0] - origins
        bx, by = float(b_pos[0]), float(b_pos[1])

        if turn == 1 and remaining:
            _, (ox, oy) = remaining[0]
            return {
                "thought": "モック: 対象物の真上へ移動して開いた爪で降下・把持します。",
                "calls": [
                    {"tool": "set_gripper", "args": {"state": "open"}},
                    {"tool": "move_eef", "args": {"x": ox, "y": oy, "z": 0.13}},
                    {"tool": "move_eef", "args": {"x": ox, "y": oy, "z": 0.060}},
                    {"tool": "set_gripper", "args": {"state": "close"}},
                ],
            }
        if turn == 2:
            return {
                "thought": "モック: 持ち上げて箱上へ運搬しリリースします。",
                "calls": [
                    {"tool": "move_eef", "args": {"x": bx, "y": by, "z": 0.16}},
                    {"tool": "move_eef", "args": {"x": bx, "y": by, "z": 0.10}},
                    {"tool": "set_gripper", "args": {"state": "open"}},
                    {"tool": "go_home", "args": {}},
                ],
            }
        return {"thought": "モック完了", "calls": [{"tool": "done", "args": {"reason": "モックツール実行完了"}}]}

    def run_instruction(self, instruction: str) -> PureLLMAgentResult:
        """自然文指示を Pure LLM のツール呼び出しループで実行する。"""
        history: list[dict[str, Any]] = []
        total_tool_calls = 0
        env = self.skills.raw_env
        origins = env.scene.env_origins[0]

        home_st = self.skills.go_home()
        if not home_st.ok:
            return PureLLMAgentResult(status="stopped", reason=home_st.reason, history=history)

        cam_pos, focal_length, horizontal_aperture = get_overhead_camera_params(env)
        conversation: list[dict[str, object]] = []
        last_turn_results: list[dict[str, Any]] = []

        for turn in range(1, self.max_turns + 1):
            rgb = self.skills.observe()
            img_b64, img_w, img_h = self._encode_rgb(rgb, draw_grid=True)
            images_b64: list[str] = [img_b64]
            wrist_rgb = self.skills.observe_wrist()
            has_wrist = wrist_rgb is not None
            if wrist_rgb is not None:
                wrist_b64, _, _ = self._encode_rgb(wrist_rgb, draw_crosshair=True)
                images_b64.append(wrist_b64)
            eef_xyz = self.skills.get_eef_pos()
            gripper_open = bool(getattr(env, "_so101_vlm_gripper_open", [True])[0])

            box_info: list[str] = []
            for bname in discover_scene_boxes(env):
                bp = env.scene[bname].data.root_pos_w.torch[0] - origins
                box_info.append(f"{bname}@(x={float(bp[0]):.2f},y={float(bp[1]):.2f})")

            if self.mock_vlm:
                decision = self._mock_decide(turn)
            else:
                if turn == 1:
                    user_text = (
                        self._build_initial_manual(instruction, box_info, has_wrist)
                        + "\n\n"
                        + self._build_turn_update(turn, eef_xyz, gripper_open, last_turn_results)
                    )
                else:
                    user_text = self._build_turn_update(turn, eef_xyz, gripper_open, last_turn_results)
                conversation.append({"role": "user", "text": user_text, "images": images_b64})
                # 直近 2 ターン分の画像のみ保持し、それ以前の画像は削ってコンテキスト肥大化を防ぐ
                user_indices = [i for i, m in enumerate(conversation) if m.get("role") == "user"]
                for old_idx in user_indices[:-2]:
                    conversation[old_idx] = {"role": "user", "text": conversation[old_idx]["text"], "images": []}
                try:
                    raw_text = post_vlm_messages(
                        conversation,
                        vlm_url=self.vlm_url,
                        vlm_model=self.vlm_model,
                        vlm_provider=self.vlm_provider,
                        timeout=120,
                    )
                    print(f"[PureLLM 応答 turn={turn}] {raw_text}")
                    conversation.append({"role": "assistant", "text": raw_text})
                    decision = parse_tool_call_response(raw_text)
                except Exception as err:
                    history.append({"turn": turn, "event": "llm_error", "error": str(err)})
                    last_turn_results = [{"event": "llm_error", "error": str(err)}]
                    print(f"[PureLLM エラー turn={turn}] {err}")
                    continue

            print(f"[PureLLM 思考 turn={turn}] {decision.get('thought', '')}")
            last_turn_results = []
            for call in decision["calls"]:
                tool = call["tool"]
                args = call.get("args") or {}
                total_tool_calls += 1

                if tool == "done":
                    reason = str(args.get("reason", decision.get("thought", "完了")))
                    history.append({"turn": turn, "tool": "done", "reason": reason})
                    return PureLLMAgentResult(
                        status="done", reason=reason, turns=turn, tool_calls=total_tool_calls, history=history
                    )
                if tool == "reject":
                    reason = str(args.get("reason", decision.get("thought", "実行不可")))
                    history.append({"turn": turn, "tool": "reject", "reason": reason})
                    return PureLLMAgentResult(
                        status="rejected", reason=reason, turns=turn, tool_calls=total_tool_calls, history=history
                    )

                if tool == "move_eef":
                    st = self.skills.move_eef(float(args["x"]), float(args["y"]), float(args["z"]))
                elif tool == "move_eef_delta":
                    st = self.skills.move_eef_delta(
                        float(args.get("dx", 0.0)),
                        float(args.get("dy", 0.0)),
                        float(args.get("dz", 0.0)),
                    )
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
                    state = str(args.get("state", "open")).strip().lower()
                    st = self.skills.set_gripper(open_gripper=(state != "close"))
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
                    return PureLLMAgentResult(
                        status="stopped", reason="sim_stopped", turns=turn, tool_calls=total_tool_calls, history=history
                    )

        return PureLLMAgentResult(
            status="max_turns",
            reason=f"最大ターン数（{self.max_turns}）に達しました。",
            turns=self.max_turns,
            tool_calls=total_tool_calls,
            history=history,
        )
