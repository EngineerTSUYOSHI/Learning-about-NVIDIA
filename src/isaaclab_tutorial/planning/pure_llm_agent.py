"""統一 Function-Calling ロボットエージェント（外部 LLM / ローカル LLM 共通・RL あり／なし切替対応）。

外部 LLM（Gemini / OpenAI 互換）でもローカル LLM（Ollama: gemma4 等）でも同一の
マルチターン Function Calling（ツール呼び出し）ループでロボットを制御する。

強化ポイント:
  - 開始時の指示バリデーション＋色・種別別目標個数の独立管理（``GoalTracker``）
  - ``rl_pick`` / ``pick_and_place_rl`` 後の手首＋俯瞰カメラ VLM 視覚確認（実機想定・案B）と誤把持時の机上戻し
  - 満杯ガード・未把持ガード・連続エラー即打ち切り
  - リトライ／ターン上限・VLM エラー時の ``on_limit_reached`` 継続判断コールバック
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
    SLOT_OFFSETS,
    SLOT_OFFSETS_BY_SHAPE,
    ask_vlm_parse_instruction_goal,
    ask_vlm_verify_held_object,
    get_overhead_camera_params,
    normalize_object_label,
    post_vlm_messages,
    post_vlm_tool_turn,
)
from isaaclab_tutorial.tasks.place_vial.mdp.task import discover_scene_boxes

from .goal_tracker import GoalTracker
from .skills import RobotSkills, SkillStatus
from .vlm_state_machine import resolve_active_box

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
            "description": "Move the robot arm aside to inspect blind spots under/behind the arm with the overhead camera.",
            "parameters": {"type": "object", "properties": {}},
        },
        {
            "name": "go_home",
            "description": "Return the robot arm to the home pose and open the gripper to clear the camera view.",
            "parameters": {"type": "object", "properties": {}},
        },
        {
            "name": "move_to_pixel",
            "description": "Move the gripper tip to normalized overhead camera (Image 1) pixel (u_norm, v_norm in 0..1000) at height z [m].",
            "parameters": {
                "type": "object",
                "properties": {
                    "u_norm": {"type": "number", "description": "Horizontal pixel coordinate in Image 1 (0..1000, left to right)."},
                    "v_norm": {"type": "number", "description": "Vertical pixel coordinate in Image 1 (0..1000, top to bottom)."},
                    "z": {"type": "number", "description": "Target height in meters (0.055..0.24)."},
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
                    "x": {"type": "number", "description": "X position in meters (0.14..0.44)."},
                    "y": {"type": "number", "description": "Y position in meters (-0.26..0.26)."},
                    "z": {"type": "number", "description": "Z height in meters (0.055..0.24)."},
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
                    "dx": {"type": "number", "description": "Delta X in meters (-0.08..0.08)."},
                    "dy": {"type": "number", "description": "Delta Y in meters (-0.08..0.08)."},
                    "dz": {"type": "number", "description": "Delta Z in meters (-0.08..0.08)."},
                },
            },
        },
        {
            "name": "set_gripper",
            "description": "Open or close the gripper jaws.",
            "parameters": {
                "type": "object",
                "properties": {
                    "state": {"type": "string", "enum": ["open", "close"], "description": "Desired gripper state."},
                },
                "required": ["state"],
            },
        },
        {
            "name": "terminate",
            "description": "Finish the task when all requested color/type counts are completely satisfied (status='done') or the instruction is impossible/nonsensical (status='rejected').",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["done", "rejected"], "description": "Completion status."},
                    "reason": {"type": "string", "description": "Short Japanese summary of why the task ended."},
                },
                "required": ["status", "reason"],
            },
        },
    ]

    if enable_rl_tools:
        rl_schemas: list[dict[str, object]] = [
            {
                "name": "rl_pick",
                "description": (
                    "Approach the target object at Image 1 normalized coordinates (u_norm, v_norm in 0..1000), "
                    "grasp and lift it with the trained RL policy, and visually verify via wrist/overhead camera "
                    "that the grasped object matches expected_label (if mismatch, automatically releases it back on the table)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "u_norm": {"type": "number", "description": "Object center X in Image 1 (0..1000, left to right)."},
                        "v_norm": {"type": "number", "description": "Object center Y in Image 1 (0..1000, top to bottom)."},
                        "expected_label": {
                            "type": "string",
                            "description": "Expected color/part category of the object to grasp (e.g. 'red', 'blue', 'yellow', 'bolt', 'nut', 'peg').",
                        },
                    },
                    "required": ["u_norm", "v_norm"],
                },
            },
            {
                "name": "place_in_box",
                "description": (
                    "Transport the currently held object safely above the specified box, lower it into a free slot, "
                    "release it, retract, and return placement verification."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "box_id": {"type": "string", "description": "Target box entity ID (e.g. 'box', 'box_red')."},
                    },
                    "required": ["box_id"],
                },
            },
            {
                "name": "pick_and_place_rl",
                "description": (
                    "Hybrid skill: approach (u_norm, v_norm in Image 1), grasp and lift with RL policy, "
                    "visually verify the grasped color/type matches expected_label (if wrong, puts it back on the table instead of placing), "
                    "then transport and place into box_id with automatic free-slot selection and verification."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "u_norm": {"type": "number", "description": "Target object center X in Image 1 (0..1000)."},
                        "v_norm": {"type": "number", "description": "Target object center Y in Image 1 (0..1000)."},
                        "box_id": {"type": "string", "description": "Target box entity ID (e.g. 'box', 'box_red')."},
                        "expected_label": {
                            "type": "string",
                            "description": "Expected color/part category (e.g. 'red', 'blue', 'yellow', 'bolt', 'nut', 'peg').",
                        },
                    },
                    "required": ["u_norm", "v_norm", "box_id"],
                },
            },
        ]
        return rl_schemas + schemas

    return schemas


@dataclass
class PureLLMAgentResult:
    """Function-Calling エージェントの 1 指示あたりの実行結果。"""

    status: str  # "done" | "rejected" | "max_turns" | "vlm_error" | "failed" | "reprompt" | "stopped"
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


def _extract_uv_from_args(args: dict[str, Any]) -> tuple[float, float]:
    """ツール引数から正規化ピクセル ``(u_norm, v_norm)`` を取り出す（``bbox_2d`` 形式にも対応）。"""
    if "u_norm" in args and "v_norm" in args:
        return float(args["u_norm"]), float(args["v_norm"])
    bbox = args.get("bbox_2d")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        ymin, xmin, ymax, xmax = [float(v) for v in bbox]
        return 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    raise ValueError(f"座標引数 (u_norm, v_norm) または bbox_2d が見つかりません: {args!r}")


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
    """外部 LLM・ローカル LLM 共通の統一 Function-Calling ロボットエージェント。

    ``enable_rl_tools=False`` で Pure LLM（RL なし）、``enable_rl_tools=True`` で
    VLM + RL ハイブリッド Function Calling モードとして動作する。
    """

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
        validate_goal_with_vlm: bool = True,
        verify_grasp_with_vlm: bool = True,
        max_consecutive_errors: int = 2,
        on_limit_reached: Callable[[dict[str, Any]], str] | None = None,
    ) -> None:
        self.skills = skills
        self.vlm_url = vlm_url
        self.vlm_model = vlm_model
        self.vlm_provider = vlm_provider
        self.mock_vlm = mock_vlm
        self.max_turns = max_turns
        self.enable_rl_tools = enable_rl_tools
        self.use_native_tools = use_native_tools
        self.max_image_turns = max_image_turns
        self.validate_goal_with_vlm = validate_goal_with_vlm
        self.verify_grasp_with_vlm = verify_grasp_with_vlm
        self.max_consecutive_errors = max(1, int(max_consecutive_errors))
        self.on_limit_reached = on_limit_reached

    def _allowed_tools(self) -> tuple[str, ...]:
        return VALID_TOOLS if self.enable_rl_tools else BASE_TOOLS

    def _collect_available_boxes(self) -> list[tuple[str, str]]:
        box_names = discover_scene_boxes(self.skills.raw_env)
        boxes: list[tuple[str, str]] = []
        for name in box_names:
            boxes.append((name, "tabletop box" if name == "box" else name.removeprefix("box_")))
        return boxes

    def _safe_inventory_outside(self) -> dict[str, int]:
        fn = getattr(self.skills, "inventory_outside_boxes", None)
        if callable(fn):
            return dict(fn())
        counts: dict[str, int] = {}
        part_map = getattr(getattr(self.skills.raw_env, "cfg", None), "_so101_part_type_by_entity", {}) or {}
        for name, _ in self.skills.list_remaining_objects_outside_boxes():
            cat = str(part_map.get(name, name)).strip().lower()
            counts[cat] = counts.get(cat, 0) + 1
        return counts

    def _safe_counts_in_box(self, box_name: str | None) -> dict[str, int] | None:
        if not box_name:
            return None
        fn = getattr(self.skills, "counts_in_box_by_category", None)
        if callable(fn):
            return dict(fn(box_name))
        return None

    def _safe_object_category(self, entity_name: str) -> str:
        fn = getattr(self.skills, "get_object_category", None)
        if callable(fn):
            return str(fn(entity_name))
        part_map = getattr(getattr(self.skills.raw_env, "cfg", None), "_so101_part_type_by_entity", {}) or {}
        return str(part_map.get(entity_name, entity_name)).strip().lower()

    def _box_remaining_capacities(self) -> dict[str, int]:
        caps: dict[str, int] = {}
        for bid, _ in self._collect_available_boxes():
            cap = int(self.skills.get_box_capacity(bid))
            used = int(self.skills.count_objects_in_box(bid))
            caps[bid] = max(0, cap - used)
        return caps

    def _build_scene_context(self) -> str:
        """シナリオに供給トレーや部品山積み情報がある場合に VLM 向け説明文を生成する。"""
        scenario = getattr(getattr(self.skills.raw_env, "cfg", None), "_scenario", None)
        trays = getattr(scenario, "trays", None) or ()
        part_piles = getattr(scenario, "part_piles", None) or ()
        if not trays or not part_piles:
            return ""
        tray_by_id = {t.id: t for t in trays}
        lines = ["Supply trays with piled parts on the table (pick parts from these trays and place into the target box):"]
        for pile in part_piles:
            t = tray_by_id.get(pile.tray_id)
            t_desc = f"{t.color} tray '{t.id}' at (x={t.pos[0]:.2f}, y={t.pos[1]:.2f})" if t else pile.tray_id
            lines.append(f"  - {pile.label_ja} ({pile.id}, {pile.count} pcs): inside {t_desc}")
        return "\n".join(lines)

    def _resolve_slot_offset(self, target_box: str) -> tuple[float, float]:
        """対象箱の空きスロットオフセット ``(dx, dy)`` を解決する。"""
        env = self.skills.raw_env
        env._so101_target_box = target_box
        box_name, box_color_key, _, (box_shape, _, _, _), _ = resolve_active_box(env, env.scene.env_origins)
        has_initial_balls = f"{box_name}_ball_0" in env.scene.keys()  # noqa: SIM118
        if not has_initial_balls:
            if len(self.skills.list_tabletop_objects()) > 1:
                slot_table = SLOT_OFFSETS_BY_SHAPE.get(box_shape, SLOT_OFFSETS)
                return self.skills.find_free_slot_offset(box_name, tuple(slot_table.values()))
            return (0.0, 0.0)
        if hasattr(env, "_so101_multibox_empty_slots") and (
            box_name in env._so101_multibox_empty_slots
            or (box_color_key is not None and box_color_key in env._so101_multibox_empty_slots)
        ):
            s_key = box_name if box_name in env._so101_multibox_empty_slots else box_color_key
            default_t = env._so101_multibox_empty_slots[s_key][0]
            return (float(default_t[0]), float(default_t[1]))
        if hasattr(env, "_so101_empty_slot_offset"):
            default_t = env._so101_empty_slot_offset[0]
            return (float(default_t[0]), float(default_t[1]))
        return (0.0, 0.0)

    def _resolve_box_id(self, raw_box: str | None) -> str:
        available = discover_scene_boxes(self.skills.raw_env)
        if not available:
            return raw_box or "box"
        if not raw_box:
            return available[0]
        low = str(raw_box).strip().lower()
        for bid in available:
            if low in (bid.lower(), bid.lower().removeprefix("box_")):
                return bid
        return available[0]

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
            cx, cy = int(round(w * 0.59)), int(round(h * 0.68))
            draw.line([(cx, 0), (cx, h)], fill=(255, 60, 60), width=1)
            draw.line([(0, cy), (w, cy)], fill=(255, 60, 60), width=1)
            r = 16
            draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], outline=(255, 60, 60), width=2)
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii"), w, h

    def _build_initial_manual(self, instruction: str, box_info: list[str], has_wrist_view: bool) -> str:
        """システムプロンプトとして先頭に固定するロボット操作マニュアル。"""
        wrist_manual = (
            "- Image 2 (Wrist camera): mounted on the gripper looking down at the jaws and tabletop. "
            "A RED CROSSHAIR marks the exact center between the gripper jaws.\n"
            "  - In Image 2: ABOVE crosshair -> (+dx); BELOW -> (-dx); LEFT -> (+dy); RIGHT -> (-dy).\n"
            if has_wrist_view
            else ""
        )
        scene_ctx = self._build_scene_context()
        scene_ctx_block = f"{scene_ctx}\n" if scene_ctx else ""

        if self.enable_rl_tools:
            return (
                "=== ROBOT OPERATION MANUAL (SO-101 HYBRID FUNCTION CALLING + RL) ===\n"
                "You control an SO-101 robot arm using Function Calling tools.\n"
                "1. Camera Views:\n"
                "- Image 1 (Overhead camera): top-down view with yellow 0..1000 coordinate grid "
                "(u_norm left->right, v_norm top->bottom). Always read object (u_norm, v_norm) from Image 1.\n"
                f"{wrist_manual}"
                f"2. Known Target Boxes on Table: {', '.join(box_info)}\n"
                f"{scene_ctx_block}"
                "3. Strict Rules:\n"
                "   - If the instruction is nonsensical, gibberish, unrelated to table manipulation, or asks for a non-existent color/part/box, "
                "IMMEDIATELY call `terminate(status='rejected', reason='<Japanese reason>')` without moving the robot.\n"
                "   - For picking and placing an object, prefer calling `pick_and_place_rl(u_norm, v_norm, box_id, expected_label)` "
                "(or `rl_pick(u_norm, v_norm, expected_label)` followed by `place_in_box(box_id)`). ALWAYS fill `expected_label` with the color/part you intend to grasp so post-grasp visual verification can catch wrong grasps.\n"
                "   - Track color/type counts independently using the provided Goal Progress. Never call `terminate(status='done')` if any requested color/part count is still short.\n"
                "   - If the target might be hidden under the robot arm, call `look_around()` first.\n"
                "   - When ALL requested color/type counts are satisfied, call `terminate(status='done', reason='<Japanese summary>')`.\n"
                f'4. Original user instruction (ALWAYS obey this goal): "{instruction}"\n'
                "Call the appropriate tool(s) via function calling (or if responding in text, output JSON only: "
                '{"thought": "<short Japanese>", "calls": [{"tool": "<name>", "args": {...}}]}).'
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
            f"{scene_ctx_block}"
            "5. Step-by-Step Procedure:\n"
            "   - If the instruction is nonsensical or impossible on this table, IMMEDIATELY call terminate(status='rejected', reason='<Japanese>').\n"
            "   Step A: Read (u_norm, v_norm) of the target ball OUTSIDE the box from Image 1 yellow grid, open gripper, move_to_pixel(z=0.12).\n"
            "   Step B: Look at Image 2 (red crosshair) & compare with previous turn. Use move_eef_delta(dx, dy, 0) to center the ball in the red circle.\n"
            "   Step C: Once centered, descend to z=0.055 (keeping the same x, y), call set_gripper('close'), then lift to z=0.16.\n"
            "   Step D: Check tool result 'holding': if holding=false, DO NOT repeat the same coordinates—open gripper, lift or go_home, check where the ball shifted, and adjust.\n"
            "   Step E: If holding=true, move above an empty slot in the target box (z=0.16), lower to z=0.10, set_gripper('open'), go_home, visually verify, then call terminate(status='done').\n\n"
            f'User instruction (ALWAYS obey this goal): "{instruction}"\n'
            "Call the appropriate tool(s) via function calling (or if responding in text, output JSON only: "
            '{"thought": "<short Japanese reasoning>", "calls": [{"tool": "<name>", "args": {...}}]}).'
        )

    def _build_turn_update(
        self,
        turn: int,
        turn_budget: int,
        instruction: str,
        eef_xyz: tuple[float, float, float],
        gripper_open: bool,
        last_results: list[dict[str, Any]],
        completed_placements: int = 0,
        goal_progress_text: str = "",
    ) -> str:
        res_text = json.dumps(last_results, ensure_ascii=False) if last_results else "[]"
        prog_line = f"{goal_progress_text}\n" if goal_progress_text else ""
        extra_line = f"Completed placements so far: {completed_placements}\n" if self.enable_rl_tools else ""
        return (
            f"[Turn {turn}/{turn_budget} Observation]\n"
            f'User instruction (goal): "{instruction}"\n'
            f"{prog_line}"
            f"{extra_line}"
            f"Current EEF [m]: x={eef_xyz[0]:.3f}, y={eef_xyz[1]:.3f}, z={eef_xyz[2]:.3f}, "
            f"gripper={'open' if gripper_open else 'closed'}\n"
            f"Previous turn tool results: {res_text}\n"
            "Compare the latest camera image(s) with previous turns and call the next tool(s)."
        )

    def _mock_decide(self, turn: int) -> dict[str, Any]:
        """``--mock_vlm`` 明示指定時のみの決定論的ツールシーケンス（オフライン検証用）。"""
        env = self.skills.raw_env
        origins = env.scene.env_origins[0]
        remaining = self.skills.list_remaining_objects_outside_boxes()
        box_names = discover_scene_boxes(env)
        target_box = box_names[0] if box_names else "box"

        if self.enable_rl_tools:
            if turn == 1 and remaining:
                cam_pos, focal_length, horizontal_aperture = get_overhead_camera_params(env)
                obj_name, (ox, oy) = remaining[0]
                dz = max(cam_pos[2] - 0.06, 0.1)
                fx = (focal_length / horizontal_aperture) * 640
                u_norm = (0.5 * 640 + (cam_pos[1] - oy) * fx / dz) / 640 * 1000.0
                v_norm = (0.5 * 480 + (cam_pos[0] - ox) * fx / dz) / 480 * 1000.0
                return {
                    "thought": "モック(RL Hybrid): pick_and_place_rl で対象を把持して箱へ投入します。",
                    "calls": [
                        {
                            "tool": "pick_and_place_rl",
                            "args": {
                                "u_norm": round(u_norm, 1),
                                "v_norm": round(v_norm, 1),
                                "box_id": target_box,
                                "expected_label": self._safe_object_category(obj_name),
                            },
                        }
                    ],
                }
            return {
                "thought": "モック(RL Hybrid): 完了",
                "calls": [{"tool": "terminate", "args": {"status": "done", "reason": "モックRLツール実行完了"}}],
            }

        b_pos = env.scene[target_box].data.root_pos_w.torch[0] - origins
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
        return {"thought": "モック完了", "calls": [{"tool": "terminate", "args": {"status": "done", "reason": "モックツール実行完了"}}]}

    def _decide_next_calls(
        self,
        conversation: list[dict[str, object]],
        schemas: list[dict[str, object]],
        turn: int,
    ) -> dict[str, Any]:
        """ネイティブ Function Calling を優先実行し、テキスト応答時は JSON パースへフォールバックする。"""
        mode_tag = "ToolAgent+RL" if self.enable_rl_tools else "PureLLM"
        allowed = self._allowed_tools()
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
                calls: list[dict[str, Any]] = []
                for tc in native_calls:
                    tname = str(tc.get("name", "")).strip().lower()
                    if tname not in allowed:
                        raise ValueError(f"不明または未許可のツール名です: {tname!r} (許可: {allowed})")
                    calls.append({"tool": tname, "args": dict(tc.get("args") or {})})
                summary = json.dumps({"thought": raw_text, "calls": calls}, ensure_ascii=False)
                print(f"[{mode_tag} NativeTool応答 turn={turn}] {summary}")
                conversation.append({"role": "assistant", "text": summary})
                return {"thought": raw_text, "calls": calls}
            print(f"[{mode_tag} 応答 turn={turn}] {raw_text}")
            conversation.append({"role": "assistant", "text": raw_text})
            return parse_tool_call_response(raw_text, allowed_tools=allowed)

        raw_text = post_vlm_messages(
            conversation,
            vlm_url=self.vlm_url,
            vlm_model=self.vlm_model,
            vlm_provider=self.vlm_provider,
            timeout=120,
        )
        print(f"[{mode_tag} 応答 turn={turn}] {raw_text}")
        conversation.append({"role": "assistant", "text": raw_text})
        return parse_tool_call_response(raw_text, allowed_tools=allowed)

    def _ask_limit_action(
        self,
        *,
        kind: str,
        reason: str,
        turns: int,
        completed: int,
        goal: GoalTracker,
    ) -> str:
        if self.on_limit_reached is None:
            return "abort"
        current_in_box = self._safe_counts_in_box(goal.target_box)
        ev = goal.evaluate(current_in_box)
        choice = self.on_limit_reached(
            {
                "kind": kind,
                "reason": reason,
                "turns": turns,
                "completed": completed,
                "target_counts": dict(goal.target_counts),
                "placed": dict(ev["placed"]),  # type: ignore[arg-type]
                "remaining": dict(ev["remaining"]),  # type: ignore[arg-type]
                "unexpected": dict(ev["unexpected"]),  # type: ignore[arg-type]
            }
        )
        return str(choice or "abort").strip().lower()

    def _verify_and_handle_wrong_grasp(
        self,
        expected_label: str | None,
        target_xy: tuple[float, float],
        allowed_labels: list[str] | None = None,
    ) -> tuple[bool, dict[str, object]]:
        """把持直後の VLM 視覚確認（実機想定・案B）。不一致なら箱へ運ばず机上へ戻す。"""
        if self.mock_vlm or not self.verify_grasp_with_vlm:
            return True, {"skipped": True}
        observe_wrist = getattr(self.skills, "observe_wrist", None)
        wrist_rgb = observe_wrist() if callable(observe_wrist) else None
        overhead_rgb = self.skills.observe()
        expected_desc = expected_label or (", ".join(allowed_labels) if allowed_labels else "requested object")
        verify = ask_vlm_verify_held_object(
            expected_label=expected_label,
            allowed_labels=allowed_labels,
            wrist_rgb_tensor=wrist_rgb,
            overhead_rgb_tensor=overhead_rgb,
            vlm_url=self.vlm_url,
            vlm_model=self.vlm_model,
            vlm_provider=self.vlm_provider,
        )
        if verify["match"]:
            print(f"[ToolAgent 把持確認 OK] 期待={expected_desc}, 視覚確認={verify.get('observed')} ({verify.get('reason')})")
            return True, verify
        print(
            f"[ToolAgent 把持確認 NG] 期待={expected_desc}, 実際={verify.get('observed')} ({verify.get('reason')}) "
            "-> 箱へ入れず机上へ戻します"
        )
        release_fn = getattr(self.skills, "release_at_table", None)
        if callable(release_fn):
            rel_st = release_fn(target_xy)
            if not rel_st.ok and rel_st.reason == "sim_stopped":
                return False, {**verify, "sim_stopped": True}
        else:
            self.skills.go_home()
        return False, verify

    def run_instruction(self, instruction: str) -> PureLLMAgentResult:
        """自然文指示を統一 Function-Calling ループで実行する。"""
        history: list[dict[str, Any]] = []
        total_tool_calls = 0
        completed_placements = 0
        last_picked_object: str | None = None
        consecutive_errors = 0
        done_pushbacks = 0
        env = self.skills.raw_env
        origins = env.scene.env_origins[0]
        mode_tag = "ToolAgent+RL" if self.enable_rl_tools else "PureLLM"
        schemas = build_tool_schemas(enable_rl_tools=self.enable_rl_tools)
        available_boxes = self._collect_available_boxes()
        goal = GoalTracker()

        home_st = self.skills.go_home()
        if not home_st.ok:
            return PureLLMAgentResult(status="stopped", reason=home_st.reason, history=history)

        # 0. 初回指示バリデーション＆色・種別別目標個数の構造化（意味不明・不可能指示を即 reject）
        if not self.mock_vlm and self.validate_goal_with_vlm:
            parsed_goal: dict[str, object] | None = None
            while parsed_goal is None:
                rgb_init = self.skills.observe()
                try:
                    parsed_goal = ask_vlm_parse_instruction_goal(
                        rgb_init,
                        instruction=instruction,
                        available_boxes=available_boxes,
                        available_inventory=self._safe_inventory_outside(),
                        box_capacity_by_id=self._box_remaining_capacities(),
                        vlm_url=self.vlm_url,
                        vlm_model=self.vlm_model,
                        vlm_provider=self.vlm_provider,
                        scene_context=self._build_scene_context() or None,
                    )
                except Exception as err:
                    msg = f"指示解析の VLM 呼び出しに失敗しました（モック自動切替なし）: {err}"
                    print(f"[{mode_tag} エラー] {msg}")
                    history.append({"event": "goal_parse_vlm_error", "error": str(err)})
                    choice = self._ask_limit_action(
                        kind="vlm_error", reason=msg, turns=0, completed=0, goal=goal
                    )
                    if choice == "continue":
                        # 検証を飛ばさずに目標解析を再試行する
                        continue
                    if choice == "reprompt":
                        return PureLLMAgentResult(status="reprompt", reason=msg, history=history)
                    if choice == "quit":
                        return PureLLMAgentResult(status="stopped", reason=msg, history=history)
                    return PureLLMAgentResult(status="vlm_error", reason=msg, history=history)

            history.append({"event": "goal_parsed", "goal": parsed_goal})
            if not parsed_goal["executable"]:
                return PureLLMAgentResult(
                    status="rejected",
                    reason=str(parsed_goal["reason"]),
                    turns=0,
                    tool_calls=0,
                    completed_placements=0,
                    history=history,
                )
            tbox = str(parsed_goal["target_box"]) if parsed_goal.get("target_box") else None
            goal = GoalTracker(
                target_box=tbox,
                target_counts=dict(parsed_goal.get("target_counts") or {}),  # type: ignore[arg-type]
                any_count=int(parsed_goal["any_count"]) if parsed_goal.get("any_count") else None,
                baseline_counts=self._safe_counts_in_box(tbox) or {},
            )
            print(f"[{mode_tag} 目標確定] box={goal.target_box} {goal.format_progress_text(self._safe_counts_in_box(goal.target_box))}")

        cam_pos, focal_length, horizontal_aperture = get_overhead_camera_params(env)
        conversation: list[dict[str, object]] = []
        last_turn_results: list[dict[str, Any]] = []

        turn = 0
        turn_budget = max(1, int(self.max_turns))

        while True:
            if turn >= turn_budget:
                msg = f"最大ターン数（{turn_budget}）に達しました。"
                choice = self._ask_limit_action(
                    kind="turn_limit", reason=msg, turns=turn, completed=completed_placements, goal=goal
                )
                if choice == "continue":
                    turn_budget += max(4, self.max_turns // 2)
                elif choice == "reprompt":
                    return PureLLMAgentResult(
                        status="reprompt",
                        reason=msg,
                        turns=turn,
                        tool_calls=total_tool_calls,
                        completed_placements=completed_placements,
                        history=history,
                    )
                elif choice == "quit":
                    return PureLLMAgentResult(
                        status="stopped",
                        reason="ユーザー終了",
                        turns=turn,
                        tool_calls=total_tool_calls,
                        completed_placements=completed_placements,
                        history=history,
                    )
                else:
                    return PureLLMAgentResult(
                        status="max_turns",
                        reason=msg,
                        turns=turn,
                        tool_calls=total_tool_calls,
                        completed_placements=completed_placements,
                        history=history,
                    )

            turn += 1
            rgb = self.skills.observe()
            img_b64, img_w, img_h = self._encode_rgb(rgb, draw_grid=True)
            images_b64: list[str] = [img_b64]
            observe_wrist = getattr(self.skills, "observe_wrist", None)
            wrist_rgb = observe_wrist() if callable(observe_wrist) else None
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

            progress_text = goal.format_progress_text(self._safe_counts_in_box(goal.target_box))

            if self.mock_vlm:
                decision = self._mock_decide(turn)
            else:
                if not conversation:
                    conversation.append(
                        {"role": "system", "text": self._build_initial_manual(instruction, box_info, has_wrist)}
                    )
                user_text = self._build_turn_update(
                    turn,
                    turn_budget,
                    instruction,
                    eef_xyz,
                    gripper_open,
                    last_turn_results,
                    completed_placements=completed_placements,
                    goal_progress_text=progress_text,
                )
                conversation.append({"role": "user", "text": user_text, "images": images_b64})
                user_indices = [i for i, m in enumerate(conversation) if m.get("role") == "user"]
                keep_n = max(1, int(self.max_image_turns))
                for old_idx in user_indices[:-keep_n]:
                    conversation[old_idx] = {"role": "user", "text": conversation[old_idx]["text"], "images": []}
                try:
                    decision = self._decide_next_calls(conversation, schemas, turn)
                except Exception as err:
                    if conversation and conversation[-1].get("role") == "user":
                        conversation.pop()
                    consecutive_errors += 1
                    history.append({"turn": turn, "event": "llm_error", "error": str(err)})
                    last_turn_results = [{"event": "llm_error", "error": str(err)}]
                    print(f"[{mode_tag} エラー turn={turn} ({consecutive_errors}/{self.max_consecutive_errors})] {err}")
                    if consecutive_errors >= self.max_consecutive_errors:
                        msg = f"LLM 応答エラーが {consecutive_errors} 回連続したため中断しました: {err}"
                        choice = self._ask_limit_action(
                            kind="vlm_error", reason=msg, turns=turn, completed=completed_placements, goal=goal
                        )
                        if choice == "continue":
                            consecutive_errors = 0
                            turn_budget += 4
                            continue
                        if choice == "reprompt":
                            return PureLLMAgentResult(
                                status="reprompt",
                                reason=msg,
                                turns=turn,
                                tool_calls=total_tool_calls,
                                completed_placements=completed_placements,
                                history=history,
                            )
                        if choice == "quit":
                            return PureLLMAgentResult(
                                status="stopped",
                                reason="ユーザー終了",
                                turns=turn,
                                tool_calls=total_tool_calls,
                                completed_placements=completed_placements,
                                history=history,
                            )
                        return PureLLMAgentResult(
                            status="vlm_error",
                            reason=msg,
                            turns=turn,
                            tool_calls=total_tool_calls,
                            completed_placements=completed_placements,
                            history=history,
                        )
                    continue

            print(f"[{mode_tag} 思考 turn={turn}] {decision.get('thought', '')}")
            last_turn_results = []
            turn_had_vlm_error = False
            for call in decision["calls"]:
                tool = call["tool"]
                args = call.get("args") or {}
                total_tool_calls += 1

                if tool in ("terminate", "done", "reject"):
                    if tool == "terminate":
                        raw_status = str(args.get("status", "done")).strip().lower()
                        final_status = "rejected" if raw_status in ("reject", "rejected") else "done"
                    else:
                        final_status = "rejected" if tool == "reject" else "done"
                    default_reason = "実行不可" if final_status == "rejected" else "完了"
                    reason = str(args.get("reason", decision.get("thought") or default_reason))

                    if final_status == "done" and goal.has_structured_goal:
                        ev = goal.evaluate(self._safe_counts_in_box(goal.target_box))
                        if not ev["satisfied"]:
                            if done_pushbacks < 1 and self.skills.list_remaining_objects_outside_boxes():
                                done_pushbacks += 1
                                entry = {
                                    "turn": turn,
                                    "tool": tool,
                                    "ok": False,
                                    "reason": "goal_not_satisfied_yet",
                                    "details": {"remaining": ev["remaining"], "unexpected": ev["unexpected"]},
                                }
                                history.append(entry)
                                last_turn_results.append(entry)
                                print(f"[{mode_tag} 完了ガード] 目標未達のため継続を要求: {ev}")
                                break
                            final_status = "failed"
                            reason = f"目標未達のまま終了判断されました（不足: {ev['remaining']}, 誤投入: {ev['unexpected']}）。"

                    history.append({"turn": turn, "tool": tool, "status": final_status, "reason": reason})
                    return PureLLMAgentResult(
                        status=final_status,
                        reason=reason,
                        turns=turn,
                        tool_calls=total_tool_calls,
                        completed_placements=completed_placements,
                        history=history,
                    )

                if tool == "rl_pick" and self.enable_rl_tools:
                    u_norm, v_norm = _extract_uv_from_args(args)
                    tx, ty = pixel_norm_to_local_xy(
                        u_norm,
                        v_norm,
                        0.06,
                        cam_pos=cam_pos,
                        focal_length=focal_length,
                        horizontal_aperture=horizontal_aperture,
                        img_w=img_w,
                        img_h=img_h,
                    )
                    st = self.skills.pick((tx, ty))
                    if st.ok:
                        counts_now = self._safe_counts_in_box(goal.target_box)
                        avail_cats = list(self._safe_inventory_outside().keys()) + list(goal.target_counts.keys())
                        raw_exp = args.get("expected_label") or goal.next_needed_label(counts_now)
                        exp_label = normalize_object_label(str(raw_exp), avail_cats) if raw_exp else None
                        allowed_labels = [exp_label] if exp_label else goal.needed_labels(counts_now)
                        try:
                            v_ok, v_info = self._verify_and_handle_wrong_grasp(
                                exp_label,
                                (tx, ty),
                                allowed_labels=allowed_labels or None,
                            )
                        except Exception as err:
                            release_fn = getattr(self.skills, "release_at_table", None)
                            if callable(release_fn):
                                release_fn((tx, ty))
                            st = SkillStatus(ok=False, reason="grasp_verify_vlm_error", steps=st.steps, details={"error": str(err)})
                            last_picked_object = None
                            turn_had_vlm_error = True
                            consecutive_errors += 1
                        else:
                            if v_info.get("sim_stopped"):
                                return PureLLMAgentResult(
                                    status="stopped",
                                    reason="sim_stopped",
                                    turns=turn,
                                    tool_calls=total_tool_calls,
                                    completed_placements=completed_placements,
                                    history=history,
                                )
                            if not v_ok:
                                st = SkillStatus(
                                    ok=False,
                                    reason="wrong_object_grasped",
                                    steps=st.steps,
                                    details={"expected": exp_label or allowed_labels, **v_info},
                                )
                                last_picked_object = None
                            else:
                                last_picked_object = str(st.details.get("object", "ball"))
                                st.details = {**st.details, "grasp_verify": v_info}
                elif tool == "place_in_box" and self.enable_rl_tools:
                    box_id = self._resolve_box_id(args.get("box_id") or args.get("target_box"))
                    hold_fn = getattr(self.skills, "is_holding_any_object", None)
                    currently_holding = bool(hold_fn()) if callable(hold_fn) else (last_picked_object is not None)
                    if goal.target_box and box_id != goal.target_box:
                        st = SkillStatus(
                            ok=False,
                            reason="wrong_target_box",
                            details={"requested_box": box_id, "expected_box": goal.target_box},
                        )
                    elif not currently_holding and last_picked_object is None:
                        st = SkillStatus(ok=False, reason="not_holding_any_object", details={"box_id": box_id})
                    elif self.skills.count_objects_in_box(box_id) >= self.skills.get_box_capacity(box_id):
                        st = SkillStatus(ok=False, reason="box_is_full", details={"box_id": box_id})
                    else:
                        slot_offset = self._resolve_slot_offset(box_id)
                        st = self.skills.place(box_id, slot_offset)
                        if st.ok:
                            target_obj = last_picked_object or "ball"
                            in_box = self.skills.is_object_in_box(target_obj, box_id)
                            cat = self._safe_object_category(target_obj)
                            if in_box:
                                completed_placements += 1
                                if not goal.target_box or box_id == goal.target_box:
                                    goal.record_placement(cat)
                            else:
                                st.ok = False
                                st.reason = "not_verified_in_box"
                            st.details = {
                                **st.details,
                                "box_id": box_id,
                                "object": target_obj,
                                "category": cat,
                                "verified_in_box": in_box,
                                "completed_placements": completed_placements,
                            }
                            last_picked_object = None
                            self.skills.go_home()
                elif tool == "pick_and_place_rl" and self.enable_rl_tools:
                    box_id = self._resolve_box_id(args.get("box_id") or args.get("target_box"))
                    if goal.target_box and box_id != goal.target_box:
                        st = SkillStatus(
                            ok=False,
                            reason="wrong_target_box",
                            details={"requested_box": box_id, "expected_box": goal.target_box},
                        )
                    elif self.skills.count_objects_in_box(box_id) >= self.skills.get_box_capacity(box_id):
                        st = SkillStatus(ok=False, reason="box_is_full", details={"box_id": box_id})
                    else:
                        u_norm, v_norm = _extract_uv_from_args(args)
                        tx, ty = pixel_norm_to_local_xy(
                            u_norm,
                            v_norm,
                            0.06,
                            cam_pos=cam_pos,
                            focal_length=focal_length,
                            horizontal_aperture=horizontal_aperture,
                            img_w=img_w,
                            img_h=img_h,
                        )
                        pick_st = self.skills.pick((tx, ty))
                        if not pick_st.ok:
                            st = pick_st
                            if st.reason != "sim_stopped":
                                self.skills.go_home()
                        else:
                            eval_box = goal.target_box or box_id
                            counts_now = self._safe_counts_in_box(eval_box)
                            avail_cats = list(self._safe_inventory_outside().keys()) + list(goal.target_counts.keys())
                            raw_exp = args.get("expected_label") or goal.next_needed_label(counts_now)
                            exp_label = normalize_object_label(str(raw_exp), avail_cats) if raw_exp else None
                            allowed_labels = [exp_label] if exp_label else goal.needed_labels(counts_now)
                            try:
                                v_ok, v_info = self._verify_and_handle_wrong_grasp(
                                    exp_label,
                                    (tx, ty),
                                    allowed_labels=allowed_labels or None,
                                )
                            except Exception as err:
                                release_fn = getattr(self.skills, "release_at_table", None)
                                if callable(release_fn):
                                    release_fn((tx, ty))
                                st = SkillStatus(ok=False, reason="grasp_verify_vlm_error", steps=pick_st.steps, details={"error": str(err)})
                                self.skills.go_home()
                                turn_had_vlm_error = True
                                consecutive_errors += 1
                            else:
                                if v_info.get("sim_stopped"):
                                    return PureLLMAgentResult(
                                        status="stopped",
                                        reason="sim_stopped",
                                        turns=turn,
                                        tool_calls=total_tool_calls,
                                        completed_placements=completed_placements,
                                        history=history,
                                    )
                                if not v_ok:
                                    st = SkillStatus(
                                        ok=False,
                                        reason="wrong_object_grasped",
                                        steps=pick_st.steps,
                                        details={"expected": exp_label or allowed_labels, **v_info},
                                    )
                                    self.skills.go_home()
                                else:
                                    picked_obj = str(pick_st.details.get("object", "ball"))
                                    last_picked_object = picked_obj
                                    slot_offset = self._resolve_slot_offset(box_id)
                                    place_st = self.skills.place(box_id, slot_offset)
                                    if not place_st.ok:
                                        st = place_st
                                        if st.reason != "sim_stopped":
                                            self.skills.go_home()
                                    else:
                                        in_box = self.skills.is_object_in_box(picked_obj, box_id)
                                        cat = self._safe_object_category(picked_obj)
                                        if in_box:
                                            completed_placements += 1
                                            if not goal.target_box or box_id == goal.target_box:
                                                goal.record_placement(cat)
                                        else:
                                            place_st.ok = False
                                            place_st.reason = "not_verified_in_box"
                                        place_st.details = {
                                            **place_st.details,
                                            "box_id": box_id,
                                            "object": picked_obj,
                                            "category": cat,
                                            "verified_in_box": in_box,
                                            "completed_placements": completed_placements,
                                            "grasp_verify": v_info,
                                        }
                                        st = place_st
                                        last_picked_object = None
                                        self.skills.go_home()
                elif tool == "move_eef":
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
                        status="stopped",
                        reason="sim_stopped",
                        turns=turn,
                        tool_calls=total_tool_calls,
                        completed_placements=completed_placements,
                        history=history,
                    )
                if st.reason == "grasp_verify_vlm_error" and consecutive_errors >= self.max_consecutive_errors:
                    msg = f"把持後視覚確認の VLM エラーが {consecutive_errors} 回連続したため中断しました: {st.details.get('error', '')}"
                    print(f"[{mode_tag} エラー] {msg}")
                    choice = self._ask_limit_action(
                        kind="vlm_error", reason=msg, turns=turn, completed=completed_placements, goal=goal
                    )
                    if choice == "continue":
                        consecutive_errors = 0
                        turn_budget += 4
                        break
                    if choice == "reprompt":
                        return PureLLMAgentResult(
                            status="reprompt",
                            reason=msg,
                            turns=turn,
                            tool_calls=total_tool_calls,
                            completed_placements=completed_placements,
                            history=history,
                        )
                    if choice == "quit":
                        return PureLLMAgentResult(
                            status="stopped",
                            reason="ユーザー終了",
                            turns=turn,
                            tool_calls=total_tool_calls,
                            completed_placements=completed_placements,
                            history=history,
                        )
                    return PureLLMAgentResult(
                        status="vlm_error",
                        reason=msg,
                        turns=turn,
                        tool_calls=total_tool_calls,
                        completed_placements=completed_placements,
                        history=history,
                    )

            if not turn_had_vlm_error:
                consecutive_errors = 0



UnifiedToolAgent = PureLLMToolAgent
