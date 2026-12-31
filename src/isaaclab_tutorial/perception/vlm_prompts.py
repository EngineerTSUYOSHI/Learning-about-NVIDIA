"""知覚ドメイン: VLM プロンプト構築と応答パース（Set-of-Mark・空きスロット再確認・旧オープンループ）。"""

from __future__ import annotations

import json
import math
import re

import torch

from isaaclab_tutorial.tasks.place_vial.mdp.task import BOX_HEIGHT, BOX_SIZE

from . import vlm_client
from .camera_geometry import crop_and_annotate_box_image
from .instruction_parser import (
    BOX_COLOR_LABELS_JA,
    _normalize_goal_counts,
    normalize_object_label,
)

# 俯瞰カメラ画像上の向きに合わせた4スロットのオフセット [m]
# 画像の上 = +X（ロボット前方）、画像の下 = -X（手前）、画像の左 = +Y（左）、画像の右 = -Y（右）
SLOT_OFFSETS: dict[str, tuple[float, float]] = {
    "top_left": (0.027, 0.027),
    "top_right": (0.027, -0.027),
    "bottom_left": (-0.027, 0.027),
    "bottom_right": (-0.027, -0.027),
}

# 箱形状ごとのスロット名 -> ローカルXYオフセット [m]
SLOT_OFFSETS_BY_SHAPE: dict[str, dict[str, tuple[float, float]]] = {
    "square": SLOT_OFFSETS,
    "circle": {
        "top_left": (0.029, 0.029),
        "top_right": (0.029, -0.029),
        "bottom_left": (-0.029, 0.029),
        "bottom_right": (-0.029, -0.029),
    },
    # 長方形（前後X=24cm）: 画像の上(+X)から順に 1, 2, 3, 4
    "rectangle": {
        "1": (0.084, 0.0),
        "2": (0.028, 0.0),
        "3": (-0.028, 0.0),
        "4": (-0.084, 0.0),
    },
}

SOM_TOOL_SCHEMAS: list[dict[str, object]] = [
    {
        "name": "pick_and_place",
        "description": (
            "Pick ONE labeled object outside the boxes from Image 1 by its number label (item_id) "
            "and place it into target box (box_id)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "item_id": {
                    "type": "integer",
                    "description": "Number label [1], [2], [3]... drawn ON the target object in Image 1.",
                },
                "box_id": {
                    "type": "string",
                    "description": "Target box ID (e.g. 'box', 'box_red', 'box_blue').",
                },
                "target_color": {
                    "type": "string",
                    "description": (
                        "Color/type of the object you are picking NOW, matching the user instruction "
                        "(e.g. 'red', 'blue', 'yellow', 'bolt', or 'any')."
                    ),
                },
                "goal_counts": {
                    "type": "object",
                    "description": (
                        "Total number of objects per color/type requested by the WHOLE user instruction "
                        "(e.g. {\"red\": 2, \"blue\": 2}). Omit if no count was specified."
                    ),
                    "additionalProperties": {"type": "integer"},
                },
                "reason": {
                    "type": "string",
                    "description": "Short Japanese explanation of the chosen action.",
                },
            },
            "required": ["item_id", "box_id", "target_color"],
        },
    },
    {
        "name": "finish",
        "description": (
            "End the task. Use status='done' ONLY when all requested colors/types/counts are inside the target box. "
            "Use status='rejected' immediately if the instruction is nonsensical, impossible, or no matching object exists."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["done", "rejected"]},
                "reason": {"type": "string", "description": "Short Japanese reason."},
            },
            "required": ["status", "reason"],
        },
    },
]


# ---------------------------------------------------------------------------
# 1. 旧オープンループ用 VLM 問い合わせ（単箱・3色箱）
# ---------------------------------------------------------------------------


def ask_local_vlm_target_box(
    rgb_tensor: torch.Tensor,
    instruction: str,
    vlm_url: str = vlm_client.DEFAULT_OLLAMA_URL,
    vlm_model: str = "gemma4:12b",
) -> tuple[str | None, str]:
    """俯瞰カメラ画像とユーザーの自然文指示を VLM へ送り、投入先の箱色（'red'/'blue'/'yellow'）または None を返す。"""
    img_b64, _, _ = vlm_client._tensor_to_png_b64(rgb_tensor)
    prompt = (
        "画像はロボットの作業机を真上から撮影したものです。\n"
        "机の上には、左に赤い箱（red）、中央に青い箱（blue）、右に黄色い箱（yellow）の3つの箱だけが置かれています。\n"
        f"ユーザーからの指示: 「{instruction}」\n\n"
        "ルール:\n"
        "- ユーザーの指示（ひらがな・色名・位置表現「左/真ん中/右」・連想表現などを含む）が、"
        "画像上の3つの箱（red / blue / yellow）のいずれか1つに明確に対応する場合は、その色を target_box に選んでください。\n"
        "- 画像に存在しない色（緑・黒・白・紫・ピンクなど）、箱への投入指示になっていない無関係な文字列、"
        "または3つのうちどれか1つに特定できない曖昧な指示の場合は、必ず target_box を \"none\" にしてください。\n"
        "- reason には判断理由を簡潔な日本語で書いてください（\"none\" の場合は再指示を促す文にしてください）。\n"
        "JSONのみで答えてください:\n"
        '{"target_box": "red" | "blue" | "yellow" | "none", "reason": "日本語の理由"}'
    )
    content = vlm_client._post_ollama_chat(vlm_url, vlm_model, prompt, img_b64, timeout=90)
    print(f"[VLM箱選択応答] {content}")

    target_box: str | None = None
    reason = ""
    json_match = re.search(r"\{.*\}", content, re.DOTALL)
    if json_match:
        try:
            parsed = json.loads(json_match.group(0))
            raw_box = str(parsed.get("target_box", "")).strip().lower()
            reason = str(parsed.get("reason", "")).strip()
            if raw_box in ("red", "blue", "yellow"):
                target_box = raw_box
            elif raw_box in ("none", "null", ""):
                target_box = None
        except json.JSONDecodeError:
            pass

    if target_box is None and not reason:
        box_match = re.search(r'"target_box"\s*:\s*"(red|blue|yellow|none)"', content, re.IGNORECASE)
        if box_match:
            val = box_match.group(1).lower()
            target_box = None if val == "none" else val
        reason_match = re.search(r'"reason"\s*:\s*"([^"]*)"', content)
        if reason_match:
            reason = reason_match.group(1).strip()

    if target_box is None and not reason:
        reason = "指示に該当する箱を特定できませんでした。赤・青・黄のいずれか、または左・真ん中・右で再度指示してください。"
    return target_box, reason


def ask_local_vlm_ball_position(
    rgb_tensor: torch.Tensor,
    ball_z: float = 0.060,
    box_local_xy: tuple[float, float] = (0.33, -0.10),
    cam_pos: tuple[float, float, float] = (0.28, 0.0, 0.65),
    focal_length: float = 18.0,
    horizontal_aperture: float = 20.955,
    vlm_url: str = vlm_client.DEFAULT_OLLAMA_URL,
    vlm_model: str = "qwen2.5vl:7b",
    box_shape: str = "square",
    box_size_x: float = BOX_SIZE,
    box_size_y: float = BOX_SIZE,
    exclude_boxes: list[tuple[str, float, float, float, float]] | None = None,
) -> tuple[float, float]:
    """俯瞰カメラの全体 RGB 画像を VLM へ送り、箱の外にあるターゲットボールのローカル XY 座標 [m] を推定する。"""
    img_b64, w, h = vlm_client._tensor_to_png_b64(rgb_tensor, save_path="/tmp/vlm_last_full_input.png")

    is_multi_box = exclude_boxes is not None and len(exclude_boxes) > 1
    if is_multi_box:
        prompt = (
            f"画像は机を真上から撮影したものです（解像度: 幅{w}px × 高さ{h}px）。\n"
            "机の上には赤・青・黄色の3つの箱（各箱の中に同じ色のボールが3個ずつ入っています）と、"
            "どの箱にも入っていない箱外の青いボールが1個あります。\n"
            "どの箱の【外】にある単独のボール1個の位置を、画像上のピクセル座標（左上原点: xは0〜"
            f"{w}, yは0〜{h}）のバウンディングボックス [x1, y1, x2, y2] で検出し、JSONのみで答えてください:\n"
            '{"bbox_2d": [x1, y1, x2, y2]}'
        )
    else:
        prompt = (
            f"画像は机を真上から撮影したものです（解像度: 幅{w}px × 高さ{h}px）。\n"
            "机の上には緑色の箱（中に青いボールが3個入っています）と、箱の外に単独で置かれた青いボールが1個あります。\n"
            "緑色の箱の【外】にある青いボール1個の位置を、画像上のピクセル座標（左上原点: xは0〜"
            f"{w}, yは0〜{h}）のバウンディングボックス [x1, y1, x2, y2] で検出し、JSONのみで答えてください:\n"
            '{"bbox_2d": [x1, y1, x2, y2]}'
        )
    content = vlm_client._post_ollama_chat(vlm_url, vlm_model, prompt, img_b64, timeout=90)
    print(f"[VLMボール検出応答] {content}")

    u: float | None = None
    v: float | None = None
    bbox_match = re.search(
        r'"(?:bbox_2d|bbox)"\s*:\s*\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]',
        content,
    )
    if bbox_match:
        x1, y1, x2, y2 = (float(bbox_match.group(i)) for i in range(1, 5))
        if max(x1, x2) > w or max(y1, y2) > h:
            x1, x2 = x1 * w / 1000.0, x2 * w / 1000.0
            y1, y2 = y1 * h / 1000.0, y2 * h / 1000.0
        u = 0.5 * (x1 + x2)
        v = 0.5 * (y1 + y2)
    else:
        raw_bbox = re.search(
            r"\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]", content
        )
        if raw_bbox:
            x1, y1, x2, y2 = (float(raw_bbox.group(i)) for i in range(1, 5))
            if max(x1, x2) > w or max(y1, y2) > h:
                x1, x2 = x1 * w / 1000.0, x2 * w / 1000.0
                y1, y2 = y1 * h / 1000.0, y2 * h / 1000.0
            u, v = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        else:
            pt_match = re.search(r"\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]", content)
            if pt_match:
                u, v = float(pt_match.group(1)), float(pt_match.group(2))
                if u > w or v > h:
                    u, v = u * w / 1000.0, v * h / 1000.0

    if u is None or v is None:
        raise ValueError(f"VLMの応答からボール座標を抽出できませんでした: {content}")

    depth = max(cam_pos[2] - ball_z, 0.1)
    fov_w_m = depth * (horizontal_aperture / focal_length)
    px_per_m = w / fov_w_m
    ball_y = cam_pos[1] - (u - w * 0.5) / px_per_m
    ball_x = cam_pos[0] - (v - h * 0.5) / px_per_m

    boxes_to_check = exclude_boxes or [(box_shape, box_local_xy[0], box_local_xy[1], box_size_x, box_size_y)]
    for b_shape, b_x, b_y, b_sx, b_sy in boxes_to_check:
        dx_box = ball_x - b_x
        dy_box = ball_y - b_y
        if b_shape == "circle":
            inside_box = math.hypot(dx_box, dy_box) < (0.5 * min(b_sx, b_sy) + 0.005)
        else:
            inside_box = abs(dx_box) < (0.5 * b_sx + 0.005) and abs(dy_box) < (0.5 * b_sy + 0.005)
        if inside_box:
            raise ValueError(
                f"VLMが箱内のボールを誤検出しました (推定: x={ball_x:.3f}, y={ball_y:.3f}, 箱中心: ({b_x:.3f}, {b_y:.3f}))"
            )
    return ball_x, ball_y


def parse_empty_slot_response(content: str, box_shape: str = "square") -> str:
    """VLM の応答テキストから空きスロットキー（長方形は '1'〜'4'、正方形・丸型は 'top_left' 等）を抽出する。"""
    if box_shape == "rectangle":
        match = re.search(r'"empty_slot"\s*:\s*"?([1-4])"?', content)
        if match:
            return match.group(1)
        matches = re.findall(r"(?<![0-9])([1-4])(?![0-9])", content)
        if matches:
            return matches[-1]
        raise ValueError(f"VLMの応答から長方形スロット番号(1〜4)を抽出できませんでした: {content}")

    match = re.search(r'"empty_slot"\s*:\s*"(top_left|top_right|bottom_left|bottom_right)"', content)
    if match:
        return match.group(1)
    matches = re.findall(r"\b(top_left|top_right|bottom_left|bottom_right)\b", content)
    if matches:
        return matches[-1]
    short_map = {"TL": "top_left", "TR": "top_right", "BL": "bottom_left", "BR": "bottom_right"}
    short_matches = re.findall(r"\b(TL|TR|BL|BR)\b", content)
    if short_matches:
        return short_map[short_matches[-1]]
    raise ValueError(f"VLMの応答からスロット名を抽出できませんでした: {content}")


def ask_local_vlm_empty_slot(
    rgb_tensor: torch.Tensor,
    box_local_xy: tuple[float, float] = (0.33, -0.10),
    cam_pos: tuple[float, float, float] = (0.28, 0.0, 0.65),
    focal_length: float = 18.0,
    horizontal_aperture: float = 20.955,
    vlm_url: str = vlm_client.DEFAULT_OLLAMA_URL,
    vlm_model: str = "qwen2.5vl:7b",
    vlm_provider: str | None = None,
    box_shape: str = "square",
    box_size_x: float = BOX_SIZE,
    box_size_y: float = BOX_SIZE,
    box_height: float = BOX_HEIGHT,
    box_color_key: str | None = None,
) -> str:
    """俯瞰カメラの RGB 画像から箱を切り抜いて VLM へ送り、空いているスロットキーを判定させる。"""
    pil_img = crop_and_annotate_box_image(
        rgb_tensor,
        box_local_xy=box_local_xy,
        cam_pos=cam_pos,
        focal_length=focal_length,
        horizontal_aperture=horizontal_aperture,
        box_shape=box_shape,
        box_size_x=box_size_x,
        box_size_y=box_size_y,
        box_height=box_height,
    )
    try:
        pil_img.save("/tmp/vlm_last_input.png")
    except OSError:
        pass

    img_b64 = vlm_client._pil_to_png_b64(pil_img)

    box_label, ball_label = BOX_COLOR_LABELS_JA.get(box_color_key or "", ("箱", "既存のボール"))
    if box_shape == "rectangle":
        prompt = (
            f"画像は縦長の{box_label}を真上から拡大し、黄色い横線で上から順に 1, 2, 3, 4 の4つの区画に区切ったものです。\n"
            f"現在3つの区画に{ball_label}が入っており、1つの区画だけボールが無く空いています。\n"
            "ボールが入っていない空いている区画の番号を1つだけ選び、JSONのみで答えてください:\n"
            '{"empty_slot": "1" | "2" | "3" | "4"}'
        )
    else:
        shape_desc = f"丸い{box_label}" if box_shape == "circle" else box_label
        prompt = (
            f"画像は{shape_desc}を真上から拡大し、黄色い十字線で4つの区画に区切ったものです。\n"
            "左上=TL(top_left)、右上=TR(top_right)、左下=BL(bottom_left)、右下=BR(bottom_right)です。\n"
            f"現在3つの区画に{ball_label}が入っており、1つの区画だけボールが無く空いています。\n"
            "ボールが入っていない空いている区画を1つだけ選び、JSONのみで答えてください:\n"
            '{"empty_slot": "top_left" | "top_right" | "bottom_left" | "bottom_right"}'
        )
    content = vlm_client.post_vlm_chat(
        prompt, img_b64, vlm_url=vlm_url, vlm_model=vlm_model, vlm_provider=vlm_provider, timeout=90
    )
    print(f"[VLM応答] {content}")
    return parse_empty_slot_response(content, box_shape=box_shape)


# ---------------------------------------------------------------------------
# 2. 現行クローズドループ用: 空きスロット再確認 & Set-of-Mark 判断
# ---------------------------------------------------------------------------


def parse_empty_slot_recheck_response(
    content: str,
    *,
    box_shape: str = "square",
) -> dict[str, str]:
    """VLM の空きスロット再確認応答をパースし、``slot``・``confidence``・``reason`` を返す。"""
    valid_slots = ("1", "2", "3", "4") if box_shape == "rectangle" else ("top_left", "top_right", "bottom_left", "bottom_right")
    short_map = {"tl": "top_left", "tr": "top_right", "bl": "bottom_left", "br": "bottom_right"}

    data: dict[str, object] | None = None
    m_json = re.search(r"\{.*\}", content, re.DOTALL)
    if m_json:
        try:
            parsed = json.loads(m_json.group(0))
            if isinstance(parsed, dict):
                data = parsed
        except (json.JSONDecodeError, ValueError):
            data = None

    reason = str((data or {}).get("reason") or "").strip()
    raw_conf = str((data or {}).get("confidence") or "high").strip().lower()
    confidence = "low" if raw_conf in ("low", "uncertain", "unsure", "false", "0") else "high"

    raw_slot_obj = (data or {}).get("empty_slot") if data is not None else None
    if raw_slot_obj is not None:
        raw_slot = str(raw_slot_obj).strip().lower()
        if raw_slot in ("none", "full", "no_empty", "なし", "満杯"):
            return {"slot": "none", "confidence": confidence, "reason": reason or "空きスロットなし"}
        if raw_slot in ("uncertain", "unknown", "unsure", "null", "", "不明"):
            return {"slot": "uncertain", "confidence": "low", "reason": reason or "判断不能"}
        if raw_slot in short_map and box_shape != "rectangle":
            return {"slot": short_map[raw_slot], "confidence": confidence, "reason": reason}
        if raw_slot in valid_slots:
            return {"slot": raw_slot, "confidence": confidence, "reason": reason}

    low = content.lower()
    if any(tok in low for tok in ('"none"', "no empty", "all full", "満杯", "空きなし")):
        return {"slot": "none", "confidence": confidence, "reason": reason or "空きスロットなし"}
    if any(tok in low for tok in ('"uncertain"', "cannot tell", "判断不能", "分からない")):
        return {"slot": "uncertain", "confidence": "low", "reason": reason or "判断不能"}
    try:
        slot_key = parse_empty_slot_response(content, box_shape=box_shape)
        return {"slot": slot_key, "confidence": confidence, "reason": reason}
    except ValueError:
        return {"slot": "uncertain", "confidence": "low", "reason": f"応答を解釈できませんでした: {content!r}"}


def ask_vlm_recheck_empty_slot(
    rgb_tensor: torch.Tensor,
    box_local_xy: tuple[float, float] = (0.33, -0.10),
    cam_pos: tuple[float, float, float] = (0.28, 0.0, 0.65),
    focal_length: float = 18.0,
    horizontal_aperture: float = 20.955,
    vlm_url: str = vlm_client.DEFAULT_OLLAMA_URL,
    vlm_model: str = "gemma4:12b",
    vlm_provider: str | None = None,
    box_shape: str = "square",
    box_size_x: float = BOX_SIZE,
    box_size_y: float = BOX_SIZE,
    box_height: float = BOX_HEIGHT,
    box_color_key: str | None = None,
    rgb_occupancy: dict[str, float] | None = None,
) -> dict[str, str]:
    """注釈付き箱拡大画像を VLM へ送り、0〜4 個の任意状態で空きスロットを再確認する。"""
    pil_img = crop_and_annotate_box_image(
        rgb_tensor,
        box_local_xy=box_local_xy,
        cam_pos=cam_pos,
        focal_length=focal_length,
        horizontal_aperture=horizontal_aperture,
        box_shape=box_shape,
        box_size_x=box_size_x,
        box_size_y=box_size_y,
        box_height=box_height,
    )
    img_b64 = vlm_client._pil_to_png_b64(pil_img)

    box_label, _ = BOX_COLOR_LABELS_JA.get(box_color_key or "", ("箱", "物体"))
    occ_note = f"\n参考（RGB画像計測の占有率）: {rgb_occupancy}" if rgb_occupancy else ""
    if box_shape == "rectangle":
        prompt = (
            f"画像は縦長の{box_label}を真上から拡大し、黄色い横線で上から順に 1, 2, 3, 4 の4つの区画に区切ったものです。"
            f"{occ_note}\n"
            "現在この箱には0〜4個の物体が入っています。新たに1個置ける【空いている区画】が明確にあれば1つ選んでください。\n"
            "全区画が埋まっているなら \"none\"、影や重なりで判断できないなら \"uncertain\" を返してください。\n"
            "JSONのみで答えてください:\n"
            '{"empty_slot": "1" | "2" | "3" | "4" | "none" | "uncertain", "confidence": "high" | "low", "reason": "<短い日本語>"}'
        )
    else:
        shape_desc = f"丸い{box_label}" if box_shape == "circle" else box_label
        prompt = (
            f"画像は{shape_desc}を真上から拡大し、黄色い十字線で4つの区画に区切ったものです。\n"
            f"左上=TL(top_left)、右上=TR(top_right)、左下=BL(bottom_left)、右下=BR(bottom_right)です。{occ_note}\n"
            "現在この箱には0〜4個の物体が入っています。新たに1個置ける【空いている区画】が明確にあれば1つ選んでください。\n"
            "全区画が埋まっているなら \"none\"、影や重なりで判断できないなら \"uncertain\" を返してください。\n"
            "JSONのみで答えてください:\n"
            '{"empty_slot": "top_left" | "top_right" | "bottom_left" | "bottom_right" | "none" | "uncertain", '
            '"confidence": "high" | "low", "reason": "<短い日本語>"}'
        )
    content = vlm_client.post_vlm_chat(
        prompt, img_b64, vlm_url=vlm_url, vlm_model=vlm_model, vlm_provider=vlm_provider, timeout=90
    )
    print(f"[VLM 空きスロット再確認応答] {content}")
    return parse_empty_slot_recheck_response(content, box_shape=box_shape)


def parse_plan_step_response(
    content: str,
    available_box_ids: list[str],
    *,
    cam_pos: tuple[float, float, float],
    focal_length: float,
    horizontal_aperture: float,
    img_w: int = 640,
    img_h: int = 480,
    object_z: float = 0.06,
    exclude_boxes: list[tuple[str, float, float, float, float]] | None = None,
) -> dict[str, object]:
    """VLM クローズドループ計画応答 JSON をパースし、action / target_box / target_xy / reason を返す。"""
    json_match = re.search(r"\{.*\}", content, re.DOTALL)
    if not json_match:
        raise ValueError(f"VLM計画応答からJSONを取得できませんでした: {content!r}")
    data = json.loads(json_match.group(0))
    action = str(data.get("action", "reject")).strip().lower()
    reason = str(data.get("reason", "")).strip() or "理由未記載"
    if action not in ("pick_and_place", "done", "reject", "look_around"):
        action = "reject"

    if action in ("done", "reject", "look_around"):
        return {"action": action, "target_box": None, "target_xy": None, "reason": reason}

    raw_box = data.get("target_box")
    target_box: str | None = None
    if raw_box is not None:
        raw_box_s = str(raw_box).strip().lower()
        for bid in available_box_ids:
            if raw_box_s in (bid.lower(), bid.lower().removeprefix("box_")):
                target_box = bid
                break
    if target_box is None and len(available_box_ids) == 1:
        target_box = available_box_ids[0]
    if target_box is None:
        return {
            "action": "reject",
            "target_box": None,
            "target_xy": None,
            "reason": f"指定された箱（{raw_box!r}）がシーンに存在しません（候補: {available_box_ids}）",
        }

    bbox = data.get("bbox_2d")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"VLM計画応答に有効な bbox_2d が含まれていません: {data!r}")
    ymin, xmin, ymax, xmax = [float(v) for v in bbox]
    u = 0.5 * (xmin + xmax) / 1000.0 * img_w
    v = 0.5 * (ymin + ymax) / 1000.0 * img_h

    dz = cam_pos[2] - object_z
    fx = (focal_length / horizontal_aperture) * img_w
    fy = fx
    dx_cam = (u - 0.5 * img_w) / fx * dz
    dy_cam = (v - 0.5 * img_h) / fy * dz
    obj_x = cam_pos[0] - dy_cam
    obj_y = cam_pos[1] - dx_cam

    if exclude_boxes:
        for b_shape, bx, by, bsx, bsy in exclude_boxes:
            if b_shape == "circle":
                if math.hypot(obj_x - bx, obj_y - by) < 0.5 * min(bsx, bsy) + 0.01:
                    raise ValueError(f"VLMが箱内のオブジェクトを誤検出しました: ({obj_x:.3f}, {obj_y:.3f})")
            else:
                if abs(obj_x - bx) < 0.5 * bsx + 0.01 and abs(obj_y - by) < 0.5 * bsy + 0.01:
                    raise ValueError(f"VLMが箱内のオブジェクトを誤検出しました: ({obj_x:.3f}, {obj_y:.3f})")

    raw_label = data.get("target_label") or data.get("target_color") or data.get("target_part")
    target_label = str(raw_label).strip().lower() if raw_label not in (None, "", "null") else None

    return {
        "action": "pick_and_place",
        "target_box": target_box,
        "target_xy": (obj_x, obj_y),
        "target_label": target_label,
        "reason": reason,
    }


def _resolve_box_id_from_text(raw_box: object, available_box_ids: list[str]) -> str:
    if raw_box not in (None, "", "null"):
        rb = str(raw_box).strip().lower()
        for bid in available_box_ids:
            if rb in (bid.lower(), bid.lower().removeprefix("box_")):
                return bid
        raise ValueError(f"指定された箱 '{raw_box}' は存在しません（候補: {available_box_ids}）")
    if len(available_box_ids) == 1:
        return available_box_ids[0]
    raise ValueError(f"複数箱があるため box_id の明示が必要です（候補: {available_box_ids}）")


def _normalize_som_action(
    tool_name: str,
    args: dict[str, object],
    *,
    valid_item_ids: list[int],
    available_box_ids: list[str],
    available_categories: list[str] | tuple[str, ...] = (),
    default_thought: str = "",
) -> dict[str, object]:
    name = str(tool_name).strip().lower()
    reason = str(args.get("reason") or default_thought or "").strip()

    if name in ("finish", "terminate", "done", "reject", "rejected"):
        if name in ("reject", "rejected"):
            status = "rejected"
        elif name == "done":
            status = "done"
        else:
            raw_st = str(args.get("status", "done")).strip().lower()
            status = "rejected" if raw_st in ("reject", "rejected") else "done"
        return {
            "action": status,
            "item_id": None,
            "box_id": None,
            "reason": reason or ("実行不可" if status == "rejected" else "完了"),
        }

    if name == "look_around":
        return {
            "action": "look_around",
            "item_id": None,
            "box_id": None,
            "reason": reason or "死角を確認します",
        }

    if name in ("pick_and_place", "pick"):
        raw_id = args.get("item_id")
        if raw_id is None or isinstance(raw_id, bool):
            raise ValueError(f"item_id が指定されていません: {args!r}")
        try:
            item_id = int(raw_id)
        except (TypeError, ValueError) as err:
            raise ValueError(f"item_id が整数ではありません: {raw_id!r}") from err
        if item_id not in valid_item_ids:
            raise ValueError(f"item_id={item_id} は現在の候補一覧 {valid_item_ids} にありません")
        box_id = _resolve_box_id_from_text(args.get("box_id") or args.get("target_box"), available_box_ids)
        raw_color = (
            args.get("target_color")
            or args.get("target_category")
            or args.get("target_type")
            or args.get("target_label")
            or args.get("color")
        )
        target_color = (
            normalize_object_label(str(raw_color), available_categories or None)
            if raw_color not in (None, "")
            else None
        )
        return {
            "action": "pick_and_place",
            "item_id": item_id,
            "box_id": box_id,
            "target_color": target_color,
            "goal_counts": _normalize_goal_counts(args.get("goal_counts"), available_categories=available_categories),
            "reason": reason or f"番号[{item_id}]を{box_id}へ投入",
        }

    raise ValueError(f"未知のアクション／ツール名です: {tool_name!r}")


def parse_som_decision(
    content: str,
    *,
    valid_item_ids: list[int],
    available_box_ids: list[str],
    available_categories: list[str] | tuple[str, ...] = (),
) -> dict[str, object]:
    """Set-of-Mark VLM テキスト応答（JSON）をパースして正規化アクション辞書を返す。"""
    json_match = re.search(r"\{.*\}", content, re.DOTALL)
    if not json_match:
        raise ValueError(f"VLM応答からJSONを取得できませんでした: {content!r}")
    data = json.loads(json_match.group(0))
    if not isinstance(data, dict):
        raise ValueError(f"VLM応答のJSONがオブジェクトではありません: {content!r}")

    if "tool" in data:
        tool_name = str(data.get("tool", ""))
        args = data.get("args") if isinstance(data.get("args"), dict) else {}
        return _normalize_som_action(
            tool_name,
            args,
            valid_item_ids=valid_item_ids,
            available_box_ids=available_box_ids,
            available_categories=available_categories,
            default_thought=str(data.get("reason") or data.get("thought") or ""),
        )
    action = str(data.get("action", "")).strip()
    if not action:
        raise ValueError(f"VLM応答に action / tool が含まれていません: {content!r}")
    return _normalize_som_action(
        action,
        data,
        valid_item_ids=valid_item_ids,
        available_box_ids=available_box_ids,
        available_categories=available_categories,
    )


def ask_vlm_som_step(
    annotated_pil,
    *,
    instruction: str,
    available_boxes: list[tuple[str, str]],
    valid_item_ids: list[int],
    box_crop_pils: list[tuple[str, object]] = (),
    failed_item_ids: list[int] = (),
    turn_logs: list[str] = (),
    turn_feedback: str | None = None,
    conversation: list[dict[str, object]] | None = None,
    vlm_url: str = vlm_client.DEFAULT_OLLAMA_URL,
    vlm_model: str = "gemma4:12b",
    vlm_provider: str | None = None,
    use_native_tools: bool = True,
    max_image_turns: int = 1,
    candidate_descriptions: list[str] | tuple[str, ...] = (),
    goal_progress_text: str | None = None,
    tray_descriptions: list[str] | tuple[str, ...] = (),
    available_categories: list[str] | tuple[str, ...] = (),
) -> dict[str, object]:
    """番号付き俯瞰画像（Set-of-Mark）＋箱拡大画像から 1 ターン 1 回で次の行動を決定する。"""
    available_box_ids = [bid for bid, _ in available_boxes]
    box_desc = ", ".join(f"{bid}({lbl})" for bid, lbl in available_boxes)
    tray_line = (
        "Supply trays (fixed equipment calibration): " + ", ".join(tray_descriptions) + ".\n"
        if tray_descriptions
        else ""
    )

    images_b64: list[str] = [vlm_client._pil_to_png_b64(annotated_pil)]
    img_desc_lines = [
        "Image 1: Top-down overhead view. Each candidate object OUTSIDE the destination boxes has its number label "
        "[1], [2], [3]... drawn directly ON TOP of the object. "
        "Red 'X' marks indicate positions where a recent pick failed."
    ]
    for bid, crop_pil in box_crop_pils:
        images_b64.append(vlm_client._pil_to_png_b64(crop_pil))
        img_desc_lines.append(
            f"Image {len(images_b64)}: Close-up view of destination box '{bid}' for visual reference."
        )

    system_prompt = (
        "You control a tabletop robot arm via 2 tools: pick_and_place, finish.\n"
        f"Available destination boxes: {box_desc}.\n"
        f"{tray_line}"
        f'User instruction (ALWAYS obey strictly): "{instruction}"\n'
        "Rules:\n"
        "1. If the instruction is nonsensical, impossible, or asks for colors/parts/boxes that do NOT exist, "
        "IMMEDIATELY call finish(status='rejected', reason='<Japanese>'). "
        "Never reject while candidates of the requested color/part are listed.\n"
        "2. The 'Candidates' list gives the verified color or part type (e.g. red/blue/yellow or bolt/nut/peg) of every numbered object. "
        "Choose ONLY a number whose listed color/type matches a STILL-NEEDED item of the instruction.\n"
        "3. Call pick_and_place(item_id=<int>, box_id='<box_id>', target_color='<color or part type>', "
        "goal_counts={<color or part type>: <total count>, ...}, reason='<Japanese>'). "
        "For part-kitting tasks, set target_color to the part type (e.g. 'bolt', 'nut', 'peg') — NOT the tray color. "
        "goal_counts is the TOTAL per color/part requested by the whole instruction (same every turn). "
        "Avoid recently failed numbers unless no other matching candidate exists.\n"
        "4. Trust 'Goal progress' strictly for how many items have been placed so far — the robot's camera verifies "
        "placements automatically. Do NOT assume an empty box already contains an item due to shadows, wall edges, or labels.\n"
        "5. Call finish(status='done', reason='<Japanese>') only when Goal progress shows nothing still needed, "
        "or when no candidate of a still-needed color/part remains.\n"
        "If responding in text instead of native tool call, respond ONLY with JSON: "
        '{"action": "pick_and_place" | "done" | "rejected", "item_id": <int or null>, '
        '"box_id": "<box_id or null>", "target_color": "<color or part type or null>", '
        '"goal_counts": {"<color or part type>": <int>} or null, "reason": "<short Japanese explanation>"}'
    )

    log_block = ("Recent actions:\n" + "\n".join(f"- {ln}" for ln in turn_logs[-6:]) + "\n") if turn_logs else ""
    fb_line = f"Last step feedback: {turn_feedback}\n" if turn_feedback else ""
    failed_line = f"Recently failed candidate IDs (avoid if possible): {failed_item_ids}\n" if failed_item_ids else ""
    cand_line = (
        f"Candidates outside boxes in Image 1 (number=color/part measured from camera): {', '.join(candidate_descriptions)}\n"
        if candidate_descriptions
        else f"Detected candidate item IDs outside boxes in Image 1: {valid_item_ids}\n"
    )
    progress_line = f"Goal progress: {goal_progress_text}\n" if goal_progress_text else ""
    user_prompt = (
        f'User instruction: "{instruction}"\n'
        f"{cand_line}"
        f"{progress_line}"
        f"{failed_line}"
        f"{log_block}"
        f"{fb_line}"
        + "\n".join(img_desc_lines)
        + "\nCheck the candidate colors/parts and goal progress, then call ONE tool."
    )

    msgs: list[dict[str, object]] = conversation if conversation is not None else []
    added_system = False
    if len(msgs) == 0:
        msgs.append({"role": "system", "text": system_prompt})
        added_system = True
    msgs.append({"role": "user", "text": user_prompt, "images": images_b64})

    user_indices = [i for i, m in enumerate(msgs) if m.get("role") == "user"]
    keep_n = max(1, int(max_image_turns))
    for old_idx in user_indices[:-keep_n]:
        msgs[old_idx] = {"role": "user", "text": msgs[old_idx]["text"], "images": []}

    try:
        if use_native_tools:
            resp = vlm_client.post_vlm_tool_turn(
                msgs,
                tools=SOM_TOOL_SCHEMAS,
                vlm_url=vlm_url,
                vlm_model=vlm_model,
                vlm_provider=vlm_provider,
                timeout=90,
            )
            native_calls = resp.get("tool_calls") or []
            raw_text = str(resp.get("text", "")).strip()
            if native_calls:
                tc = native_calls[0]
                decision = _normalize_som_action(
                    str(tc.get("name", "")),
                    dict(tc.get("args") or {}),
                    valid_item_ids=valid_item_ids,
                    available_box_ids=available_box_ids,
                    available_categories=available_categories,
                    default_thought=raw_text,
                )
                summary = json.dumps(decision, ensure_ascii=False)
                print(f"[VLM SoM応答(tool)] {summary}")
                msgs.append({"role": "assistant", "text": summary})
                return decision
            print(f"[VLM SoM応答(text)] {raw_text}")
            decision = parse_som_decision(
                raw_text,
                valid_item_ids=valid_item_ids,
                available_box_ids=available_box_ids,
                available_categories=available_categories,
            )
            msgs.append({"role": "assistant", "text": raw_text})
            return decision

        raw_text = vlm_client.post_vlm_messages(
            msgs,
            vlm_url=vlm_url,
            vlm_model=vlm_model,
            vlm_provider=vlm_provider,
            timeout=90,
        )
        print(f"[VLM SoM応答] {raw_text}")
        decision = parse_som_decision(
            raw_text,
            valid_item_ids=valid_item_ids,
            available_box_ids=available_box_ids,
            available_categories=available_categories,
        )
        msgs.append({"role": "assistant", "text": raw_text})
        return decision
    except Exception:
        if msgs and msgs[-1].get("role") == "user":
            msgs.pop()
        if added_system and msgs and msgs[-1].get("role") == "system":
            msgs.pop()
        raise
