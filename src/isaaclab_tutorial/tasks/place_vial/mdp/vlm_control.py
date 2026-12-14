"""ステップC（VLM連携＋2カメラハイブリッド制御）用のアクション制御モジュール。

制御の流れ（案A: VLM＋関数によるプレグラスプ移動 → RL把持 → 関数による運搬・投入）:
1. 開始直後（アームがホーム姿勢で机上を隠していない時）:
   全体俯瞰カメラ（``overhead_camera``）の映像から、ローカルVLM（未接続または ``SO101_VLM_MODE=mock`` 時は
   環境の正解座標）を用いて以下2つを認識・記憶する:
   - ① 緑の箱の外にあるターゲットボールの位置 ``(ball_x, ball_y)``
   - ② 箱の領域を切り抜き（クロップ＋2x2十字線描画）して判定した空きスペースのスロット座標
2. Phase 0（ボール真上への接近フェーズ: 関数制御）:
   記憶した箱外ボール位置の真上（プレグラスプ高さ）へ等速軌道追従で移動し、グリッパーを開いた状態で静止する。
3. Phase 1（把持・持ち上げフェーズ: RLモデル制御）:
   学習済み強化学習モデル（.pt）の行動をそのまま通し、真下のボールを掴んで少し浮上させる。
4. Phase 2〜6（運搬・投入・退避フェーズ: 関数制御）:
   把持＆浮上を検知した瞬間、手首の回転角（``wrist_roll``）を維持したまま
   垂直上昇 → 記憶した空きスロット真上へ水平移動 → 降下 → リリース → 上空退避を行う。
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import urllib.request
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions.actions_cfg import RelativeJointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import RelativeJointPositionAction
from isaaclab.utils.configclass import configclass

from .task import (
    BALL_LIFT_TARGET_HEIGHT,
    BALL_PLACE_APPROACH_HEIGHT,
    BOX_HEIGHT,
    BOX_SIZE,
    ball_height,
    ball_is_holding,
    ball_lift_min_height,
    ball_radius,
    box_geometry_params,
    grasp_center_w,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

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


# 箱Lv5（3色マルチ箱）の色名エイリアスと日本語表記（--mock_vlm 等のフォールバック用）
TARGET_BOX_ALIASES: dict[str, str] = {
    "red": "red",
    "赤": "red",
    "赤い": "red",
    "あか": "red",
    "あかい": "red",
    "アカ": "red",
    "blue": "blue",
    "青": "blue",
    "青い": "blue",
    "あお": "blue",
    "あおい": "blue",
    "アオ": "blue",
    "yellow": "yellow",
    "黄": "yellow",
    "黄色": "yellow",
    "黄色い": "yellow",
    "きいろ": "yellow",
    "きいろい": "yellow",
    "キイロ": "yellow",
}

BOX_COLOR_LABELS_JA: dict[str, tuple[str, str]] = {
    "red": ("赤い箱", "赤いボール"),
    "blue": ("青い箱", "青いボール"),
    "yellow": ("黄色い箱", "黄色いボール"),
}


def resolve_target_box_color(raw: str | None = None) -> str:
    """環境変数 ``SO101_TARGET_BOX`` または指定文字列（単語・自然文）から対象箱の色キー（'red'/'blue'/'yellow'）を返す。"""
    value = (raw if raw is not None else os.environ.get("SO101_TARGET_BOX", "blue")).strip().lower()
    if value in ("", "auto"):
        return "blue"
    if value in TARGET_BOX_ALIASES:
        return TARGET_BOX_ALIASES[value]
    # 自然文（「赤い箱に入れて」「あお」「きいろにお願い」「put it in the blue box」等）からの色キーワード抽出
    for keyword, color_key in (
        ("yellow", "yellow"),
        ("黄色", "yellow"),
        ("きいろ", "yellow"),
        ("キイロ", "yellow"),
        ("黄", "yellow"),
        ("red", "red"),
        ("あか", "red"),
        ("アカ", "red"),
        ("赤", "red"),
        ("blue", "blue"),
        ("あお", "blue"),
        ("アオ", "blue"),
        ("青", "blue"),
    ):
        if keyword in value:
            return color_key
    raise ValueError(
        f"Unknown SO101_TARGET_BOX={value!r}. Choose from ('red', 'blue', 'yellow', '赤', '青', '黄')."
    )


def ask_local_vlm_target_box(
    rgb_tensor: torch.Tensor,
    instruction: str,
    vlm_url: str = "http://localhost:11434/api/chat",
    vlm_model: str = "gemma4:12b",
) -> tuple[str | None, str]:
    """俯瞰カメラ画像とユーザーの自然文指示をローカルVLMへ送り、投入先の箱色（'red'/'blue'/'yellow'）または None を返す。

    存在しない色や意味不明・曖昧な指示の場合は ``(None, reason)`` を返し、呼び出し側で再指示を促せるようにする。
    """
    from PIL import Image

    img_np = rgb_tensor[0, ..., :3].detach().cpu().numpy()
    if img_np.dtype != "uint8":
        img_np = (img_np.clip(0.0, 1.0) * 255).astype("uint8")
    pil_img = Image.fromarray(img_np)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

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
    payload = {
        "model": vlm_model,
        "messages": [{"role": "user", "content": prompt, "images": [img_b64]}],
        "stream": False,
        "think": False,
        "options": {"temperature": 0.0},
    }
    req = urllib.request.Request(
        vlm_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        res_json = json.loads(resp.read().decode("utf-8"))
    content = res_json["message"]["content"]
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


def _resolve_active_box(
    env: ManagerBasedRLEnv, origins: torch.Tensor
) -> tuple[str, str | None, torch.Tensor, tuple[str, float, float, float], list[tuple[str, float, float, float, float]]]:
    """シーンから対象箱を解決する（単箱 ``box`` と 3色マルチ箱 ``box_red/blue/yellow`` の両対応）。

    Returns:
        ``(box_name, color_key, box_local_pos, (shape, size_x, size_y, height), all_box_footprints)``
    """
    scene_keys = set(env.scene.keys())  # noqa: SIM118
    multi_names = [f"box_{c}" for c in ("red", "blue", "yellow") if f"box_{c}" in scene_keys]
    if multi_names:
        color_key = resolve_target_box_color()
        box_name = f"box_{color_key}"
        if box_name not in scene_keys:
            box_name = multi_names[0]
            color_key = box_name.removeprefix("box_")
        all_names = multi_names
    else:
        color_key = None
        box_name = "box"
        all_names = ["box"] if "box" in scene_keys else []

    box_entity = env.scene[box_name]
    box_local = box_entity.data.root_pos_w.torch - origins
    spawn = box_entity.cfg.spawn
    shape = str(getattr(spawn, "shape", "square"))
    base_size = float(getattr(spawn, "size", BOX_SIZE))
    size_x = float(getattr(spawn, "size_x", None) or base_size)
    size_y = float(getattr(spawn, "size_y", None) or base_size)
    height = float(getattr(spawn, "height", BOX_HEIGHT))

    footprints: list[tuple[str, float, float, float, float]] = []
    for name in all_names:
        ent = env.scene[name]
        pos = ent.data.root_pos_w.torch[0] - origins[0]
        sp = ent.cfg.spawn
        sp_shape = str(getattr(sp, "shape", "square"))
        sp_base = float(getattr(sp, "size", BOX_SIZE))
        sp_sx = float(getattr(sp, "size_x", None) or sp_base)
        sp_sy = float(getattr(sp, "size_y", None) or sp_base)
        footprints.append((sp_shape, float(pos[0]), float(pos[1]), sp_sx, sp_sy))

    return box_name, color_key, box_local, (shape, size_x, size_y, height), footprints


def _get_overhead_camera_params(env: ManagerBasedRLEnv) -> tuple[tuple[float, float, float], float, float]:
    """環境の ``overhead_camera`` 設定から (pos, focal_length, horizontal_aperture) を取得する。"""
    default_pos = (0.28, 0.0, 0.65)
    default_fl = 18.0
    default_ha = 20.955
    if "overhead_camera" not in env.scene.sensors:
        return default_pos, default_fl, default_ha
    cam_cfg = env.scene.sensors["overhead_camera"].cfg
    pos = tuple(float(v) for v in cam_cfg.offset.pos)
    fl = float(getattr(cam_cfg.spawn, "focal_length", default_fl))
    ha = float(getattr(cam_cfg.spawn, "horizontal_aperture", default_ha))
    return (pos[0], pos[1], pos[2]), fl, ha


def _crop_and_annotate_box_image(
    rgb_tensor: torch.Tensor,
    box_local_xy: tuple[float, float],
    cam_pos: tuple[float, float, float] = (0.28, 0.0, 0.65),
    focal_length: float = 18.0,
    horizontal_aperture: float = 20.955,
    box_shape: str = "square",
    box_size_x: float = BOX_SIZE,
    box_size_y: float = BOX_SIZE,
    box_height: float = BOX_HEIGHT,
):
    """俯瞰カメラ画像から箱の周辺だけを切り抜き、形状に応じた区切り線とラベルを描画したPIL画像を返す。

    * ``square`` / ``circle``: 2x2 十字線 + ``TL / TR / BL / BR``
    * ``rectangle``: 縦方向（前後X）に横線3本で4分割 + 上から ``1 / 2 / 3 / 4``
    """
    from PIL import Image, ImageDraw

    img_np = rgb_tensor[0, ..., :3].detach().cpu().numpy()
    if img_np.dtype != "uint8":
        img_np = (img_np.clip(0.0, 1.0) * 255).astype("uint8")
    pil_img = Image.fromarray(img_np)
    w, h = pil_img.size

    # カメラから箱の上面までの距離 [m] と 1m あたりのピクセル数
    depth = max(cam_pos[2] - (0.035 + 0.5 * box_height), 0.1)
    fov_w_m = depth * (horizontal_aperture / focal_length)
    px_per_m = w / fov_w_m

    # 画像の右 = -Y（幅方向=box_size_y）、画像の上 = +X（高さ方向=box_size_x）に対応
    cx = w * 0.5 - (box_local_xy[1] - cam_pos[1]) * px_per_m
    cy = h * 0.5 - (box_local_xy[0] - cam_pos[0]) * px_per_m

    if box_shape == "rectangle":
        half_crop_w = max(int(0.5 * box_size_y * 1.55 * px_per_m), 24)
        half_crop_h = max(int(0.5 * box_size_x * 1.12 * px_per_m), 48)
        left = max(0, int(cx - half_crop_w))
        top = max(0, int(cy - half_crop_h))
        right = min(w, int(cx + half_crop_w))
        bottom = min(h, int(cy + half_crop_h))

        out_w, out_h = 160, 384
        cropped = pil_img.crop((left, top, right, bottom)).resize((out_w, out_h), Image.Resampling.BILINEAR)
        draw = ImageDraw.Draw(cropped)

        # 箱の内側上端・下端に対応する出力画像のY座標を求め、4区画に均等分割
        crop_h_px = max(bottom - top, 1)
        scale_y = out_h / crop_h_px
        inner_half_x_px = 0.5 * max(box_size_x - 0.012, 0.05) * px_per_m
        y_top = max(0.0, (cy - inner_half_x_px - top) * scale_y)
        y_bot = min(float(out_h), (cy + inner_half_x_px - top) * scale_y)
        band_h = (y_bot - y_top) / 4.0

        for k in (1, 2, 3):
            y_line = int(round(y_top + k * band_h))
            draw.line([(0, y_line), (out_w, y_line)], fill=(255, 255, 0), width=2)
        for idx in range(4):
            lx = 8
            ly = int(round(y_top + idx * band_h + 6))
            draw.rectangle([(lx - 2, ly - 2), (lx + 16, ly + 16)], fill=(0, 0, 0))
            draw.text((lx + 3, ly + 1), str(idx + 1), fill=(255, 255, 0))
        return cropped

    # 正方形・丸型: 2x2 の十字線と象限ラベルを描画
    box_span = max(box_size_x, box_size_y)
    half_crop = max(int(0.5 * box_span * 1.35 * px_per_m), 32)
    left = max(0, int(cx - half_crop))
    top = max(0, int(cy - half_crop))
    right = min(w, int(cx + half_crop))
    bottom = min(h, int(cy + half_crop))

    cropped = pil_img.crop((left, top, right, bottom)).resize((256, 256), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(cropped)
    draw.line([(128, 0), (128, 256)], fill=(255, 255, 0), width=2)
    draw.line([(0, 128), (256, 128)], fill=(255, 255, 0), width=2)
    draw.text((8, 8), "TL", fill=(255, 255, 0))
    draw.text((228, 8), "TR", fill=(255, 255, 0))
    draw.text((8, 236), "BL", fill=(255, 255, 0))
    draw.text((228, 236), "BR", fill=(255, 255, 0))
    return cropped


def ask_local_vlm_ball_position(
    rgb_tensor: torch.Tensor,
    ball_z: float = 0.060,
    box_local_xy: tuple[float, float] = (0.33, -0.10),
    cam_pos: tuple[float, float, float] = (0.28, 0.0, 0.65),
    focal_length: float = 18.0,
    horizontal_aperture: float = 20.955,
    vlm_url: str = "http://localhost:11434/api/chat",
    vlm_model: str = "qwen2.5vl:7b",
    box_shape: str = "square",
    box_size_x: float = BOX_SIZE,
    box_size_y: float = BOX_SIZE,
    exclude_boxes: list[tuple[str, float, float, float, float]] | None = None,
) -> tuple[float, float]:
    """俯瞰カメラの全体RGB画像をローカルVLMへ送り、箱の外にあるターゲットボールのローカルXY座標 [m] を推定する。"""
    from PIL import Image

    img_np = rgb_tensor[0, ..., :3].detach().cpu().numpy()
    if img_np.dtype != "uint8":
        img_np = (img_np.clip(0.0, 1.0) * 255).astype("uint8")
    pil_img = Image.fromarray(img_np)
    w, h = pil_img.size
    try:
        pil_img.save("/tmp/vlm_last_full_input.png")
    except OSError:
        pass

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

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
    payload = {
        "model": vlm_model,
        "messages": [{"role": "user", "content": prompt, "images": [img_b64]}],
        "stream": False,
        "think": False,
        "options": {"temperature": 0.0},
    }
    req = urllib.request.Request(
        vlm_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        res_json = json.loads(resp.read().decode("utf-8"))
    content = res_json["message"]["content"]
    print(f"[VLMボール検出応答] {content}")

    # bbox_2d / bbox の4数値 [x1, y1, x2, y2] を最優先で抽出
    u: float | None = None
    v: float | None = None
    bbox_match = re.search(
        r'"(?:bbox_2d|bbox)"\s*:\s*\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]',
        content,
    )
    if bbox_match:
        x1, y1, x2, y2 = (float(bbox_match.group(i)) for i in range(1, 5))
        # Qwen2.5-VL が 0..1000 正規化座標で返した場合は実ピクセルへスケーリング
        if max(x1, x2) > w or max(y1, y2) > h:
            x1, x2 = x1 * w / 1000.0, x2 * w / 1000.0
            y1, y2 = y1 * h / 1000.0, y2 * h / 1000.0
        u = 0.5 * (x1 + x2)
        v = 0.5 * (y1 + y2)
    else:
        # フォールバック: center [cx, cy] または生の4数値配列 [x1, y1, x2, y2]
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

    # ピンホール逆投影（画像の右=-Y, 画像の上=+X）でボール中心高さ平面上のローカルXY座標 [m] を算出
    depth = max(cam_pos[2] - ball_z, 0.1)
    fov_w_m = depth * (horizontal_aperture / focal_length)
    px_per_m = w / fov_w_m
    ball_y = cam_pos[1] - (u - w * 0.5) / px_per_m
    ball_x = cam_pos[0] - (v - h * 0.5) / px_per_m

    # 箱の内側を誤検出していないか安全チェック（単箱・3色マルチ箱、正方形・長方形・丸型対応）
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


def _parse_empty_slot_response(content: str, box_shape: str = "square") -> str:
    """VLMの応答テキストから空きスロットキー（長方形は '1'〜'4'、正方形・丸型は 'top_left' 等）を抽出する。"""
    if box_shape == "rectangle":
        match = re.search(r'"empty_slot"\s*:\s*"?([1-4])"?', content)
        if match:
            return match.group(1)
        matches = re.findall(r"(?<![0-9])([1-4])(?![0-9])", content)
        if matches:
            return matches[-1]
        raise ValueError(f"VLMの応答から長方形スロット番号(1〜4)を抽出できませんでした: {content}")

    # 1. 厳密な JSON 形式を最優先で抽出
    match = re.search(r'"empty_slot"\s*:\s*"(top_left|top_right|bottom_left|bottom_right)"', content)
    if match:
        return match.group(1)
    # 2. JSON以外の文章で返った場合、先頭バイアスを避けるため最後に言及された結論を採用
    matches = re.findall(r"\b(top_left|top_right|bottom_left|bottom_right)\b", content)
    if matches:
        return matches[-1]
    # 3. 短縮ラベル（TL/TR/BL/BR）で返った場合のフォールバック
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
    vlm_url: str = "http://localhost:11434/api/chat",
    vlm_model: str = "qwen2.5vl:7b",
    box_shape: str = "square",
    box_size_x: float = BOX_SIZE,
    box_size_y: float = BOX_SIZE,
    box_height: float = BOX_HEIGHT,
    box_color_key: str | None = None,
) -> str:
    """俯瞰カメラのRGB画像から箱を切り抜いてローカルVLMへ送り、空いているスロットキーを判定させる。"""
    pil_img = _crop_and_annotate_box_image(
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

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    box_label, ball_label = BOX_COLOR_LABELS_JA.get(box_color_key or "", ("緑色の箱", "青いボール"))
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
    payload = {
        "model": vlm_model,
        "messages": [{"role": "user", "content": prompt, "images": [img_b64]}],
        "stream": False,
        "think": False,
        "options": {"temperature": 0.0},
    }
    req = urllib.request.Request(
        vlm_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        res_json = json.loads(resp.read().decode("utf-8"))
    content = res_json["message"]["content"]
    print(f"[VLM応答] {content}")
    return _parse_empty_slot_response(content, box_shape=box_shape)


SO101_ALL_JOINTS: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

# 等速軌道追従パラメータ（重力＋クーロン静止摩擦によるストールを防ぎつつ滑らかに動かす）
_TRAJ_MAX_STEP_RAD: float = 0.04
_TRAJ_MAX_LEAD_RAD: float = 0.20


def compute_pregrasp_z(env: ManagerBasedRLEnv, clearance: float = 0.045) -> torch.Tensor:
    """AI/幾何計算: 机高さ(0.035) + ボール直径(2*r) + クリアランスからボール真上のプレグラスプ高さを算出する。"""
    r = ball_radius(env)
    return 0.035 + 2.0 * r + clearance


def compute_safe_lift_z(env: ManagerBasedRLEnv, box_height: float = BOX_HEIGHT, margin: float = 0.025) -> torch.Tensor:
    """AI/幾何計算: 机高さ(0.035) + 箱の壁の高さ + ボール半径 + 安全マージンから必要持ち上げ高さを動的算出する。"""
    r = ball_radius(env)
    return 0.035 + box_height + r + margin


def move_arm_approach_ball_joints(
    env: ManagerBasedRLEnv, ball_xy_local: torch.Tensor, pregrasp_z: torch.Tensor, wrist_roll: torch.Tensor
) -> torch.Tensor:
    """VLMが検出した箱外ボールの真上（プレグラスプ位置）へ移動する5関節角度を算出する。"""
    target_xyz = torch.zeros((env.num_envs, 3), device=env.device)
    target_xyz[:, :2] = ball_xy_local
    target_xyz[:, 2] = pregrasp_z
    q = _solve_arm_joints_from_table(env, target_xyz)
    q[:, 4] = wrist_roll
    return q


def move_arm_vertical_joints(
    env: ManagerBasedRLEnv,
    lift_z: torch.Tensor,
    wrist_roll: torch.Tensor,
    lift_xy_local: torch.Tensor | None = None,
) -> torch.Tensor:
    """把持開始時のXY座標を保ったまま、指定された高さ lift_z まで真上に垂直上昇する5関節角度を算出する。"""
    if lift_xy_local is None:
        origins = env.scene.env_origins
        lift_xy_local = (grasp_center_w(env) - origins)[:, :2]
    target_xyz = torch.zeros((env.num_envs, 3), device=env.device)
    target_xyz[:, :2] = lift_xy_local
    target_xyz[:, 2] = lift_z
    q = _solve_arm_joints_from_table(env, target_xyz)
    q[:, 4] = wrist_roll
    return q


def move_arm_horizontal_joints(
    env: ManagerBasedRLEnv, target_xy_local: torch.Tensor, lift_z: torch.Tensor, wrist_roll: torch.Tensor
) -> torch.Tensor:
    """安全高さ lift_z を維持したまま、目標XY座標の真上へ水平移動する5関節角度を算出する。"""
    target_xyz = torch.zeros((env.num_envs, 3), device=env.device)
    target_xyz[:, :2] = target_xy_local
    target_xyz[:, 2] = lift_z
    q = _solve_arm_joints_from_table(env, target_xyz)
    q[:, 4] = wrist_roll
    return q


def move_arm_drop_joints(
    env: ManagerBasedRLEnv, target_xy_local: torch.Tensor, drop_z: torch.Tensor, wrist_roll: torch.Tensor
) -> torch.Tensor:
    """目標XY座標の上空から、箱の中の投下高さ drop_z まで垂直降下する5関節角度を算出する。"""
    target_xyz = torch.zeros((env.num_envs, 3), device=env.device)
    target_xyz[:, :2] = target_xy_local
    target_xyz[:, 2] = drop_z
    q = _solve_arm_joints_from_table(env, target_xyz)
    q[:, 4] = wrist_roll
    return q


def _ensure_vlm_state(env: ManagerBasedRLEnv) -> None:
    """環境上に3層アーキテクチャ連携（VLM + 決定論的移動メソッド）用の状態テンソルとFKテーブルを初期化する。"""
    if hasattr(env, "_so101_vlm_initialized"):
        return
    n = env.num_envs
    device = env.device
    robot = env.scene["robot"]
    arm_joint_ids, _ = robot.find_joints(list(SO101_ALL_JOINTS[:5]), preserve_order=True)
    all_joint_ids, _ = robot.find_joints(list(SO101_ALL_JOINTS), preserve_order=True)

    env._so101_vlm_initialized = True
    env._so101_vlm_arm_joint_ids = arm_joint_ids
    env._so101_vlm_all_joint_ids = all_joint_ids
    # phase: 0=APPROACH_BALL(関数), 1=RL_PICK(RL), 2=LIFT_VERTICAL, 3=MOVE_HORIZONTAL, 4=DROP_VERTICAL, 5=RELEASE, 6=RETRACT
    env._so101_vlm_phase = torch.zeros(n, dtype=torch.long, device=device)
    env._so101_vlm_phase_timer = torch.zeros(n, dtype=torch.long, device=device)
    env._so101_vlm_queried = torch.zeros(n, dtype=torch.bool, device=device)
    env._so101_vlm_ball_xy = torch.zeros((n, 2), dtype=torch.float32, device=device)
    env._so101_vlm_slot_offset = torch.zeros((n, 2), dtype=torch.float32, device=device)
    env._so101_vlm_saved_lift_xy = torch.zeros((n, 2), dtype=torch.float32, device=device)
    env._so101_vlm_saved_wrist_roll = torch.full((n,), -0.8044, dtype=torch.float32, device=device)
    env._so101_vlm_target_q = torch.zeros((n, 5), dtype=torch.float32, device=device)
    env._so101_vlm_cmd_q = torch.zeros((n, 5), dtype=torch.float32, device=device)
    env._so101_vlm_fk_table: tuple[torch.Tensor, torch.Tensor] | None = None


def _calibrate_fk_table(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """机全域をカバーする5関節角度と両爪中心ローカル座標(XYZ)の対応テーブルをFKで構築する。

    異なる手首角度（``wrist_flex``）のIK解を補間で混ぜないよう、
    標準テーブル（``wrist_flex=1.15``）と遠距離リーチ用テーブル（``wrist_flex=0.75``）を分離して返す。
    """
    robot = env.scene["robot"]
    device = env.device
    saved_q = robot.data.joint_pos.torch.clone()
    all_joint_ids = env._so101_vlm_all_joint_ids

    pans = torch.linspace(-1.75, 1.75, 29, device=device)
    lifts = torch.linspace(-0.75, 1.15, 15, device=device)
    elbows = torch.linspace(-1.15, 0.55, 13, device=device)
    grid_pan, grid_lift, grid_elbow = torch.meshgrid(pans, lifts, elbows, indexing="ij")
    num_pts = grid_pan.numel()

    n = env.num_envs
    all_ids = torch.arange(n, device=device)
    origins = env.scene.env_origins

    def _build_for_wrist(wrist_flex: float) -> tuple[torch.Tensor, torch.Tensor]:
        q_ordered = torch.zeros((num_pts, 6), device=device)
        q_ordered[:, 0] = grid_pan.reshape(-1)
        q_ordered[:, 1] = grid_lift.reshape(-1)
        q_ordered[:, 2] = grid_elbow.reshape(-1)
        q_ordered[:, 3] = wrist_flex
        q_ordered[:, 4] = -0.8044
        q_ordered[:, 5] = math.radians(18.0)

        q_sim = torch.zeros_like(q_ordered)
        q_sim[:, all_joint_ids] = q_ordered

        tcp_local = torch.zeros((num_pts, 3), device=device)
        for start in range(0, num_pts, n):
            chunk = q_sim[start : start + n]
            k = len(chunk)
            robot.write_joint_position_to_sim_index(position=chunk, env_ids=all_ids[:k])
            env.sim.forward()
            tcp_w = grasp_center_w(env)[:k]
            tcp_local[start : start + k] = tcp_w - origins[:k]

        valid_mask = tcp_local[:, 2] >= 0.030
        return q_ordered[valid_mask, :5], tcp_local[valid_mask]

    q_std, tcp_std = _build_for_wrist(1.15)
    q_far, tcp_far = _build_for_wrist(0.75)

    robot.write_joint_position_to_sim_index(position=saved_q, env_ids=all_ids)
    env.sim.forward()

    print(
        f"[VLM制御] アームFKテーブル構築完了 "
        f"(標準={len(q_std)}/{num_pts}, 遠距離={len(q_far)}/{num_pts}, "
        f"Z範囲: {float(tcp_std[:, 2].min()):.3f}〜{float(tcp_std[:, 2].max()):.3f}m)"
    )
    return q_std, tcp_std, q_far, tcp_far


def _solve_arm_joints_from_table(
    env: ManagerBasedRLEnv, target_local_xyz: torch.Tensor
) -> torch.Tensor:
    """FKテーブルから目標ローカル座標 ``target_local_xyz`` [N, 3] に対応する5関節角度 [N, 5] を補間算出する。

    標準テーブル（``wrist_flex=1.15``）を優先し、2.5cm以内に届かない遠距離目標のみ
    遠距離テーブル（``wrist_flex=0.75``）へ切り替える（異なる手首角は決して混在補間しない）。
    """
    if env._so101_vlm_fk_table is None:
        env._so101_vlm_fk_table = _calibrate_fk_table(env)
    q_std, tcp_std, q_far, tcp_far = env._so101_vlm_fk_table

    dists_std = torch.linalg.vector_norm(tcp_std.unsqueeze(0) - target_local_xyz.unsqueeze(1), dim=-1)
    top_d_std, top_i_std = dists_std.topk(4, largest=False, dim=-1)
    w_std = (-top_d_std / 0.012).softmax(dim=-1)
    q_out_std = (q_std[top_i_std] * w_std.unsqueeze(-1)).sum(dim=1)

    need_far = top_d_std[:, 0] > 0.025
    if not need_far.any():
        return q_out_std

    dists_far = torch.linalg.vector_norm(tcp_far.unsqueeze(0) - target_local_xyz.unsqueeze(1), dim=-1)
    top_d_far, top_i_far = dists_far.topk(4, largest=False, dim=-1)
    w_far = (-top_d_far / 0.012).softmax(dim=-1)
    q_out_far = (q_far[top_i_far] * w_far.unsqueeze(-1)).sum(dim=1)

    use_far = need_far & (top_d_far[:, 0] < top_d_std[:, 0])
    return torch.where(use_far.unsqueeze(-1), q_out_far, q_out_std)


def _update_vlm_transport_state(env: ManagerBasedRLEnv) -> None:
    """開始直後のVLM認識（箱外ボール位置＋指示箱の空きスロット）、および全フェーズ（接近→RL把持→運搬→リリース）の状態を更新する。"""
    _ensure_vlm_state(env)
    origins = env.scene.env_origins
    box_name, box_color_key, box_local, (box_shape, box_size_x, box_size_y, box_height), all_box_footprints = (
        _resolve_active_box(env, origins)
    )
    ball_local = env.scene["ball"].data.root_pos_w.torch - origins

    # 0. 把持中の接触状態を乱さないよう、アームがホーム姿勢にある開始時点でFKテーブルを事前構築しておく
    if env._so101_vlm_fk_table is None:
        env._so101_vlm_fk_table = _calibrate_fk_table(env)

    # 1. エピソード開始直後（アームがまだホーム姿勢で机上を隠していない時）に全体カメラでボール位置と空きスロットを記憶する
    if (env.episode_length_buf >= 1).any() and not env._so101_vlm_queried.all():
        vlm_mode = os.environ.get("SO101_VLM_MODE", "auto").lower()
        vlm_url = os.environ.get("SO101_VLM_URL", "http://localhost:11434/api/chat")
        vlm_model = os.environ.get("SO101_VLM_MODEL", "qwen2.5vl:7b")

        # デフォルト（フォールバック／モック用）として環境の正解ボール位置と指示箱の正解空きスロットをセット
        default_ball_xy = ball_local[:, :2].clone()
        if box_color_key is not None and hasattr(env, "_so101_multibox_empty_slots"):
            default_offset = env._so101_multibox_empty_slots[box_color_key].clone()
        else:
            default_offset = getattr(
                env, "_so101_empty_slot_offset", torch.zeros((env.num_envs, 2), device=env.device)
            ).clone()
        env._so101_vlm_ball_xy[:] = default_ball_xy
        env._so101_vlm_slot_offset[:] = default_offset

        target_tag = f"{box_name}({box_color_key})" if box_color_key is not None else box_name
        skip_pregrasp = os.environ.get("SO101_SKIP_PREGRASP", "1").lower() not in ("0", "false", "no")
        if vlm_mode != "mock" and "overhead_camera" in env.scene.sensors:
            env.scene.sensors["overhead_camera"].update(dt=env.step_dt)
            rgb = env.scene.sensors["overhead_camera"].data.output["rgb"].torch
            cam_pos, focal_length, horizontal_aperture = _get_overhead_camera_params(env)
            box_xy = (float(box_local[0, 0]), float(box_local[0, 1]))
            ball_z = float(0.035 + ball_radius(env)[0])

            # ① 箱外ボールの位置推定（Phase 0 スキップ時は不要なため省略して応答を高速化）
            if not skip_pregrasp:
                try:
                    bx, by = ask_local_vlm_ball_position(
                        rgb,
                        ball_z=ball_z,
                        box_local_xy=box_xy,
                        cam_pos=cam_pos,
                        focal_length=focal_length,
                        horizontal_aperture=horizontal_aperture,
                        vlm_url=vlm_url,
                        vlm_model=vlm_model,
                        box_shape=box_shape,
                        box_size_x=box_size_x,
                        box_size_y=box_size_y,
                        exclude_boxes=all_box_footprints,
                    )
                    env._so101_vlm_ball_xy[:, 0] = bx
                    env._so101_vlm_ball_xy[:, 1] = by
                    err_cm = math.hypot(bx - float(default_ball_xy[0, 0]), by - float(default_ball_xy[0, 1])) * 100.0
                    print(
                        f"[VLM判定] 箱外ボール位置: ({bx:.3f}, {by:.3f}) "
                        f"(正解: ({float(default_ball_xy[0, 0]):.3f}, {float(default_ball_xy[0, 1]):.3f}), 誤差: {err_cm:.1f}cm)"
                    )
                except Exception as err:
                    print(
                        f"[VLM判定] ボール位置推定に失敗したため環境のボール実座標を使用します "
                        f"(pos=({float(default_ball_xy[0, 0]):.3f}, {float(default_ball_xy[0, 1]):.3f})): {err}"
                    )

            # ② 指示箱の空きスロット判定（正方形・丸型: TL/TR/BL/BR、長方形: 1〜4）
            try:
                slot_key = ask_local_vlm_empty_slot(
                    rgb,
                    box_local_xy=box_xy,
                    cam_pos=cam_pos,
                    focal_length=focal_length,
                    horizontal_aperture=horizontal_aperture,
                    vlm_url=vlm_url,
                    vlm_model=vlm_model,
                    box_shape=box_shape,
                    box_size_x=box_size_x,
                    box_size_y=box_size_y,
                    box_height=box_height,
                    box_color_key=box_color_key,
                )
                slot_table = SLOT_OFFSETS_BY_SHAPE.get(box_shape, SLOT_OFFSETS)
                dx, dy = slot_table[slot_key]
                env._so101_vlm_slot_offset[:, 0] = dx
                env._so101_vlm_slot_offset[:, 1] = dy
                print(
                    f"[VLM判定] 対象箱={target_tag} 判定スロット({box_shape}): {slot_key} -> offset=({dx:+.3f}, {dy:+.3f}) "
                    f"(正解: ({float(default_offset[0, 0]):+.3f}, {float(default_offset[0, 1]):+.3f}))"
                )
            except Exception as err:
                print(
                    f"[VLM判定] 対象箱={target_tag} ローカルVLM未接続のため環境の空きスロット座標を使用します "
                    f"(offset=({float(default_offset[0, 0]):+.3f}, {float(default_offset[0, 1]):+.3f})): {err}"
                )
        else:
            print(
                f"[VLM判定] 対象箱={target_tag} ボール位置・空きスロット座標を記憶(モック): "
                f"ball=({float(default_ball_xy[0, 0]):.3f}, {float(default_ball_xy[0, 1]):.3f}), "
                f"slot_offset=({float(default_offset[0, 0]):+.3f}, {float(default_offset[0, 1]):+.3f})"
            )

        env._so101_vlm_queried[:] = True

    # 2. フェーズ別シーケンス制御
    phase = env._so101_vlm_phase
    holding = ball_is_holding(env)
    pregrasp_z = compute_pregrasp_z(env)
    lift_z = compute_safe_lift_z(env)
    target_xy_local = box_local[:, :2] + env._so101_vlm_slot_offset
    tcp_local = grasp_center_w(env) - origins
    arm_joint_ids = env._so101_vlm_arm_joint_ids
    current_arm_q = env.scene["robot"].data.joint_pos.torch[:, arm_joint_ids]
    current_wrist_roll = current_arm_q[:, 4]

    # Phase 0: 関数によるボール真上（プレグラスプ位置）への接近移動（SO101_SKIP_PREGRASP=1 の場合は即 Phase 1 へ）
    in_phase0 = phase == 0
    if in_phase0.any():
        queried = env._so101_vlm_queried
        skip_pregrasp = os.environ.get("SO101_SKIP_PREGRASP", "1").lower() not in ("0", "false", "no")
        if skip_pregrasp:
            approach_done = in_phase0 & queried
            if approach_done.any():
                env._so101_vlm_phase = torch.where(approach_done, torch.tensor(1, device=env.device), env._so101_vlm_phase)
                env._so101_vlm_phase_timer = torch.where(
                    approach_done, torch.tensor(0, device=env.device), env._so101_vlm_phase_timer
                )
                phase = env._so101_vlm_phase
                print("[3層連携] Phase 0 スキップ -> ホーム姿勢から直接 RL把持フェーズへ移行")
        else:
            # 撮影前（ステップ0）はホーム姿勢を維持し、撮影完了後にボール真上へ移動する
            q_approach = move_arm_approach_ball_joints(
                env, env._so101_vlm_ball_xy, pregrasp_z, env._so101_vlm_saved_wrist_roll
            )
            q_phase0 = torch.where(queried.unsqueeze(-1), q_approach, current_arm_q)
            env._so101_vlm_target_q = torch.where(in_phase0.unsqueeze(-1), q_phase0, env._so101_vlm_target_q)
            env._so101_vlm_phase_timer = torch.where(
                in_phase0 & queried, env._so101_vlm_phase_timer + 1, env._so101_vlm_phase_timer
            )

            xy_dist_ball = torch.linalg.vector_norm(tcp_local[:, :2] - env._so101_vlm_ball_xy, dim=-1)
            z_err_ball = (tcp_local[:, 2] - pregrasp_z).abs()
            approach_done = in_phase0 & queried & (
                ((xy_dist_ball < 0.015) & (z_err_ball < 0.025)) | (env._so101_vlm_phase_timer >= 90)
            )
            if approach_done.any():
                env._so101_vlm_phase = torch.where(approach_done, torch.tensor(1, device=env.device), env._so101_vlm_phase)
                env._so101_vlm_phase_timer = torch.where(
                    approach_done, torch.tensor(0, device=env.device), env._so101_vlm_phase_timer
                )
                phase = env._so101_vlm_phase
                print(
                    f"[3層連携] ボール真上到達 (xy誤差={float(xy_dist_ball[0])*100:.1f}cm, "
                    f"tcp_z={float(tcp_local[0, 2]):.3f}m) -> RL把持フェーズへ移行"
                )

    # Phase 1: RLモデルによる把持＆浮上中 -> 机から浮上＆把持確認でPhase 2（垂直上昇）へ移行
    newly_grasped = (phase == 1) & holding & (ball_height(env) >= (ball_lift_min_height(env) + 0.008))
    if newly_grasped.any():
        env._so101_vlm_saved_wrist_roll = torch.where(
            newly_grasped, current_wrist_roll, env._so101_vlm_saved_wrist_roll
        )
        # 上昇中に円弧運動で目標XYがドリフトしないよう、把持完了時点のXYを固定保存する
        env._so101_vlm_saved_lift_xy = torch.where(
            newly_grasped.unsqueeze(-1), tcp_local[:, :2], env._so101_vlm_saved_lift_xy
        )
        # 等速軌道追従の初期指令角を現在の実測角に合わせる
        env._so101_vlm_cmd_q = torch.where(
            newly_grasped.unsqueeze(-1), current_arm_q, env._so101_vlm_cmd_q
        )
        env._so101_vlm_phase = torch.where(newly_grasped, torch.tensor(2, device=env.device), env._so101_vlm_phase)
        env._so101_vlm_phase_timer = torch.where(newly_grasped, torch.tensor(0, device=env.device), env._so101_vlm_phase_timer)
        # 同じステップ内で直ちに Phase 2 の目標角を計算できるよう phase を再取得する（ゼロ指令防止）
        phase = env._so101_vlm_phase
        print(f"[3層連携] 把持完了を検知 -> プログラム垂直持ち上げフェーズへ移行 (lift_z={float(lift_z[0]):.3f}m)")

    # Phase 2: 垂直上昇（固定した把持XYのまま真上に lift_z まで持ち上げる）
    in_phase2 = phase == 2
    if in_phase2.any():
        q_lift = move_arm_vertical_joints(
            env, lift_z, env._so101_vlm_saved_wrist_roll, lift_xy_local=env._so101_vlm_saved_lift_xy
        )
        env._so101_vlm_target_q = torch.where(in_phase2.unsqueeze(-1), q_lift, env._so101_vlm_target_q)
        env._so101_vlm_phase_timer = torch.where(
            in_phase2, env._so101_vlm_phase_timer + 1, env._so101_vlm_phase_timer
        )
        joint_err = (q_lift - current_arm_q).abs().amax(dim=-1)
        # TCP高さが目標-1.5cmに達するか、関節角が十分収束／一定時間経過しつつ壁越え安全高さ(-3.0cm)に達したら水平移動へ
        lift_reached = in_phase2 & (
            (tcp_local[:, 2] >= (lift_z - 0.015))
            | ((joint_err < 0.035) & (tcp_local[:, 2] >= (lift_z - 0.025)))
            | ((env._so101_vlm_phase_timer >= 60) & (tcp_local[:, 2] >= (lift_z - 0.030)))
        )
        if lift_reached.any():
            env._so101_vlm_phase = torch.where(lift_reached, torch.tensor(3, device=env.device), env._so101_vlm_phase)
            env._so101_vlm_phase_timer = torch.where(lift_reached, torch.tensor(0, device=env.device), env._so101_vlm_phase_timer)
            print(
                f"[3層連携] 垂直持ち上げ完了 (tcp_z={float(tcp_local[0, 2]):.3f}m) -> 空きスロット水平移動フェーズへ移行"
            )

    # Phase 3: 水平移動（lift_z を維持したまま空きスロット直上へ運搬）
    in_phase3 = phase == 3
    if in_phase3.any():
        q_move = move_arm_horizontal_joints(env, target_xy_local, lift_z, env._so101_vlm_saved_wrist_roll)
        env._so101_vlm_target_q = torch.where(in_phase3.unsqueeze(-1), q_move, env._so101_vlm_target_q)
        env._so101_vlm_phase_timer = torch.where(
            in_phase3, env._so101_vlm_phase_timer + 1, env._so101_vlm_phase_timer
        )
        xy_dist = torch.linalg.vector_norm(tcp_local[:, :2] - target_xy_local, dim=-1)
        ball_xy_speed = torch.linalg.vector_norm(env.scene["ball"].data.root_lin_vel_w.torch[:, :2], dim=-1)
        aligned_and_calm = in_phase3 & (
            ((xy_dist < 0.015) & (ball_xy_speed < 0.06))
            | ((env._so101_vlm_phase_timer >= 90) & (xy_dist < 0.045) & (ball_xy_speed < 0.08))
        )
        if aligned_and_calm.any():
            env._so101_vlm_phase = torch.where(aligned_and_calm, torch.tensor(4, device=env.device), env._so101_vlm_phase)
            env._so101_vlm_phase_timer = torch.where(aligned_and_calm, torch.tensor(0, device=env.device), env._so101_vlm_phase_timer)
            print(
                f"[3層連携] 空きスロット真上到達＆静止 (xy誤差={float(xy_dist[0])*100:.1f}cm) -> 垂直降下フェーズへ移行"
            )

    # Phase 4: 垂直降下（箱の縁付近 drop_z へ降ろす。爪が隣のボールに挟まれないよう縁の少し下で留める）
    in_phase4 = phase == 4
    if in_phase4.any():
        drop_z = box_local[:, 2] + BOX_HEIGHT - 0.25 * ball_radius(env)
        q_drop = move_arm_drop_joints(env, target_xy_local, drop_z, env._so101_vlm_saved_wrist_roll)
        env._so101_vlm_target_q = torch.where(in_phase4.unsqueeze(-1), q_drop, env._so101_vlm_target_q)
        env._so101_vlm_phase_timer = torch.where(in_phase4, env._so101_vlm_phase_timer + 1, env._so101_vlm_phase_timer)
        # 爪先端高さが降下目標付近（+1.5cm以内）に到達、または最大20ステップ経過でリリースへ
        z_reached = tcp_local[:, 2] <= (drop_z + 0.015)
        dropped_ready = in_phase4 & (z_reached | (env._so101_vlm_phase_timer >= 20))
        if dropped_ready.any():
            env._so101_vlm_phase = torch.where(dropped_ready, torch.tensor(5, device=env.device), env._so101_vlm_phase)
            env._so101_vlm_phase_timer = torch.where(dropped_ready, torch.tensor(0, device=env.device), env._so101_vlm_phase_timer)
            print(f"[3層連携] 降下完了 -> リリースフェーズ（指を開く）へ移行")

    # Phase 5: リリース（指を開く）
    in_phase5 = phase == 5
    if in_phase5.any():
        env._so101_vlm_phase_timer = torch.where(in_phase5, env._so101_vlm_phase_timer + 1, env._so101_vlm_phase_timer)
        release_done = in_phase5 & (env._so101_vlm_phase_timer >= 10)
        if release_done.any():
            env._so101_vlm_phase = torch.where(release_done, torch.tensor(6, device=env.device), env._so101_vlm_phase)
            env._so101_vlm_phase_timer = torch.where(release_done, torch.tensor(0, device=env.device), env._so101_vlm_phase_timer)
            print(f"[3層連携] リリース完了 -> 上空退避フェーズへ移行")

    # Phase 6: 退避（アームを少し上へ引き上げる）
    in_phase6 = phase == 6
    if in_phase6.any():
        q_retract = move_arm_horizontal_joints(env, target_xy_local, lift_z, env._so101_vlm_saved_wrist_roll)
        env._so101_vlm_target_q = torch.where(in_phase6.unsqueeze(-1), q_retract, env._so101_vlm_target_q)


class VLMGuidedArmAction(RelativeJointPositionAction):
    """ボール真上への接近(Phase 0)と把持後の運搬・投入(Phase 2〜6)は等速軌道追従で制御し、把持(Phase 1)はRLポリシーへ委譲する。"""

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        _ensure_vlm_state(self._env)
        ids = slice(None) if env_ids is None else env_ids
        init_q = self._asset.data.joint_pos.torch[ids][:, self._joint_ids]
        self._env._so101_vlm_phase[ids] = 0
        self._env._so101_vlm_phase_timer[ids] = 0
        self._env._so101_vlm_queried[ids] = False
        self._env._so101_vlm_saved_wrist_roll[ids] = -0.8044
        self._env._so101_vlm_target_q[ids] = init_q
        self._env._so101_vlm_cmd_q[ids] = init_q

    def process_actions(self, actions: torch.Tensor) -> None:
        _update_vlm_transport_state(self._env)
        # Phase 1 (RL_PICK) のみRLポリシーの行動をそのまま通し、Phase 0 と Phase 2〜6 は関数軌道で制御する
        active = self._env._so101_vlm_phase != 1
        if active.any():
            actions = actions.clone()
            current_q = self._asset.data.joint_pos.torch[:, self._joint_ids]
            target_q = self._env._so101_vlm_target_q
            cmd_q = self._env._so101_vlm_cmd_q

            # 内部目標角 cmd_q を target_q へ一定速度で進め、重力＋静止摩擦に負けない先行角（最大0.20 rad）を確保する
            step_delta = (target_q - cmd_q).clamp(-_TRAJ_MAX_STEP_RAD, _TRAJ_MAX_STEP_RAD)
            next_cmd_q = (cmd_q + step_delta).clamp(current_q - _TRAJ_MAX_LEAD_RAD, current_q + _TRAJ_MAX_LEAD_RAD)
            self._env._so101_vlm_cmd_q = torch.where(active.unsqueeze(-1), next_cmd_q, current_q)

            guided_act = (self._env._so101_vlm_cmd_q - current_q) / self._scale
            actions = torch.where(active.unsqueeze(-1), guided_act, actions)
        super().process_actions(actions)

    def apply_actions(self) -> None:
        super().apply_actions()
        _ensure_vlm_state(self._env)
        active = self._env._so101_vlm_phase != 1
        if active.any():
            env_ids = active.nonzero(as_tuple=False).squeeze(-1)
            joint_ids = None if self._joint_ids == slice(None) else self._joint_ids
            self._asset.set_joint_position_target_index(
                target=self._env._so101_vlm_cmd_q[env_ids],
                joint_ids=joint_ids,
                env_ids=env_ids,
            )


class VLMGuidedGripperAction(RelativeJointPositionAction):
    """ボール接近中(Phase 0)はプレグラスプ開度を維持し、把持(Phase 1)はRLへ委譲、運搬中(Phase 2〜4)は閉じ続け、Phase 5〜6で開いて放す。"""

    def process_actions(self, actions: torch.Tensor) -> None:
        _ensure_vlm_state(self._env)
        phase = self._env._so101_vlm_phase
        active = phase != 1
        if active.any():
            actions = actions.clone()
            current_grip = self._asset.data.joint_pos.torch[:, self._joint_ids]
            # Phase 0 (APPROACH_BALL): 学習時初期開度(30°)以上かつ大径ボール(最大7cm)も挟める開き角を維持
            r = ball_radius(self._env)
            target_pregrasp_grip = torch.clamp(
                math.radians(30.0) + (r - 0.025).clamp_min(0.0) * 18.0,
                min=math.radians(30.0),
                max=math.radians(55.0),
            ).unsqueeze(-1)
            pregrasp_cmd = ((target_pregrasp_grip - current_grip) / self._scale).clamp(-1.0, 1.0)

            # Phase 5 (RELEASE) / Phase 6 (RETRACT) は指を開く (+1.0)、Phase 2〜4 はしっかり閉じて保持 (-1.0)
            should_open = (phase == 5) | (phase == 6)
            transport_cmd = torch.where(should_open, 1.0, -1.0).unsqueeze(-1)

            grip_cmd = torch.where((phase == 0).unsqueeze(-1), pregrasp_cmd, transport_cmd)
            actions = torch.where(active.unsqueeze(-1), grip_cmd, actions)
        super().process_actions(actions)


@configclass
class VLMGuidedArmActionCfg(RelativeJointPositionActionCfg):
    class_type: type = VLMGuidedArmAction


@configclass
class VLMGuidedGripperActionCfg(RelativeJointPositionActionCfg):
    class_type: type = VLMGuidedGripperAction
