"""実機互換の純 RGB 知覚モジュール（Set-of-Mark 候補物体検出・番号描画・箱空きスロット判定）。

シミュレータの真値座標（``root_pos_w``）には一切依存せず、俯瞰カメラの RGB 画像と
カメラキャリブレーション（ピンホール幾何）のみで完結するため、実機カメラへそのまま流用できる。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch

from isaaclab_tutorial.tasks.place_vial.mdp.task import BOX_HEIGHT, BOX_SIZE

from .camera_geometry import crop_box_image


@dataclass(frozen=True)
class BoxSpec:
    """投入先箱の幾何仕様（Sim 環境・実機キャリブレーション共通フォーマット）。"""

    box_id: str
    label: str
    local_xy: tuple[float, float]
    shape: str = "square"
    size_x: float = BOX_SIZE
    size_y: float = BOX_SIZE
    height: float = BOX_HEIGHT


@dataclass(frozen=True)
class DetectedCandidate:
    """俯瞰 RGB 画像から検出された机上の把持候補物体（Set-of-Mark 対象）。"""

    item_id: int
    u_px: float
    v_px: float
    local_xy: tuple[float, float]
    area_px: int
    mean_rgb: tuple[int, int, int]
    recently_failed: bool = False


def _tensor_to_uint8_rgb(rgb_tensor: torch.Tensor | np.ndarray) -> np.ndarray:
    """``(1, H, W, 3+)`` / ``(H, W, 3+)`` のテンソルまたは ndarray を ``(H, W, 3) uint8`` へ変換する。"""
    if isinstance(rgb_tensor, torch.Tensor):
        arr = rgb_tensor.detach().cpu().numpy()
    else:
        arr = np.asarray(rgb_tensor)
    if arr.ndim == 4:
        arr = arr[0]
    arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    return np.ascontiguousarray(arr)


def pixel_to_local_xy(
    u_px: float,
    v_px: float,
    *,
    img_w: int,
    img_h: int,
    object_z: float = 0.06,
    cam_pos: tuple[float, float, float] = (0.28, 0.0, 0.65),
    focal_length: float = 18.0,
    horizontal_aperture: float = 20.955,
) -> tuple[float, float]:
    """俯瞰カメラ画像上のピクセル座標 ``(u_px, v_px)`` を机上ローカル座標 ``(x, y)`` [m] へ逆投影する。

    画像の上 = +X（ロボット前方）、画像の左 = +Y（左）の規約。
    """
    depth = max(float(cam_pos[2]) - float(object_z), 0.1)
    fov_w_m = depth * (float(horizontal_aperture) / float(focal_length))
    px_per_m = float(img_w) / fov_w_m
    local_x = float(cam_pos[0]) - (float(v_px) - float(img_h) * 0.5) / px_per_m
    local_y = float(cam_pos[1]) - (float(u_px) - float(img_w) * 0.5) / px_per_m
    return (local_x, local_y)


def local_xy_to_pixel(
    local_x: float,
    local_y: float,
    *,
    img_w: int,
    img_h: int,
    object_z: float = 0.06,
    cam_pos: tuple[float, float, float] = (0.28, 0.0, 0.65),
    focal_length: float = 18.0,
    horizontal_aperture: float = 20.955,
) -> tuple[float, float]:
    """机上ローカル座標 ``(x, y)`` [m] を俯瞰カメラ画像のピクセル座標 ``(u_px, v_px)`` へ投影する。"""
    depth = max(float(cam_pos[2]) - float(object_z), 0.1)
    fov_w_m = depth * (float(horizontal_aperture) / float(focal_length))
    px_per_m = float(img_w) / fov_w_m
    u_px = float(img_w) * 0.5 - (float(local_y) - float(cam_pos[1])) * px_per_m
    v_px = float(img_h) * 0.5 - (float(local_x) - float(cam_pos[0])) * px_per_m
    return (u_px, v_px)


def _point_in_box(
    x: float,
    y: float,
    box: BoxSpec,
    margin_m: float = 0.018,
) -> bool:
    dx = abs(x - box.local_xy[0])
    dy = abs(y - box.local_xy[1])
    if box.shape == "circle":
        radius = 0.5 * max(box.size_x, box.size_y) + margin_m
        return (dx * dx + dy * dy) <= (radius * radius)
    return dx <= (0.5 * box.size_x + margin_m) and dy <= (0.5 * box.size_y + margin_m)


def _binary_open_3x3(mask: np.ndarray) -> np.ndarray:
    """純 NumPy による 3x3 収縮→膨張（微小ノイズ除去）。"""
    if mask.shape[0] < 3 or mask.shape[1] < 3:
        return mask
    pad = np.pad(mask, 1, mode="constant", constant_values=False)
    neighbor_sum = (
        pad[:-2, :-2].astype(np.uint8)
        + pad[:-2, 1:-1]
        + pad[:-2, 2:]
        + pad[1:-1, :-2]
        + pad[1:-1, 1:-1]
        + pad[1:-1, 2:]
        + pad[2:, :-2]
        + pad[2:, 1:-1]
        + pad[2:, 2:]
    )
    eroded = neighbor_sum >= 6
    pad_e = np.pad(eroded, 1, mode="constant", constant_values=False)
    dilated = (
        pad_e[:-2, :-2]
        | pad_e[:-2, 1:-1]
        | pad_e[:-2, 2:]
        | pad_e[1:-1, :-2]
        | pad_e[1:-1, 1:-1]
        | pad_e[1:-1, 2:]
        | pad_e[2:, :-2]
        | pad_e[2:, 1:-1]
        | pad_e[2:, 2:]
    )
    return dilated


def _connected_components_stats(mask: np.ndarray) -> list[tuple[int, float, float]]:
    """2D 真偽マスクの 4 近傍連結成分ごとに ``(area, mean_row, mean_col)`` を返す。"""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=np.bool_)
    ys, xs = np.nonzero(mask)
    components: list[tuple[int, float, float]] = []
    for r0, c0 in zip(ys.tolist(), xs.tolist()):
        if visited[r0, c0]:
            continue
        visited[r0, c0] = True
        q: deque[tuple[int, int]] = deque([(r0, c0)])
        area = 0
        sum_r = 0.0
        sum_c = 0.0
        while q:
            r, c = q.popleft()
            area += 1
            sum_r += r
            sum_c += c
            if r > 0 and mask[r - 1, c] and not visited[r - 1, c]:
                visited[r - 1, c] = True
                q.append((r - 1, c))
            if r + 1 < h and mask[r + 1, c] and not visited[r + 1, c]:
                visited[r + 1, c] = True
                q.append((r + 1, c))
            if c > 0 and mask[r, c - 1] and not visited[r, c - 1]:
                visited[r, c - 1] = True
                q.append((r, c - 1))
            if c + 1 < w and mask[r, c + 1] and not visited[r, c + 1]:
                visited[r, c + 1] = True
                q.append((r, c + 1))
        components.append((area, sum_r / area, sum_c / area))
    return components


def detect_tabletop_candidates(
    rgb_tensor: torch.Tensor | np.ndarray,
    *,
    boxes: list[BoxSpec] | tuple[BoxSpec, ...] = (),
    cam_pos: tuple[float, float, float] = (0.28, 0.0, 0.65),
    focal_length: float = 18.0,
    horizontal_aperture: float = 20.955,
    object_z: float = 0.06,
    workspace_x: tuple[float, float] = (0.14, 0.44),
    workspace_y: tuple[float, float] = (-0.26, 0.26),
    failed_xy: list[tuple[float, float]] | tuple[tuple[float, float], ...] = (),
    color_thresh: float = 34.0,
    sat_thresh: float = 28.0,
    min_area_px: int = 80,
    max_area_px: int = 18000,
    box_margin_m: float = 0.018,
    failed_radius_m: float = 0.035,
) -> list[DetectedCandidate]:
    """俯瞰カメラの RGB 画像のみから箱外の把持候補物体を検出し、安定した連番 ``1..N`` を付与する。

    - ワークスペース内の画素中央値から机面の色を自動推定し、色差・彩度差で前景物体を抽出する。
    - ``boxes`` で指定された箱領域（壁＋マージン含む）は除外するため、箱内の物体には番号が付かない。
    - Sim の真値座標には一切依存しない。
    """
    img = _tensor_to_uint8_rgb(rgb_tensor)
    img_h, img_w, _ = img.shape

    # 高速化のため 2x ダウンサンプリング（320x240 相当）で処理
    ds = 2 if (img_w >= 320 and img_h >= 240) else 1
    small = img[::ds, ::ds, :]
    sh, sw, _ = small.shape

    # 各ダウンサンプル画素の机上ローカル座標 (x, y) グリッドを生成
    depth = max(float(cam_pos[2]) - float(object_z), 0.1)
    fov_w_m = depth * (float(horizontal_aperture) / float(focal_length))
    px_per_m = float(img_w) / fov_w_m

    u_coords = (np.arange(sw, dtype=np.float32) + 0.5) * ds
    v_coords = (np.arange(sh, dtype=np.float32) + 0.5) * ds
    x_grid = float(cam_pos[0]) - (v_coords[:, None] - float(img_h) * 0.5) / px_per_m
    y_grid = float(cam_pos[1]) - (u_coords[None, :] - float(img_w) * 0.5) / px_per_m

    valid_mask = (
        (x_grid >= workspace_x[0])
        & (x_grid <= workspace_x[1])
        & (y_grid >= workspace_y[0])
        & (y_grid <= workspace_y[1])
    )
    for box in boxes:
        dx = np.abs(x_grid - float(box.local_xy[0]))
        dy = np.abs(y_grid - float(box.local_xy[1]))
        if box.shape == "circle":
            rad = 0.5 * max(box.size_x, box.size_y) + box_margin_m
            in_b = (dx * dx + dy * dy) <= (rad * rad)
        else:
            in_b = (dx <= (0.5 * box.size_x + box_margin_m)) & (dy <= (0.5 * box.size_y + box_margin_m))
        valid_mask &= ~in_b

    if not np.any(valid_mask):
        return []

    small_f = small.astype(np.float32)
    bg_rgb = np.median(small_f[valid_mask], axis=0)
    bg_sat = float(bg_rgb.max() - bg_rgb.min())

    color_dist = np.linalg.norm(small_f - bg_rgb[None, None, :], axis=-1)
    sat = small_f.max(axis=-1) - small_f.min(axis=-1)
    fg_raw = valid_mask & ((color_dist > float(color_thresh)) | ((sat - bg_sat) > float(sat_thresh)))
    fg_clean = _binary_open_3x3(fg_raw)

    scale_area = ds * ds
    min_small = max(4, int(min_area_px // scale_area))
    max_small = max(min_small + 1, int(max_area_px // scale_area))

    comps = _connected_components_stats(fg_clean)
    # 収縮で極小部品がすべて消えた場合のみ元マスクから再検出
    if not any(min_small <= a <= max_small for a, _, _ in comps):
        comps = _connected_components_stats(fg_raw)

    raw_items: list[tuple[float, float, tuple[float, float], int, tuple[int, int, int], bool]] = []
    for area_s, r_mean, c_mean in comps:
        if area_s < min_small or area_s > max_small:
            continue
        u_px = (c_mean + 0.5) * ds
        v_px = (r_mean + 0.5) * ds
        lx, ly = pixel_to_local_xy(
            u_px,
            v_px,
            img_w=img_w,
            img_h=img_h,
            object_z=object_z,
            cam_pos=cam_pos,
            focal_length=focal_length,
            horizontal_aperture=horizontal_aperture,
        )
        # 念のため箱内・ワークスペース外の重心を除外
        if not (workspace_x[0] <= lx <= workspace_x[1] and workspace_y[0] <= ly <= workspace_y[1]):
            continue
        if any(_point_in_box(lx, ly, b, margin_m=box_margin_m * 0.8) for b in boxes):
            continue

        rc = int(min(max(round(r_mean), 0), sh - 1))
        cc = int(min(max(round(c_mean), 0), sw - 1))
        patch = small[max(0, rc - 1) : rc + 2, max(0, cc - 1) : cc + 2, :]
        m_rgb = tuple(int(round(v)) for v in patch.reshape(-1, 3).mean(axis=0))
        is_failed = any(math.hypot(lx - fx, ly - fy) <= failed_radius_m for fx, fy in failed_xy)
        raw_items.append((u_px, v_px, (lx, ly), int(area_s * scale_area), m_rgb, is_failed))

    # 上から下（v 昇順を 32px バケット化）→ 左から右（u 昇順）で安定した番号を振る
    raw_items.sort(key=lambda it: (int(it[1] // 32), it[0]))
    return [
        DetectedCandidate(
            item_id=idx + 1,
            u_px=u_px,
            v_px=v_px,
            local_xy=lxy,
            area_px=area_px,
            mean_rgb=m_rgb,
            recently_failed=is_failed,
        )
        for idx, (u_px, v_px, lxy, area_px, m_rgb, is_failed) in enumerate(raw_items)
    ]


def annotate_candidates_image(
    rgb_tensor: torch.Tensor | np.ndarray,
    candidates: list[DetectedCandidate] | tuple[DetectedCandidate, ...],
    *,
    boxes: list[BoxSpec] | tuple[BoxSpec, ...] = (),
    failed_xy: list[tuple[float, float]] | tuple[tuple[float, float], ...] = (),
    cam_pos: tuple[float, float, float] = (0.28, 0.0, 0.65),
    focal_length: float = 18.0,
    horizontal_aperture: float = 20.955,
    object_z: float = 0.06,
):
    """俯瞰カメラ画像へ Set-of-Mark 候補番号 ``[1] [2] [3]...`` と箱名・失敗箇所 ``×`` を描画した PIL 画像を返す。"""
    from PIL import Image, ImageDraw

    img = _tensor_to_uint8_rgb(rgb_tensor)
    pil_img = Image.fromarray(img)
    w, h = pil_img.size
    draw = ImageDraw.Draw(pil_img)

    # 1. 箱のラベルを描画（複数箱でも VLM が一目で識別できるようにする）
    for box in boxes:
        bu, bv = local_xy_to_pixel(
            box.local_xy[0],
            box.local_xy[1],
            img_w=w,
            img_h=h,
            object_z=0.035 + box.height,
            cam_pos=cam_pos,
            focal_length=focal_length,
            horizontal_aperture=horizontal_aperture,
        )
        tag = f"BOX:{box.box_id}"
        tx = max(4, min(w - len(tag) * 7 - 8, int(bu) - len(tag) * 3))
        ty = max(4, min(h - 18, int(bv) - 24))
        draw.rectangle([(tx - 3, ty - 2), (tx + len(tag) * 6 + 4, ty + 13)], fill=(0, 0, 0), outline=(0, 255, 255), width=1)
        draw.text((tx, ty), tag, fill=(0, 255, 255))

    # 2. 直前失敗箇所に赤い × 印を描画
    for fx, fy in failed_xy:
        fu, fv = local_xy_to_pixel(
            fx,
            fy,
            img_w=w,
            img_h=h,
            object_z=object_z,
            cam_pos=cam_pos,
            focal_length=focal_length,
            horizontal_aperture=horizontal_aperture,
        )
        r = 10
        draw.line([(fu - r, fv - r), (fu + r, fv + r)], fill=(255, 40, 40), width=3)
        draw.line([(fu - r, fv + r), (fu + r, fv - r)], fill=(255, 40, 40), width=3)

    # 3. 候補物体の番号バッジを描画（視認性重視の白枠＋黒背景＋白文字、直前失敗は赤枠）
    for cand in candidates:
        cx, cy = int(round(cand.u_px)), int(round(cand.v_px))
        ring_color = (255, 60, 60) if cand.recently_failed else (255, 255, 255)
        draw.ellipse([(cx - 13, cy - 13), (cx + 13, cy + 13)], outline=ring_color, width=2)
        label = str(cand.item_id)
        bw = 10 + 6 * len(label)
        bx0 = max(2, min(w - bw - 2, cx - bw // 2))
        by0 = max(2, min(h - 18, cy - 26))
        draw.rectangle([(bx0, by0), (bx0 + bw, by0 + 15)], fill=(0, 0, 0), outline=ring_color, width=2)
        draw.text((bx0 + 5, by0 + 2), label, fill=(255, 255, 255))

    return pil_img


def find_empty_slot_from_image(
    rgb_tensor: torch.Tensor | np.ndarray,
    box: BoxSpec,
    *,
    cam_pos: tuple[float, float, float] = (0.28, 0.0, 0.65),
    focal_length: float = 18.0,
    horizontal_aperture: float = 20.955,
    slot_table: dict[str, tuple[float, float]] | None = None,
) -> tuple[str, tuple[float, float], dict[str, float]]:
    """俯瞰カメラの RGB 画像のみから対象箱の最も空いているスロットを選ぶ（実機互換・Sim 真値ゼロ）。

    Returns:
        ``(best_slot_key, (dx, dy), occupancy_by_slot)``
    """
    from .vlm_client import SLOT_OFFSETS, SLOT_OFFSETS_BY_SHAPE

    effective_table = slot_table or SLOT_OFFSETS_BY_SHAPE.get(box.shape, SLOT_OFFSETS)
    if isinstance(rgb_tensor, np.ndarray):
        rgb_t = torch.from_numpy(rgb_tensor).unsqueeze(0) if rgb_tensor.ndim == 3 else torch.from_numpy(rgb_tensor)
    else:
        rgb_t = rgb_tensor

    cropped_pil = crop_box_image(
        rgb_t,
        box_local_xy=box.local_xy,
        cam_pos=cam_pos,
        focal_length=focal_length,
        horizontal_aperture=horizontal_aperture,
        box_shape=box.shape,
        box_size_x=box.size_x,
        box_size_y=box.size_y,
        box_height=box.height,
    )
    arr = np.asarray(cropped_pil, dtype=np.float32)
    h, w, _ = arr.shape

    # 箱の壁を避けて内側領域（上下左右 16% 内側）を切り出す
    my = max(4, int(round(h * 0.16)))
    mx = max(4, int(round(w * 0.16)))
    inner = arr[my : h - my, mx : w - mx, :]
    ih, iw, _ = inner.shape

    # 箱底面の基準色: 彩度が低い下位 25% 画素の中央値（3/4 埋まっていても空区画の底色を取れる）
    flat = inner.reshape(-1, 3)
    sat_flat = flat.max(axis=-1) - flat.min(axis=-1)
    k = max(16, int(len(sat_flat) * 0.25))
    low_sat_idx = np.argpartition(sat_flat, k - 1)[:k]
    floor_rgb = np.median(flat[low_sat_idx], axis=0)
    floor_sat = float(floor_rgb.max() - floor_rgb.min())

    color_diff = np.linalg.norm(inner - floor_rgb[None, None, :], axis=-1)
    sat_map = inner.max(axis=-1) - inner.min(axis=-1)
    occ_mask = (color_diff > 28.0) | ((sat_map - floor_sat) > 26.0)

    regions: dict[str, np.ndarray] = {}
    if box.shape == "rectangle":
        band = max(1, ih // 4)
        for idx, key in enumerate(("1", "2", "3", "4")):
            y0 = idx * band
            y1 = ih if idx == 3 else (idx + 1) * band
            regions[key] = occ_mask[y0:y1, :]
    else:
        hy, hx = ih // 2, iw // 2
        regions = {
            "top_left": occ_mask[:hy, :hx],
            "top_right": occ_mask[:hy, hx:],
            "bottom_left": occ_mask[hy:, :hx],
            "bottom_right": occ_mask[hy:, hx:],
        }

    occupancy: dict[str, float] = {}
    for key in effective_table:
        reg = regions.get(key)
        occupancy[key] = round(float(reg.mean()), 4) if (reg is not None and reg.size > 0) else 0.0

    best_key = min(occupancy, key=lambda k_name: occupancy[k_name])
    return best_key, effective_table[best_key], occupancy
