"""実機互換の純 RGB 知覚モジュール（Set-of-Mark 候補物体検出・番号描画・箱空きスロット判定）。

シミュレータの真値座標（``root_pos_w``）には一切依存せず、俯瞰カメラの RGB 画像と
カメラキャリブレーション（ピンホール幾何）のみで完結するため、実機カメラへそのまま流用できる。
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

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


# 純 RGB 色分類で扱う色名（シナリオ COLOR_PALETTE と同じ英語キー）
CHROMATIC_COLOR_NAMES: tuple[str, ...] = ("red", "orange", "yellow", "green", "cyan", "blue", "purple")
ACHROMATIC_COLOR_NAMES: tuple[str, ...] = ("white", "silver", "black")
KNOWN_COLOR_NAMES: tuple[str, ...] = CHROMATIC_COLOR_NAMES + ACHROMATIC_COLOR_NAMES

# 色相 [deg] の境界（sRGB 出力・リニア出力のどちらでも赤/橙/黄が混ざらない値）
_HUE_EDGES: tuple[tuple[str, float, float], ...] = (
    ("orange", 15.0, 42.0),
    ("yellow", 42.0, 75.0),
    ("green", 75.0, 165.0),
    ("cyan", 165.0, 195.0),
    ("blue", 195.0, 255.0),
    ("purple", 255.0, 330.0),
)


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
    color_name: str = "unknown"


def rgb_to_hsv_np(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(..., 3)`` の RGB（uint8 または 0..1 float）を ``H[0,360), S[0,1], V[0,1]`` へ変換する。"""
    f = rgb.astype(np.float32)
    if rgb.dtype == np.uint8 or float(f.max(initial=0.0)) > 1.0:
        f = f / 255.0
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    mx = f.max(axis=-1)
    mn = f.min(axis=-1)
    d = mx - mn
    h = np.zeros_like(mx)
    nz = d > 1e-6
    rm = nz & (mx == r)
    gm = nz & (mx == g) & ~rm
    bm = nz & ~rm & ~gm
    safe_d = np.where(nz, d, 1.0)
    h = np.where(rm, np.mod(60.0 * (g - b) / safe_d, 360.0), h)
    h = np.where(gm, 60.0 * (b - r) / safe_d + 120.0, h)
    h = np.where(bm, 60.0 * (r - g) / safe_d + 240.0, h)
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0.0)
    return h.astype(np.float32), s.astype(np.float32), mx.astype(np.float32)


def _hue_to_color_name(h: float) -> str:
    for name, lo, hi in _HUE_EDGES:
        if lo <= h < hi:
            return name
    return "red"


def classify_rgb_color(rgb: tuple[int, int, int] | tuple[float, float, float]) -> str:
    """単一 RGB 値（uint8 相当）を色名（``red`` / ``blue`` / ``yellow`` / ``silver`` 等）へ分類する。"""
    arr = np.asarray(rgb, dtype=np.float32).reshape(1, 3)
    if float(arr.max()) <= 1.0:
        arr = arr * 255.0
    h, s, v = rgb_to_hsv_np(arr.astype(np.uint8))
    hv, sv, vv = float(h[0]), float(s[0]), float(v[0])
    if sv <= 0.25:
        if vv >= 0.80:
            return "white"
        if vv < 0.22:
            return "black"
        return "silver"
    return _hue_to_color_name(hv)


def _dilate(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """純 NumPy の 3x3 膨張。"""
    out = mask
    for _ in range(max(0, int(iterations))):
        p = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:]
            | p[1:-1, :-2] | p[1:-1, 1:-1] | p[1:-1, 2:]
            | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:]
        )
    return out


def _erode(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """純 NumPy の 3x3 収縮（画像外は背景扱い）。"""
    out = mask
    for _ in range(max(0, int(iterations))):
        p = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            p[:-2, :-2] & p[:-2, 1:-1] & p[:-2, 2:]
            & p[1:-1, :-2] & p[1:-1, 1:-1] & p[1:-1, 2:]
            & p[2:, :-2] & p[2:, 1:-1] & p[2:, 2:]
        )
    return out


def _label_components(mask: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """2D 真偽マスクの 4 近傍連結成分ごとに ``(rows, cols)`` 画素配列を返す。"""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=np.bool_)
    ys, xs = np.nonzero(mask)
    comps: list[tuple[np.ndarray, np.ndarray]] = []
    for r0, c0 in zip(ys.tolist(), xs.tolist(), strict=True):
        if visited[r0, c0]:
            continue
        visited[r0, c0] = True
        q: deque[tuple[int, int]] = deque([(r0, c0)])
        rr: list[int] = []
        cc: list[int] = []
        while q:
            r, c = q.popleft()
            rr.append(r)
            cc.append(c)
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and not visited[nr, nc]:
                    visited[nr, nc] = True
                    q.append((nr, nc))
        comps.append((np.asarray(rr, dtype=np.int32), np.asarray(cc, dtype=np.int32)))
    return comps


def _erosion_depth(mask: np.ndarray, max_iter: int = 64) -> np.ndarray:
    """反復 3x3 収縮で各前景画素の「境界からの深さ」（チェス盤距離）を求める。"""
    depth = np.zeros(mask.shape, dtype=np.int32)
    cur = mask.copy()
    d = 0
    while cur.any() and d < max_iter:
        d += 1
        depth[cur] = d
        cur = _erode(cur)
    return depth


def _split_component(
    rows: np.ndarray,
    cols: np.ndarray,
    *,
    min_sep_px: float,
) -> tuple[int, list[tuple[np.ndarray, np.ndarray]]]:
    """接触している同色物体の塊を、収縮深さの峰（物体中心）ごとに分割する。

    2 つの峰を結ぶ線分上の深さに「くびれ（谷）」がある場合のみ別物体とみなすため、
    細長いボルト・ペグ 1 本を誤って 2 個に割らない。

    Returns:
        ``(max_depth, [(rows, cols), ...])``
    """
    r0 = int(rows.min()) - 1
    c0 = int(cols.min()) - 1
    hh = int(rows.max()) - r0 + 2
    ww = int(cols.max()) - c0 + 2
    local = np.zeros((hh, ww), dtype=np.bool_)
    lr = rows - r0
    lc = cols - c0
    local[lr, lc] = True
    depth = _erosion_depth(local)
    max_d = int(depth.max())
    if max_d <= 2 or rows.size < 12:
        return max_d, [(rows, cols)]

    p = np.pad(depth, 1, mode="constant", constant_values=0)
    nmax = np.maximum.reduce(
        [p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:], p[1:-1, :-2], p[1:-1, 2:], p[2:, :-2], p[2:, 1:-1], p[2:, 2:]]
    )
    min_peak = max(2, int(math.ceil(0.45 * max_d)))
    is_peak = (depth >= nmax) & (depth >= min_peak)
    pr, pc = np.nonzero(is_peak)
    order = np.argsort(-depth[pr, pc], kind="stable")

    peaks: list[tuple[int, int, int]] = []
    for i in order.tolist():
        r, c, dv = int(pr[i]), int(pc[i]), int(depth[pr[i], pc[i]])
        ok = True
        for ar, ac, ad in peaks:
            dist = math.hypot(r - ar, c - ac)
            if dist < min_sep_px:
                ok = False
                break
            # 2 峰の間に十分な谷が無ければ同一物体（細長い部品・楕円）とみなす
            n = max(2, int(dist) + 1)
            ts = np.linspace(0.0, 1.0, n)
            sr = np.clip(np.round(ar + (r - ar) * ts).astype(np.int32), 0, hh - 1)
            sc = np.clip(np.round(ac + (c - ac) * ts).astype(np.int32), 0, ww - 1)
            valley = int(depth[sr, sc].min())
            if valley >= 0.7 * min(dv, ad):
                ok = False
                break
        if ok:
            peaks.append((r, c, dv))

    if len(peaks) <= 1:
        return max_d, [(rows, cols)]

    pk = np.asarray([[a, b] for a, b, _ in peaks], dtype=np.float32)
    d2 = (lr[:, None].astype(np.float32) - pk[None, :, 0]) ** 2 + (lc[:, None].astype(np.float32) - pk[None, :, 1]) ** 2
    owner = np.argmin(d2, axis=1)
    groups = [(rows[owner == k], cols[owner == k]) for k in range(len(peaks))]
    return max_d, [g for g in groups if g[0].size > 0]


def detect_tabletop_candidates(
    rgb_tensor: torch.Tensor | np.ndarray,
    *,
    boxes: list[BoxSpec] | tuple[BoxSpec, ...] = (),
    cam_pos: tuple[float, float, float] = (0.28, 0.0, 0.65),
    focal_length: float = 18.0,
    horizontal_aperture: float = 20.955,
    object_z: float = 0.06,
    workspace_x: tuple[float, float] = (0.16, 0.48),
    workspace_y: tuple[float, float] = (-0.29, 0.29),
    failed_xy: list[tuple[float, float]] | tuple[tuple[float, float], ...] = (),
    min_area_px: int = 65,
    box_margin_m: float = 0.018,
    failed_radius_m: float = 0.035,
    robot_base_xy: tuple[float, float] = (0.10, 0.0),
    robot_base_radius_m: float = 0.075,
    min_sep_m: float = 0.032,
    max_object_radius_m: float = 0.05,
    chroma_thresh: float = 0.10,
    achroma_thresh: float = 0.07,
    ignore_colors: tuple[str, ...] = (),
) -> list[DetectedCandidate]:
    """俯瞰カメラの RGB 画像のみから箱外の把持候補物体を検出し、安定した連番 ``1..N`` と色名を付与する。

    - **影・照明ムラに強い前景抽出**: 机面の色を画素中央値から自動推定し、明るさではなく
      **色度（``RGB / (R+G+B)``）の差** で物体を抽出する。木目机の影は色度が机と同じため前景にならない。
    - **色ごとに分けて連結成分化**: 隣り合う別色のボール同士が 1 つの塊に融合しない。
    - **接触した同色物体の分割**: 収縮深さの峰で物体中心を分離する（巨大な塊を黙って捨てない）。
    - ``boxes`` の箱領域・ロボット台座付近は除外する。Sim の真値座標には一切依存しない。
    """
    img = _tensor_to_uint8_rgb(rgb_tensor)
    img_h, img_w, _ = img.shape

    # 高速化のため 2x ダウンサンプリング（320x240 相当）で処理
    ds = 2 if (img_w >= 320 and img_h >= 240) else 1
    small = img[::ds, ::ds, :]
    sh, sw, _ = small.shape

    depth_m = max(float(cam_pos[2]) - float(object_z), 0.1)
    fov_w_m = depth_m * (float(horizontal_aperture) / float(focal_length))
    px_per_m = float(img_w) / fov_w_m
    px_per_m_small = px_per_m / ds

    u_coords = (np.arange(sw, dtype=np.float32) + 0.5) * ds
    v_coords = (np.arange(sh, dtype=np.float32) + 0.5) * ds
    x_grid = float(cam_pos[0]) - (v_coords[:, None] - float(img_h) * 0.5) / px_per_m
    y_grid = float(cam_pos[1]) - (u_coords[None, :] - float(img_w) * 0.5) / px_per_m
    x_grid = np.broadcast_to(x_grid, (sh, sw))
    y_grid = np.broadcast_to(y_grid, (sh, sw))

    valid_mask = (
        (x_grid >= workspace_x[0])
        & (x_grid <= workspace_x[1])
        & (y_grid >= workspace_y[0])
        & (y_grid <= workspace_y[1])
    )
    if robot_base_radius_m > 0.0:
        valid_mask &= ((x_grid - robot_base_xy[0]) ** 2 + (y_grid - robot_base_xy[1]) ** 2) > robot_base_radius_m**2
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
    hue, sat, val = rgb_to_hsv_np(small)
    chrom = small_f / np.maximum(small_f.sum(axis=-1, keepdims=True), 1.0)

    bg_rgb = np.median(small_f[valid_mask], axis=0)
    bg_chrom = bg_rgb / max(float(bg_rgb.sum()), 1.0)
    _, bg_s_arr, bg_v_arr = rgb_to_hsv_np(np.clip(bg_rgb, 0, 255).astype(np.uint8).reshape(1, 3))
    bg_s = float(bg_s_arr[0])
    bg_v = max(float(bg_v_arr[0]), 1e-3)

    chrom_dist = np.linalg.norm(chrom - bg_chrom[None, None, :], axis=-1)

    # 有彩色の前景: 机と色度が明確に違う（影・照明ムラは色度が変わらないので除外される）
    chroma_fg = valid_mask & (sat > 0.28) & (val > 0.12) & (chrom_dist > float(chroma_thresh))
    # 無彩色（銀・白・黒）の前景
    achroma = valid_mask & (sat <= 0.25)
    if bg_s > 0.22:
        achroma_fg = achroma & (val > 0.22) & (chrom_dist > float(achroma_thresh)) & (sat < bg_s - 0.12)
    else:
        achroma_fg = achroma & ((val > 1.26 * bg_v) | (val < 0.25 * bg_v))

    # 有彩色画素を色相バケットへ分類し、色ごとにクロージング（鏡面ハイライトの穴埋め）
    bucket_masks: dict[str, np.ndarray] = {}
    red_mask = chroma_fg.copy()
    for name, lo, hi in _HUE_EDGES:
        m = chroma_fg & (hue >= lo) & (hue < hi)
        red_mask &= ~m
        bucket_masks[name] = m
    bucket_masks["red"] = red_mask
    any_chroma = np.zeros_like(chroma_fg)
    for name in list(bucket_masks):
        closed = _erode(_dilate(bucket_masks[name], 2), 2) & valid_mask
        bucket_masks[name] = closed
        any_chroma |= closed

    # ボール表面の白い鏡面反射は無彩色物体として数えない（有彩色領域の近傍は除外）
    achroma_fg &= ~_dilate(any_chroma, 2)
    white_m = achroma_fg & (val >= 0.80)
    black_m = achroma_fg & (val < 0.22)
    silver_m = achroma_fg & ~white_m & ~black_m
    for name, m in (("white", white_m), ("silver", silver_m), ("black", black_m)):
        bucket_masks[name] = _erode(_dilate(m, 1), 1) & valid_mask

    scale_area = ds * ds
    min_small = max(4, int(min_area_px // scale_area))
    min_sep_px = max(3.0, float(min_sep_m) * px_per_m_small)
    max_depth_px = float(max_object_radius_m) * px_per_m_small

    raw_items: list[tuple[float, float, tuple[float, float], int, tuple[int, int, int], bool, str]] = []
    for color_name, mask in bucket_masks.items():
        if color_name in ignore_colors or not mask.any():
            continue
        for rows, cols in _label_components(mask):
            if rows.size < min_small:
                continue
            max_d, groups = _split_component(rows, cols, min_sep_px=min_sep_px)
            # 供給トレー底面など、把持物体より明らかに大きい平面は候補にしない
            if max_d > max_depth_px:
                continue
            for g_rows, g_cols in groups:
                if g_rows.size < min_small:
                    continue
                r_mean = float(g_rows.mean())
                c_mean = float(g_cols.mean())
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
                if not (workspace_x[0] <= lx <= workspace_x[1] and workspace_y[0] <= ly <= workspace_y[1]):
                    continue
                if any(_point_in_box(lx, ly, b, margin_m=box_margin_m * 0.8) for b in boxes):
                    continue
                m_rgb_arr = small[g_rows, g_cols].reshape(-1, 3).astype(np.float32).mean(axis=0)
                m_rgb = (int(round(m_rgb_arr[0])), int(round(m_rgb_arr[1])), int(round(m_rgb_arr[2])))
                is_failed = any(math.hypot(lx - fx, ly - fy) <= failed_radius_m for fx, fy in failed_xy)
                raw_items.append((u_px, v_px, (lx, ly), int(g_rows.size * scale_area), m_rgb, is_failed, color_name))

    # 上から下へ行クラスタリング（行内のばらつき 3cm 未満は同じ行）→ 行内は左から右で安定した番号を振る
    raw_items.sort(key=lambda it: it[1])
    row_tol_px = 0.03 * px_per_m
    rows_grouped: list[list[tuple]] = []
    for it in raw_items:
        if rows_grouped and (it[1] - rows_grouped[-1][0][1]) < row_tol_px:
            rows_grouped[-1].append(it)
        else:
            rows_grouped.append([it])
    ordered = [it for row in rows_grouped for it in sorted(row, key=lambda x: x[0])]
    return [
        DetectedCandidate(
            item_id=idx + 1,
            u_px=u_px,
            v_px=v_px,
            local_xy=lxy,
            area_px=area_px,
            mean_rgb=m_rgb,
            recently_failed=is_failed,
            color_name=cname,
        )
        for idx, (u_px, v_px, lxy, area_px, m_rgb, is_failed, cname) in enumerate(ordered)
    ]


def describe_candidates(candidates: list[DetectedCandidate] | tuple[DetectedCandidate, ...]) -> list[str]:
    """VLM プロンプト・ログ用に ``[1]=red`` 形式の候補説明文リストを返す。"""
    return [f"[{c.item_id}]={c.color_name}" + (" (recently failed)" if c.recently_failed else "") for c in candidates]


def _load_font(size: int):
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # 古い Pillow（< 10.1）はサイズ指定不可
        return ImageFont.load_default()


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
    badge_font = _load_font(18)
    box_font = _load_font(14)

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
        l0, t0, r0, b0 = draw.textbbox((0, 0), tag, font=box_font)
        tw, th = r0 - l0, b0 - t0
        tx = max(4, min(w - tw - 8, int(bu) - tw // 2))
        ty = max(4, min(h - th - 8, int(bv) - th // 2))
        draw.rectangle([(tx - 4, ty - 3), (tx + tw + 4, ty + th + 4)], fill=(0, 0, 0), outline=(0, 255, 255), width=1)
        draw.text((tx - l0, ty - t0), tag, fill=(0, 255, 255), font=box_font)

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

    # 3. 候補物体の番号バッジを物体の「真上（中心）」に描画する
    #    （以前は 26px 上にずらしていたため上の行のボールと番号を取り違えていた）。
    #    コンパクトな黒地＋白文字で、物体の色の縁がバッジの周囲に見えるサイズに抑える。直前失敗は赤枠。
    for cand in candidates:
        cx, cy = int(round(cand.u_px)), int(round(cand.v_px))
        ring_color = (255, 60, 60) if cand.recently_failed else (255, 255, 255)
        obj_r = max(8, int(round(math.sqrt(max(cand.area_px, 1) / math.pi))) + 3)
        draw.ellipse([(cx - obj_r, cy - obj_r), (cx + obj_r, cy + obj_r)], outline=ring_color, width=1)
        label = str(cand.item_id)
        l0, t0, r0, b0 = draw.textbbox((0, 0), label, font=badge_font)
        tw, th = r0 - l0, b0 - t0
        bw, bh = tw + 8, th + 6
        bx0 = max(1, min(w - bw - 1, cx - bw // 2))
        by0 = max(1, min(h - bh - 1, cy - bh // 2))
        draw.rectangle([(bx0, by0), (bx0 + bw, by0 + bh)], fill=(0, 0, 0), outline=ring_color, width=2)
        draw.text((bx0 + 4 - l0, by0 + 3 - t0), label, fill=(255, 255, 255), font=badge_font)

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
