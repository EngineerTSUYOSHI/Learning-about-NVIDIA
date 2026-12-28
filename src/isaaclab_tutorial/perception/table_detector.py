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
class TraySpec:
    """部品供給トレーの固定設備仕様（Sim シナリオ・実機キャリブレーション共通フォーマット）。"""

    tray_id: str
    part_type: str
    label: str
    local_xy: tuple[float, float]
    shape: str = "square"
    size_x: float = 0.18
    size_y: float = 0.18
    height: float = 0.025
    color: str = ""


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
    box: BoxSpec | TraySpec,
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
    """俯瞰 RGB 画像から検出された把持候補物体（Set-of-Mark 対象）。"""

    item_id: int
    u_px: float
    v_px: float
    local_xy: tuple[float, float]
    area_px: int
    mean_rgb: tuple[int, int, int]
    recently_failed: bool = False
    color_name: str = "unknown"
    category: str = ""
    tray_id: str | None = None
    confidence: float = 1.0
    source: str = "rgb"

    @property
    def effective_category(self) -> str:
        """進捗管理・ガードに使う正規カテゴリ（トレー/部品種別があればそれを優先、無ければ RGB 色名）。"""
        return self.category or self.color_name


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


def _detect_candidates_in_tray(
    img: np.ndarray,
    tray: TraySpec,
    *,
    cam_pos: tuple[float, float, float],
    focal_length: float,
    horizontal_aperture: float,
    object_z: float,
    failed_xy: list[tuple[float, float]] | tuple[tuple[float, float], ...],
    failed_radius_m: float,
    max_candidates_per_tray: int = 6,
    min_area_px: int = 30,
) -> list[tuple[float, float, tuple[float, float], int, tuple[int, int, int], bool, str, str, str]]:
    """供給トレーの内側領域のみから、トレー底面色との純 RGB 差分で把持候補点を抽出する（Sim 真値ゼロ）。"""
    img_h, img_w, _ = img.shape
    inner_rgb, inner_valid, fg_mask, px_per_m, (orig_u, orig_v) = _extract_container_inner_fg(
        img,
        tray,
        cam_pos=cam_pos,
        focal_length=focal_length,
        horizontal_aperture=horizontal_aperture,
        wall_margin_m=0.010,
        object_z=object_z,
    )
    if not inner_valid.any() or not fg_mask.any():
        return []

    cleaned = _erode(_dilate(fg_mask, 1), 1) & inner_valid
    if int(cleaned.sum()) < min_area_px:
        cleaned = fg_mask & inner_valid
    if int(cleaned.sum()) < min_area_px:
        return []

    min_sep_px = max(5.0, 0.024 * px_per_m)
    groups_scored: list[tuple[float, float, float, int, tuple[int, int, int]]] = []
    for rows, cols in _label_components(cleaned):
        if rows.size < min_area_px:
            continue
        _, groups = _split_component(rows, cols, min_sep_px=min_sep_px)
        for gr, gc in groups:
            if gr.size < min_area_px:
                continue
            r_mean = float(gr.mean())
            c_mean = float(gc.mean())
            u_px = orig_u + c_mean + 0.5
            v_px = orig_v + r_mean + 0.5
            m_rgb_arr = inner_rgb[gr, gc].reshape(-1, 3).astype(np.float32).mean(axis=0)
            m_rgb = (int(round(m_rgb_arr[0])), int(round(m_rgb_arr[1])), int(round(m_rgb_arr[2])))
            groups_scored.append((u_px, v_px, float(gr.size), int(gr.size), m_rgb))

    # 全成分が細分化されすぎて落ちた場合でも、十分な前景画素があれば全体重心を 1 候補として救済する
    if not groups_scored:
        ry, rx = np.nonzero(cleaned)
        if ry.size >= min_area_px:
            u_px = orig_u + float(rx.mean()) + 0.5
            v_px = orig_v + float(ry.mean()) + 0.5
            m_rgb_arr = inner_rgb[ry, rx].reshape(-1, 3).astype(np.float32).mean(axis=0)
            m_rgb = (int(round(m_rgb_arr[0])), int(round(m_rgb_arr[1])), int(round(m_rgb_arr[2])))
            groups_scored.append((u_px, v_px, float(ry.size), int(ry.size), m_rgb))

    # 失敗していない点 → トレー中心に近く面積が大きい（山の上層・掴みやすい）候補を上位 max_candidates_per_tray 個採用
    candidates_raw: list[tuple[bool, float, float, float, tuple[float, float], int, tuple[int, int, int]]] = []
    for u_px, v_px, area_f, area_i, m_rgb in groups_scored:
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
        dist_center = math.hypot(lx - tray.local_xy[0], ly - tray.local_xy[1])
        is_failed = any(math.hypot(lx - fx, ly - fy) <= failed_radius_m for fx, fy in failed_xy)
        # スコアが小さいほど優先（未失敗・中心寄り・面積大）
        score = dist_center - min(area_f, 400.0) * 0.0001
        candidates_raw.append((is_failed, score, u_px, v_px, (lx, ly), area_i, m_rgb))

    candidates_raw.sort(key=lambda t: (t[0], t[1]))
    picked: list[tuple[float, float, tuple[float, float], int, tuple[int, int, int], bool, str, str, str]] = []
    for is_failed, _score, u_px, v_px, lxy, area_i, m_rgb in candidates_raw:
        if any(math.hypot(lxy[0] - p[2][0], lxy[1] - p[2][1]) < 0.022 for p in picked):
            continue
        cname = classify_rgb_color(m_rgb)
        picked.append((u_px, v_px, lxy, area_i, m_rgb, is_failed, cname, tray.part_type, tray.tray_id))
        if len(picked) >= max(1, int(max_candidates_per_tray)):
            break
    return picked


def detect_tabletop_candidates(
    rgb_tensor: torch.Tensor | np.ndarray,
    *,
    boxes: list[BoxSpec] | tuple[BoxSpec, ...] = (),
    trays: list[TraySpec] | tuple[TraySpec, ...] = (),
    default_category: str | None = None,
    cam_pos: tuple[float, float, float] = (0.28, 0.0, 0.65),
    focal_length: float = 18.0,
    horizontal_aperture: float = 20.955,
    object_z: float = 0.06,
    workspace_x: tuple[float, float] = (0.16, 0.50),
    workspace_y: tuple[float, float] = (-0.30, 0.30),
    failed_xy: list[tuple[float, float]] | tuple[tuple[float, float], ...] = (),
    min_area_px: int = 65,
    box_margin_m: float = 0.018,
    tray_margin_m: float = 0.014,
    failed_radius_m: float = 0.035,
    robot_base_xy: tuple[float, float] = (0.10, 0.0),
    robot_base_radius_m: float = 0.075,
    min_sep_m: float = 0.032,
    max_object_radius_m: float = 0.05,
    chroma_thresh: float = 0.10,
    achroma_thresh: float = 0.07,
    ignore_colors: tuple[str, ...] = (),
    max_candidates_per_tray: int = 6,
) -> list[DetectedCandidate]:
    """俯瞰カメラの RGB 画像のみから箱外の把持候補物体を検出し、安定した連番 ``1..N`` と色名／カテゴリを付与する。

    - **影・照明ムラに強い前景抽出**: 机面の色を画素中央値から自動推定し、明るさではなく
      **色度（``RGB / (R+G+B)``）の差** で物体を抽出する。木目机の影は色度が机と同じため前景にならない。
    - **色ごとに分けて連結成分化**: 隣り合う別色のボール同士が 1 つの塊に融合しない。
    - **接触した同色物体の分割**: 収縮深さの峰で物体中心を分離する（巨大な塊を黙って捨てない）。
    - **供給トレー（``trays``）対応**: トレー外枠・底面は机上検出から除外して偽候補を防ぎ、
      各トレー内側から純 RGB で部品候補を抽出して ``category = tray.part_type`` を付与する。
    - ``boxes`` の箱領域・ロボット台座付近は除外する。Sim の真値座標には一切依存しない。
    """
    img = _tensor_to_uint8_rgb(rgb_tensor)
    img_h, img_w, _ = img.shape

    depth_m = max(float(cam_pos[2]) - float(object_z), 0.1)
    fov_w_m = depth_m * (float(horizontal_aperture) / float(focal_length))
    px_per_m = float(img_w) / fov_w_m

    raw_items: list[tuple[float, float, tuple[float, float], int, tuple[int, int, int], bool, str, str, str | None]] = []

    # A. 供給トレー内側の部品候補（純 RGB 検出 + 固定トレーキャリブの部品種別を付与）
    for tray in trays:
        for item in _detect_candidates_in_tray(
            img,
            tray,
            cam_pos=cam_pos,
            focal_length=focal_length,
            horizontal_aperture=horizontal_aperture,
            object_z=object_z,
            failed_xy=failed_xy,
            failed_radius_m=failed_radius_m,
            max_candidates_per_tray=max_candidates_per_tray,
        ):
            raw_items.append(item)

    # B. トレー外・箱外の机上オブジェクト検出
    # 高速化のため 2x ダウンサンプリング（320x240 相当）で処理
    ds = 2 if (img_w >= 320 and img_h >= 240) else 1
    small = img[::ds, ::ds, :]
    sh, sw, _ = small.shape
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
    for tray in trays:
        dx = np.abs(x_grid - float(tray.local_xy[0]))
        dy = np.abs(y_grid - float(tray.local_xy[1]))
        if tray.shape == "circle":
            rad = 0.5 * max(tray.size_x, tray.size_y) + tray_margin_m
            in_t = (dx * dx + dy * dy) <= (rad * rad)
        else:
            in_t = (dx <= (0.5 * tray.size_x + tray_margin_m)) & (dy <= (0.5 * tray.size_y + tray_margin_m))
        valid_mask &= ~in_t

    if np.any(valid_mask):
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
                    if any(_point_in_box(lx, ly, t, margin_m=tray_margin_m * 0.8) for t in trays):
                        continue
                    m_rgb_arr = small[g_rows, g_cols].reshape(-1, 3).astype(np.float32).mean(axis=0)
                    m_rgb = (int(round(m_rgb_arr[0])), int(round(m_rgb_arr[1])), int(round(m_rgb_arr[2])))
                    is_failed = any(math.hypot(lx - fx, ly - fy) <= failed_radius_m for fx, fy in failed_xy)
                    cat = default_category if default_category else color_name
                    raw_items.append((u_px, v_px, (lx, ly), int(g_rows.size * scale_area), m_rgb, is_failed, color_name, cat, None))

    if not raw_items:
        return []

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
            category=cat,
            tray_id=tid,
        )
        for idx, (u_px, v_px, lxy, area_px, m_rgb, is_failed, cname, cat, tid) in enumerate(ordered)
    ]


def describe_candidates(candidates: list[DetectedCandidate] | tuple[DetectedCandidate, ...]) -> list[str]:
    """VLM プロンプト・ログ用に ``[1]=red`` や ``[1]=bolt (in tray_bolt)`` 形式の候補説明文リストを返す。"""
    out: list[str] = []
    for c in candidates:
        if c.tray_id:
            base = f"[{c.item_id}]={c.effective_category} (in {c.tray_id})"
        elif c.category and c.category != c.color_name:
            base = f"[{c.item_id}]={c.category} ({c.color_name})"
        else:
            base = f"[{c.item_id}]={c.color_name}"
        if c.recently_failed:
            base += " (recently failed)"
        out.append(base)
    return out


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
    trays: list[TraySpec] | tuple[TraySpec, ...] = (),
    failed_xy: list[tuple[float, float]] | tuple[tuple[float, float], ...] = (),
    cam_pos: tuple[float, float, float] = (0.28, 0.0, 0.65),
    focal_length: float = 18.0,
    horizontal_aperture: float = 20.955,
    object_z: float = 0.06,
):
    """俯瞰カメラ画像へ Set-of-Mark 候補番号 ``[1] [2] [3]...`` と箱名・供給トレー名・失敗箇所 ``×`` を描画した PIL 画像を返す。"""
    from PIL import Image, ImageDraw

    img = _tensor_to_uint8_rgb(rgb_tensor)
    pil_img = Image.fromarray(img)
    w, h = pil_img.size
    draw = ImageDraw.Draw(pil_img)
    badge_font = _load_font(18)
    box_font = _load_font(14)

    # 1. 箱のラベルを箱の上辺外側に描画（箱の中身を覆い隠さず、複数箱でも VLM が識別できるようにする）
    for box in boxes:
        bu, bv = local_xy_to_pixel(
            box.local_xy[0] + 0.5 * box.size_x,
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
        ty = max(4, min(h - th - 8, int(bv) - th - 4))
        draw.rectangle([(tx - 4, ty - 3), (tx + tw + 4, ty + th + 4)], fill=(0, 0, 0), outline=(0, 255, 255), width=1)
        draw.text((tx - l0, ty - t0), tag, fill=(0, 255, 255), font=box_font)

    # 1-b. 供給トレーの上辺に部品種別ラベル（TRAY:bolt / TRAY:nut / TRAY:peg）を描画
    for tray in trays:
        tu, tv = local_xy_to_pixel(
            tray.local_xy[0] + 0.5 * tray.size_x,
            tray.local_xy[1],
            img_w=w,
            img_h=h,
            object_z=0.035 + tray.height,
            cam_pos=cam_pos,
            focal_length=focal_length,
            horizontal_aperture=horizontal_aperture,
        )
        tag = f"TRAY:{tray.part_type}"
        l0, t0, r0, b0 = draw.textbbox((0, 0), tag, font=box_font)
        tw, th = r0 - l0, b0 - t0
        tx = max(4, min(w - tw - 8, int(tu) - tw // 2))
        ty = max(4, min(h - th - 8, int(tv) - th - 4))
        draw.rectangle([(tx - 4, ty - 3), (tx + tw + 4, ty + th + 4)], fill=(0, 0, 0), outline=(140, 255, 100), width=1)
        draw.text((tx - l0, ty - t0), tag, fill=(140, 255, 100), font=box_font)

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


@dataclass(frozen=True)
class BoxInspection:
    """純 RGB 画像のみから計測した対象箱内部の物体カウント・占有率（Sim 真値ゼロ）。"""

    total_count: int
    counts_by_color: dict[str, int]
    occupancy_ratio: float


def _extract_container_inner_fg(
    rgb_tensor: torch.Tensor | np.ndarray,
    box: BoxSpec | TraySpec,
    *,
    cam_pos: tuple[float, float, float] = (0.28, 0.0, 0.65),
    focal_length: float = 18.0,
    horizontal_aperture: float = 20.955,
    wall_margin_m: float = 0.008,
    object_z: float = 0.06,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, tuple[int, int]]:
    """箱または供給トレーの内側パッチ ``(inner_rgb, inner_valid_mask, fg_mask, px_per_m, (orig_u, orig_v))`` を影耐性で抽出する。

    - 壁リングの色度を基準にしつつ、内側に壁と同色度の底面が見えていれば底面画素で精細化する。
      そのため 4/4 満杯時でもボールを底面と誤認せず、木目・緑箱・グレー箱・色付きトレーの影も前景にならない。
    """
    img = _tensor_to_uint8_rgb(rgb_tensor)
    img_h, img_w, _ = img.shape
    depth_m = max(float(cam_pos[2]) - float(object_z), 0.1)
    fov_w_m = depth_m * (float(horizontal_aperture) / float(focal_length))
    px_per_m = float(img_w) / fov_w_m

    bu, bv = local_xy_to_pixel(
        box.local_xy[0],
        box.local_xy[1],
        img_w=img_w,
        img_h=img_h,
        object_z=object_z,
        cam_pos=cam_pos,
        focal_length=focal_length,
        horizontal_aperture=horizontal_aperture,
    )
    pad_u = int(math.ceil((0.5 * box.size_y + 0.004) * px_per_m))
    pad_v = int(math.ceil((0.5 * box.size_x + 0.004) * px_per_m))
    u0 = max(0, int(math.floor(bu - pad_u)))
    u1 = min(img_w, int(math.ceil(bu + pad_u)))
    v0 = max(0, int(math.floor(bv - pad_v)))
    v1 = min(img_h, int(math.ceil(bv + pad_v)))
    if u1 <= u0 + 4 or v1 <= v0 + 4:
        empty = np.zeros((1, 1), dtype=np.bool_)
        return np.zeros((1, 1, 3), dtype=np.uint8), empty, empty, px_per_m, (u0, v0)

    patch = img[v0:v1, u0:u1, :]
    u_coords = np.arange(u0, u1, dtype=np.float32) + 0.5
    v_coords = np.arange(v0, v1, dtype=np.float32) + 0.5
    x_grid = float(cam_pos[0]) - (v_coords[:, None] - float(img_h) * 0.5) / px_per_m
    y_grid = float(cam_pos[1]) - (u_coords[None, :] - float(img_w) * 0.5) / px_per_m
    dx = np.abs(x_grid - float(box.local_xy[0]))
    dy = np.abs(y_grid - float(box.local_xy[1]))

    hx_out = 0.5 * float(box.size_x)
    hy_out = 0.5 * float(box.size_y)
    # 透視投影による容器内壁の回り込み（カメラ軸からの距離 × 容器高さ / カメラ高さ）を幾何学的に除外
    cam_h = max(float(cam_pos[2]) - 0.035, 0.2)
    box_h = float(getattr(box, "height", 0.04))
    radial_x = abs(float(box.local_xy[0]) - float(cam_pos[0])) + hx_out
    radial_y = abs(float(box.local_xy[1]) - float(cam_pos[1])) + hy_out
    margin_x = max(float(wall_margin_m), 0.006 + min(0.012, radial_x * (box_h / cam_h) * 0.5))
    margin_y = max(float(wall_margin_m), 0.006 + min(0.012, radial_y * (box_h / cam_h) * 0.5))
    hx_in = max(0.015, hx_out - margin_x)
    hy_in = max(0.015, hy_out - margin_y)
    if box.shape == "circle":
        r_out = min(hx_out, hy_out)
        r_in = max(0.015, r_out - max(margin_x, margin_y))
        r2 = dx * dx + dy * dy
        outer_mask = r2 <= (r_out * r_out)
        inner_mask = r2 <= (r_in * r_in)
    else:
        outer_mask = (dx <= hx_out) & (dy <= hy_out)
        inner_mask = (dx <= hx_in) & (dy <= hy_in)
    wall_mask = outer_mask & (~inner_mask)

    if not inner_mask.any():
        empty = np.zeros((1, 1), dtype=np.bool_)
        return np.zeros((1, 1, 3), dtype=np.uint8), empty, empty, px_per_m, (u0, v0)

    patch_f = patch.astype(np.float32)
    _, sat, val = rgb_to_hsv_np(patch)
    chrom = patch_f / np.maximum(patch_f.sum(axis=-1, keepdims=True), 1.0)

    # 基準底面色: まず壁リング中央値を取り、内側に壁と同色度の床が 10% 以上見えていれば床画素で精細化
    if wall_mask.any():
        wall_rgb = np.median(patch_f[wall_mask], axis=0)
        wall_chrom = wall_rgb / max(float(wall_rgb.sum()), 1.0)
        wall_cdist = np.linalg.norm(chrom - wall_chrom[None, None, :], axis=-1)
        floor_like = inner_mask & (wall_cdist < 0.085)
        if int(floor_like.sum()) >= max(16, int(0.10 * int(inner_mask.sum()))):
            floor_rgb = np.median(patch_f[floor_like], axis=0)
        else:
            floor_rgb = wall_rgb
    else:
        flat = patch_f[inner_mask]
        sat_flat = flat.max(axis=-1) - flat.min(axis=-1)
        k = max(16, int(len(sat_flat) * 0.25))
        floor_rgb = np.median(flat[np.argpartition(sat_flat, k - 1)[:k]], axis=0)

    floor_chrom = floor_rgb / max(float(floor_rgb.sum()), 1.0)
    _, floor_s_arr, floor_v_arr = rgb_to_hsv_np(np.clip(floor_rgb, 0, 255).astype(np.uint8).reshape(1, 3))
    floor_s = float(floor_s_arr[0])
    floor_v = max(float(floor_v_arr[0]), 1e-3)
    chrom_dist = np.linalg.norm(chrom - floor_chrom[None, None, :], axis=-1)

    # 影耐性前景: 色度差（主）＋同色系ボール用の彩度/輝度差（副）
    chroma_fg = inner_mask & (sat > 0.25) & (val > 0.12) & (
        (chrom_dist > 0.095) | ((sat > floor_s + 0.18) & (val > floor_v * 1.15))
    )
    achroma = inner_mask & (sat <= 0.25)
    if floor_s > 0.20:
        # 青・赤・黄などの有彩色トレー／箱の上にある銀色金属部品を確実に拾う
        achroma_fg = achroma & (val > 0.16) & (chrom_dist > 0.065) & (sat < floor_s - 0.10)
    else:
        # グレー箱の上の銀色金属部品（輝度差がやや小さめ）も安定検出できるよう閾値を調整
        achroma_fg = achroma & ((val > 1.15 * floor_v) | (val < 0.45 * floor_v))
    fg_full = chroma_fg | achroma_fg

    # 内側領域の外接矩形へタイトにトリミングして返す
    ys, xs = np.nonzero(inner_mask)
    r0, r1 = int(ys.min()), int(ys.max()) + 1
    c0, c1 = int(xs.min()), int(xs.max()) + 1
    return patch[r0:r1, c0:c1, :], inner_mask[r0:r1, c0:c1], fg_full[r0:r1, c0:c1], px_per_m, (u0 + c0, v0 + r0)


@dataclass(frozen=True)
class BoxDiffResult:
    """投入直前と直後の対象箱パッチの純 RGB 画像差分結果（影・壁の固定要素を相殺）。"""

    added_detected: bool
    changed_px: int
    changed_ratio: float
    mean_diff: float
    added_color: str = "unknown"


def compare_box_before_after(
    rgb_before: torch.Tensor | np.ndarray,
    rgb_after: torch.Tensor | np.ndarray,
    box: BoxSpec,
    *,
    cam_pos: tuple[float, float, float] = (0.28, 0.0, 0.65),
    focal_length: float = 18.0,
    horizontal_aperture: float = 20.955,
    diff_thresh: float = 24.0,
    min_changed_px: int = 25,
    min_changed_ratio: float = 0.015,
) -> BoxDiffResult:
    """投入前後の俯瞰 RGB 画像から対象箱内部の差分を計測し、新規物体が入ったかを判定する（実機互換）。

    箱の内壁・落ち影・照明ムラなどの静的要素は前後フレームで同一のため差分 0 に相殺され、
    グレー箱上の銀色小部品でも空箱誤カウントを起こさずに投入増加を安定検証できる。
    """
    before_rgb, before_valid, _, _, _ = _extract_container_inner_fg(
        rgb_before,
        box,
        cam_pos=cam_pos,
        focal_length=focal_length,
        horizontal_aperture=horizontal_aperture,
    )
    after_rgb, after_valid, _, _, _ = _extract_container_inner_fg(
        rgb_after,
        box,
        cam_pos=cam_pos,
        focal_length=focal_length,
        horizontal_aperture=horizontal_aperture,
    )
    if before_rgb.shape != after_rgb.shape or not before_valid.any():
        return BoxDiffResult(added_detected=False, changed_px=0, changed_ratio=0.0, mean_diff=0.0)

    valid = before_valid & after_valid
    valid_px = int(valid.sum())
    if valid_px <= 1:
        return BoxDiffResult(added_detected=False, changed_px=0, changed_ratio=0.0, mean_diff=0.0)

    diff = np.linalg.norm(after_rgb.astype(np.float32) - before_rgb.astype(np.float32), axis=-1)
    raw_changed = valid & (diff >= float(diff_thresh))
    # 1px レンダリングノイズだけ除去し、14mm 小型部品の塊は残す
    cleaned = _dilate(_erode(raw_changed, 1), 1) & valid
    changed_px = int(cleaned.sum())
    changed_ratio = float(changed_px) / float(valid_px)
    mean_diff = float(diff[cleaned].mean()) if changed_px > 0 else 0.0

    added_color = "unknown"
    if changed_px > 0:
        m_rgb = after_rgb[cleaned].reshape(-1, 3).astype(np.float32).mean(axis=0)
        added_color = classify_rgb_color((float(m_rgb[0]), float(m_rgb[1]), float(m_rgb[2])))

    added = changed_px >= int(min_changed_px) and changed_ratio >= float(min_changed_ratio)
    return BoxDiffResult(
        added_detected=added,
        changed_px=changed_px,
        changed_ratio=round(changed_ratio, 4),
        mean_diff=round(mean_diff, 2),
        added_color=added_color,
    )


def _extract_box_inner_fg(
    rgb_tensor: torch.Tensor | np.ndarray,
    box: BoxSpec,
    *,
    cam_pos: tuple[float, float, float] = (0.28, 0.0, 0.65),
    focal_length: float = 18.0,
    horizontal_aperture: float = 20.955,
    wall_margin_m: float = 0.008,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    inner_rgb, inner_valid, fg_mask, px_per_m, _ = _extract_container_inner_fg(
        rgb_tensor,
        box,
        cam_pos=cam_pos,
        focal_length=focal_length,
        horizontal_aperture=horizontal_aperture,
        wall_margin_m=wall_margin_m,
    )
    return inner_rgb, inner_valid, fg_mask, px_per_m


def count_objects_in_box_from_image(
    rgb_tensor: torch.Tensor | np.ndarray,
    box: BoxSpec,
    *,
    cam_pos: tuple[float, float, float] = (0.28, 0.0, 0.65),
    focal_length: float = 18.0,
    horizontal_aperture: float = 20.955,
    min_area_px: int = 35,
    min_sep_m: float = 0.025,
) -> BoxInspection:
    """俯瞰カメラの RGB 画像のみから対象箱内の物体個数・色別個数・占有率を計測する（実機互換・Sim 真値ゼロ）。"""
    inner_rgb, inner_valid, fg_mask, px_per_m = _extract_box_inner_fg(
        rgb_tensor,
        box,
        cam_pos=cam_pos,
        focal_length=focal_length,
        horizontal_aperture=horizontal_aperture,
    )
    valid_px = int(inner_valid.sum())
    if valid_px <= 1 or int(inner_rgb.max(initial=0)) == 0:
        return BoxInspection(total_count=0, counts_by_color={}, occupancy_ratio=0.0)

    hue, sat, val = rgb_to_hsv_np(inner_rgb)
    chroma_fg = fg_mask & (sat > 0.25) & (val > 0.12)
    achroma_fg = fg_mask & (sat <= 0.25)

    buckets: dict[str, np.ndarray] = {}
    red_mask = chroma_fg.copy()
    for name, lo, hi in _HUE_EDGES:
        m = chroma_fg & (hue >= lo) & (hue < hi)
        red_mask &= ~m
        buckets[name] = m
    buckets["red"] = red_mask

    any_chroma = np.zeros_like(chroma_fg)
    for name in list(buckets):
        closed = _erode(_dilate(buckets[name], 2), 2) & inner_valid
        buckets[name] = closed
        any_chroma |= closed

    achroma_fg &= ~_dilate(any_chroma, 2)
    white_m = achroma_fg & (val >= 0.80)
    black_m = achroma_fg & (val < 0.22)
    silver_m = achroma_fg & ~white_m & ~black_m
    for name, m in (("white", white_m), ("silver", silver_m), ("black", black_m)):
        buckets[name] = _erode(_dilate(m, 1), 1) & inner_valid

    min_sep_px = max(6.0, float(min_sep_m) * px_per_m)
    counts_by_color: dict[str, int] = {}
    total = 0
    for cname, mask in buckets.items():
        if not mask.any():
            continue
        for rows, cols in _label_components(mask):
            if rows.size < min_area_px:
                continue
            _, groups = _split_component(rows, cols, min_sep_px=min_sep_px)
            n_valid = sum(1 for gr, _ in groups if gr.size >= min_area_px)
            if n_valid > 0:
                counts_by_color[cname] = counts_by_color.get(cname, 0) + n_valid
                total += n_valid

    occ_ratio = round(float(fg_mask[inner_valid].mean()), 4)
    return BoxInspection(total_count=total, counts_by_color=counts_by_color, occupancy_ratio=occ_ratio)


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

    影耐性のある色度＋HSV 前景マスクと壁色基準により、空箱〜4/4 満杯まで安定して占有率を算出する。

    Returns:
        ``(best_slot_key, (dx, dy), occupancy_by_slot)``
    """
    from .vlm_client import SLOT_OFFSETS, SLOT_OFFSETS_BY_SHAPE

    effective_table = slot_table or SLOT_OFFSETS_BY_SHAPE.get(box.shape, SLOT_OFFSETS)
    _, inner_valid, occ_mask, _ = _extract_box_inner_fg(
        rgb_tensor,
        box,
        cam_pos=cam_pos,
        focal_length=focal_length,
        horizontal_aperture=horizontal_aperture,
    )
    ih, iw = occ_mask.shape

    regions: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if box.shape == "rectangle":
        band = max(1, ih // 4)
        for idx, key in enumerate(("1", "2", "3", "4")):
            y0 = idx * band
            y1 = ih if idx == 3 else (idx + 1) * band
            regions[key] = (occ_mask[y0:y1, :], inner_valid[y0:y1, :])
    else:
        hy, hx = ih // 2, iw // 2
        regions = {
            "top_left": (occ_mask[:hy, :hx], inner_valid[:hy, :hx]),
            "top_right": (occ_mask[:hy, hx:], inner_valid[:hy, hx:]),
            "bottom_left": (occ_mask[hy:, :hx], inner_valid[hy:, :hx]),
            "bottom_right": (occ_mask[hy:, hx:], inner_valid[hy:, hx:]),
        }

    occupancy: dict[str, float] = {}
    for key in effective_table:
        pair = regions.get(key)
        if pair is None:
            occupancy[key] = 0.0
            continue
        reg_fg, reg_valid = pair
        occupancy[key] = round(float(reg_fg[reg_valid].mean()), 4) if reg_valid.any() else 0.0

    best_key = min(occupancy, key=lambda k_name: occupancy[k_name])
    return best_key, effective_table[best_key], occupancy


def assess_empty_slot_confidence(
    occupancy: dict[str, float],
    *,
    clear_occ_thresh: float = 0.15,
    very_empty_thresh: float = 0.08,
    min_margin: float = 0.08,
    full_occ_thresh: float = 0.25,
) -> dict[str, object]:
    """純 RGB スロット占有率から、そのまま自動投入してよい明確さがあるか（要 VLM 再確認か）を判定する。"""
    if not occupancy:
        return {
            "confident": False,
            "looks_full": False,
            "best_key": None,
            "best_occ": 1.0,
            "second_occ": 1.0,
            "reason": "スロット情報が空です",
        }
    ranked = sorted(occupancy.items(), key=lambda kv: kv[1])
    best_key, best_occ = ranked[0]
    second_occ = ranked[1][1] if len(ranked) > 1 else 1.0
    max_occ = ranked[-1][1]
    looks_full = best_occ >= full_occ_thresh

    if best_occ <= very_empty_thresh or (best_occ <= clear_occ_thresh and (max_occ <= clear_occ_thresh or (second_occ - best_occ) >= min_margin)):
        return {
            "confident": True,
            "looks_full": False,
            "best_key": best_key,
            "best_occ": best_occ,
            "second_occ": second_occ,
            "reason": f"明確に空いているスロットを検出 ({best_key}: {best_occ:.1%})",
        }
    if looks_full:
        reason = f"全スロットが高占有で満杯の疑い (最小 {best_key}={best_occ:.1%})"
    elif best_occ > clear_occ_thresh:
        reason = f"最空き候補 {best_key} の占有率が高め ({best_occ:.1%} > {clear_occ_thresh:.0%})"
    else:
        reason = f"上位候補が僅差 ({best_key}={best_occ:.1%}, 次点={second_occ:.1%})"
    return {
        "confident": False,
        "looks_full": looks_full,
        "best_key": best_key,
        "best_occ": best_occ,
        "second_occ": second_occ,
        "reason": reason,
    }

