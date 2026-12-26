"""木目机＋影＋照明ムラ＋鏡面ハイライト＋オレンジのアームのリアル寄り合成俯瞰画像（テスト・検証用）。"""

from __future__ import annotations

import numpy as np
import torch

from isaaclab_tutorial.perception import local_xy_to_pixel

NINE_BALLS = [
    (0.21, 0.15, "red"), (0.21, 0.07, "blue"), (0.21, -0.01, "yellow"),
    (0.28, 0.15, "blue"), (0.28, 0.07, "yellow"), (0.28, -0.01, "red"),
    (0.35, 0.15, "yellow"), (0.35, 0.07, "red"), (0.35, -0.01, "blue"),
]
PALETTE = {
    "red": (0.95, 0.08, 0.04),
    "blue": (0.15, 0.42, 0.90),
    "yellow": (1.0, 0.82, 0.03),
    "green": (0.15, 0.55, 0.30),
}


def render_realistic_table(balls, *, srgb: bool, box_xy=(0.35, -0.15), arm=True, width=640, height=480):
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    desk = np.array((0.35, 0.22, 0.12), np.float32)
    # 照明ムラ（左上明るい→右下暗い）
    light = 0.70 + 0.45 * (1.0 - (xx / width) * 0.6 - (yy / height) * 0.4)
    img = desk[None, None, :] * light[..., None]
    px_per_m = width / ((0.65 - 0.06) * (20.955 / 18.0))
    r_ball = 0.025 * px_per_m

    # 影（ボール右下に落ち、隣同士の影が帯状につながる）
    shadow = np.ones((height, width), np.float32)
    for bx, by, _ in balls:
        u, v = local_xy_to_pixel(bx, by, img_w=width, img_h=height)
        d = ((xx - (u + 16)) / 1.6) ** 2 + (yy - (v + 14)) ** 2
        shadow = np.minimum(shadow, np.where(d < (r_ball * 1.25) ** 2, 0.28, 1.0))
    # 行全体をつなぐ影の帯
    for row_x in (0.21, 0.28, 0.35):
        _, v = local_xy_to_pixel(row_x, 0.0, img_w=width, img_h=height)
        band = (np.abs(yy - (v + 22)) < 9) & (xx > 150) & (xx < 470)
        shadow = np.where(band, np.minimum(shadow, 0.35), shadow)
    img = img * shadow[..., None]

    # 箱（緑・壁＋底）
    bu, bv = local_xy_to_pixel(box_xy[0], box_xy[1], img_w=width, img_h=height)
    half = 0.06 * px_per_m
    in_box = (np.abs(xx - bu) < half) & (np.abs(yy - bv) < half)
    inner = (np.abs(xx - bu) < half - 6) & (np.abs(yy - bv) < half - 6)
    green = np.array(PALETTE["green"], np.float32)
    img = np.where(in_box[..., None], green * 0.9, img)
    img = np.where(inner[..., None], green * 0.6, img)

    # ボール（球面シェーディング＋鏡面ハイライト）
    for bx, by, cname in balls:
        u, v = local_xy_to_pixel(bx, by, img_w=width, img_h=height)
        d2 = (xx - u) ** 2 + (yy - v) ** 2
        inside = d2 < r_ball**2
        nz = np.sqrt(np.clip(1.0 - d2 / r_ball**2, 0.0, 1.0))
        shade = 0.35 + 0.75 * nz
        col = np.array(PALETTE[cname], np.float32)
        ball_rgb = col[None, None, :] * shade[..., None]
        img = np.where(inside[..., None], ball_rgb, img)
        hl = ((xx - (u - 7)) ** 2 + (yy - (v - 7)) ** 2) < 5.5**2
        img = np.where(hl[..., None], np.array((0.97, 0.97, 0.95), np.float32), img)

    # ロボット台座付近のオレンジ色アーム（look_around 退避姿勢で画像下端付近に写り込む）
    if arm:
        bu0, bv0 = local_xy_to_pixel(0.10, 0.0, img_w=width, img_h=height)
        bu1, bv1 = local_xy_to_pixel(0.13, 0.14, img_w=width, img_h=height)
        t = np.clip(((xx - bu0) * (bu1 - bu0) + (yy - bv0) * (bv1 - bv0)) / ((bu1 - bu0) ** 2 + (bv1 - bv0) ** 2), 0, 1)
        dist = np.hypot(xx - (bu0 + t * (bu1 - bu0)), yy - (bv0 + t * (bv1 - bv0)))
        img = np.where((dist < 20)[..., None], np.array((1.0, 0.22, 0.015), np.float32), img)

    img = np.clip(img, 0.0, 1.0)
    if srgb:
        img = np.where(img <= 0.0031308, 12.92 * img, 1.055 * np.power(img, 1 / 2.4) - 0.055)
    arr = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    return torch.from_numpy(arr).unsqueeze(0)
