"""知覚ドメイン: 俯瞰カメラのパラメータ取得・箱領域クロップ＆注釈描画・ピンホール逆投影。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab_tutorial.tasks.place_vial.mdp.task import BOX_HEIGHT, BOX_SIZE

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def get_overhead_camera_params(env: ManagerBasedRLEnv) -> tuple[tuple[float, float, float], float, float]:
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


def crop_and_annotate_box_image(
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


def crop_box_image(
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
    """俯瞰カメラ画像から対象箱の周辺だけを区切り線・文字なしでクリーンに拡大クロップして PIL 画像を返す。

    箱入れ完了後の色・個数カウント用。黄色ラベル等でボール色誤認が起きないよう注釈は一切描かない。
    """
    from PIL import Image

    img_np = rgb_tensor[0, ..., :3].detach().cpu().numpy()
    if img_np.dtype != "uint8":
        img_np = (img_np.clip(0.0, 1.0) * 255).astype("uint8")
    pil_img = Image.fromarray(img_np)
    w, h = pil_img.size

    depth = max(cam_pos[2] - (0.035 + 0.5 * box_height), 0.1)
    fov_w_m = depth * (horizontal_aperture / focal_length)
    px_per_m = w / fov_w_m

    cx = w * 0.5 - (box_local_xy[1] - cam_pos[1]) * px_per_m
    cy = h * 0.5 - (box_local_xy[0] - cam_pos[0]) * px_per_m

    if box_shape == "rectangle":
        half_crop_w = max(int(0.5 * box_size_y * 1.45 * px_per_m), 24)
        half_crop_h = max(int(0.5 * box_size_x * 1.12 * px_per_m), 48)
        out_size = (200, 384)
    else:
        box_span = max(box_size_x, box_size_y)
        half_crop_w = max(int(0.5 * box_span * 1.30 * px_per_m), 32)
        half_crop_h = half_crop_w
        out_size = (320, 320)

    left = max(0, int(cx - half_crop_w))
    top = max(0, int(cy - half_crop_h))
    right = min(w, int(cx + half_crop_w))
    bottom = min(h, int(cy + half_crop_h))
    if right <= left or bottom <= top:
        return pil_img.resize(out_size, Image.Resampling.BILINEAR)
    return pil_img.crop((left, top, right, bottom)).resize(out_size, Image.Resampling.BILINEAR)

