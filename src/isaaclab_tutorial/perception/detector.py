"""物体検出バックエンド（YOLO-World / 純 RGB フォールバック＋将来の深度入力対応）。

実機互換の共通インターフェース ``ObjectDetector`` を提供し、手書き HSV ルールベースへの
過度な依存から脱却する。

- ``YoloWorldDetector``（推奨・案 2）: ``ultralytics.YOLOWorld``（既定 ``yolov8s-worldv2.pt``,
  CPU 実行で VRAM 消費 0 MB）により、ボール・異形状・工業部品（ボルト／ナット／ペグ）を
  オープン語彙で直接検出する。供給トレーがある場合はトレー内側を拡大クロップして小部品を検出する。
- ``RgbTabletopDetector``: ``ultralytics`` 未導入環境・CPU 単体テスト向けの軽量フォールバック。
- ``unproject_pixel_to_local_xy``: 将来の深度カメラ（案 1: RGB-D）導入時に ``depth_map`` を
  そのまま差し込める 2D/3D 逆投影ヘルパー。
"""

from __future__ import annotations

import importlib.util
import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from .table_detector import (
    BoxSpec,
    DetectedCandidate,
    TraySpec,
    _point_in_box,
    _tensor_to_uint8_rgb,
    classify_rgb_color,
    detect_tabletop_candidates,
    local_xy_to_pixel,
    pixel_to_local_xy,
)

DEFAULT_YOLO_WORLD_MODEL: str = "yolov8s-worldv2.pt"

# カテゴリ名 -> YOLO-World 用オープン語彙プロンプト（小部品・幾何形状を安定検出する英語表現）
CATEGORY_YOLO_PROMPTS: dict[str, tuple[str, ...]] = {
    "ball": ("ball", "sphere"),
    "cube": ("cube", "block", "dice"),
    "cylinder": ("cylinder", "can"),
    "cone": ("cone",),
    "triangular_pyramid": ("pyramid", "cone"),
    "bolt": ("bolt", "screw", "metal bolt", "small metal part"),
    "screw": ("screw", "bolt", "metal screw"),
    "nut": ("hex nut", "metal nut", "washer", "small metal part"),
    "peg": ("metal pin", "metal rod", "cylinder", "metal peg", "small metal part"),
}

# YOLO-World の検出クラス文字列 -> 本リポジトリの正規カテゴリキー
_YOLO_CLASS_TO_CATEGORY: dict[str, str] = {
    "ball": "ball",
    "sphere": "ball",
    "cube": "cube",
    "block": "cube",
    "dice": "cube",
    "cylinder": "cylinder",
    "can": "cylinder",
    "cone": "cone",
    "pyramid": "triangular_pyramid",
    "bolt": "bolt",
    "metal bolt": "bolt",
    "screw": "screw",
    "metal screw": "screw",
    "hex nut": "nut",
    "metal nut": "nut",
    "washer": "nut",
    "metal pin": "peg",
    "metal rod": "peg",
    "metal peg": "peg",
}

DEFAULT_TABLETOP_PROMPTS: tuple[str, ...] = (
    "ball",
    "sphere",
    "cube",
    "cylinder",
    "cone",
    "bolt",
    "screw",
    "hex nut",
    "metal pin",
)


def is_ultralytics_available() -> bool:
    """``ultralytics`` パッケージが現在環境に導入されているかを返す。"""
    return importlib.util.find_spec("ultralytics") is not None


def _depth_to_numpy(depth_map: np.ndarray | torch.Tensor | None) -> np.ndarray | None:
    if depth_map is None:
        return None
    if isinstance(depth_map, torch.Tensor):
        arr = depth_map.detach().cpu().numpy()
    else:
        arr = np.asarray(depth_map)
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        return None
    return arr.astype(np.float32)


def unproject_pixel_to_local_xy(
    u_px: float,
    v_px: float,
    *,
    img_w: int,
    img_h: int,
    object_z: float = 0.06,
    cam_pos: tuple[float, float, float] = (0.28, 0.0, 0.65),
    focal_length: float = 18.0,
    horizontal_aperture: float = 20.955,
    depth_map: np.ndarray | torch.Tensor | None = None,
) -> tuple[float, float]:
    """画素 ``(u_px, v_px)`` を机上ローカル ``(x, y)`` [m] へ逆投影する（将来の案 1 深度マップ対応）。

    ``depth_map``（カメラ光軸距離 [m] の 2D 配列）が与えられた場合は、その近傍中央値から
    正確な高さ ``z = cam_pos[2] - depth`` を使って透視視差ゼロで逆投影する。
    """
    eff_z = float(object_z)
    d_arr = _depth_to_numpy(depth_map)
    if d_arr is not None and d_arr.shape[0] == img_h and d_arr.shape[1] == img_w:
        ui = int(round(u_px))
        vi = int(round(v_px))
        r0, r1 = max(0, vi - 2), min(img_h, vi + 3)
        c0, c1 = max(0, ui - 2), min(img_w, ui + 3)
        patch = d_arr[r0:r1, c0:c1]
        valid = patch[np.isfinite(patch) & (patch > 0.1) & (patch < 2.0)]
        if valid.size > 0:
            est_z = float(cam_pos[2]) - float(np.median(valid))
            # 机天板〜把持可能高さの範囲に収まる妥当な深度のみ採用
            if 0.030 <= est_z <= 0.25:
                eff_z = est_z
    return pixel_to_local_xy(
        u_px,
        v_px,
        img_w=img_w,
        img_h=img_h,
        object_z=eff_z,
        cam_pos=cam_pos,
        focal_length=focal_length,
        horizontal_aperture=horizontal_aperture,
    )


def _order_and_number_items(
    raw_items: list[tuple[float, float, tuple[float, float], int, tuple[int, int, int], bool, str, str, str | None, float, str]],
    *,
    px_per_m: float,
) -> list[DetectedCandidate]:
    """上から下（行内 3 cm 許容）→ 左から右の安定順序で ``item_id = 1..N`` を振る。"""
    if not raw_items:
        return []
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
            confidence=conf,
            source=src,
        )
        for idx, (u_px, v_px, lxy, area_px, m_rgb, is_failed, cname, cat, tid, conf, src) in enumerate(ordered)
    ]


class ObjectDetector(ABC):
    """俯瞰カメラ画像から把持候補物体を検出する共通インターフェース（実機・Sim 共通）。"""

    name: str = "base"

    @abstractmethod
    def detect(
        self,
        rgb_tensor: torch.Tensor | np.ndarray,
        *,
        boxes: Sequence[BoxSpec] = (),
        trays: Sequence[TraySpec] = (),
        default_category: str | None = None,
        target_categories: Sequence[str] = (),
        cam_pos: tuple[float, float, float] = (0.28, 0.0, 0.65),
        focal_length: float = 18.0,
        horizontal_aperture: float = 20.955,
        object_z: float = 0.06,
        depth_map: np.ndarray | torch.Tensor | None = None,
        failed_xy: Sequence[tuple[float, float]] = (),
        failed_radius_m: float = 0.035,
        max_candidates_per_tray: int = 6,
    ) -> list[DetectedCandidate]:
        """箱外の把持候補物体一覧を返す。"""


class RgbTabletopDetector(ObjectDetector):
    """既存の純 RGB 色度＋HSV 検出器ラッパー（依存ゼロ・フォールバック用）。"""

    name: str = "rgb"

    def detect(
        self,
        rgb_tensor: torch.Tensor | np.ndarray,
        *,
        boxes: Sequence[BoxSpec] = (),
        trays: Sequence[TraySpec] = (),
        default_category: str | None = None,
        target_categories: Sequence[str] = (),
        cam_pos: tuple[float, float, float] = (0.28, 0.0, 0.65),
        focal_length: float = 18.0,
        horizontal_aperture: float = 20.955,
        object_z: float = 0.06,
        depth_map: np.ndarray | torch.Tensor | None = None,
        failed_xy: Sequence[tuple[float, float]] = (),
        failed_radius_m: float = 0.035,
        max_candidates_per_tray: int = 6,
    ) -> list[DetectedCandidate]:
        cands = detect_tabletop_candidates(
            rgb_tensor,
            boxes=tuple(boxes),
            trays=tuple(trays),
            default_category=default_category,
            cam_pos=cam_pos,
            focal_length=focal_length,
            horizontal_aperture=horizontal_aperture,
            object_z=object_z,
            failed_xy=tuple(failed_xy),
            failed_radius_m=failed_radius_m,
            max_candidates_per_tray=max_candidates_per_tray,
        )
        if depth_map is None:
            return cands
        img = _tensor_to_uint8_rgb(rgb_tensor)
        img_h, img_w, _ = img.shape
        out: list[DetectedCandidate] = []
        for c in cands:
            lxy = unproject_pixel_to_local_xy(
                c.u_px,
                c.v_px,
                img_w=img_w,
                img_h=img_h,
                object_z=object_z,
                cam_pos=cam_pos,
                focal_length=focal_length,
                horizontal_aperture=horizontal_aperture,
                depth_map=depth_map,
            )
            out.append(
                DetectedCandidate(
                    item_id=c.item_id,
                    u_px=c.u_px,
                    v_px=c.v_px,
                    local_xy=lxy,
                    area_px=c.area_px,
                    mean_rgb=c.mean_rgb,
                    recently_failed=c.recently_failed,
                    color_name=c.color_name,
                    category=c.category,
                    tray_id=c.tray_id,
                    confidence=c.confidence,
                    source="rgb",
                )
            )
        return out


class YoloWorldDetector(ObjectDetector):
    """YOLO-World（``ultralytics``）によるオープン語彙物体検出バックエンド（案 2）。

    - 既定は ``device="cpu"``（VRAM 消費 0 MB、1 回 0.2〜0.3 秒）で T4 15 GB の Isaac Lab / VLM と安全に共存。
    - 供給トレーありシーンではトレー内側をクロップ・拡大して YOLO 推論し、小部品（ボルト・ナット・ペグ）を検出。
    - ゼロショットで見落としが起きた領域のみ任意で RGB フォールバックする安全網付き。
    """

    name: str = "yolo_world"

    def __init__(
        self,
        *,
        model_path: str = DEFAULT_YOLO_WORLD_MODEL,
        device: str = "cpu",
        conf: float = 0.12,
        iou: float = 0.45,
        tray_conf: float = 0.08,
        fallback_to_rgb: bool = True,
        workspace_x: tuple[float, float] = (0.16, 0.50),
        workspace_y: tuple[float, float] = (-0.30, 0.30),
        robot_base_xy: tuple[float, float] = (0.10, 0.0),
        robot_base_radius_m: float = 0.075,
        box_margin_m: float = 0.015,
        tray_margin_m: float = 0.014,
        max_box_span_m: float = 0.11,
        model: Any = None,
    ) -> None:
        self.model_path = str(model_path)
        self.device = str(device)
        self.conf = float(conf)
        self.iou = float(iou)
        self.tray_conf = float(tray_conf)
        self.fallback_to_rgb = bool(fallback_to_rgb)
        self.workspace_x = workspace_x
        self.workspace_y = workspace_y
        self.robot_base_xy = robot_base_xy
        self.robot_base_radius_m = float(robot_base_radius_m)
        self.box_margin_m = float(box_margin_m)
        self.tray_margin_m = float(tray_margin_m)
        self.max_box_span_m = float(max_box_span_m)
        self._model: Any = model
        self._active_classes: tuple[str, ...] = ()

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from ultralytics import YOLOWorld
        except ImportError as err:
            raise ImportError(
                "YOLO-World 検出を使うには ultralytics が必要です。"
                "`uv pip install ultralytics`（または `uv sync --extra detector`）を実行してください。"
            ) from err
        self._model = YOLOWorld(self.model_path)
        return self._model

    def _set_classes(self, model: Any, classes: Sequence[str]) -> None:
        cls_tuple = tuple(dict.fromkeys(str(c).strip().lower() for c in classes if str(c).strip()))
        if not cls_tuple or cls_tuple == self._active_classes:
            return
        setter = getattr(model, "set_classes", None)
        if callable(setter):
            setter(list(cls_tuple))
        self._active_classes = cls_tuple

    def _predict_boxes(
        self,
        img_rgb: np.ndarray,
        classes: Sequence[str],
        *,
        conf: float,
    ) -> list[tuple[float, float, float, float, float, str]]:
        """画像に対して YOLO 推論を行い ``[(x1, y1, x2, y2, score, class_name), ...]`` を返す。"""
        model = self._ensure_model()
        self._set_classes(model, classes)
        # ultralytics は ndarray (BGR 前提) または PIL.Image (RGB) を受け取る。色ズレ防止のため PIL(RGB) で渡す
        from PIL import Image

        pil_img = Image.fromarray(img_rgb)
        results = model.predict(
            pil_img,
            conf=conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []
        res0 = results[0]
        boxes = getattr(res0, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        names = getattr(res0, "names", None) or {}
        xyxy = boxes.xyxy.detach().cpu().numpy() if hasattr(boxes.xyxy, "detach") else np.asarray(boxes.xyxy)
        confs = boxes.conf.detach().cpu().numpy() if hasattr(boxes.conf, "detach") else np.asarray(boxes.conf)
        clss = boxes.cls.detach().cpu().numpy() if hasattr(boxes.cls, "detach") else np.asarray(boxes.cls)

        out: list[tuple[float, float, float, float, float, str]] = []
        for bb, sc, ci in zip(xyxy, confs, clss, strict=True):
            c_idx = int(ci)
            if isinstance(names, dict):
                cname = str(names.get(c_idx, "")).strip().lower()
            elif isinstance(names, (list, tuple)) and 0 <= c_idx < len(names):
                cname = str(names[c_idx]).strip().lower()
            else:
                cname = self._active_classes[c_idx] if 0 <= c_idx < len(self._active_classes) else ""
            out.append((float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]), float(sc), cname))
        return out

    @staticmethod
    def _sample_center_rgb(img: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> tuple[int, int, int]:
        """bbox 中央 40% の平均 RGB を取得する（背景・影の混入を回避）。"""
        h, w, _ = img.shape
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        hw = max(2.0, 0.22 * (x2 - x1))
        hh = max(2.0, 0.22 * (y2 - y1))
        c0 = max(0, int(math.floor(cx - hw)))
        c1 = min(w, int(math.ceil(cx + hw)))
        r0 = max(0, int(math.floor(cy - hh)))
        r1 = min(h, int(math.ceil(cy + hh)))
        if c1 <= c0 or r1 <= r0:
            return (128, 128, 128)
        patch = img[r0:r1, c0:c1, :].reshape(-1, 3).astype(np.float32)
        m = np.median(patch, axis=0)
        return (int(round(float(m[0]))), int(round(float(m[1]))), int(round(float(m[2]))))

    def _detect_in_tray(
        self,
        img: np.ndarray,
        tray: TraySpec,
        *,
        cam_pos: tuple[float, float, float],
        focal_length: float,
        horizontal_aperture: float,
        object_z: float,
        depth_map: np.ndarray | torch.Tensor | None,
        failed_xy: Sequence[tuple[float, float]],
        failed_radius_m: float,
        max_candidates_per_tray: int,
    ) -> list[tuple[float, float, tuple[float, float], int, tuple[int, int, int], bool, str, str, str | None, float, str]]:
        """供給トレー領域を拡大クロップして YOLO-World で小部品候補を検出する。"""
        from PIL import Image

        img_h, img_w, _ = img.shape
        tray_obj_z = 0.035 + min(float(tray.height), 0.025)
        depth_m = max(float(cam_pos[2]) - tray_obj_z, 0.1)
        px_per_m = float(img_w) / (depth_m * (float(horizontal_aperture) / float(focal_length)))

        tu, tv = local_xy_to_pixel(
            tray.local_xy[0],
            tray.local_xy[1],
            img_w=img_w,
            img_h=img_h,
            object_z=tray_obj_z,
            cam_pos=cam_pos,
            focal_length=focal_length,
            horizontal_aperture=horizontal_aperture,
        )
        half_w = int(math.ceil((0.5 * tray.size_y + 0.008) * px_per_m))
        half_h = int(math.ceil((0.5 * tray.size_x + 0.008) * px_per_m))
        u0, u1 = max(0, int(math.floor(tu - half_w))), min(img_w, int(math.ceil(tu + half_w)))
        v0, v1 = max(0, int(math.floor(tv - half_h))), min(img_h, int(math.ceil(tv + half_h)))
        if u1 <= u0 + 8 or v1 <= v0 + 8:
            return []

        crop = img[v0:v1, u0:u1, :]
        ch, cw, _ = crop.shape
        # 小部品（14〜50mm）を YOLO が捉えやすいよう 320px 相当へ拡大推論
        scale = max(1.0, 320.0 / float(max(cw, ch)))
        if scale > 1.05:
            up_w, up_h = int(round(cw * scale)), int(round(ch * scale))
            infer_img = np.asarray(Image.fromarray(crop).resize((up_w, up_h), Image.Resampling.BILINEAR))
        else:
            scale = 1.0
            infer_img = crop

        prompts = CATEGORY_YOLO_PROMPTS.get(tray.part_type, ("small metal part", "metal object", "cylinder"))
        dets = self._predict_boxes(infer_img, prompts, conf=self.tray_conf)

        # 壁内側マージン（壁厚＋透視投影余裕）
        wall_margin = 0.012
        hx_in = max(0.02, 0.5 * float(tray.size_x) - wall_margin)
        hy_in = max(0.02, 0.5 * float(tray.size_y) - wall_margin)
        max_part_span = min(0.095, 0.60 * min(tray.size_x, tray.size_y))

        scored: list[tuple[bool, float, float, float, tuple[float, float], int, tuple[int, int, int], float]] = []
        for x1, y1, x2, y2, score, _cname in dets:
            fx1, fy1 = u0 + x1 / scale, v0 + y1 / scale
            fx2, fy2 = u0 + x2 / scale, v0 + y2 / scale
            bw_m = (fx2 - fx1) / px_per_m
            bh_m = (fy2 - fy1) / px_per_m
            # トレー全体そのものや極小ノイズを除外
            if bw_m > max_part_span or bh_m > max_part_span or bw_m < 0.005 or bh_m < 0.005:
                continue
            u_px = 0.5 * (fx1 + fx2)
            v_px = 0.5 * (fy1 + fy2)
            lx, ly = unproject_pixel_to_local_xy(
                u_px,
                v_px,
                img_w=img_w,
                img_h=img_h,
                object_z=tray_obj_z,
                cam_pos=cam_pos,
                focal_length=focal_length,
                horizontal_aperture=horizontal_aperture,
                depth_map=depth_map,
            )
            if abs(lx - tray.local_xy[0]) > hx_in or abs(ly - tray.local_xy[1]) > hy_in:
                continue
            area_px = max(1, int(round((fx2 - fx1) * (fy2 - fy1))))
            m_rgb = self._sample_center_rgb(img, fx1, fy1, fx2, fy2)
            is_failed = any(math.hypot(lx - fx, ly - fy) <= failed_radius_m for fx, fy in failed_xy)
            dist_center = math.hypot(lx - tray.local_xy[0], ly - tray.local_xy[1])
            # 優先順: 未失敗 -> 高信頼度＋中心寄り
            rank = dist_center - 0.08 * score
            scored.append((is_failed, rank, u_px, v_px, (lx, ly), area_px, m_rgb, score))

        scored.sort(key=lambda t: (t[0], t[1]))
        picked: list[
            tuple[float, float, tuple[float, float], int, tuple[int, int, int], bool, str, str, str | None, float, str]
        ] = []
        for is_failed, _rank, u_px, v_px, lxy, area_px, m_rgb, score in scored:
            if any(math.hypot(lxy[0] - p[2][0], lxy[1] - p[2][1]) < 0.022 for p in picked):
                continue
            cname = classify_rgb_color(m_rgb)
            picked.append((u_px, v_px, lxy, area_px, m_rgb, is_failed, cname, tray.part_type, tray.tray_id, score, "yolo_world"))
            if len(picked) >= max(1, int(max_candidates_per_tray)):
                break
        return picked

    def detect(
        self,
        rgb_tensor: torch.Tensor | np.ndarray,
        *,
        boxes: Sequence[BoxSpec] = (),
        trays: Sequence[TraySpec] = (),
        default_category: str | None = None,
        target_categories: Sequence[str] = (),
        cam_pos: tuple[float, float, float] = (0.28, 0.0, 0.65),
        focal_length: float = 18.0,
        horizontal_aperture: float = 20.955,
        object_z: float = 0.06,
        depth_map: np.ndarray | torch.Tensor | None = None,
        failed_xy: Sequence[tuple[float, float]] = (),
        failed_radius_m: float = 0.035,
        max_candidates_per_tray: int = 6,
    ) -> list[DetectedCandidate]:
        img = _tensor_to_uint8_rgb(rgb_tensor)
        img_h, img_w, _ = img.shape
        depth_m = max(float(cam_pos[2]) - float(object_z), 0.1)
        px_per_m = float(img_w) / (depth_m * (float(horizontal_aperture) / float(focal_length)))

        raw_items: list[
            tuple[float, float, tuple[float, float], int, tuple[int, int, int], bool, str, str, str | None, float, str]
        ] = []

        # A. 供給トレー内の部品検出（YOLO-World のトレー拡大推論 → 見落とし・全候補失敗時は RGB で別領域を補完）
        for tray in trays:
            tray_items = self._detect_in_tray(
                img,
                tray,
                cam_pos=cam_pos,
                focal_length=focal_length,
                horizontal_aperture=horizontal_aperture,
                object_z=object_z,
                depth_map=depth_map,
                failed_xy=failed_xy,
                failed_radius_m=failed_radius_m,
                max_candidates_per_tray=max_candidates_per_tray,
            )
            has_unfailed = any(not it[5] for it in tray_items)
            if (not tray_items or not has_unfailed) and self.fallback_to_rgb:
                rgb_cands = detect_tabletop_candidates(
                    img,
                    boxes=tuple(boxes),
                    trays=(tray,),
                    cam_pos=cam_pos,
                    focal_length=focal_length,
                    horizontal_aperture=horizontal_aperture,
                    object_z=object_z,
                    failed_xy=tuple(failed_xy),
                    failed_radius_m=failed_radius_m,
                    max_candidates_per_tray=max_candidates_per_tray,
                )
                merged = list(tray_items)
                for rc in rgb_cands:
                    if rc.tray_id != tray.tray_id:
                        continue
                    if any(math.hypot(rc.local_xy[0] - it[2][0], rc.local_xy[1] - it[2][1]) < 0.022 for it in merged):
                        continue
                    merged.append(
                        (
                            rc.u_px,
                            rc.v_px,
                            rc.local_xy,
                            rc.area_px,
                            rc.mean_rgb,
                            rc.recently_failed,
                            rc.color_name,
                            rc.effective_category,
                            rc.tray_id,
                            0.5,
                            "rgb_fallback",
                        )
                    )
                    if len(merged) >= max(1, int(max_candidates_per_tray)):
                        break
                raw_items.extend(merged)
            else:
                raw_items.extend(tray_items)

        # B. トレー外・箱外の机上物体検出
        if not trays:
            prompts: list[str] = []
            for cat in target_categories:
                prompts.extend(CATEGORY_YOLO_PROMPTS.get(str(cat).strip().lower(), ()))
            if default_category:
                prompts.extend(CATEGORY_YOLO_PROMPTS.get(str(default_category).strip().lower(), ()))
            if not prompts:
                prompts = list(DEFAULT_TABLETOP_PROMPTS)
            dets = self._predict_boxes(img, prompts, conf=self.conf)

            target_set = {str(c).strip().lower() for c in target_categories if str(c).strip()}
            table_items: list[
                tuple[float, float, tuple[float, float], int, tuple[int, int, int], bool, str, str, str | None, float, str]
            ] = []
            # 高信頼度から重複除去しつつ机上候補を採用
            for x1, y1, x2, y2, score, yolo_cls in sorted(dets, key=lambda d: -d[4]):
                bw_m = (x2 - x1) / px_per_m
                bh_m = (y2 - y1) / px_per_m
                if bw_m > self.max_box_span_m or bh_m > self.max_box_span_m or bw_m < 0.006 or bh_m < 0.006:
                    continue
                u_px = 0.5 * (x1 + x2)
                v_px = 0.5 * (y1 + y2)
                lx, ly = unproject_pixel_to_local_xy(
                    u_px,
                    v_px,
                    img_w=img_w,
                    img_h=img_h,
                    object_z=object_z,
                    cam_pos=cam_pos,
                    focal_length=focal_length,
                    horizontal_aperture=horizontal_aperture,
                    depth_map=depth_map,
                )
                if not (self.workspace_x[0] <= lx <= self.workspace_x[1] and self.workspace_y[0] <= ly <= self.workspace_y[1]):
                    continue
                if self.robot_base_radius_m > 0.0 and math.hypot(lx - self.robot_base_xy[0], ly - self.robot_base_xy[1]) <= self.robot_base_radius_m:
                    continue
                if any(_point_in_box(lx, ly, b, margin_m=self.box_margin_m) for b in boxes):
                    continue
                if any(_point_in_box(lx, ly, t, margin_m=self.tray_margin_m) for t in trays):
                    continue
                if any(math.hypot(lx - it[2][0], ly - it[2][1]) < 0.022 for it in table_items):
                    continue

                area_px = max(1, int(round((x2 - x1) * (y2 - y1))))
                m_rgb = self._sample_center_rgb(img, x1, y1, x2, y2)
                cname = classify_rgb_color(m_rgb)
                mapped_shape = _YOLO_CLASS_TO_CATEGORY.get(yolo_cls, "")
                if default_category:
                    cat = default_category
                elif mapped_shape and mapped_shape in target_set:
                    cat = mapped_shape
                else:
                    cat = cname
                is_failed = any(math.hypot(lx - fx, ly - fy) <= failed_radius_m for fx, fy in failed_xy)
                table_items.append((u_px, v_px, (lx, ly), area_px, m_rgb, is_failed, cname, cat, None, score, "yolo_world"))

            if not table_items and self.fallback_to_rgb:
                return RgbTabletopDetector().detect(
                    img,
                    boxes=boxes,
                    trays=trays,
                    default_category=default_category,
                    target_categories=target_categories,
                    cam_pos=cam_pos,
                    focal_length=focal_length,
                    horizontal_aperture=horizontal_aperture,
                    object_z=object_z,
                    depth_map=depth_map,
                    failed_xy=failed_xy,
                    failed_radius_m=failed_radius_m,
                    max_candidates_per_tray=max_candidates_per_tray,
                )
            raw_items.extend(table_items)

        return _order_and_number_items(raw_items, px_per_m=px_per_m)


def create_object_detector(
    backend: str | ObjectDetector = "auto",
    *,
    model_path: str = DEFAULT_YOLO_WORLD_MODEL,
    device: str = "cpu",
    conf: float = 0.12,
    fallback_to_rgb: bool = True,
) -> ObjectDetector:
    """指定バックエンド名から ``ObjectDetector`` インスタンスを生成する。

    - ``"yolo"`` / ``"yolo_world"``: ``YoloWorldDetector``（未導入なら明確な導入手順付きで ``ImportError``）
    - ``"rgb"``: 既存の純 RGB 検出器 ``RgbTabletopDetector``
    - ``"auto"``: ``ultralytics`` 導入済みなら ``YoloWorldDetector``、未導入なら ``RgbTabletopDetector``
    """
    if isinstance(backend, ObjectDetector):
        return backend
    key = str(backend or "auto").strip().lower()
    if key in ("rgb", "hsv", "legacy"):
        return RgbTabletopDetector()
    if key in ("yolo", "yolo_world", "yoloworld", "ultralytics"):
        return YoloWorldDetector(
            model_path=model_path,
            device=device,
            conf=conf,
            fallback_to_rgb=fallback_to_rgb,
        )
    if key == "auto":
        if is_ultralytics_available():
            return YoloWorldDetector(
                model_path=model_path,
                device=device,
                conf=conf,
                fallback_to_rgb=fallback_to_rgb,
            )
        return RgbTabletopDetector()
    raise ValueError(f"Unknown detector backend {backend!r}. Choose from ('auto', 'yolo', 'rgb').")
