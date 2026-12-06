"""双腕 SO-ARM101 テレオペ用の 3 カメラ同時ライブモニター（別プロセス pyglet 表示）。

Newton ビューアと同じプロセス内で OpenGL / X11 コンテキストが競合しないよう、
専用の軽量子プロセスで ``LEFT WRIST | OVERHEAD | RIGHT WRIST`` をリアルタイム横並び表示する。
"""

from __future__ import annotations

import contextlib
import os
import struct
import subprocess
import sys
import threading
import time
from typing import Mapping

import numpy as np

PREVIEW_CAMERA_ORDER: tuple[str, ...] = ("left_wrist", "overhead", "right_wrist")
PREVIEW_CAMERA_LABELS: dict[str, str] = {
    "left_wrist": "LEFT WRIST",
    "overhead": "OVERHEAD",
    "right_wrist": "RIGHT WRIST",
}
PREVIEW_HEADER_HEIGHT: int = 20
_HEADER_FMT = "<II"  # (width, height) uint32


def compose_preview_frame(
    images: Mapping[str, np.ndarray],
    camera_order: tuple[str, ...] = PREVIEW_CAMERA_ORDER,
) -> np.ndarray | None:
    """3 カメラ RGB 画像を横並び結合し、上部ラベル帯を合成した uint8 RGB 配列を返す。"""
    from PIL import Image, ImageDraw

    selected = [c for c in camera_order if c in images]
    if not selected:
        selected = sorted(images.keys())
    if not selected:
        return None

    tiles: list[np.ndarray] = []
    for name in selected:
        arr = np.asarray(images[name])
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
        if arr.ndim == 3 and arr.shape[-1] > 3:
            arr = arr[..., :3]
        tiles.append(arr)

    tile_h, tile_w = tiles[0].shape[0], tiles[0].shape[1]
    row = np.concatenate(tiles, axis=1)
    total_w = tile_w * len(selected)

    header_img = Image.new("RGB", (total_w, PREVIEW_HEADER_HEIGHT), (22, 26, 33))
    draw = ImageDraw.Draw(header_img)
    for idx, name in enumerate(selected):
        x0 = idx * tile_w
        if idx > 0:
            draw.line([(x0, 0), (x0, PREVIEW_HEADER_HEIGHT - 1)], fill=(65, 74, 88), width=1)
        label = PREVIEW_CAMERA_LABELS.get(name, name.upper())
        draw.text((x0 + 8, 4), label, fill=(230, 236, 245))

    header = np.asarray(header_img, dtype=np.uint8)
    return np.concatenate([header, row], axis=0)


class LiveCameraPreviewWindow:
    """3 カメラ映像を非同期で子プロセスのライブウィンドウへ送る軽量クライアント。"""

    def __init__(self, max_fps: float = 20.0) -> None:
        self.max_fps = max(float(max_fps), 1.0)
        self._min_interval = 1.0 / self.max_fps
        self._last_submit_t: float = 0.0
        self._proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()
        self._pending_frame: np.ndarray | None = None
        self._frame_event = threading.Event()
        self._stop_event = threading.Event()
        self._writer_thread: threading.Thread | None = None

    def start(self) -> bool:
        """DCV / X11 ディスプレイが利用可能ならライブプレビュー子プロセスを起動する。"""
        if sys.platform not in ("win32", "darwin") and not os.environ.get("DISPLAY"):
            return False
        if self._proc is not None and self._proc.poll() is None:
            return True

        self._stop_event.clear()
        cmd = [sys.executable, "-m", "isaaclab_tutorial.teleop.camera_preview"]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except OSError:
            self._proc = None
            return False

        self._stderr_thread = threading.Thread(
            target=self._stderr_loop, name="camera-preview-stderr", daemon=True
        )
        self._stderr_thread.start()
        self._writer_thread = threading.Thread(
            target=self._writer_loop, name="camera-preview-writer", daemon=True
        )
        self._writer_thread.start()
        return True

    def _stderr_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        for raw_line in proc.stderr:
            text = raw_line.decode("utf-8", errors="replace").strip()
            if text:
                print(f"\n[CameraPreview] {text}", file=sys.stderr, flush=True)

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def should_capture(self) -> bool:
        """次回フレーム更新タイミングに達しているかを返す（不要な GPU→CPU 転送を省くため）。"""
        if not self.is_alive():
            return False
        return (time.monotonic() - self._last_submit_t) >= self._min_interval

    def update(self, images: Mapping[str, np.ndarray] | None) -> None:
        """最新の 3 カメラ RGB 辞書をプレビューへ投入する（メインループをブロックしない）。"""
        if not images or not self.is_alive():
            return
        now = time.monotonic()
        if now - self._last_submit_t < self._min_interval:
            return
        frame = compose_preview_frame(images)
        if frame is None:
            return
        self._last_submit_t = now
        with self._lock:
            self._pending_frame = np.ascontiguousarray(frame, dtype=np.uint8)
        self._frame_event.set()

    def _writer_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self._frame_event.wait(timeout=0.2):
                continue
            self._frame_event.clear()
            with self._lock:
                frame = self._pending_frame
                self._pending_frame = None
            if frame is None:
                continue
            proc = self._proc
            if proc is None or proc.poll() is not None or proc.stdin is None:
                break
            h, w = int(frame.shape[0]), int(frame.shape[1])
            payload = struct.pack(_HEADER_FMT, w, h) + frame.tobytes()
            try:
                proc.stdin.write(payload)
                proc.stdin.flush()
            except OSError:
                break

    def close(self) -> None:
        """プレビューウィンドウ子プロセスを安全に終了する。"""
        self._stop_event.set()
        self._frame_event.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            if proc.stdin is not None:
                with contextlib.suppress(OSError):
                    proc.stdin.close()
            if proc.poll() is None:
                try:
                    proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=1.5)
        if self._writer_thread is not None:
            self._writer_thread.join(timeout=1.0)
            self._writer_thread = None


def _read_exact(stream, size: int) -> bytes | None:
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        data = stream.read(remaining)
        if not data:
            return None
        chunks.append(data)
        remaining -= len(data)
    return b"".join(chunks)


def _run_viewer_subprocess() -> int:
    """stdin から生 RGB フレームを受信し、pyglet ウィンドウへリアルタイム描画する。"""
    if sys.platform not in ("win32", "darwin"):
        with contextlib.suppress(ImportError, AttributeError):
            from pyglet.display import xlib as _pyglet_xlib

            if not hasattr(_pyglet_xlib.XlibScreen, "is_primary"):
                _pyglet_xlib.XlibScreen.is_primary = False

    import pyglet

    window = pyglet.window.Window(
        width=960,
        height=260,
        caption="SO-101 3-Camera Live Monitor (Left Wrist | Overhead | Right Wrist)",
        resizable=True,
    )

    state: dict[str, object] = {"frame": None, "closed": False}
    lock = threading.Lock()

    def _reader() -> None:
        stdin_buf = sys.stdin.buffer
        header_size = struct.calcsize(_HEADER_FMT)
        while True:
            hdr = _read_exact(stdin_buf, header_size)
            if hdr is None:
                break
            w, h = struct.unpack(_HEADER_FMT, hdr)
            if w == 0 or h == 0 or w > 4096 or h > 4096:
                break
            raw = _read_exact(stdin_buf, w * h * 3)
            if raw is None:
                break
            with lock:
                state["frame"] = (w, h, raw)
        with lock:
            state["closed"] = True

    threading.Thread(target=_reader, name="preview-stdin-reader", daemon=True).start()

    @window.event
    def on_draw() -> None:
        window.clear()
        with lock:
            item = state["frame"]
        if item is None:
            return
        w, h, raw = item  # type: ignore[misc]
        # pyglet の ImageData は pitch を負にすると上下反転せずそのまま表示できる
        img = pyglet.image.ImageData(w, h, "RGB", raw, pitch=-w * 3)
        img.blit(0, 0, width=window.width, height=window.height)

    def _tick(_dt: float) -> None:
        with lock:
            if state["closed"]:
                window.close()
                pyglet.app.exit()
                return
            item = state["frame"]
        if item is not None:
            w, h, _ = item  # type: ignore[misc]
            if window.width == 960 and window.height == 260 and (w, h) != (960, 260):
                window.set_size(w, h)

    pyglet.clock.schedule_interval(_tick, 1.0 / 30.0)
    try:
        pyglet.app.run()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_viewer_subprocess())
