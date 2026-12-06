"""双腕 SO-ARM101 テレオペデモの HDF5 レコーダー（カメラ画像＋状態＋12次元アクション）。

VLA / ACT / LeRobot / BC / RL いずれの学習パイプラインにも変換しやすい構造で保存する:

```text
demos/bimanual_pack_YYYYMMDD_HHMMSS.hdf5
└── data/
    ├── demo_0/
    │   ├── obs/
    │   │   ├── left_joint_pos      (T, 6)  float32
    │   │   ├── left_joint_vel      (T, 6)  float32
    │   │   ├── right_joint_pos     (T, 6)  float32
    │   │   ├── right_joint_vel     (T, 6)  float32
    │   │   ├── left_ee_pos         (T, 3)  float32
    │   │   ├── right_ee_pos        (T, 3)  float32
    │   │   ├── box_pose            (T, 7)  float32
    │   │   ├── balls_pose          (T, 4, 7) float32
    │   │   └── images/             (カメラ有効時のみ)
    │   │       ├── overhead        (T, H, W, 3) uint8 (gzip)
    │   │       ├── left_wrist      (T, H, W, 3) uint8 (gzip)
    │   │       └── right_wrist     (T, H, W, 3) uint8 (gzip)
    │   ├── actions                 (T, 12) float32
    │   └── attrs: { control_hz, num_steps, success, record_cameras }
    └── demo_1/ ...
```
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


class BimanualDemoRecorder:
    """エピソード単位でテレオペ軌跡をバッファリングし、HDF5 ファイルへ追記保存するレコーダー。"""

    def __init__(
        self,
        output_path: str | Path,
        control_hz: int = 60,
        record_cameras: bool = True,
        compression: str | None = "gzip",
        compression_opts: int = 2,
        default_task: str = "Pick up the blue balls and place them into the box",
        min_steps: int = 1,
    ) -> None:
        self.output_path = Path(output_path)
        self.control_hz = int(control_hz)
        self.record_cameras = bool(record_cameras)
        self.compression = compression
        self.compression_opts = int(compression_opts)
        self.default_task = str(default_task)
        self.min_steps = max(int(min_steps), 1)

        self._episode_count: int = 0
        self._next_demo_index: int = 0
        self._buffer: dict[str, list[np.ndarray]] = {}
        self._image_buffer: dict[str, list[np.ndarray]] = {}
        self.reset_buffer()

        if self.output_path.exists():
            self._episode_count, self._next_demo_index = self._inspect_existing_demos()

    @property
    def saved_episodes(self) -> int:
        return self._episode_count

    @property
    def current_steps(self) -> int:
        return len(self._buffer.get("actions", []))

    def reset_buffer(self) -> None:
        """現在記録中のエピソードバッファを破棄して初期化する。"""
        self._buffer = {
            "left_joint_pos": [],
            "left_joint_vel": [],
            "right_joint_pos": [],
            "right_joint_vel": [],
            "left_ee_pos": [],
            "right_ee_pos": [],
            "box_pose": [],
            "balls_pose": [],
            "actions": [],
        }
        self._image_buffer = {}

    def record_step(
        self,
        *,
        left_joint_pos: np.ndarray,
        left_joint_vel: np.ndarray,
        right_joint_pos: np.ndarray,
        right_joint_vel: np.ndarray,
        left_ee_pos: np.ndarray,
        right_ee_pos: np.ndarray,
        box_pose: np.ndarray,
        balls_pose: np.ndarray,
        action: np.ndarray,
        images: dict[str, np.ndarray] | None = None,
    ) -> None:
        """1 ステップ分の観測・カメラ画像・アクションをメモリバッファへ追加する。"""
        self._buffer["left_joint_pos"].append(np.asarray(left_joint_pos, dtype=np.float32))
        self._buffer["left_joint_vel"].append(np.asarray(left_joint_vel, dtype=np.float32))
        self._buffer["right_joint_pos"].append(np.asarray(right_joint_pos, dtype=np.float32))
        self._buffer["right_joint_vel"].append(np.asarray(right_joint_vel, dtype=np.float32))
        self._buffer["left_ee_pos"].append(np.asarray(left_ee_pos, dtype=np.float32))
        self._buffer["right_ee_pos"].append(np.asarray(right_ee_pos, dtype=np.float32))
        self._buffer["box_pose"].append(np.asarray(box_pose, dtype=np.float32))
        self._buffer["balls_pose"].append(np.asarray(balls_pose, dtype=np.float32))
        self._buffer["actions"].append(np.asarray(action, dtype=np.float32))

        if self.record_cameras and images:
            for cam_name, img in images.items():
                arr = np.asarray(img)
                if arr.dtype != np.uint8:
                    arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
                if arr.ndim == 3 and arr.shape[-1] > 3:
                    arr = arr[..., :3]
                self._image_buffer.setdefault(cam_name, []).append(arr)

    def save_episode(
        self,
        success: bool = True,
        task: str | None = None,
        metadata: dict[str, Any] | None = None,
        force: bool = False,
    ) -> str | None:
        """バッファ内のエピソードを HDF5 へ追記保存し、保存したグループ名（例: ``demo_0``）を返す。"""
        if self.current_steps == 0:
            return None
        if not force and self.current_steps < self.min_steps:
            return None

        h5py = _import_h5py()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        task_text = str(task if task is not None else self.default_task)
        with h5py.File(self.output_path, "a") as h5f:
            data_grp = h5f.require_group("data")
            data_grp.attrs["control_hz"] = self.control_hz
            data_grp.attrs["record_cameras"] = self.record_cameras
            data_grp.attrs["default_task"] = self.default_task

            # 途中エピソード削除後の追記でも既存キーと衝突しないよう最大番号 + 1 を使う
            next_idx = self._next_demo_index
            for k in data_grp.keys():
                if k.startswith("demo_") and k[5:].isdigit():
                    next_idx = max(next_idx, int(k[5:]) + 1)
            demo_name = f"demo_{next_idx}"

            ep_grp = data_grp.create_group(demo_name)
            ep_grp.attrs["num_steps"] = self.current_steps
            ep_grp.attrs["control_hz"] = self.control_hz
            ep_grp.attrs["success"] = bool(success)
            ep_grp.attrs["task"] = task_text
            if metadata:
                for k, v in metadata.items():
                    ep_grp.attrs[k] = v

            ep_grp.create_dataset("actions", data=np.stack(self._buffer["actions"], axis=0), dtype="float32")

            obs_grp = ep_grp.create_group("obs")
            for key in (
                "left_joint_pos",
                "left_joint_vel",
                "right_joint_pos",
                "right_joint_vel",
                "left_ee_pos",
                "right_ee_pos",
                "box_pose",
                "balls_pose",
            ):
                obs_grp.create_dataset(key, data=np.stack(self._buffer[key], axis=0), dtype="float32")

            if self.record_cameras and self._image_buffer:
                img_grp = obs_grp.create_group("images")
                for cam_name, frames in self._image_buffer.items():
                    stacked = np.stack(frames, axis=0)
                    kwargs: dict[str, Any] = {}
                    if self.compression:
                        kwargs["compression"] = self.compression
                        if self.compression == "gzip":
                            kwargs["compression_opts"] = self.compression_opts
                        kwargs["chunks"] = (1, *stacked.shape[1:])
                    img_grp.create_dataset(cam_name, data=stacked, dtype="uint8", **kwargs)

        self._episode_count += 1
        self._next_demo_index = next_idx + 1
        self.reset_buffer()
        return demo_name

    def _inspect_existing_demos(self) -> tuple[int, int]:
        """既存 HDF5 内の (エピソード数, 次に使うべき demo_<N> 番号) を返す。"""
        try:
            h5py = _import_h5py()
            with h5py.File(self.output_path, "r") as h5f:
                if "data" in h5f:
                    keys = list(h5f["data"].keys())
                    max_idx = -1
                    for k in keys:
                        if k.startswith("demo_") and k[5:].isdigit():
                            max_idx = max(max_idx, int(k[5:]))
                    return len(keys), max(len(keys), max_idx + 1)
        except Exception:
            pass
        return 0, 0


def load_episode(hdf5_path: str | Path, episode_index: int = 0) -> dict[str, Any]:
    """HDF5 ファイルから指定エピソードのアクション・初期物体姿勢・メタデータを読み込む。"""
    h5py = _import_h5py()
    demo_name = f"demo_{episode_index}"
    with h5py.File(hdf5_path, "r") as h5f:
        ep = h5f["data"][demo_name]
        result: dict[str, Any] = {
            "demo_name": demo_name,
            "actions": np.asarray(ep["actions"], dtype=np.float32),
            "left_joint_pos": np.asarray(ep["obs"]["left_joint_pos"], dtype=np.float32),
            "right_joint_pos": np.asarray(ep["obs"]["right_joint_pos"], dtype=np.float32),
            "box_pose": np.asarray(ep["obs"]["box_pose"], dtype=np.float32),
            "balls_pose": np.asarray(ep["obs"]["balls_pose"], dtype=np.float32),
            "attrs": dict(ep.attrs),
            "camera_names": list(ep["obs"]["images"].keys()) if "images" in ep["obs"] else [],
        }
    return result


def _import_h5py():
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "HDF5 保存には 'h5py' が必要です。EC2 環境で `uv pip install h5py` を実行してください。"
        ) from exc
    return h5py
