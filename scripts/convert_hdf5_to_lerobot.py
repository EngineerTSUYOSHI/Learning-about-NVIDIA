"""双腕 SO-ARM101 の録画済み HDF5 デモを LeRobot v2.1 標準データセット形式へ変換するスクリプト。

変換後のディレクトリはそのまま LeRobot（ACT / SmolVLA 等）の学習や Hugging Face Hub へのアップロードに利用できる:

```text
datasets/<dataset_name>/
├── data/chunk-000/episode_000000.parquet
├── videos/chunk-000/
│   ├── observation.images.overhead/episode_000000.mp4
│   ├── observation.images.left_wrist/episode_000000.mp4
│   └── observation.images.right_wrist/episode_000000.mp4
└── meta/
    ├── info.json
    ├── episodes.jsonl
    ├── tasks.jsonl
    └── episodes_stats.jsonl
```

【使い方（EC2）】
  uv run python scripts/convert_hdf5_to_lerobot.py \\
    --datasets demos/bimanual_pack.hdf5 \\
    --output datasets/bimanual_pack_v1 \\
    --default-task "Pick up the blue balls and place them into the box"
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

BIMANUAL_STATE_NAMES: list[str] = [
    "left_shoulder_pan",
    "left_shoulder_lift",
    "left_elbow_flex",
    "left_wrist_flex",
    "left_wrist_roll",
    "left_gripper",
    "right_shoulder_pan",
    "right_shoulder_lift",
    "right_elbow_flex",
    "right_wrist_flex",
    "right_wrist_roll",
    "right_gripper",
]
CAMERA_KEYS: tuple[str, ...] = ("overhead", "left_wrist", "right_wrist")


def _sort_demo_keys(keys: list[str]) -> list[str]:
    def _key(name: str) -> tuple[int, str]:
        if name.startswith("demo_") and name[5:].isdigit():
            return (int(name[5:]), name)
        return (10**9, name)

    return sorted(keys, key=_key)


def _array_stats(arr: np.ndarray) -> dict[str, Any]:
    arr64 = np.asarray(arr, dtype=np.float64)
    return {
        "min": arr64.min(axis=0).tolist(),
        "max": arr64.max(axis=0).tolist(),
        "mean": arr64.mean(axis=0).tolist(),
        "std": arr64.std(axis=0).tolist(),
        "count": [int(arr64.shape[0])],
    }


def _image_stats_sampled(frames_ds, max_samples: int = 128) -> dict[str, Any]:
    """カメラ画像のチャネル別 [C, 1, 1] 統計（0..1 正規化）を省メモリで計算する。"""
    n = int(frames_ds.shape[0])
    indices = np.linspace(0, n - 1, min(n, max_samples), dtype=int)
    # h5py はソート済みユニーク index を要求
    indices = np.unique(indices)
    sample = np.asarray(frames_ds[indices], dtype=np.float32) / 255.0  # [S, H, W, 3]
    # [3, 1, 1] 形式（LeRobot v2.1 標準）
    mins = sample.min(axis=(0, 1, 2)).reshape(3, 1, 1).tolist()
    maxs = sample.max(axis=(0, 1, 2)).reshape(3, 1, 1).tolist()
    means = sample.mean(axis=(0, 1, 2)).reshape(3, 1, 1).tolist()
    stds = sample.std(axis=(0, 1, 2)).reshape(3, 1, 1).tolist()
    return {"min": mins, "max": maxs, "mean": means, "std": stds, "count": [n]}


def _write_camera_mp4(frames_ds, out_path: Path, fps: float, chunk_size: int = 120) -> None:
    import imageio.v2 as imageio

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(out_path),
        format="FFMPEG",
        mode="I",
        fps=float(fps),
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
        ffmpeg_params=["-crf", "20", "-movflags", "+faststart"],
    )
    try:
        total = int(frames_ds.shape[0])
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            chunk = np.asarray(frames_ds[start:end], dtype=np.uint8)
            for i in range(end - start):
                writer.append_data(chunk[i])
    finally:
        writer.close()


def convert_hdf5_to_lerobot(
    hdf5_paths: list[str | Path],
    output_dir: str | Path,
    *,
    default_task: str = "Pick up the blue balls and place them into the box",
    force_task: str | None = None,
    min_steps: int = 30,
    overwrite: bool = False,
    robot_type: str = "bimanual_so101",
    chunks_size: int = 1000,
) -> dict[str, Any]:
    """1 つ以上の双腕 HDF5 デモを LeRobot v2.1 標準データセットへ変換する。"""
    import h5py
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_root = Path(output_dir)
    if out_root.exists():
        if not overwrite:
            raise FileExistsError(f"出力先がすでに存在します: {out_root}（上書きするには --overwrite を指定）")
        shutil.rmtree(out_root)

    (out_root / "meta").mkdir(parents=True, exist_ok=True)

    task_to_index: dict[str, int] = {}
    episodes_meta: list[dict[str, Any]] = []
    episodes_stats: list[dict[str, Any]] = []

    episode_idx = 0
    global_frame_idx = 0
    total_videos_written = 0
    detected_fps: int | None = None
    detected_cameras: list[str] | None = None
    camera_shapes: dict[str, tuple[int, int, int]] = {}

    for src in [Path(p) for p in hdf5_paths]:
        with h5py.File(src, "r") as h5f:
            if "data" not in h5f:
                continue
            data_grp = h5f["data"]
            file_default_task = str(data_grp.attrs.get("default_task", default_task))

            for demo_name in _sort_demo_keys(list(data_grp.keys())):
                ep = data_grp[demo_name]
                actions = np.asarray(ep["actions"], dtype=np.float32)
                num_steps = int(actions.shape[0])
                if num_steps < min_steps:
                    print(f"[Convert] スキップ: {src.name}/{demo_name} ({num_steps} < {min_steps} steps)")
                    continue

                obs = ep["obs"]
                if "images" in obs:
                    img_grp = obs["images"]
                    ep_cams = [c for c in CAMERA_KEYS if c in img_grp]
                    if not ep_cams:
                        ep_cams = sorted(img_grp.keys())
                else:
                    ep_cams = []

                if detected_cameras is None:
                    detected_cameras = ep_cams
                elif detected_cameras != ep_cams:
                    print(
                        f"[Convert] スキップ（カメラ構成不一致: 期待={detected_cameras}, 実測={ep_cams}）: "
                        f"{src.name}/{demo_name}"
                    )
                    continue

                left_q = np.asarray(obs["left_joint_pos"], dtype=np.float32)
                right_q = np.asarray(obs["right_joint_pos"], dtype=np.float32)
                states = np.concatenate([left_q, right_q], axis=-1)  # (T, 12)

                hz = int(ep.attrs.get("control_hz", data_grp.attrs.get("control_hz", 60)))
                if detected_fps is None:
                    detected_fps = hz
                if force_task:
                    task_text = force_task
                else:
                    task_text = str(ep.attrs.get("task", file_default_task)) or default_task
                if task_text not in task_to_index:
                    task_to_index[task_text] = len(task_to_index)
                task_idx = task_to_index[task_text]

                chunk_idx = episode_idx // chunks_size
                ep_parquet = out_root / "data" / f"chunk-{chunk_idx:03d}" / f"episode_{episode_idx:06d}.parquet"
                ep_parquet.parent.mkdir(parents=True, exist_ok=True)

                timestamps = (np.arange(num_steps, dtype=np.float32) / float(hz)).tolist()
                frame_indices = list(range(num_steps))
                ep_indices = [episode_idx] * num_steps
                global_indices = list(range(global_frame_idx, global_frame_idx + num_steps))
                task_indices = [task_idx] * num_steps

                table = pa.table(
                    {
                        "observation.state": pa.array(states.tolist(), type=pa.list_(pa.float32(), 12)),
                        "action": pa.array(actions.tolist(), type=pa.list_(pa.float32(), 12)),
                        "timestamp": pa.array(timestamps, type=pa.float32()),
                        "frame_index": pa.array(frame_indices, type=pa.int64()),
                        "episode_index": pa.array(ep_indices, type=pa.int64()),
                        "index": pa.array(global_indices, type=pa.int64()),
                        "task_index": pa.array(task_indices, type=pa.int64()),
                    }
                )
                pq.write_table(table, ep_parquet)

                ep_stat: dict[str, Any] = {
                    "observation.state": _array_stats(states),
                    "action": _array_stats(actions),
                    "timestamp": _array_stats(np.asarray(timestamps, dtype=np.float32)[:, None]),
                    "frame_index": _array_stats(np.asarray(frame_indices, dtype=np.int64)[:, None]),
                    "episode_index": _array_stats(np.asarray(ep_indices, dtype=np.int64)[:, None]),
                    "index": _array_stats(np.asarray(global_indices, dtype=np.int64)[:, None]),
                    "task_index": _array_stats(np.asarray(task_indices, dtype=np.int64)[:, None]),
                }

                # 各カメラを LeRobot 規約パスへ MP4 書き出し
                if detected_cameras:
                    img_grp = obs["images"]
                    for cam in detected_cameras:
                        ds = img_grp[cam]
                        h, w, c = int(ds.shape[1]), int(ds.shape[2]), int(ds.shape[3])
                        camera_shapes[cam] = (h, w, c)
                        vid_key = f"observation.images.{cam}"
                        vid_path = (
                            out_root
                            / "videos"
                            / f"chunk-{chunk_idx:03d}"
                            / vid_key
                            / f"episode_{episode_idx:06d}.mp4"
                        )
                        _write_camera_mp4(ds, vid_path, fps=float(hz))
                        total_videos_written += 1
                        ep_stat[vid_key] = _image_stats_sampled(ds)

                episodes_meta.append(
                    {
                        "episode_index": episode_idx,
                        "tasks": [task_text],
                        "length": num_steps,
                    }
                )
                episodes_stats.append({"episode_index": episode_idx, "stats": ep_stat})

                print(
                    f"[Convert] episode_{episode_idx:06d} <- {src.name}/{demo_name} "
                    f"({num_steps} steps @ {hz} Hz, cameras={detected_cameras})"
                )
                episode_idx += 1
                global_frame_idx += num_steps

    if episode_idx == 0:
        raise ValueError(f"変換対象の有効エピソードがありませんでした（min_steps={min_steps}）。")

    cameras_final = detected_cameras or []
    fps = detected_fps or 60
    features: dict[str, Any] = {
        "observation.state": {"dtype": "float32", "shape": [12], "names": BIMANUAL_STATE_NAMES},
        "action": {"dtype": "float32", "shape": [12], "names": BIMANUAL_STATE_NAMES},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    for cam in cameras_final:
        h, w, c = camera_shapes[cam]
        features[f"observation.images.{cam}"] = {
            "dtype": "video",
            "shape": [h, w, c],
            "names": ["height", "width", "channels"],
            "info": {
                "video.fps": float(fps),
                "video.height": h,
                "video.width": w,
                "video.channels": c,
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "has_audio": False,
            },
        }

    total_chunks = (episode_idx - 1) // chunks_size + 1
    info = {
        "codebase_version": "v2.1",
        "robot_type": robot_type,
        "total_episodes": episode_idx,
        "total_frames": global_frame_idx,
        "total_tasks": len(task_to_index),
        "total_videos": total_videos_written,
        "total_chunks": total_chunks,
        "chunks_size": chunks_size,
        "fps": fps,
        "splits": {"train": f"0:{episode_idx}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }

    (out_root / "meta" / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (out_root / "meta" / "tasks.jsonl").open("w", encoding="utf-8") as f:
        for text, idx in sorted(task_to_index.items(), key=lambda kv: kv[1]):
            f.write(json.dumps({"task_index": idx, "task": text}, ensure_ascii=False) + "\n")
    with (out_root / "meta" / "episodes.jsonl").open("w", encoding="utf-8") as f:
        for item in episodes_meta:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    with (out_root / "meta" / "episodes_stats.jsonl").open("w", encoding="utf-8") as f:
        for item in episodes_stats:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(
        f"[Convert] 完了: {out_root} "
        f"(episodes={episode_idx}, frames={global_frame_idx}, fps={fps}, cameras={detected_cameras})"
    )
    return info


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="双腕 HDF5 デモ → LeRobot v2.1 データセット変換スクリプト")
    parser.add_argument("--datasets", nargs="+", required=True, help="入力 HDF5 ファイルパス（複数指定可）")
    parser.add_argument("--output", type=str, required=True, help="出力先 LeRobot データセットディレクトリ")
    parser.add_argument(
        "--default-task",
        type=str,
        default="Pick up the blue balls and place them into the box",
        help="HDF5 側に task 属性がない場合のみ使われるデフォルト言語指示",
    )
    parser.add_argument(
        "--force-task",
        type=str,
        default=None,
        help="HDF5 内の task 属性を無視し、全エピソードの言語指示をこの文字列で上書きする",
    )
    parser.add_argument("--min-steps", type=int, default=30, help="これ未満の短いエピソードを除外（既定: 30）")
    parser.add_argument("--overwrite", action="store_true", help="出力先ディレクトリが既存なら上書きする")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    convert_hdf5_to_lerobot(
        hdf5_paths=args.datasets,
        output_dir=args.output,
        default_task=args.default_task,
        force_task=args.force_task,
        min_steps=args.min_steps,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
