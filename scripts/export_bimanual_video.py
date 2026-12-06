"""双腕 SO-ARM101 の録画済み HDF5 デモから 3 カメラ横並び MP4 動画を書き出すスクリプト。

【使い方（EC2）】
  # demo_0 を MP4 へ書き出し（出力先: demos/bimanual_pack_demo_0.mp4）
  uv run python scripts/export_bimanual_video.py --dataset demos/bimanual_pack.hdf5 --episode 0

  # エピソード一覧だけ確認
  uv run python scripts/export_bimanual_video.py --dataset demos/bimanual_pack.hdf5 --list

  # 全エピソードを一括書き出し（2ステップ未満の空エピソードはスキップ）
  uv run python scripts/export_bimanual_video.py --dataset demos/bimanual_pack.hdf5 --all
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

DEFAULT_CAMERA_ORDER: tuple[str, ...] = ("left_wrist", "overhead", "right_wrist")
CAMERA_LABELS: dict[str, str] = {
    "left_wrist": "LEFT WRIST",
    "overhead": "OVERHEAD",
    "right_wrist": "RIGHT WRIST",
}
HEADER_HEIGHT: int = 16  # 240 + 16 = 256 (H.264 16px ブロック境界に一致)


def _list_episodes(hdf5_path: Path) -> list[dict]:
    import h5py

    episodes: list[dict] = []
    with h5py.File(hdf5_path, "r") as h5f:
        if "data" not in h5f:
            return episodes
        data_grp = h5f["data"]

        def _sort_key(name: str) -> tuple[int, str]:
            if name.startswith("demo_") and name[5:].isdigit():
                return (int(name[5:]), name)
            return (10**9, name)

        for name in sorted(data_grp.keys(), key=_sort_key):
            ep = data_grp[name]
            num_steps = int(ep.attrs.get("num_steps", len(ep["actions"])))
            hz = int(ep.attrs.get("control_hz", 60))
            cams = list(ep["obs"]["images"].keys()) if ("obs" in ep and "images" in ep["obs"]) else []
            episodes.append(
                {
                    "name": name,
                    "num_steps": num_steps,
                    "control_hz": hz,
                    "duration_s": num_steps / max(hz, 1),
                    "success": bool(ep.attrs.get("success", True)),
                    "cameras": cams,
                }
            )
    return episodes


def _render_header(
    cam_names: list[str],
    tile_w: int,
    step: int,
    total_steps: int,
    fps: float,
) -> np.ndarray:
    from PIL import Image, ImageDraw

    total_w = tile_w * len(cam_names)
    img = Image.new("RGB", (total_w, HEADER_HEIGHT), (22, 26, 33))
    draw = ImageDraw.Draw(img)
    for idx, cam in enumerate(cam_names):
        x0 = idx * tile_w
        if idx > 0:
            draw.line([(x0, 0), (x0, HEADER_HEIGHT - 1)], fill=(65, 74, 88), width=1)
        label = CAMERA_LABELS.get(cam, cam.upper())
        draw.text((x0 + 8, 2), label, fill=(230, 236, 245))
    t_sec = step / max(fps, 1.0)
    stamp = f"step {step + 1}/{total_steps} ({t_sec:5.1f}s)"
    draw.text((max(total_w - 155, 8), 2), stamp, fill=(140, 210, 255))
    return np.asarray(img, dtype=np.uint8)


def export_episode_to_mp4(
    hdf5_path: str | Path,
    demo_name: str,
    output_path: str | Path,
    *,
    cameras: tuple[str, ...] = DEFAULT_CAMERA_ORDER,
    fps: float | None = None,
    speed: float = 1.0,
    show_labels: bool = True,
    chunk_size: int = 120,
) -> Path:
    """指定エピソードのカメラ映像を横並び結合して H.264 MP4 へ書き出す。"""
    import h5py
    import imageio.v2 as imageio

    hdf5_path = Path(hdf5_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(hdf5_path, "r") as h5f:
        ep = h5f["data"][demo_name]
        if "obs" not in ep or "images" not in ep["obs"]:
            raise ValueError(f"{demo_name} にはカメラ画像（obs/images）が保存されていません。")
        img_grp = ep["obs"]["images"]
        available = list(img_grp.keys())
        cam_names = [c for c in cameras if c in available]
        if not cam_names:
            cam_names = sorted(available)

        datasets = [img_grp[c] for c in cam_names]
        total_steps = min(int(ds.shape[0]) for ds in datasets)
        if total_steps == 0:
            raise ValueError(f"{demo_name} のフレーム数が 0 です。")

        tile_h, tile_w = int(datasets[0].shape[1]), int(datasets[0].shape[2])
        source_hz = float(ep.attrs.get("control_hz", 60))
        out_fps = float(fps) if fps is not None else source_hz * max(float(speed), 0.1)

        writer = imageio.get_writer(
            str(output_path),
            format="FFMPEG",
            mode="I",
            fps=out_fps,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=1,
            ffmpeg_params=["-crf", "20", "-movflags", "+faststart"],
        )
        try:
            for start in range(0, total_steps, chunk_size):
                end = min(start + chunk_size, total_steps)
                chunks = [np.asarray(ds[start:end], dtype=np.uint8) for ds in datasets]
                for local_i in range(end - start):
                    row = np.concatenate([c[local_i] for c in chunks], axis=1)
                    if show_labels:
                        header = _render_header(
                            cam_names=cam_names,
                            tile_w=tile_w,
                            step=start + local_i,
                            total_steps=total_steps,
                            fps=source_hz,
                        )
                        frame = np.concatenate([header, row], axis=0)
                    else:
                        frame = row
                    writer.append_data(frame)
        finally:
            writer.close()

    size_mb = output_path.stat().st_size / (1024.0 * 1024.0)
    print(
        f"[Export] 完了: {output_path} "
        f"({demo_name}, {total_steps} frames @ {out_fps:.1f} fps, "
        f"{tile_w * len(cam_names)}x{tile_h + (HEADER_HEIGHT if show_labels else 0)}, {size_mb:.2f} MB)"
    )
    return output_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="双腕 SO-ARM101 HDF5 デモの 3 カメラ MP4 書き出しスクリプト")
    parser.add_argument("--dataset", type=str, required=True, help="入力 HDF5 ファイルパス")
    parser.add_argument("--episode", type=int, default=0, help="書き出すエピソード番号（demo_<N>）")
    parser.add_argument("--all", action="store_true", help="2ステップ以上の全エピソードを一括書き出しする")
    parser.add_argument("--list", action="store_true", help="HDF5 内のエピソード一覧を表示して終了する")
    parser.add_argument("--output", type=str, default=None, help="出力 MP4 パス（--all 時は出力フォルダ）")
    parser.add_argument(
        "--cameras",
        type=str,
        default=",".join(DEFAULT_CAMERA_ORDER),
        help="左から並べるカメラ順（カンマ区切り、既定: left_wrist,overhead,right_wrist）",
    )
    parser.add_argument("--fps", type=float, default=None, help="出力動画 FPS（未指定時は録画 Hz × speed）")
    parser.add_argument("--speed", type=float, default=1.0, help="再生速度倍率（例: 2.0 で2倍速）")
    parser.add_argument("--no-labels", action="store_true", help="上部のカメラ名・タイムスタンプ帯を非表示にする")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"エラー: HDF5 ファイルが見つかりません: {dataset_path}")
        return 1

    episodes = _list_episodes(dataset_path)
    if args.list:
        if not episodes:
            print(f"{dataset_path} にエピソードがありません。")
            return 0
        print(f"=== {dataset_path} ({len(episodes)} episodes) ===")
        for ep in episodes:
            print(
                f"  {ep['name']}: {ep['num_steps']} steps ({ep['duration_s']:.1f}s @ {ep['control_hz']} Hz) "
                f"| cameras={ep['cameras']} | success={ep['success']}"
            )
        return 0

    cameras = tuple(c.strip() for c in args.cameras.split(",") if c.strip())

    if args.all:
        out_dir = Path(args.output) if args.output else dataset_path.parent
        exported = 0
        for ep in episodes:
            if ep["num_steps"] < 2:
                print(f"[Export] スキップ ({ep['name']}: {ep['num_steps']} step のみ)")
                continue
            if not ep["cameras"]:
                print(f"[Export] スキップ ({ep['name']}: カメラ画像なし)")
                continue
            out_file = out_dir / f"{dataset_path.stem}_{ep['name']}.mp4"
            export_episode_to_mp4(
                dataset_path,
                ep["name"],
                out_file,
                cameras=cameras,
                fps=args.fps,
                speed=args.speed,
                show_labels=not args.no_labels,
            )
            exported += 1
        print(f"[Export] 合計 {exported} 本の MP4 を書き出しました。")
        return 0

    demo_name = f"demo_{args.episode}"
    out_path = Path(args.output) if args.output else dataset_path.parent / f"{dataset_path.stem}_{demo_name}.mp4"
    export_episode_to_mp4(
        dataset_path,
        demo_name,
        out_path,
        cameras=cameras,
        fps=args.fps,
        speed=args.speed,
        show_labels=not args.no_labels,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
