"""双腕 SO-ARM101 の録画済み HDF5 デモから 3 カメラ ACT ポリシーを学習するスクリプト（Tesla T4 最適化）。

【使い方（EC2）】
  # 単一または複数の HDF5 から ACT を学習（オフライン学習・シミュレータ不要）
  uv run python scripts/train_bimanual_act.py \\
    --datasets demos/bimanual_pack.hdf5 \\
    --output-dir outputs/bimanual_act/run1 \\
    --steps 5000 --batch-size 16 --chunk-size 30

  # 事前学習済み ResNet18 重みを使う場合（初回のみ数秒ダウンロード・推奨）
  uv run python scripts/train_bimanual_act.py \\
    --datasets demos/bimanual_pack.hdf5 \\
    --output-dir outputs/bimanual_act/run1 \\
    --pretrained --steps 5000
"""

from __future__ import annotations

import argparse
import datetime
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from isaaclab_tutorial.teleop.act_policy import (
    BimanualACTConfig,
    BimanualACTPolicy,
    save_act_checkpoint,
)


def _sort_demo_keys(keys: list[str]) -> list[str]:
    def _key(name: str) -> tuple[int, str]:
        if name.startswith("demo_") and name[5:].isdigit():
            return (int(name[5:]), name)
        return (10**9, name)

    return sorted(keys, key=_key)


class BimanualHDF5ChunkDataset(Dataset):
    """HDF5 から ``(state, 3-camera RGB, future action chunk)`` を省メモリでサンプルする Dataset。"""

    def __init__(
        self,
        hdf5_paths: list[str | Path],
        *,
        chunk_size: int = 30,
        camera_names: tuple[str, ...] = ("overhead", "left_wrist", "right_wrist"),
        min_steps: int = 30,
    ) -> None:
        self.chunk_size = int(chunk_size)
        self.camera_names = tuple(camera_names)
        self._episodes: list[dict] = []
        self._index: list[tuple[int, int]] = []  # (ep_idx, t)
        self._handles: dict[str, h5py.File] = {}

        all_states: list[np.ndarray] = []
        all_actions: list[np.ndarray] = []
        self.control_hz: int = 60
        self.image_size: tuple[int, int] = (240, 320)

        for src in [Path(p) for p in hdf5_paths]:
            with h5py.File(src, "r") as h5f:
                if "data" not in h5f:
                    continue
                data_grp = h5f["data"]
                for demo_name in _sort_demo_keys(list(data_grp.keys())):
                    ep = data_grp[demo_name]
                    actions = np.asarray(ep["actions"], dtype=np.float32)
                    num_steps = int(actions.shape[0])
                    if num_steps < min_steps:
                        continue
                    obs = ep["obs"]
                    if "images" not in obs:
                        print(f"[TrainACT] スキップ（カメラ画像なし）: {src.name}/{demo_name}")
                        continue
                    img_grp = obs["images"]
                    missing = [c for c in self.camera_names if c not in img_grp]
                    if missing:
                        print(f"[TrainACT] スキップ（不足カメラ {missing}）: {src.name}/{demo_name}")
                        continue

                    first_ds = img_grp[self.camera_names[0]]
                    self.image_size = (int(first_ds.shape[1]), int(first_ds.shape[2]))
                    self.control_hz = int(ep.attrs.get("control_hz", self.control_hz))

                    left_q = np.asarray(obs["left_joint_pos"], dtype=np.float32)
                    right_q = np.asarray(obs["right_joint_pos"], dtype=np.float32)
                    states = np.concatenate([left_q, right_q], axis=-1)

                    ep_idx = len(self._episodes)
                    self._episodes.append(
                        {
                            "path": str(src),
                            "demo_name": demo_name,
                            "states": states,
                            "actions": actions,
                            "length": num_steps,
                        }
                    )
                    for t in range(num_steps):
                        self._index.append((ep_idx, t))
                    all_states.append(states)
                    all_actions.append(actions)

        if not self._episodes:
            raise ValueError(f"学習対象の有効エピソードが見つかりません（min_steps={min_steps}）。")

        cat_states = np.concatenate(all_states, axis=0)
        cat_actions = np.concatenate(all_actions, axis=0)
        self.state_mean = cat_states.mean(axis=0).astype(np.float32)
        self.state_std = np.maximum(cat_states.std(axis=0), 1.0e-3).astype(np.float32)
        self.action_mean = cat_actions.mean(axis=0).astype(np.float32)
        self.action_std = np.maximum(cat_actions.std(axis=0), 1.0e-3).astype(np.float32)

        # データ品質の自動診断統計（静止フレーム率・各関節の可動幅・先頭カメラ画像の健全性）
        lengths = [ep["length"] for ep in self._episodes]
        step_deltas = np.max(np.abs(cat_actions - cat_states), axis=-1)
        idle_ratio = float(np.mean(step_deltas < 0.01))
        chunk_spans: list[float] = []
        for ep in self._episodes:
            act = ep["actions"]
            if len(act) > self.chunk_size:
                span = np.max(np.abs(act[self.chunk_size :] - act[: -self.chunk_size]), axis=-1)
                chunk_spans.append(float(np.mean(span)))
        cam_stats: dict[str, dict[str, float]] = {}
        first_ep = self._episodes[0]
        with h5py.File(first_ep["path"], "r") as h5f:
            img_grp = h5f["data"][first_ep["demo_name"]]["obs"]["images"]
            for cam in self.camera_names:
                arr = np.asarray(img_grp[cam][0], dtype=np.float32)
                cam_stats[cam] = {
                    "min": float(arr.min()),
                    "max": float(arr.max()),
                    "mean": float(arr.mean()),
                    "std": float(arr.std()),
                }
        self.diagnostics = {
            "num_episodes": len(self._episodes),
            "total_frames": len(self._index),
            "ep_len_min": int(min(lengths)),
            "ep_len_median": int(np.median(lengths)),
            "ep_len_max": int(max(lengths)),
            "idle_frame_ratio": idle_ratio,
            "mean_step_delta_rad": float(np.mean(step_deltas)),
            "mean_chunk_span_rad": float(np.mean(chunk_spans)) if chunk_spans else 0.0,
            "low_var_action_dims": [int(i) for i, s in enumerate(cat_actions.std(axis=0)) if s < 0.02],
            "camera_sample_stats": cam_stats,
        }

    @property
    def num_episodes(self) -> int:
        return len(self._episodes)

    def __len__(self) -> int:
        return len(self._index)

    def _get_file(self, path: str) -> h5py.File:
        f = self._handles.get(path)
        if f is None or not f.id.valid:
            f = h5py.File(path, "r")
            self._handles[path] = f
        return f

    def close(self) -> None:
        for f in self._handles.values():
            try:
                f.close()
            except Exception:
                pass
        self._handles.clear()

    def __getitem__(self, idx: int) -> dict:
        ep_idx, t = self._index[idx]
        ep = self._episodes[ep_idx]
        length = ep["length"]

        state = ep["states"][t]
        end = min(t + self.chunk_size, length)
        chunk = ep["actions"][t:end]
        valid_len = chunk.shape[0]
        if valid_len < self.chunk_size:
            pad = np.repeat(chunk[-1:], self.chunk_size - valid_len, axis=0)
            chunk = np.concatenate([chunk, pad], axis=0)
        mask = np.zeros(self.chunk_size, dtype=np.float32)
        mask[:valid_len] = 1.0

        h5f = self._get_file(ep["path"])
        img_grp = h5f["data"][ep["demo_name"]]["obs"]["images"]
        images = {cam: np.asarray(img_grp[cam][t], dtype=np.uint8) for cam in self.camera_names}

        return {
            "state": torch.from_numpy(state.copy()),
            "actions": torch.from_numpy(chunk.copy()),
            "action_mask": torch.from_numpy(mask),
            "images": {cam: torch.from_numpy(img) for cam, img in images.items()},
        }


def _default_output_dir() -> str:
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"outputs/bimanual_act/{stamp}"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="双腕 SO-ARM101 3カメラ ACT 学習スクリプト（Tesla T4 最適化）")
    parser.add_argument("--datasets", nargs="+", required=True, help="学習用 HDF5 ファイルパス（複数指定可）")
    parser.add_argument("--output-dir", type=str, default=_default_output_dir(), help="チェックポイント保存先フォルダ")
    parser.add_argument("--steps", type=int, default=5000, help="総学習ステップ数（既定: 5000）")
    parser.add_argument("--batch-size", type=int, default=16, help="バッチサイズ（T4 15GB では 16〜32 推奨）")
    parser.add_argument("--chunk-size", type=int, default=30, help="アクションチャンク長（60Hz で 30 = 0.5秒）")
    parser.add_argument("--lr", type=float, default=1.0e-4, help="学習率")
    parser.add_argument("--kl-weight", type=float, default=10.0, help="CVAE KL 正則化重み")
    parser.add_argument("--min-steps", type=int, default=30, help="これ未満の短いエピソードを除外")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader ワーカー数")
    parser.add_argument("--save-every", type=int, default=1000, help="途中チェックポイント保存間隔")
    parser.add_argument("--log-every", type=int, default=50, help="ログ表示間隔")
    parser.add_argument("--pretrained", action="store_true", help="ImageNet 事前学習済み ResNet18 重みを使う")
    parser.add_argument("--no-amp", action="store_true", help="FP16 混合精度（AMP）を無効化する")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = BimanualHDF5ChunkDataset(
        hdf5_paths=args.datasets,
        chunk_size=args.chunk_size,
        min_steps=args.min_steps,
    )
    diag = dataset.diagnostics
    print(
        f"[TrainACT] データ読み込み完了: {dataset.num_episodes} episodes, {len(dataset)} frames "
        f"(hz={dataset.control_hz}, image={dataset.image_size}, device={device})\n"
        f"  エピソード長: min={diag['ep_len_min']}, median={diag['ep_len_median']}, max={diag['ep_len_max']} steps\n"
        f"  動作統計: 静止フレーム率(|a-s|<0.01)={diag['idle_frame_ratio']*100:.1f}%, "
        f"平均1step差={diag['mean_step_delta_rad']:.4f} rad, "
        f"平均{args.chunk_size}step変化量={diag['mean_chunk_span_rad']:.4f} rad"
    )
    for cam, st in diag["camera_sample_stats"].items():
        print(f"  カメラ[{cam}] 先頭フレーム: min={st['min']:.0f}, max={st['max']:.0f}, mean={st['mean']:.1f}, std={st['std']:.1f}")
        if st["std"] < 1.0:
            print(f"  [警告] カメラ[{cam}] の先頭フレームがほぼ単色です（録画時レンダリングを確認してください）")
    if diag["idle_frame_ratio"] > 0.5:
        print(
            "  [警告] 静止フレーム率が 50% を超えています。学習済みモデルが「その場で静止する」癖を持ちやすくなります。"
        )
    if diag["low_var_action_dims"]:
        print(f"  [情報] ほとんど動いていないアクション軸 index={diag['low_var_action_dims']} (std<0.02 rad)")

    cfg = BimanualACTConfig(
        chunk_size=args.chunk_size,
        image_size=dataset.image_size,
        kl_weight=args.kl_weight,
        pretrained_backbone=args.pretrained,
        control_hz=dataset.control_hz,
    )
    policy = BimanualACTPolicy(cfg).to(device)
    policy.set_norm_stats(dataset.state_mean, dataset.state_std, dataset.action_mean, dataset.action_std)

    num_params = sum(p.numel() for p in policy.parameters()) / 1e6
    print(f"[TrainACT] モデル構築完了: {num_params:.2f}M params (pretrained_backbone={args.pretrained})")

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1.0e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.steps, 1), eta_min=args.lr * 0.1)
    use_amp = (device.type == "cuda") and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    loader = DataLoader(
        dataset,
        batch_size=min(args.batch_size, len(dataset)),
        shuffle=True,
        drop_last=len(dataset) >= args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    policy.train()
    step = 0
    t0 = time.monotonic()
    running_loss = 0.0
    running_l1 = 0.0
    running_kl = 0.0
    running_mu = 0.0
    log_count = 0

    try:
        while step < args.steps:
            for batch in loader:
                if step >= args.steps:
                    break
                state = batch["state"].to(device, non_blocking=True)
                actions = batch["actions"].to(device, non_blocking=True)
                action_mask = batch["action_mask"].to(device, non_blocking=True)
                images = {k: v.to(device, non_blocking=True) for k, v in batch["images"].items()}

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    losses = policy.compute_loss(state, images, actions, action_mask=action_mask)
                    loss = losses["loss"]

                if not torch.isfinite(loss):
                    print(f"[TrainACT][警告] step {step + 1} で非有限 loss ({loss.item()}) を検出しました。スキップします。")
                    continue

                scale_before = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=10.0)
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale_before:
                    scheduler.step()

                step += 1
                running_loss += float(loss.item())
                running_l1 += float(losses["l1"].item())
                running_kl += float(losses["kl"].item())
                running_mu += float(losses["mu_abs"].item())
                log_count += 1

                if step % args.log_every == 0 or step == 1 or step == args.steps:
                    elapsed = time.monotonic() - t0
                    sps = step / max(elapsed, 1.0e-6)
                    # 推論時と同じ z=0 条件での L1 誤差と予測動作量も計測（CVAE の z 依存を即検知）
                    policy.eval()
                    with torch.inference_mode():
                        pred_chunk = policy.predict_chunk(state, images)  # [B, K, 12]
                        pred_norm = (pred_chunk - policy.action_mean) / policy.action_std
                        target_norm = (actions - policy.action_mean) / policy.action_std
                        mask = action_mask.unsqueeze(-1)
                        infer_l1 = float(
                            ((pred_norm - target_norm).abs() * mask).sum().item()
                            / max(float(mask.sum().item()) * policy.cfg.action_dim, 1.0)
                        )
                        pred_span = float((pred_chunk[:, -1] - pred_chunk[:, 0]).abs().max(dim=-1).values.mean().item())
                        gt_span = float((actions[:, -1] - actions[:, 0]).abs().max(dim=-1).values.mean().item())
                    policy.train()

                    print(
                        f"[TrainACT] step {step:5d}/{args.steps} "
                        f"| loss={running_loss / log_count:.4f} "
                        f"(l1={running_l1 / log_count:.4f}, infer_l1={infer_l1:.4f}, "
                        f"kl={running_kl / log_count:.4f}, |mu|={running_mu / log_count:.3f}) "
                        f"| span(pred/gt)={pred_span:.3f}/{gt_span:.3f} rad "
                        f"| lr={scheduler.get_last_lr()[0]:.2e} | {sps:.1f} steps/s"
                    )
                    running_loss = running_l1 = running_kl = running_mu = 0.0
                    log_count = 0

                if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
                    extra_meta = {"datasets": [str(p) for p in args.datasets], "dataset_diagnostics": diag}
                    ckpt = save_act_checkpoint(
                        out_dir / f"checkpoint_step_{step:06d}.pt",
                        policy,
                        step=step,
                        extra=extra_meta,
                    )
                    save_act_checkpoint(
                        out_dir / "checkpoint_latest.pt",
                        policy,
                        step=step,
                        extra=extra_meta,
                    )
                    print(f"[TrainACT] 途中保存: {ckpt} (+ checkpoint_latest.pt 更新)")

        latest_path = save_act_checkpoint(
            out_dir / "checkpoint_latest.pt",
            policy,
            step=step,
            extra={"datasets": [str(p) for p in args.datasets], "dataset_diagnostics": diag},
        )
        print(f"[TrainACT] 学習完了! チェックポイント: {latest_path}")
    except KeyboardInterrupt:
        if step > 0:
            interrupted_path = save_act_checkpoint(
                out_dir / "checkpoint_latest.pt",
                policy,
                step=step,
                extra={
                    "datasets": [str(p) for p in args.datasets],
                    "dataset_diagnostics": diag,
                    "interrupted": True,
                },
            )
            print(f"\n[TrainACT] 中断されました（step={step}）。途中結果を保存しました: {interrupted_path}")
        else:
            print("\n[TrainACT] 中断されました。")
        return 130
    finally:
        dataset.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
