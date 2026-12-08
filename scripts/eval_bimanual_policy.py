"""学習済み双腕ポリシー（ACT / LeRobot VLA）を Isaac Lab シミュレータ上で自律実行＆評価するスクリプト。

【使い方（EC2）】
  # 1. train_bimanual_act.py で学習した ACT チェックポイントを DCV ビューア付きで自律評価
  uv run python scripts/eval_bimanual_policy.py \\
    --checkpoint outputs/bimanual_act/run1/checkpoint_latest.pt \\
    --episodes 3 --max-steps 600 --visualizer newton \\
    presets=newton_mjwarp,newton_renderer

  # 2. ロールアウトの 3 カメラ MP4 動画も自動保存しながらヘッドレス評価
  uv run python scripts/eval_bimanual_policy.py \\
    --checkpoint outputs/bimanual_act/run1/checkpoint_latest.pt \\
    --episodes 1 --max-steps 600 \\
    --save-video outputs/eval_rollout.mp4 \\
    presets=newton_mjwarp,newton_renderer

  # 3. 将来 LeRobot 形式（SmolVLA 等）のチェックポイントを言語指示付きで評価する場合
  uv run python scripts/eval_bimanual_policy.py \\
    --backend lerobot --checkpoint <lerobot_ckpt_dir> \\
    --task-prompt "Pick up the blue balls and place them into the box" \\
    --visualizer newton presets=newton_mjwarp,newton_renderer
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.cli import load_external_tasks


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="双腕 SO-ARM101 学習済みポリシーの Sim 自律評価スクリプト (60 Hz)")
    parser.add_argument("--checkpoint", type=str, required=True, help="学習済みチェックポイント（.pt または LeRobot フォルダ）")
    parser.add_argument(
        "--backend",
        choices=("act", "lerobot"),
        default="act",
        help="ポリシー形式（既定: act = train_bimanual_act.py の .pt。SmolVLA 等は lerobot）",
    )
    parser.add_argument(
        "--verify-dataset",
        type=str,
        default=None,
        help="シミュレータを起動せず、指定 HDF5 デモ上でモデルの推論健全性（z=0 誤差・動作量・NaN等）を数秒で診断する",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="IsaacTutorial-Bimanual-Pack-SO101-Teleop",
        help="Isaac Lab タスク ID",
    )
    parser.add_argument(
        "--task-prompt",
        type=str,
        default="Pick up the blue balls and place them into the box",
        help="言語指示テキスト（VLA / LeRobot ポリシー用）",
    )
    parser.add_argument("--episodes", type=int, default=3, help="評価エピソード数")
    parser.add_argument("--max-steps", type=int, default=1200, help="1 エピソードの最大ステップ数（60Hz で 1200 = 20秒）")
    parser.add_argument("--query-interval", type=int, default=15, help="Action Chunking の再推論間隔（ステップ）")
    parser.add_argument("--log-every", type=int, default=60, help="診断ログの表示間隔ステップ数（既定: 60 = 1秒ごと）")
    parser.add_argument("--debug-json", type=str, default=None, help="診断ログを JSON ファイルへ保存するパス")
    parser.add_argument("--no-temporal-ensemble", action="store_true", help="Temporal Ensemble を無効化する")
    parser.add_argument("--no-camera-preview", action="store_true", help="3カメラ同時ライブモニターを非表示にする")
    parser.add_argument("--no-realtime-pacing", action="store_true", help="60 Hz の実時間スリープ制御を無効化する")
    parser.add_argument("--save-video", type=str, default=None, help="最初のエピソードの 3カメラ MP4 保存先")
    parser.add_argument("--presets", default="newton_mjwarp,newton_renderer", help="カンマ区切りのプリセット")
    add_launcher_args(parser)
    args, unknown = parser.parse_known_args(argv)
    for token in unknown:
        if token.startswith("presets="):
            args.presets = token.removeprefix("presets=")
        else:
            parser.error(f"不明な引数です（カンマの前後にスペースを入れないでください）: {token}")
    return args


def _count_balls_in_box(env) -> int:
    """箱の内側に収まっているボール個数（0〜4）を厳密判定する。

    壁厚（6mm）とボール半径の余裕を差し引いた内側領域かつ、
    箱の縁の上や空中で把持中のボールを除外する高さ範囲で判定する。
    """
    from isaaclab_tutorial.tasks.place_vial.config.so101.bimanual_env_cfg import (
        BIMANUAL_BALL_NAMES,
        BIMANUAL_BOX_HEIGHT,
        BIMANUAL_BOX_SIZE,
    )

    wall_thickness = 0.006
    inner_half = 0.5 * BIMANUAL_BOX_SIZE - wall_thickness - 0.010  # 内壁 64mm に対し中心 54mm 以内
    box_pos = env.scene["box"].data.root_pose_w.torch[0, :3]
    count = 0
    for name in BIMANUAL_BALL_NAMES:
        b_pos = env.scene[name].data.root_pose_w.torch[0, :3]
        dx = abs(float((b_pos[0] - box_pos[0]).item()))
        dy = abs(float((b_pos[1] - box_pos[1]).item()))
        dz = float((b_pos[2] - box_pos[2]).item())
        # 箱底面 (dz≈0.031m) 〜 箱上縁高さ以内（縁乗り dz≈0.080m や上空把持を除外）
        if dx <= inner_half and dy <= inner_half and 0.005 <= dz <= BIMANUAL_BOX_HEIGHT:
            count += 1
    return count


def _read_camera_images(env) -> dict[str, np.ndarray]:
    images: dict[str, np.ndarray] = {}
    for key, sensor_name in (
        ("overhead", "overhead_camera"),
        ("left_wrist", "left_wrist_camera"),
        ("right_wrist", "right_wrist_camera"),
    ):
        if sensor_name in env.scene.sensors:
            rgb = env.scene.sensors[sensor_name].data.output["rgb"].torch[0, ..., :3].detach().cpu().numpy()
            if rgb.dtype != np.uint8:
                rgb = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)
            images[key] = rgb
    return images


class _LeRobotPolicyAdapter:
    """LeRobot 形式（ACT / SmolVLA 等）チェックポイント用の推論アダプタ。

    ``config.json`` からポリシー種別を解決して具象クラスでロードし、
    ``make_pre_post_processors`` が利用可能な場合は正規化・言語トークナイズ・逆正規化も通す。
    """

    def __init__(self, checkpoint_dir: str, device: str, task_prompt: str) -> None:
        try:
            from lerobot.configs.policies import PreTrainedConfig
            from lerobot.policies.factory import get_policy_class
        except ImportError as exc:
            raise ImportError(
                "LeRobot バックエンドを使うには `lerobot` パッケージが必要です。"
                "まずは `--backend act`（標準搭載）で評価するか、LeRobot 専用環境で実行してください。"
            ) from exc

        self.device = device
        self.task_prompt = task_prompt

        policy_cfg = PreTrainedConfig.from_pretrained(checkpoint_dir)
        policy_cls = get_policy_class(policy_cfg.type)
        self.policy = policy_cls.from_pretrained(checkpoint_dir).to(device)
        self.policy.eval()

        self.preprocessor = None
        self.postprocessor = None
        try:
            from lerobot.policies.factory import make_pre_post_processors

            self.preprocessor, self.postprocessor = make_pre_post_processors(
                policy_cfg=self.policy.config,
                pretrained_path=checkpoint_dir,
            )
        except ImportError:
            # 旧バージョンの LeRobot はポリシー内部で正規化を完結させるためそのまま推論する
            pass

    def reset(self) -> None:
        self.policy.reset()
        if self.preprocessor is not None and hasattr(self.preprocessor, "reset"):
            self.preprocessor.reset()
        if self.postprocessor is not None and hasattr(self.postprocessor, "reset"):
            self.postprocessor.reset()

    def select_action(self, state_t, images_np: dict[str, np.ndarray]):
        import torch

        batch: dict = {
            "observation.state": state_t,
            "task": [self.task_prompt],
        }
        for cam, arr in images_np.items():
            t = torch.from_numpy(arr).to(self.device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
            batch[f"observation.images.{cam}"] = t

        with torch.inference_mode():
            if self.preprocessor is not None:
                batch = self.preprocessor(batch)
            act = self.policy.select_action(batch)
            if self.postprocessor is not None:
                act = self.postprocessor(act)
        if not isinstance(act, torch.Tensor):
            act = torch.as_tensor(act, device=self.device, dtype=torch.float32)
        act = act.to(device=self.device, dtype=torch.float32)
        return act if act.ndim == 2 else act.unsqueeze(0)


def inspect_act_checkpoint(policy, meta: dict[str, Any]) -> dict[str, Any]:
    """ACT チェックポイントの重み健全性・正規化統計を診断して表示する。"""
    import torch

    non_finite_params = [name for name, p in policy.named_parameters() if not torch.isfinite(p).all()]
    non_finite_buffers = [name for name, b in policy.named_buffers() if not torch.isfinite(b).all()]
    state_std = policy.state_std.detach().cpu().numpy()
    action_std = policy.action_std.detach().cpu().numpy()
    info = {
        "train_step": meta.get("step"),
        "chunk_size": policy.cfg.chunk_size,
        "camera_names": list(policy.cfg.camera_names),
        "image_size": list(policy.cfg.image_size),
        "kl_weight": policy.cfg.kl_weight,
        "weights_finite": (len(non_finite_params) == 0 and len(non_finite_buffers) == 0),
        "non_finite_params": non_finite_params[:5],
        "non_finite_buffers": non_finite_buffers[:5],
        "state_std_min": float(state_std.min()),
        "state_std_max": float(state_std.max()),
        "action_std_min": float(action_std.min()),
        "action_std_max": float(action_std.max()),
        "low_var_action_dims": [int(i) for i, v in enumerate(action_std) if v < 0.02],
    }
    print(
        f"[Diag] Checkpoint: step={info['train_step']}, finite={'OK' if info['weights_finite'] else 'NG!'}, "
        f"state_std=[{info['state_std_min']:.4f}..{info['state_std_max']:.4f}], "
        f"action_std=[{info['action_std_min']:.4f}..{info['action_std_max']:.4f}]"
    )
    if not info["weights_finite"]:
        print(f"[Diag][異常] 重み/バッファに NaN/Inf があります: params={non_finite_params[:5]}, buf={non_finite_buffers[:5]}")
    if info["low_var_action_dims"]:
        print(f"[Diag][情報] 学習データでほぼ動いていない軸 index={info['low_var_action_dims']} (std<0.02 rad)")
    return info


def verify_act_on_hdf5(
    checkpoint_path: str | Path,
    hdf5_path: str | Path,
    *,
    device: str = "cuda",
    num_samples: int = 16,
    debug_json: str | Path | None = None,
) -> dict[str, Any]:
    """シミュレータを起動せず、録画済み HDF5 上で ACT の推論精度（zあり vs z=0）と動作量を診断する。"""
    import h5py
    import torch

    from isaaclab_tutorial.teleop.act_policy import load_act_checkpoint

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    policy, meta = load_act_checkpoint(checkpoint_path, device=dev)
    ckpt_info = inspect_act_checkpoint(policy, meta)

    chunk_size = policy.cfg.chunk_size
    cam_names = policy.cfg.camera_names
    samples: list[tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]] = []

    with h5py.File(hdf5_path, "r") as h5f:
        data_grp = h5f["data"]
        demo_keys = sorted(
            data_grp.keys(),
            key=lambda k: (int(k[5:]) if k.startswith("demo_") and k[5:].isdigit() else 10**9, k),
        )
        valid_demos = [
            k for k in demo_keys if len(data_grp[k]["actions"]) >= chunk_size and "images" in data_grp[k]["obs"]
        ]
        if not valid_demos:
            raise ValueError(f"{hdf5_path} に検証可能なカメラ付きエピソード（>={chunk_size} steps）がありません。")

        for i in range(num_samples):
            demo_k = valid_demos[i % len(valid_demos)]
            ep = data_grp[demo_k]
            length = len(ep["actions"])
            t = int(round((i / max(num_samples - 1, 1)) * max(length - chunk_size, 0)))
            left_q = np.asarray(ep["obs"]["left_joint_pos"][t], dtype=np.float32)
            right_q = np.asarray(ep["obs"]["right_joint_pos"][t], dtype=np.float32)
            state = np.concatenate([left_q, right_q], axis=-1)
            actions = np.asarray(ep["actions"][t : t + chunk_size], dtype=np.float32)
            imgs = {cam: np.asarray(ep["obs"]["images"][cam][t], dtype=np.uint8) for cam in cam_names}
            samples.append((state, actions, imgs))

    states_t = torch.from_numpy(np.stack([s[0] for s in samples], axis=0)).to(dev)
    actions_t = torch.from_numpy(np.stack([s[1] for s in samples], axis=0)).to(dev)
    images_t = {
        cam: torch.from_numpy(np.stack([s[2][cam] for s in samples], axis=0)).to(dev) for cam in cam_names
    }

    policy.eval()
    with torch.inference_mode():
        losses_with_z = policy.compute_loss(states_t, images_t, actions_t)
        pred_z0 = policy.predict_chunk(states_t, images_t)  # [N, K, 12]
        pred_z0_norm = (pred_z0 - policy.action_mean) / policy.action_std
        gt_norm = (actions_t - policy.action_mean) / policy.action_std
        eval_l1_norm = float((pred_z0_norm - gt_norm).abs().mean().item())
        eval_l1_rad = float((pred_z0 - actions_t).abs().mean().item())
        pred_span = float((pred_z0[:, -1] - pred_z0[:, 0]).abs().max(dim=-1).values.mean().item())
        gt_span = float((actions_t[:, -1] - actions_t[:, 0]).abs().max(dim=-1).values.mean().item())
        pred_delta = float((pred_z0[:, 0] - states_t).abs().max(dim=-1).values.mean().item())
        gt_delta = float((actions_t[:, 0] - states_t).abs().max(dim=-1).values.mean().item())
        pred_finite = bool(torch.isfinite(pred_z0).all().item())

    cam_means = {cam: float(images_t[cam].float().mean().item()) for cam in cam_names}
    cam_stds = {cam: float(images_t[cam].float().std().item()) for cam in cam_names}
    l1_with_z = float(losses_with_z["l1"].item())
    kl_val = float(losses_with_z["kl"].item())
    mu_abs = float(losses_with_z["mu_abs"].item())

    findings: list[str] = []
    if not ckpt_info["weights_finite"] or not pred_finite:
        findings.append("異常: モデル重みまたは予測出力に NaN/Inf が発生しています（AMP オーバーフロー等）。")
    if eval_l1_norm > max(l1_with_z * 2.5, l1_with_z + 0.25):
        findings.append(
            f"CVAE の z 依存（チート）の可能性大: 学習時(zあり) l1={l1_with_z:.3f} に対し "
            f"推論時(z=0) eval_l1={eval_l1_norm:.3f} と大きく乖離しています。新しい KL 修正版で再学習してください。"
        )
    if gt_span < 0.02:
        findings.append("データ側の動きが極小です（静止フレーム過多・録画内容を確認してください）。")
    elif pred_span < gt_span * 0.25:
        findings.append(
            f"モデル出力の変化量（pred_span={pred_span:.3f}）が正解（gt_span={gt_span:.3f}）より極端に小さく、"
            "平均姿勢に潰れています（学習不足・静止フレーム過多・z 依存の疑い）。"
        )
    if any(v < 1.0 for v in cam_stds.values()):
        findings.append(f"カメラ画像の一部が単色/真っ黒です: std={cam_stds}")
    if not findings:
        findings.append(
            "オフライン推論（HDF5 上）は正常です。これで Sim 上だけ動かない場合は、"
            "評価時の Sim カメラ画像・背景（倉庫有無）・初期姿勢のズレを確認してください。"
        )

    report = {
        "checkpoint": str(checkpoint_path),
        "dataset": str(hdf5_path),
        "checkpoint_info": ckpt_info,
        "num_samples": len(samples),
        "l1_with_z": l1_with_z,
        "eval_l1_z0_norm": eval_l1_norm,
        "eval_l1_z0_rad": eval_l1_rad,
        "kl": kl_val,
        "mu_abs": mu_abs,
        "pred_chunk_span_rad": pred_span,
        "gt_chunk_span_rad": gt_span,
        "pred_step0_delta_rad": pred_delta,
        "gt_step0_delta_rad": gt_delta,
        "pred_finite": pred_finite,
        "camera_mean": cam_means,
        "camera_std": cam_stds,
        "findings": findings,
    }
    print(
        f"[VerifyHDF5] samples={len(samples)} | l1(zあり)={l1_with_z:.4f} vs eval_l1(z=0)={eval_l1_norm:.4f} "
        f"({eval_l1_rad:.4f} rad) | kl={kl_val:.4f}, |mu|={mu_abs:.3f}\n"
        f"  チャンク動作量({chunk_size}steps): pred={pred_span:.4f} rad vs gt={gt_span:.4f} rad\n"
        f"  step0 指令差(|a-s|): pred={pred_delta:.4f} rad vs gt={gt_delta:.4f} rad\n"
        f"  カメラ統計 mean={ {k: round(v, 1) for k, v in cam_means.items()} }, "
        f"std={ {k: round(v, 1) for k, v in cam_stds.items()} }"
    )
    for msg in findings:
        print(f"  【診断】{msg}")

    if debug_json is not None:
        out_j = Path(debug_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[VerifyHDF5] 診断 JSON 保存完了: {out_j}")
    return report


def summarize_episode_diagnostics(
    *,
    max_cmd_delta: float,
    max_chunk_span: float,
    max_actual_move: float,
    min_img_std: float,
    max_ood_zscore: float,
    has_non_finite: bool,
) -> list[str]:
    """1 エピソードの計測値から「動かない・誤動作する」原因候補を自動診断する。"""
    notes: list[str] = []
    if has_non_finite:
        notes.append("アクション出力に NaN/Inf が発生しました（チェックポイント破損または AMP 異常）。")
    if min_img_std < 1.0:
        notes.append("カメラ映像が真っ黒/単色になっています（レンダラ設定やカメラ構成を確認してください）。")
    if max_ood_zscore > 5.0:
        notes.append(
            f"評価時の関節状態が学習データ分布から大きく外れています (max |z-score|={max_ood_zscore:.1f})。"
        )
    if max_chunk_span < 0.02 and max_cmd_delta < 0.03:
        notes.append(
            "モデル出力自体がほぼ静止しています（静止フレーム過多・CVAE z 依存・学習不足の可能性。"
            "`--verify-dataset` で HDF5 上の推論を確認してください）。"
        )
    elif max_cmd_delta >= 0.08 and max_actual_move < 0.02:
        notes.append(
            "モデルは十分な関節指令を出していますが、実ロボット関節が動いていません（物理/アクション適用・関節リミットを確認）。"
        )
    if not notes:
        notes.append("推論指令・カメラ入力・関節追従はいずれも正常に動作しています。")
    return notes


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.verify_dataset:
        if args.backend != "act":
            print("エラー: `--verify-dataset` は現在 `--backend act` 専用です。")
            return 1
        verify_act_on_hdf5(
            args.checkpoint,
            args.verify_dataset,
            device=getattr(args, "device", None) or "cuda",
            debug_json=args.debug_json,
        )
        return 0

    load_external_tasks()
    from isaaclab_tasks.utils.hydra import resolve_presets
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    import isaaclab_tutorial.tasks  # noqa: F401
    from isaaclab_tutorial.teleop import LiveCameraPreviewWindow
    from isaaclab_tutorial.teleop.act_policy import ActionChunkRunner, load_act_checkpoint
    from isaaclab_tutorial.teleop.bimanual_ik import SO101_JOINTS
    from isaaclab_tutorial.teleop.camera_preview import compose_preview_frame

    presets = [p.strip() for p in args.presets.split(",") if p.strip()]
    env_cfg = resolve_presets(load_cfg_from_registry(args.task, "env_cfg_entry_point"), presets)
    if hasattr(env_cfg, "play_mode"):
        env_cfg.play_mode()
    if getattr(args, "device", None):
        env_cfg.sim.device = args.device

    preview: LiveCameraPreviewWindow | None = None
    if not args.no_camera_preview:
        preview = LiveCameraPreviewWindow(max_fps=20.0)
        if not preview.start():
            preview = None

    try:
        with launch_simulation(env_cfg, args):
            import torch

            from isaaclab.envs import ManagerBasedRLEnv

            env = ManagerBasedRLEnv(env_cfg)
            try:
                device = env.device
                policy = None
                ckpt_diag: dict[str, Any] | None = None
                if args.backend == "act":
                    policy, meta = load_act_checkpoint(args.checkpoint, device=device)
                    ckpt_diag = inspect_act_checkpoint(policy, meta)
                    runner = ActionChunkRunner(
                        policy,
                        query_interval=args.query_interval,
                        temporal_ensemble=not args.no_temporal_ensemble,
                    )
                    print(
                        f"[Eval] ACT 読み込み完了: {args.checkpoint} "
                        f"(train_step={meta.get('step')}, chunk={policy.cfg.chunk_size}, "
                        f"query_interval={args.query_interval}, ensemble={not args.no_temporal_ensemble})"
                    )
                else:
                    runner = _LeRobotPolicyAdapter(args.checkpoint, device=str(device), task_prompt=args.task_prompt)
                    print(f"[Eval] LeRobot ポリシー読み込み完了: {args.checkpoint}")

                left_ids, _ = env.scene["robot_left"].find_joints(list(SO101_JOINTS), preserve_order=True)
                right_ids, _ = env.scene["robot_right"].find_joints(list(SO101_JOINTS), preserve_order=True)
                step_dt = float(env.step_dt)
                log_every = max(int(args.log_every), 1)

                video_writer = None
                if args.save_video:
                    import imageio.v2 as imageio

                    out_vid = Path(args.save_video)
                    out_vid.parent.mkdir(parents=True, exist_ok=True)
                    video_writer = imageio.get_writer(
                        str(out_vid),
                        format="FFMPEG",
                        mode="I",
                        fps=1.0 / step_dt,
                        codec="libx264",
                        pixelformat="yuv420p",
                        macro_block_size=1,
                        ffmpeg_params=["-crf", "20", "-movflags", "+faststart"],
                    )

                try:
                    from isaaclab_tutorial.teleop.bimanual_ik import compute_robot_grasp_center_w

                    results: list[int] = []
                    all_episode_diags: list[dict[str, Any]] = []
                    for ep_idx in range(args.episodes):
                        if not env.sim.is_running():
                            break
                        env.reset()
                        runner.reset()
                        print(f"[Eval] エピソード {ep_idx + 1}/{args.episodes} 開始 (max_steps={args.max_steps})")

                        ended_by_env_reset = False
                        pre_reset_in_box = _count_balls_in_box(env)
                        init_q: torch.Tensor | None = None
                        prev_log_q: torch.Tensor | None = None
                        max_cmd_delta = 0.0
                        max_chunk_span = 0.0
                        max_actual_move = 0.0
                        min_img_std = float("inf")
                        max_ood_zscore = 0.0
                        has_non_finite = False
                        step_logs: list[dict[str, Any]] = []

                        for step in range(args.max_steps):
                            if not env.sim.is_running():
                                break
                            t0 = time.monotonic()

                            left_q = env.scene["robot_left"].data.joint_pos.torch[0, left_ids]
                            right_q = env.scene["robot_right"].data.joint_pos.torch[0, right_ids]
                            state_t = torch.cat([left_q, right_q], dim=0).unsqueeze(0).to(dtype=torch.float32)
                            if init_q is None:
                                init_q = state_t[0].detach().clone()
                                prev_log_q = init_q.clone()
                            images_np = _read_camera_images(env)

                            if preview is not None and preview.should_capture():
                                preview.update(images_np)

                            if video_writer is not None and ep_idx == 0:
                                frame = compose_preview_frame(images_np)
                                if frame is not None:
                                    video_writer.append_data(frame)

                            if args.backend == "act":
                                images_t = {
                                    cam: torch.from_numpy(arr).to(device).unsqueeze(0) for cam, arr in images_np.items()
                                }
                                action = runner.select_action(state_t, images_t)
                            else:
                                action = runner.select_action(state_t, images_np)

                            # 診断メトリクス収集
                            action_finite = bool(torch.isfinite(action).all().item())
                            if not action_finite:
                                has_non_finite = True
                            cmd_diff = (action[0] - state_t[0]).abs()
                            cmd_delta = float(cmd_diff.max().item()) if action_finite else float("nan")
                            left_cmd_d = float(cmd_diff[:6].max().item()) if action_finite else float("nan")
                            right_cmd_d = float(cmd_diff[6:].max().item()) if action_finite else float("nan")
                            if action_finite:
                                max_cmd_delta = max(max_cmd_delta, cmd_delta)

                            chunk_span = 0.0
                            if args.backend == "act":
                                latest_chunk = (
                                    runner._history[-1][1]
                                    if runner.temporal_ensemble and runner._history
                                    else runner._cached_chunk
                                )
                                if latest_chunk is not None and len(latest_chunk) >= 2:
                                    chunk_span = float((latest_chunk[-1] - latest_chunk[0]).abs().max().item())
                                    max_chunk_span = max(max_chunk_span, chunk_span)

                            ood_z = 0.0
                            if policy is not None:
                                ood_z = float(((state_t[0] - policy.state_mean) / policy.state_std).abs().max().item())
                                max_ood_zscore = max(max_ood_zscore, ood_z)

                            actual_from_init = float((state_t[0] - init_q).abs().max().item())
                            max_actual_move = max(max_actual_move, actual_from_init)

                            # ManagerBasedRLEnv.step() は終了時に自動でリセットするため、直前の投入数を保持する
                            pre_reset_in_box = _count_balls_in_box(env)

                            if step == 0 or (step + 1) % log_every == 0:
                                img_stds = {cam: float(arr.astype(np.float32).std()) for cam, arr in images_np.items()}
                                img_means = {cam: float(arr.astype(np.float32).mean()) for cam, arr in images_np.items()}
                                if img_stds:
                                    min_img_std = min(min_img_std, min(img_stds.values()))
                                move_window = float((state_t[0] - prev_log_q).abs().max().item())
                                move_l = float((state_t[0, :6] - prev_log_q[:6]).abs().max().item())
                                move_r = float((state_t[0, 6:] - prev_log_q[6:]).abs().max().item())
                                prev_log_q = state_t[0].detach().clone()

                                origins = env.scene.env_origins[0]
                                ee_l = (compute_robot_grasp_center_w(env, "robot_left")[0] - origins).detach().cpu().tolist()
                                ee_r = (compute_robot_grasp_center_w(env, "robot_right")[0] - origins).detach().cpu().tolist()
                                cam_str = " ".join(f"{c[:3]}={img_means[c]:.0f}/{img_stds[c]:.0f}" for c in sorted(img_stds))
                                print(
                                    f"[EvalDiag] ep={ep_idx + 1} step={step:4d} "
                                    f"| cmdΔ(L/R)={left_cmd_d:.3f}/{right_cmd_d:.3f} rad "
                                    f"| chunkΔ={chunk_span:.3f} "
                                    f"| moveΔ(L/R)={move_l:.3f}/{move_r:.3f} (累計={actual_from_init:.3f}) "
                                    f"| ood={ood_z:.1f} | cam(m/s):{cam_str} "
                                    f"| EE_L=({ee_l[0]:.2f},{ee_l[1]:.2f},{ee_l[2]:.2f}) "
                                    f"EE_R=({ee_r[0]:.2f},{ee_r[1]:.2f},{ee_r[2]:.2f}) "
                                    f"| box={pre_reset_in_box}/4"
                                )
                                step_logs.append(
                                    {
                                        "step": step,
                                        "left_cmd_delta": left_cmd_d,
                                        "right_cmd_delta": right_cmd_d,
                                        "chunk_span": chunk_span,
                                        "move_window": move_window,
                                        "move_from_init": actual_from_init,
                                        "ood_zscore": ood_z,
                                        "cam_mean": img_means,
                                        "cam_std": img_stds,
                                        "balls_in_box": pre_reset_in_box,
                                    }
                                )

                            with torch.inference_mode():
                                _, _, terminated, truncated, _ = env.step(action)

                            if bool(terminated[0].item()) or bool(truncated[0].item()):
                                ended_by_env_reset = True
                                break

                            if not args.no_realtime_pacing:
                                sleep_s = step_dt - (time.monotonic() - t0)
                                if sleep_s > 0.0:
                                    time.sleep(sleep_s)

                        in_box = pre_reset_in_box if ended_by_env_reset else _count_balls_in_box(env)
                        results.append(in_box)
                        effective_min_img_std = 0.0 if min_img_std == float("inf") else min_img_std
                        findings = summarize_episode_diagnostics(
                            max_cmd_delta=max_cmd_delta,
                            max_chunk_span=max_chunk_span,
                            max_actual_move=max_actual_move,
                            min_img_std=effective_min_img_std,
                            max_ood_zscore=max_ood_zscore,
                            has_non_finite=has_non_finite,
                        )
                        print(
                            f"[Eval] エピソード {ep_idx + 1} 完了: 箱に入ったボール = {in_box}/4 個 "
                            f"(max_cmdΔ={max_cmd_delta:.3f}, max_chunkΔ={max_chunk_span:.3f}, "
                            f"max_move={max_actual_move:.3f} rad, max_ood={max_ood_zscore:.1f})"
                        )
                        for msg in findings:
                            print(f"  【自動診断】{msg}")
                        all_episode_diags.append(
                            {
                                "episode": ep_idx,
                                "balls_in_box": in_box,
                                "max_cmd_delta": max_cmd_delta,
                                "max_chunk_span": max_chunk_span,
                                "max_actual_move": max_actual_move,
                                "min_img_std": effective_min_img_std,
                                "max_ood_zscore": max_ood_zscore,
                                "has_non_finite": has_non_finite,
                                "findings": findings,
                                "step_logs": step_logs,
                            }
                        )

                    if results:
                        avg = sum(results) / len(results)
                        print(f"[Eval] 評価終了: 平均ボール投入数 = {avg:.2f}/4 個 ({results})")
                    if args.debug_json:
                        out_j = Path(args.debug_json)
                        out_j.parent.mkdir(parents=True, exist_ok=True)
                        payload = {
                            "checkpoint": args.checkpoint,
                            "backend": args.backend,
                            "checkpoint_info": ckpt_diag,
                            "episodes": all_episode_diags,
                        }
                        out_j.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                        print(f"[Eval] 診断 JSON 保存完了: {out_j}")
                finally:
                    if video_writer is not None:
                        video_writer.close()
                        print(f"[Eval] ロールアウト動画保存完了: {args.save_video}")
            finally:
                env.close()
    finally:
        if preview is not None:
            preview.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
