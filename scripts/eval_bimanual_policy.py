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
import time
from pathlib import Path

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


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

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
                if args.backend == "act":
                    policy, meta = load_act_checkpoint(args.checkpoint, device=device)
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
                    results: list[int] = []
                    for ep_idx in range(args.episodes):
                        if not env.sim.is_running():
                            break
                        env.reset()
                        runner.reset()
                        print(f"[Eval] エピソード {ep_idx + 1}/{args.episodes} 開始 (max_steps={args.max_steps})")

                        ended_by_env_reset = False
                        pre_reset_in_box = _count_balls_in_box(env)
                        for step in range(args.max_steps):
                            if not env.sim.is_running():
                                break
                            t0 = time.monotonic()

                            left_q = env.scene["robot_left"].data.joint_pos.torch[0, left_ids]
                            right_q = env.scene["robot_right"].data.joint_pos.torch[0, right_ids]
                            state_t = torch.cat([left_q, right_q], dim=0).unsqueeze(0).to(dtype=torch.float32)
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

                            # ManagerBasedRLEnv.step() は終了時に自動でリセットするため、直前の投入数を保持する
                            pre_reset_in_box = _count_balls_in_box(env)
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
                        print(f"[Eval] エピソード {ep_idx + 1} 完了: 箱に入ったボール = {in_box}/4 個")

                    if results:
                        avg = sum(results) / len(results)
                        print(f"[Eval] 評価終了: 平均ボール投入数 = {avg:.2f}/4 個 ({results})")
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
