"""EC2 側で双腕 SO-ARM101 を 60 Hz でテレオペ＆HDF5 録画するメインスクリプト。

【起動手順】
1. EC2 でこのスクリプトを起動（既定: 6軸ダイレクト操作 ``--control-mode joint``）:
   uv run python scripts/teleop_bimanual.py --output demos/bimanual_pack.hdf5 presets=newton_mjwarp,newton_renderer

   ※カメラ録画なしで操作感だけ先に試す場合:
   uv run python scripts/teleop_bimanual.py --no-cameras --no-record presets=newton_mjwarp,newton_renderer

2. ローカル PC で SSH ポートフォワーディング（別ターミナル）:
   ssh -L 8765:127.0.0.1:8765 <あなたのEC2ホスト>

3. ローカル PC で PS5 / キーボードクライアントを起動:
   python scripts/ps5_teleop_client.py --host 127.0.0.1 --port 8765
"""

from __future__ import annotations

import argparse
import datetime
import math
import time
from pathlib import Path

import numpy as np

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.cli import load_external_tasks


def _default_output_path() -> str:
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"demos/bimanual_pack_{stamp}.hdf5"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="双腕 SO-ARM101 PS5/キーボード テレオペ＆HDF5 デモ録画スクリプト (60 Hz)")
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        help="タスクID（未指定時はカメラ有無に応じて自動選択）",
    )
    parser.add_argument(
        "--control-mode",
        choices=("joint", "ik"),
        default="joint",
        help="操作モード（既定: joint = 6軸ダイレクト両腕操作 / ik = 手先 XYZ 逆運動学）",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="クライアント待ち受けホスト")
    parser.add_argument("--port", type=int, default=8765, help="クライアント待ち受け TCP ポート")
    parser.add_argument("--output", type=str, default=_default_output_path(), help="保存先 HDF5 パス")
    parser.add_argument(
        "--task-prompt",
        type=str,
        default="Pick up the blue balls and place them into the box",
        help="VLA 学習用に HDF5 へ記録するタスク言語指示テキスト",
    )
    parser.add_argument(
        "--min-save-steps",
        type=int,
        default=30,
        help="誤保存（ボタン二度押し等）を防ぐ最小ステップ数（既定: 30 = 0.5秒）",
    )
    parser.add_argument(
        "--record-idle",
        action="store_true",
        help="操作開始前の静止待機フレームも録画に含める（既定では最初の操作入力から録画開始）",
    )
    parser.add_argument("--no-cameras", action="store_true", help="3カメラ（俯瞰・左右手首）を無効化して軽量動作する")
    parser.add_argument("--no-camera-preview", action="store_true", help="3カメラ同時ライブモニターウィンドウを表示しない")
    parser.add_argument("--no-record", action="store_true", help="HDF5 へ録画せずテレオペ操作のみ行う")
    parser.add_argument("--no-realtime-pacing", action="store_true", help="60 Hz の実時間スリープ制御を無効化する")
    parser.add_argument("--presets", default="newton_mjwarp,newton_renderer", help="カンマ区切りのプリセット")
    add_launcher_args(parser)
    args, unknown = parser.parse_known_args(argv)
    for token in unknown:
        if token.startswith("presets="):
            args.presets = token.removeprefix("presets=")
        else:
            parser.error(f"不明な引数です（カンマの前後にスペースを入れないでください）: {token}")
    return args


def _has_teleop_activity(state, deadzone: float = 0.10) -> bool:
    """PS5 コントローラまたはキーボードに実質的な操作入力があるかを判定する（先頭の静止フレーム録画防止用）。"""
    if state.left_joint_cmd is not None and any(abs(v) > 1.0e-4 for v in state.left_joint_cmd):
        return True
    if state.right_joint_cmd is not None and any(abs(v) > 1.0e-4 for v in state.right_joint_cmd):
        return True
    return (
        abs(state.lx) > deadzone
        or abs(state.ly) > deadzone
        or abs(state.rx) > deadzone
        or abs(state.ry) > deadzone
        or state.l2 > 0.05
        or state.r2 > 0.05
        or state.l1
        or state.r1
        or state.dpad_x != 0
        or state.dpad_y != 0
        or state.tri_cross != 0
        or state.sq_cir != 0
    )


def _read_camera_images(env) -> dict[str, np.ndarray]:
    """3 カメラ（俯瞰・左右手首）の現在 RGB フレームを uint8 numpy 辞書で取得する。"""
    images: dict[str, np.ndarray] = {}
    cam_map = (
        ("overhead", "overhead_camera"),
        ("left_wrist", "left_wrist_camera"),
        ("right_wrist", "right_wrist_camera"),
    )
    for key, sensor_name in cam_map:
        if sensor_name in env.scene.sensors:
            rgb = env.scene.sensors[sensor_name].data.output["rgb"].torch[0, ..., :3].detach().cpu().numpy()
            if rgb.dtype != np.uint8:
                rgb = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)
            images[key] = rgb
    return images


def _collect_step_observations(env, left_joint_ids: list[int], right_joint_ids: list[int], record_cameras: bool):
    """現在ステップの数値状態と3カメラ RGB 画像を numpy 配列で抽出する。"""
    from isaaclab_tutorial.tasks.place_vial.config.so101.bimanual_env_cfg import BIMANUAL_BALL_NAMES
    from isaaclab_tutorial.teleop.bimanual_ik import compute_robot_grasp_center_w

    origins = env.scene.env_origins[0]
    robot_left = env.scene["robot_left"]
    robot_right = env.scene["robot_right"]

    left_q = robot_left.data.joint_pos.torch[0, left_joint_ids].detach().cpu().numpy()
    left_dq = robot_left.data.joint_vel.torch[0, left_joint_ids].detach().cpu().numpy()
    right_q = robot_right.data.joint_pos.torch[0, right_joint_ids].detach().cpu().numpy()
    right_dq = robot_right.data.joint_vel.torch[0, right_joint_ids].detach().cpu().numpy()

    left_ee = (compute_robot_grasp_center_w(env, "robot_left")[0] - origins).detach().cpu().numpy()
    right_ee = (compute_robot_grasp_center_w(env, "robot_right")[0] - origins).detach().cpu().numpy()

    box_pose = env.scene["box"].data.root_pose_w.torch[0].clone()
    box_pose[:3] -= origins
    box_pose_np = box_pose.detach().cpu().numpy()

    balls_list = []
    for name in BIMANUAL_BALL_NAMES:
        pose = env.scene[name].data.root_pose_w.torch[0].clone()
        pose[:3] -= origins
        balls_list.append(pose.detach().cpu().numpy())
    balls_pose_np = np.stack(balls_list, axis=0)

    images: dict[str, np.ndarray] | None = _read_camera_images(env) if record_cameras else None

    return {
        "left_joint_pos": left_q,
        "left_joint_vel": left_dq,
        "right_joint_pos": right_q,
        "right_joint_vel": right_dq,
        "left_ee_pos": left_ee,
        "right_ee_pos": right_ee,
        "box_pose": box_pose_np,
        "balls_pose": balls_pose_np,
        "images": images,
    }


def _format_arm_status(controller) -> str:
    if controller.cfg.control_mode == "joint":
        lq = ",".join(f"{math.degrees(v):+.0f}" for v in controller.left_q)
        rq = ",".join(f"{math.degrees(v):+.0f}" for v in controller.right_q)
        return f"L_deg=[{lq}] R_deg=[{rq}]"
    return (
        f"L=({controller.left.x:.2f},{controller.left.y:.2f},{controller.left.z:.2f}) "
        f"R=({controller.right.x:.2f},{controller.right.y:.2f},{controller.right.z:.2f})"
    )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    task_id = args.task or (
        "IsaacTutorial-Bimanual-Pack-SO101-Teleop-NoCam"
        if args.no_cameras
        else "IsaacTutorial-Bimanual-Pack-SO101-Teleop"
    )

    load_external_tasks()
    from isaaclab_tasks.utils.hydra import resolve_presets
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    import isaaclab_tutorial.tasks  # noqa: F401
    from isaaclab_tutorial.teleop import (
        BimanualDemoRecorder,
        BimanualTeleopController,
        LiveCameraPreviewWindow,
        TeleopConfig,
        TeleopStateReceiver,
    )
    from isaaclab_tutorial.teleop.bimanual_ik import SO101_JOINTS

    presets = [p.strip() for p in args.presets.split(",") if p.strip()]
    env_cfg = resolve_presets(load_cfg_from_registry(task_id, "env_cfg_entry_point"), presets)
    if hasattr(env_cfg, "play_mode"):
        env_cfg.play_mode()
    if getattr(args, "device", None):
        env_cfg.sim.device = args.device

    receiver = TeleopStateReceiver(host=args.host, port=args.port)
    receiver.start()
    print(f"[Teleop] クライアント入力待ち受け開始: {args.host}:{receiver.bound_port}")

    record_enabled = not args.no_record
    record_cameras = not args.no_cameras
    recorder = (
        BimanualDemoRecorder(
            output_path=Path(args.output),
            control_hz=60,
            record_cameras=record_cameras,
            default_task=args.task_prompt,
            min_steps=args.min_save_steps,
        )
        if record_enabled
        else None
    )
    if recorder is not None:
        print(
            f"[Teleop] HDF5 保存先: {recorder.output_path} "
            f"(カメラ録画={'ON' if record_cameras else 'OFF'}, task='{args.task_prompt}')"
        )

    preview: LiveCameraPreviewWindow | None = None
    if record_cameras and not args.no_camera_preview:
        preview = LiveCameraPreviewWindow(max_fps=20.0)
        if preview.start():
            print("[Teleop] 3カメラ同時ライブモニター起動 (LEFT WRIST | OVERHEAD | RIGHT WRIST)")
        else:
            preview = None

    try:
        with launch_simulation(env_cfg, args):
            import torch

            from isaaclab.envs import ManagerBasedRLEnv

            env = ManagerBasedRLEnv(env_cfg)
            controller = BimanualTeleopController(TeleopConfig(control_mode=args.control_mode))
            try:
                env.reset()
                if args.control_mode == "ik":
                    controller.calibrate_fk_table(env)
                else:
                    controller.calibrate_joint_limits(env)
                controller.sync_targets_from_env(env)

                left_ids, _ = env.scene["robot_left"].find_joints(list(SO101_JOINTS), preserve_order=True)
                right_ids, _ = env.scene["robot_right"].find_joints(list(SO101_JOINTS), preserve_order=True)
                step_dt = float(env.step_dt)
                print(
                    f"[Teleop] 起動完了 (制御={1.0 / step_dt:.1f} Hz, mode={args.control_mode}, タスク={task_id})\n"
                    "  Options/Enter=成功保存＆リセット | Create/BS=破棄＆リセット | Touchpad/Tab=ホーム復帰 | PS/Space=一時停止"
                )

                last_status_t = time.monotonic()
                recording_started = bool(args.record_idle)
                while env.sim.is_running():
                    loop_t0 = time.monotonic()

                    # 1. ボタンイベント処理
                    for ev in receiver.pop_events():
                        if ev == "pause":
                            controller.paused = not controller.paused
                            print(f"\n[Teleop] {'一時停止' if controller.paused else '再開'}")
                        elif ev == "home":
                            controller.reset_targets_to_home()
                            print("\n[Teleop] 両腕をホーム姿勢へ復帰")
                        elif ev == "save":
                            if recorder is not None:
                                demo_name = recorder.save_episode(success=True, task=args.task_prompt)
                                if demo_name is None:
                                    print(
                                        f"\n[Teleop] ステップ不足のため保存をスキップしました "
                                        f"({recorder.current_steps} < {recorder.min_steps} steps)"
                                    )
                                    continue
                                print(
                                    f"\n[Teleop] エピソード保存完了: {demo_name} "
                                    f"(累計 {recorder.saved_episodes} 本) → 環境リセット"
                                )
                            env.reset()
                            controller.sync_targets_from_env(env)
                            recording_started = bool(args.record_idle)
                        elif ev == "discard":
                            if recorder is not None:
                                dropped = recorder.current_steps
                                recorder.reset_buffer()
                                print(f"\n[Teleop] エピソード破棄 ({dropped} steps) → 環境リセット")
                            env.reset()
                            controller.sync_targets_from_env(env)
                            recording_started = bool(args.record_idle)

                    # 2. 入力から目標更新 → 12 次元絶対目標関節角アクション算出
                    state = receiver.get_state()
                    if (
                        not recording_started
                        and receiver.is_connected
                        and not controller.paused
                        and _has_teleop_activity(state, deadzone=controller.cfg.deadzone)
                    ):
                        recording_started = True

                    controller.update_from_dualsense(state, dt=step_dt)
                    with torch.inference_mode():
                        action = controller.compute_action(env)

                        # 3. 録画用観測の取得（最初の操作入力から録画を開始し、先頭の無操作静止フレームを除外）
                        should_record_step = (
                            recorder is not None
                            and receiver.is_connected
                            and not controller.paused
                            and recording_started
                        )
                        obs_snapshot = (
                            _collect_step_observations(env, list(left_ids), list(right_ids), record_cameras)
                            if should_record_step
                            else None
                        )

                        # 3カメラ同時ライブモニターへ最新フレームを送信（録画中以外でも常時表示）
                        if preview is not None and preview.should_capture():
                            preview_imgs = (
                                obs_snapshot["images"]
                                if (obs_snapshot is not None and obs_snapshot["images"])
                                else _read_camera_images(env)
                            )
                            preview.update(preview_imgs)

                        _, _, terminated, truncated, _ = env.step(action)

                    if recorder is not None and obs_snapshot is not None:
                        recorder.record_step(
                            **obs_snapshot,
                            action=action[0].detach().cpu().numpy(),
                        )

                    # タイムアウト到達時は自動リセット（録画バッファは破棄して誤保存を防止）
                    if bool(terminated[0].item()) or bool(truncated[0].item()):
                        if recorder is not None and recorder.current_steps > 0:
                            print(f"\n[Teleop] タイムアウトによりリセット（未保存 {recorder.current_steps} steps を破棄）")
                            recorder.reset_buffer()
                        env.reset()
                        controller.sync_targets_from_env(env)
                        recording_started = bool(args.record_idle)

                    # 1秒ごとにステータス表示
                    now = time.monotonic()
                    if now - last_status_t >= 1.0:
                        conn_str = f"接続中(rx={receiver.rx_count})" if receiver.is_connected else "未接続"
                        pause_str = " [一時停止]" if controller.paused else ""
                        if recorder is not None:
                            rec_state = (
                                f"録画中={recorder.current_steps} steps"
                                if recording_started
                                else "待機中(操作で録画開始)"
                            )
                            rec_str = f" | {rec_state} (保存済={recorder.saved_episodes})"
                        else:
                            rec_str = ""
                        print(
                            f"\r[Teleop] 入力={conn_str}{pause_str}{rec_str} | {_format_arm_status(controller)}   ",
                            end="",
                            flush=True,
                        )
                        last_status_t = now

                    # 60 Hz 実時間ペーシング
                    if not args.no_realtime_pacing:
                        sleep_s = step_dt - (time.monotonic() - loop_t0)
                        if sleep_s > 0.0:
                            time.sleep(sleep_s)
            finally:
                print()
                env.close()
    finally:
        if preview is not None:
            preview.close()
        receiver.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
