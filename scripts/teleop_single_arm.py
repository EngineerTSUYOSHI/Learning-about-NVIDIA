"""EC2 側 単腕 SO-ARM101 実機リーダー連動テレオペ＆デモ録画サーバー（60 Hz・2カメラ）。

ローカル PC で ``scripts/so101_leader_client.py`` を起動し、SSH ポートフォワード（8765）越しに
実機 SO-ARM101 の 6 関節角度を受信して Sim 上の SO-101 をリアルタイム同期・HDF5 録画します。

実行例（EC2・DCV 上）:
  uv run python scripts/teleop_single_arm.py \
    --output demos/single_arm_leader.hdf5 \
    --visualizer newton \
    presets=newton_mjwarp,newton_renderer
"""

from __future__ import annotations

import argparse
import datetime
import sys
import time
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.cli import load_external_tasks


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="単腕 SO-ARM101 実機リーダー連動テレオペ＆デモ録画サーバー")
    parser.add_argument(
        "--task",
        type=str,
        default="IsaacTutorial-SingleArm-SO101-Teleop",
        help="タスク名（--no-cameras 時は自動で NoCam 版へ切替）",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="TCP 待ち受けホスト")
    parser.add_argument("--port", type=int, default=8765, help="TCP 待ち受けポート（既定 8765）")
    parser.add_argument("--output", type=str, default=None, help="録画 HDF5 出力パス")
    parser.add_argument("--task-prompt", type=str, default="Pick up the ball and place it into the box.")
    parser.add_argument("--smooth", type=float, default=0.35, help="リーダー角度の EMA 平滑化係数 (0=そのまま, 0.35=軽平滑)")
    parser.add_argument("--no-record", action="store_true", help="HDF5 録画を行わずライブ連動テストのみ行う")
    parser.add_argument("--no-cameras", action="store_true", help="カメラ無しの軽量モードで起動する")
    parser.add_argument("--presets", type=str, default="newton_mjwarp,newton_renderer", help="カンマ区切りプリセット")
    add_launcher_args(parser)
    args, unknown = parser.parse_known_args(argv)
    for token in unknown:
        if token.startswith("presets="):
            args.presets = token.removeprefix("presets=")
        else:
            parser.error(f"不明な引数です: {token}")
    return args


class _SingleArmRecorder:
    """単腕 6 軸（state/action）＋ 2 カメラ（overhead_rgb / wrist_rgb）を HDF5 へ保存する軽量レコーダ。"""

    def __init__(self, output_path: str | Path, task_prompt: str, record_cameras: bool = True) -> None:
        self.output_path = Path(output_path)
        self.task_prompt = task_prompt
        self.record_cameras = record_cameras
        self.saved_episodes = 0
        self._buf_state: list = []
        self._buf_action: list = []
        self._buf_overhead: list = []
        self._buf_wrist: list = []

    @property
    def num_steps(self) -> int:
        return len(self._buf_state)

    def clear(self) -> None:
        self._buf_state.clear()
        self._buf_action.clear()
        self._buf_overhead.clear()
        self._buf_wrist.clear()

    def record_step(self, state_6: list[float], action_6: list[float], overhead_rgb=None, wrist_rgb=None) -> None:
        self._buf_state.append(state_6)
        self._buf_action.append(action_6)
        if self.record_cameras and overhead_rgb is not None:
            self._buf_overhead.append(overhead_rgb)
        if self.record_cameras and wrist_rgb is not None:
            self._buf_wrist.append(wrist_rgb)

    def save_episode(self, min_steps: int = 30) -> bool:
        if len(self._buf_state) < min_steps:
            self.clear()
            return False
        import h5py
        import numpy as np

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(self.output_path, "a") as h5f:
            grp = h5f.require_group("data")
            grp.attrs["robot"] = "so101_single_arm"
            grp.attrs["control_hz"] = 60.0
            grp.attrs["record_cameras"] = self.record_cameras
            grp.attrs["default_task"] = self.task_prompt

            existing_ids = [
                int(k.removeprefix("demo_"))
                for k in grp.keys()
                if k.startswith("demo_") and k.removeprefix("demo_").isdigit()
            ]
            next_idx = (max(existing_ids) + 1) if existing_ids else 0
            ep = grp.create_group(f"demo_{next_idx}")
            ep.attrs["task"] = self.task_prompt
            ep.attrs["num_steps"] = len(self._buf_state)
            ep.create_dataset("states", data=np.asarray(self._buf_state, dtype=np.float32))
            ep.create_dataset("actions", data=np.asarray(self._buf_action, dtype=np.float32))
            if self._buf_overhead:
                ep.create_dataset("overhead_rgb", data=np.asarray(self._buf_overhead, dtype=np.uint8), compression="gzip")
            if self._buf_wrist:
                ep.create_dataset("wrist_rgb", data=np.asarray(self._buf_wrist, dtype=np.uint8), compression="gzip")
        self.saved_episodes += 1
        self.clear()
        return True


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    task_name = "IsaacTutorial-SingleArm-SO101-Teleop-NoCam" if args.no_cameras else args.task
    presets = [p.strip() for p in args.presets.split(",") if p.strip()]
    if args.no_cameras:
        presets = [p for p in presets if p != "newton_renderer"]

    if args.output is None:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = f"demos/single_arm_leader_{stamp}.hdf5"

    load_external_tasks()
    from isaaclab_tasks.utils.hydra import resolve_presets
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    import isaaclab_tutorial.tasks  # noqa: F401
    from isaaclab_tutorial.teleop.protocol import TeleopStateReceiver

    env_cfg = resolve_presets(load_cfg_from_registry(task_name, "env_cfg_entry_point"), presets)
    if getattr(args, "device", None):
        env_cfg.sim.device = args.device

    receiver = TeleopStateReceiver(host=args.host, port=args.port)
    receiver.start()
    recorder = None if args.no_record else _SingleArmRecorder(args.output, args.task_prompt, record_cameras=not args.no_cameras)

    try:
        with launch_simulation(env_cfg, args):
            import torch

            from isaaclab.envs import ManagerBasedRLEnv
            from isaaclab_tutorial.tasks.place_vial.config.so101.env_cfg import JOINTS

            env = ManagerBasedRLEnv(env_cfg)
            try:
                env.reset()
                robot = env.scene["robot"]
                joint_ids, _ = robot.find_joints(JOINTS, preserve_order=True)
                soft_limits = robot.data.soft_joint_pos_limits.torch[0, joint_ids]  # (6, 2)
                low_lim, high_lim = soft_limits[:, 0], soft_limits[:, 1]

                target_q = robot.data.joint_pos.torch[0, joint_ids].clone()
                paused = False
                motion_started = False
                initial_leader_q: torch.Tensor | None = None
                alpha = max(0.0, min(0.95, float(args.smooth)))

                print(f"[SingleArmTeleop] 起動完了 (制御=60.0 Hz, タスク={task_name}, TCP={args.host}:{args.port})")
                print("  Enter/s=保存＆リセット | r=破棄＆リセット | p=一時停止 | h=ホーム復帰")

                step_dt = float(env.step_dt)
                while env.sim.is_running():
                    t_start = time.monotonic()
                    state, events = receiver.get_state_and_events()

                    if events.get("pause"):
                        paused = not paused
                        print(f"\n[SingleArmTeleop] {'一時停止' if paused else '再開'}")

                    if events.get("save"):
                        if recorder is not None:
                            saved = recorder.save_episode()
                            print(f"\n[SingleArmTeleop] エピソード{'保存完了' if saved else '破棄(短すぎ)'} (保存済={recorder.saved_episodes})")
                        env.reset()
                        target_q = robot.data.joint_pos.torch[0, joint_ids].clone()
                        motion_started = False
                        initial_leader_q = None
                        continue

                    if events.get("discard"):
                        if recorder is not None:
                            recorder.clear()
                        print("\n[SingleArmTeleop] エピソード破棄＆リセット")
                        env.reset()
                        target_q = robot.data.joint_pos.torch[0, joint_ids].clone()
                        motion_started = False
                        initial_leader_q = None
                        continue

                    if events.get("home"):
                        env.reset()
                        target_q = robot.data.joint_pos.torch[0, joint_ids].clone()
                        motion_started = False
                        initial_leader_q = None
                        continue

                    if not paused and state.abs_joint_pos is not None:
                        leader_q = torch.tensor(state.abs_joint_pos, dtype=torch.float32, device=env.device)
                        leader_q = torch.clamp(leader_q, min=low_lim, max=high_lim)
                        if initial_leader_q is None:
                            initial_leader_q = leader_q.clone()
                        elif not motion_started and float((leader_q - initial_leader_q).abs().amax().item()) > 0.03:
                            motion_started = True
                        target_q = alpha * target_q + (1.0 - alpha) * leader_q

                    action = target_q.unsqueeze(0)
                    _, _, terminated, truncated, _ = env.step(action)

                    if recorder is not None and receiver.is_connected and not paused and motion_started:
                        cur_q = robot.data.joint_pos.torch[0, joint_ids].detach().cpu().tolist()
                        act_q = target_q.detach().cpu().tolist()
                        ov_rgb = wr_rgb = None
                        if not args.no_cameras:
                            if "overhead_camera" in env.scene.sensors:
                                ov_rgb = env.scene.sensors["overhead_camera"].data.output["rgb"].torch[0].detach().cpu().numpy()
                            if "wrist_camera" in env.scene.sensors:
                                wr_rgb = env.scene.sensors["wrist_camera"].data.output["rgb"].torch[0].detach().cpu().numpy()
                        recorder.record_step(cur_q, act_q, ov_rgb, wr_rgb)

                    if bool(terminated[0].item() or truncated[0].item()):
                        if recorder is not None:
                            recorder.clear()
                        motion_started = False
                        initial_leader_q = None

                    rec_steps = recorder.num_steps if recorder is not None else 0
                    saved_n = recorder.saved_episodes if recorder is not None else 0
                    conn = "接続中" if receiver.is_connected else "未接続"
                    sys.stdout.write(f"\r[SingleArmTeleop] Leader={conn} | 録画中={rec_steps} steps (保存済={saved_n})   ")
                    sys.stdout.flush()

                    elapsed = time.monotonic() - t_start
                    if elapsed < step_dt:
                        time.sleep(step_dt - elapsed)
            finally:
                env.close()
    finally:
        receiver.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
