"""録画済み HDF5 デモのアクションを双腕 SO-ARM101 環境で再生・再現性検証するスクリプト。

【使い方（EC2）】
  uv run python scripts/replay_bimanual.py --dataset demos/bimanual_pack.hdf5 --episode 0 presets=newton_mjwarp,newton_renderer
"""

from __future__ import annotations

import argparse
import time

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.cli import load_external_tasks


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="双腕 SO-ARM101 HDF5 デモのリプレイ検証スクリプト")
    parser.add_argument("--dataset", type=str, required=True, help="再生する HDF5 ファイルのパス")
    parser.add_argument("--episode", type=int, default=0, help="再生するエピソード番号（demo_<N>）")
    parser.add_argument(
        "--task",
        type=str,
        default="IsaacTutorial-Bimanual-Pack-SO101-Teleop-NoCam",
        help="タスクID（デフォルトは軽量再生用の NoCam）",
    )
    parser.add_argument("--no-realtime-pacing", action="store_true", help="実時間スリープ制御を無効化する")
    parser.add_argument("--presets", default="newton_mjwarp,newton_renderer", help="カンマ区切りのプリセット")
    add_launcher_args(parser)
    args, unknown = parser.parse_known_args(argv)
    for token in unknown:
        if token.startswith("presets="):
            args.presets = token.removeprefix("presets=")
        else:
            parser.error(f"不明な引数です（カンマの前後にスペースを入れないでください）: {token}")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    load_external_tasks()
    from isaaclab_tasks.utils.hydra import resolve_presets
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    import isaaclab_tutorial.tasks  # noqa: F401
    from isaaclab_tutorial.tasks.place_vial.config.so101.bimanual_env_cfg import BIMANUAL_BALL_NAMES
    from isaaclab_tutorial.teleop.bimanual_ik import SO101_JOINTS
    from isaaclab_tutorial.teleop.recorder import load_episode

    ep = load_episode(args.dataset, args.episode)
    actions_np = ep["actions"]
    print(
        f"[Replay] 読み込み完了: {ep['demo_name']} "
        f"(steps={len(actions_np)}, hz={ep['attrs'].get('control_hz', 60)}, cameras={ep['camera_names']})"
    )

    presets = [p.strip() for p in args.presets.split(",") if p.strip()]
    env_cfg = resolve_presets(load_cfg_from_registry(args.task, "env_cfg_entry_point"), presets)
    if hasattr(env_cfg, "play_mode"):
        env_cfg.play_mode()
    if getattr(args, "device", None):
        env_cfg.sim.device = args.device

    with launch_simulation(env_cfg, args):
        import torch

        from isaaclab.envs import ManagerBasedRLEnv

        env = ManagerBasedRLEnv(env_cfg)
        try:
            env.reset()
            device = env.device
            origins = env.scene.env_origins[0]
            env_ids = torch.zeros(1, dtype=torch.long, device=device)

            # 録画開始時 (t=0) の箱・ボール位置と両腕関節角を復元
            zero_vel = torch.zeros((1, 6), dtype=torch.float32, device=device)
            box_p0 = torch.tensor(ep["box_pose"][0], dtype=torch.float32, device=device).unsqueeze(0)
            box_p0[:, :3] += origins
            env.scene["box"].write_root_pose_to_sim_index(root_pose=box_p0, env_ids=env_ids)
            env.scene["box"].write_root_velocity_to_sim_index(root_velocity=zero_vel, env_ids=env_ids)

            for idx, name in enumerate(BIMANUAL_BALL_NAMES):
                b_p0 = torch.tensor(ep["balls_pose"][0, idx], dtype=torch.float32, device=device).unsqueeze(0)
                b_p0[:, :3] += origins
                env.scene[name].write_root_pose_to_sim_index(root_pose=b_p0, env_ids=env_ids)
                env.scene[name].write_root_velocity_to_sim_index(root_velocity=zero_vel, env_ids=env_ids)

            for robot_name, q_key in (("robot_left", "left_joint_pos"), ("robot_right", "right_joint_pos")):
                robot = env.scene[robot_name]
                ids, _ = robot.find_joints(list(SO101_JOINTS), preserve_order=True)
                q_sim = robot.data.joint_pos.torch.clone()
                q_sim[0, ids] = torch.tensor(ep[q_key][0], dtype=torch.float32, device=device)
                robot.write_joint_position_to_sim_index(position=q_sim, env_ids=env_ids)
            env.sim.forward()

            step_dt = float(env.step_dt)
            for t in range(len(actions_np)):
                if not env.sim.is_running():
                    break
                t0 = time.monotonic()
                act = torch.tensor(actions_np[t], dtype=torch.float32, device=device).unsqueeze(0)
                with torch.inference_mode():
                    env.step(act)
                if not args.no_realtime_pacing:
                    sleep_s = step_dt - (time.monotonic() - t0)
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)

            # 最終ステップの関節角誤差をレポート
            left_ids, _ = env.scene["robot_left"].find_joints(list(SO101_JOINTS), preserve_order=True)
            right_ids, _ = env.scene["robot_right"].find_joints(list(SO101_JOINTS), preserve_order=True)
            left_err = float(
                (
                    env.scene["robot_left"].data.joint_pos.torch[0, left_ids].cpu()
                    - torch.tensor(ep["left_joint_pos"][-1])
                )
                .abs()
                .max()
            )
            right_err = float(
                (
                    env.scene["robot_right"].data.joint_pos.torch[0, right_ids].cpu()
                    - torch.tensor(ep["right_joint_pos"][-1])
                )
                .abs()
                .max()
            )
            print(f"[Replay] 再生完了 (最終関節誤差 max: 左={left_err:.4f} rad, 右={right_err:.4f} rad)")
        finally:
            env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
