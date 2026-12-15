#!/usr/bin/env python3
"""実機 SO-ARM101（LeRobot キャリブレーション済み）→ Isaac Lab Sim リアルタイム同期クライアント。

ローカル PC（Mac / Windows / Linux）上で実行し、USB 接続した実機 SO-ARM101 の 6 関節角度を
60 Hz で読み取り、SSH ポートフォワーディング（TCP 8765）経由で EC2 の Sim 上 SO-101 を動かします。
Isaac Lab / PyTorch は不要です（LeRobot が入ったローカル環境でそのまま動作します）。

【使い方 1: まずローカル PC だけで実機の角度読み取りを確認（--dry-run）】
  python scripts/so101_leader_client.py --port /dev/tty.usbmodemXXXX --robot-id my_so101 --dry-run
  # Windows の例:
  python scripts/so101_leader_client.py --port COM3 --robot-id my_so101 --dry-run

【使い方 2: EC2 の Sim（scripts/teleop_single_arm.py）と接続してリアルタイム連動】
  # 別ターミナルで SSH ポートフォワード:
  ssh -i ~/.ssh/isaac-sim-dev.pem -N -L 8765:127.0.0.1:8765 ubuntu@<EC2_IP>
  # クライアント起動:
  python scripts/so101_leader_client.py --port /dev/tty.usbmodemXXXX --robot-id my_so101

【使い方 3: 実機なしで通信テスト（--mock-leader）】
  python scripts/so101_leader_client.py --mock-leader
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import sys
import time
from pathlib import Path
from typing import Any

# リポジトリの src/ を import パスに追加（uv / python 直接実行の両対応）
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from isaaclab_tutorial.teleop.protocol import DualSenseState  # noqa: E402

SO101_JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

# docs/SIM2REAL.md 記載の標準グリッパーゼロ点オフセット [rad]
DEFAULT_GRIPPER_OFFSET_RAD: float = -0.21826654582754615
# キャリブレーション JSON が見つからない場合のグリッパー 0〜100% 既定変換係数 [rad/%]
DEFAULT_GRIPPER_SCALE_RAD_PER_PCT: float = math.radians(80.0) / 100.0


def find_lerobot_calibration_file(robot_id: str, robot_type: str = "so101_leader") -> Path | None:
    """LeRobot の標準キャリブレーション保存先から ``<robot_id>.json`` を探索する。"""
    base = Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration"
    candidates = [
        base / "teleoperators" / robot_type / f"{robot_id}.json",
        base / "teleoperators" / "so101_leader" / f"{robot_id}.json",
        base / "teleoperators" / "so_leader" / f"{robot_id}.json",
        base / "robots" / robot_type / f"{robot_id}.json",
        base / "robots" / "so101_follower" / f"{robot_id}.json",
        base / "robots" / "so_follower" / f"{robot_id}.json",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def compute_gripper_scale_from_calibration(calib_path: Path | None) -> float:
    """LeRobot キャリブレーション JSON の ``gripper`` tick 範囲から ``rad / %`` 変換係数を算出する。"""
    if calib_path is None or not calib_path.is_file():
        return DEFAULT_GRIPPER_SCALE_RAD_PER_PCT
    try:
        data = json.loads(calib_path.read_text(encoding="utf-8"))
        grip = data.get("gripper")
        if isinstance(grip, dict) and "range_min" in grip and "range_max" in grip:
            span_ticks = abs(float(grip["range_max"]) - float(grip["range_min"]))
            if span_ticks > 10.0:
                return span_ticks * (360.0 / 4095.0) / 100.0 * (math.pi / 180.0)
    except Exception:
        pass
    return DEFAULT_GRIPPER_SCALE_RAD_PER_PCT


def load_joint_map(path: Path | None) -> dict[str, tuple[float, float]] | None:
    """``docs/SIM2REAL.md`` 形式の ``joint_map.json`` を読み込み ``{joint: (scale, offset)}`` を返す。"""
    if path is None:
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    joints = data.get("joints", {})
    out: dict[str, tuple[float, float]] = {}
    for name in SO101_JOINT_NAMES:
        if name in joints:
            out[name] = (float(joints[name]["scale"]), float(joints[name]["offset"]))
    return out


def lerobot_obs_to_sim_radians(
    raw_obs: dict[str, float],
    *,
    gripper_scale: float = DEFAULT_GRIPPER_SCALE_RAD_PER_PCT,
    gripper_offset: float = DEFAULT_GRIPPER_OFFSET_RAD,
    joint_map: dict[str, tuple[float, float]] | None = None,
    invert_joints: set[str] | None = None,
    offset_deg: dict[str, float] | None = None,
) -> tuple[float, float, float, float, float, float]:
    """LeRobot の関節観測 dict（``shoulder_pan.pos`` 等）を Isaac Lab 準拠の 6 軸ラジアンへ変換する。

    - アーム 5 軸: LeRobot の度（キャリブ中央 = 0°）→ ラジアン（``π/180``）
    - グリッパー: LeRobot の 0〜100% → ``gripper_scale * pct + gripper_offset``
    - ``joint_map`` 指定時は ``sim_rad = scale * val + offset`` を優先使用
    """
    inv = invert_joints or set()
    offs = offset_deg or {}
    result: list[float] = []
    for name in SO101_JOINT_NAMES:
        val = float(raw_obs.get(f"{name}.pos", raw_obs.get(name, 0.0)))
        if joint_map and name in joint_map:
            scale, offset = joint_map[name]
            rad = scale * val + offset
        elif name == "gripper":
            rad = gripper_scale * val + gripper_offset
        else:
            rad = math.radians(val)
        if name in inv:
            rad = -rad
        if name in offs:
            rad += math.radians(offs[name])
        result.append(rad)
    return (result[0], result[1], result[2], result[3], result[4], result[5])


def _connect_lerobot_arm(port: str, robot_id: str, robot_type: str):
    """LeRobot 経由で実機 SO-ARM101（リーダーまたはフォロワー・トルクOFF）へ接続する。"""
    if robot_type == "so101_leader":
        # LeRobot 0.4+ / 0.5+ / 0.6+ のクラスパス差異を吸収
        cfg_cls = arm_cls = None
        for mod_path in (
            "lerobot.teleoperators.so101_leader",
            "lerobot.teleoperators.so_leader",
        ):
            try:
                mod = __import__(mod_path, fromlist=["SO101Leader", "SO101LeaderConfig"])
                arm_cls = getattr(mod, "SO101Leader", None)
                cfg_cls = getattr(mod, "SO101LeaderConfig", None)
                if arm_cls and cfg_cls:
                    break
            except ImportError:
                continue
        if arm_cls is None or cfg_cls is None:
            raise ImportError(
                "lerobot の SO101Leader が見つかりません。LeRobot を導入した環境で実行してください。"
            )
        arm = arm_cls(cfg_cls(port=port, id=robot_id, use_degrees=True))
        arm.connect(calibrate=False)
        if hasattr(arm, "bus") and hasattr(arm.bus, "disable_torque"):
            arm.bus.disable_torque()
        return arm, "leader"

    # so101_follower（フォロワーアームをトルクOFFにしてリーダー代わりに使う場合）
    cfg_cls = arm_cls = None
    for mod_path in (
        "lerobot.robots.so101_follower",
        "lerobot.robots.so_follower",
    ):
        try:
            mod = __import__(mod_path, fromlist=["SO101Follower", "SO101FollowerConfig"])
            arm_cls = getattr(mod, "SO101Follower", None)
            cfg_cls = getattr(mod, "SO101FollowerConfig", None)
            if arm_cls and cfg_cls:
                break
        except ImportError:
            continue
    if arm_cls is None or cfg_cls is None:
        raise ImportError(
            "lerobot の SO101Follower が見つかりません。LeRobot を導入した環境で実行してください。"
        )
    arm = arm_cls(cfg_cls(port=port, id=robot_id, use_degrees=True))
    arm.connect(calibrate=False)
    if hasattr(arm, "bus") and hasattr(arm.bus, "disable_torque"):
        arm.bus.disable_torque()
    return arm, "follower"


def _read_lerobot_positions(arm: Any, kind: str) -> dict[str, float]:
    """接続済み LeRobot アームから現在の 6 関節位置 dict を読み取る。"""
    if kind == "leader" and hasattr(arm, "get_action"):
        return {k: float(v) for k, v in arm.get_action().items()}
    if hasattr(arm, "get_observation"):
        return {k: float(v) for k, v in arm.get_observation().items()}
    if hasattr(arm, "bus") and hasattr(arm.bus, "sync_read"):
        raw = arm.bus.sync_read("Present_Position")
        return {f"{k}.pos": float(v) for k, v in raw.items()}
    raise RuntimeError("LeRobot アームから関節角度を読み取るメソッドが見つかりませんでした。")


class _NonBlockingKeyReader:
    """Mac / Linux / Windows 両対応の非ブロッキング 1 文字キーボード入力リーダー。"""

    def __init__(self) -> None:
        self._is_win = sys.platform == "win32"
        self._old_term = None

    def __enter__(self) -> _NonBlockingKeyReader:
        if not self._is_win and sys.stdin.isatty():
            import termios
            import tty

            self._old_term = termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())
        return self

    def __exit__(self, *args: Any) -> None:
        if not self._is_win and self._old_term is not None:
            import termios

            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._old_term)

    def read_key(self) -> str | None:
        if self._is_win:
            import msvcrt

            if msvcrt.kbhit():
                ch = msvcrt.getwch()
                return ch
            return None
        if not sys.stdin.isatty():
            return None
        import select

        rlist, _, _ = select.select([sys.stdin], [], [], 0.0)
        if rlist:
            return sys.stdin.read(1)
        return None


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="実機 SO-ARM101（LeRobot）→ Isaac Lab Sim テレオペ送信クライアント")
    parser.add_argument("--port", type=str, default=None, help="実機シリアルポート（Mac: /dev/tty.usbmodem..., Win: COM3）")
    parser.add_argument("--robot-id", type=str, default="my_so101", help="LeRobot キャリブレーション時のロボット ID")
    parser.add_argument(
        "--robot-type",
        type=str,
        default="so101_leader",
        choices=("so101_leader", "so101_follower"),
        help="接続する実機の種別（フォロワーをトルクOFFでリーダー利用する場合は so101_follower）",
    )
    parser.add_argument("--calibration-file", type=str, default=None, help="LeRobot キャリブレーション JSON の明示パス")
    parser.add_argument("--joint-map", type=str, default=None, help="docs/SIM2REAL.md 形式の joint_map.json パス（任意）")
    parser.add_argument(
        "--invert-joints",
        type=str,
        default="",
        help="回転方向を反転する関節名のカンマ区切り（例: shoulder_pan,wrist_roll）",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="送信先 TCP ホスト（SSH 転送時は 127.0.0.1）")
    parser.add_argument("--tcp-port", type=int, default=8765, help="送信先 TCP ポート（既定 8765）")
    parser.add_argument("--hz", type=float, default=60.0, help="送信周波数 [Hz]（既定 60 Hz）")
    parser.add_argument("--dry-run", action="store_true", help="EC2 へ送信せずローカルで 6 関節角度を表示するだけ")
    parser.add_argument("--mock-leader", action="store_true", help="実機なしでサイン波を送信する通信テストモード")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not args.mock_leader and not args.port:
        print("エラー: --port（またはテスト用の --mock-leader）を指定してください。", file=sys.stderr)
        return 2

    calib_path = (
        Path(args.calibration_file)
        if args.calibration_file
        else find_lerobot_calibration_file(args.robot_id, args.robot_type)
    )
    gripper_scale = compute_gripper_scale_from_calibration(calib_path)
    joint_map = load_joint_map(Path(args.joint_map)) if args.joint_map else None
    invert_joints = {s.strip() for s in args.invert_joints.split(",") if s.strip()}

    print(f"[SO101 Leader] robot_type={args.robot_type}, id={args.robot_id}, calib={calib_path or 'default'}")
    print(f"[SO101 Leader] gripper_scale={gripper_scale:.5f} rad/%, invert={sorted(invert_joints)}")

    arm = None
    kind = "mock"
    if not args.mock_leader:
        arm, kind = _connect_lerobot_arm(args.port, args.robot_id, args.robot_type)
        print(f"[SO101 Leader] 実機接続完了（トルクOFF・手で動かせます）: {args.port}")

    sock: socket.socket | None = None

    def _ensure_connected() -> socket.socket | None:
        nonlocal sock
        if args.dry_run:
            return None
        if sock is not None:
            return sock
        try:
            s = socket.create_connection((args.host, args.tcp_port), timeout=2.0)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock = s
            print(f"\n[SO101 Leader] EC2 接続成功: {args.host}:{args.tcp_port}")
            return sock
        except OSError:
            return None

    print("操作キー: [Enter/s]=保存＆リセット | [r]=破棄＆リセット | [p]=一時停止 | [h]=ホーム | [q]=終了")
    period = 1.0 / max(args.hz, 1.0)
    t0 = time.monotonic()

    try:
        with _NonBlockingKeyReader() as keys:
            while True:
                loop_start = time.monotonic()
                ch = keys.read_key()
                save_btn = discard_btn = home_btn = pause_btn = False
                if ch is not None:
                    low = ch.lower()
                    if low == "q":
                        print("\n[SO101 Leader] 終了します。")
                        break
                    elif ch in ("\r", "\n") or low == "s":
                        save_btn = True
                    elif low == "r":
                        discard_btn = True
                    elif low == "h":
                        home_btn = True
                    elif low == "p":
                        pause_btn = True

                if args.mock_leader:
                    dt = loop_start - t0
                    q_rad = (
                        0.4 * math.sin(dt * 1.2),
                        -0.5 + 0.25 * math.sin(dt * 0.9),
                        0.4 + 0.25 * math.cos(dt * 0.9),
                        1.0,
                        -0.8,
                        0.3 + 0.25 * math.sin(dt * 2.0),
                    )
                else:
                    raw_obs = _read_lerobot_positions(arm, kind)
                    q_rad = lerobot_obs_to_sim_radians(
                        raw_obs,
                        gripper_scale=gripper_scale,
                        joint_map=joint_map,
                        invert_joints=invert_joints,
                    )

                if args.dry_run:
                    deg_str = " ".join(f"{n[:4]}={math.degrees(v):+6.1f}°" for n, v in zip(SO101_JOINT_NAMES, q_rad))
                    sys.stdout.write(f"\r[DryRun] {deg_str}   ")
                    sys.stdout.flush()
                else:
                    s = _ensure_connected()
                    if s is not None:
                        pkt = DualSenseState(
                            abs_joint_pos=q_rad,
                            save_btn=save_btn,
                            discard_btn=discard_btn,
                            home_btn=home_btn,
                            pause_btn=pause_btn,
                            timestamp=time.time(),
                        ).to_json_line()
                        try:
                            s.sendall(pkt)
                        except OSError:
                            print("\n[SO101 Leader] 接続が切れました。再接続します...")
                            try:
                                s.close()
                            except OSError:
                                pass
                            sock = None
                    deg_str = " ".join(f"{math.degrees(v):+5.1f}°" for v in q_rad)
                    conn_tag = "接続中" if sock is not None else "接続待ち"
                    sys.stdout.write(f"\r[SO101 Leader:{conn_tag}] q=[{deg_str}]   ")
                    sys.stdout.flush()

                elapsed = time.monotonic() - loop_start
                if elapsed < period:
                    time.sleep(period - elapsed)
    except KeyboardInterrupt:
        print("\n[SO101 Leader] Ctrl+C により終了します。")
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        if arm is not None and hasattr(arm, "disconnect"):
            try:
                arm.disconnect()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
