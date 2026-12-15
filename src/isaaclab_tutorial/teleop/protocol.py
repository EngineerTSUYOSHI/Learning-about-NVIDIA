"""PS5 DualSense / キーボード テレオペ入力プロトコルと EC2 側 TCP 受信サーバー。

ローカル側クライアント（``scripts/ps5_teleop_client.py``）から SSH ポートフォワーディング経由で
NDJSON（1行1JSON）を受信し、Isaac Lab 側の 60 Hz ループへ最新の入力状態とボタン押下イベントを供給する。
"""

from __future__ import annotations

import json
import socket
import threading
import time
from dataclasses import asdict, dataclass


def apply_deadzone(value: float, deadzone: float = 0.10) -> float:
    """スティックのアナログ値 ``[-1, 1]`` にデッドゾーンを適用し、残りの範囲を ``[-1, 1]`` へ再スケールする。"""
    if abs(value) <= deadzone:
        return 0.0
    sign = 1.0 if value > 0.0 else -1.0
    scaled = (abs(value) - deadzone) / max(1.0 - deadzone, 1.0e-6)
    return sign * min(max(scaled, 0.0), 1.0)


def _parse_joint_cmd(raw: object) -> tuple[float, float, float, float, float, float] | None:
    """JSON 配列から 6 軸の正規化速度指令 ``(v0..v5)`` を復元する（未指定時は ``None``）。"""
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 6:
        raise ValueError("joint_cmd must be a 6-element list or null")
    vals = tuple(float(v) for v in raw)
    return (vals[0], vals[1], vals[2], vals[3], vals[4], vals[5])


@dataclass
class DualSenseState:
    """正規化済みの PS5 DualSense / キーボード 12 軸テレオペ入力状態。

    スティック座標系は直感的な方向へ正規化する:
    - ``lx``, ``rx``: 右倒し = ``+1.0``、左倒し = ``-1.0``
    - ``ly``, ``ry``: 上（奥）倒し = ``+1.0``、下（手前）倒し = ``-1.0``
    - ``l2``, ``r2``: 離している = ``0.0``、最大押し込み = ``1.0``

    キーボード等の 6 軸ダイレクト操作時は ``left_joint_cmd`` / ``right_joint_cmd`` に
    ``[-1.0, +1.0]`` の 6 要素角速度指令を格納して送信する。
    """

    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    l2: float = 0.0
    r2: float = 0.0
    l1: bool = False
    r1: bool = False
    dpad_x: int = 0  # +1: 右, -1: 左（左腕 wrist_roll）
    dpad_y: int = 0  # +1: 上, -1: 下（左腕 wrist_flex / IK Z補助）
    tri_cross: int = 0  # +1: △, -1: ×（右腕 wrist_flex / IK Z補助）
    sq_cir: int = 0  # +1: ○, -1: □（右腕 wrist_roll）
    left_joint_cmd: tuple[float, float, float, float, float, float] | None = None
    right_joint_cmd: tuple[float, float, float, float, float, float] | None = None
    abs_joint_pos: tuple[float, float, float, float, float, float] | None = None  # 実機リーダーアーム用（6軸絶対目標角 [rad]）
    save_btn: bool = False  # Options / Enter: エピソード保存＆リセット
    discard_btn: bool = False  # Create(Share) / Backspace: 失敗破棄＆リセット
    home_btn: bool = False  # Touchpad / Tab: ホーム姿勢復帰
    pause_btn: bool = False  # PS / Space: 一時停止トグル
    timestamp: float = 0.0

    def to_json_line(self) -> bytes:
        """NDJSON 1行分の UTF-8 バイト列へシリアライズする。"""
        payload = asdict(self)
        if payload["left_joint_cmd"] is None:
            del payload["left_joint_cmd"]
        if payload["right_joint_cmd"] is None:
            del payload["right_joint_cmd"]
        if payload["abs_joint_pos"] is None:
            del payload["abs_joint_pos"]
        return (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")

    @classmethod
    def from_json_line(cls, raw: bytes | str) -> DualSenseState:
        """NDJSON 1行から ``DualSenseState`` を復元する。"""
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        data = json.loads(text)
        return cls(
            lx=float(data.get("lx", 0.0)),
            ly=float(data.get("ly", 0.0)),
            rx=float(data.get("rx", 0.0)),
            ry=float(data.get("ry", 0.0)),
            l2=float(data.get("l2", 0.0)),
            r2=float(data.get("r2", 0.0)),
            l1=bool(data.get("l1", False)),
            r1=bool(data.get("r1", False)),
            dpad_x=int(data.get("dpad_x", 0)),
            dpad_y=int(data.get("dpad_y", 0)),
            tri_cross=int(data.get("tri_cross", 0)),
            sq_cir=int(data.get("sq_cir", 0)),
            left_joint_cmd=_parse_joint_cmd(data.get("left_joint_cmd")),
            right_joint_cmd=_parse_joint_cmd(data.get("right_joint_cmd")),
            abs_joint_pos=_parse_joint_cmd(data.get("abs_joint_pos")),
            save_btn=bool(data.get("save_btn", False)),
            discard_btn=bool(data.get("discard_btn", False)),
            home_btn=bool(data.get("home_btn", False)),
            pause_btn=bool(data.get("pause_btn", False)),
            timestamp=float(data.get("timestamp", 0.0)),
        )


class TeleopStateReceiver:
    """EC2 側でクライアントからの TCP 接続を待ち受け、最新状態とボタンイベントを提供する受信サーバー。"""

    def __init__(self, host: str = "127.0.0.1", port: int = 8765, stale_timeout_s: float = 0.5) -> None:
        self.host = host
        self.port = port
        self.stale_timeout_s = stale_timeout_s

        self._lock = threading.Lock()
        self._state = DualSenseState()
        self._prev_buttons: dict[str, bool] = {
            "save": False,
            "discard": False,
            "home": False,
            "pause": False,
        }
        self._pending_events: list[str] = []
        self._last_rx_time: float = 0.0
        self._rx_count: int = 0
        self._connected: bool = False
        self._stop_event = threading.Event()
        self._server_sock: socket.socket | None = None
        self._thread: threading.Thread | None = None

    @property
    def bound_port(self) -> int:
        if self._server_sock is None:
            return self.port
        return int(self._server_sock.getsockname()[1])

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def rx_count(self) -> int:
        with self._lock:
            return self._rx_count

    def start(self) -> None:
        """バックグラウンド受信スレッドを起動する。"""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.port))
        sock.listen(1)
        sock.settimeout(0.5)
        self._server_sock = sock
        self._thread = threading.Thread(target=self._serve_loop, name="teleop-tcp-receiver", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """受信スレッドとソケットを停止する。"""
        self._stop_event.set()
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def get_state(self) -> DualSenseState:
        """最新の入力状態を返す。切断中やタイムアウト時は安全のため全軸停止（トリガー状態のみ維持）を返す。"""
        with self._lock:
            if not self._connected or (time.monotonic() - self._last_rx_time) > self.stale_timeout_s:
                return DualSenseState(l2=self._state.l2, r2=self._state.r2)
            return DualSenseState(**asdict(self._state))

    def pop_events(self) -> list[str]:
        """前回呼び出し以降に立ち上がり検出されたボタンイベント一覧（``save``, ``discard``, ``home``, ``pause``）を返す。"""
        with self._lock:
            events = list(self._pending_events)
            self._pending_events.clear()
            return events

    def _update_state(self, new_state: DualSenseState) -> None:
        with self._lock:
            current_buttons = {
                "save": new_state.save_btn,
                "discard": new_state.discard_btn,
                "home": new_state.home_btn,
                "pause": new_state.pause_btn,
            }
            for key, pressed in current_buttons.items():
                if pressed and not self._prev_buttons[key]:
                    self._pending_events.append(key)
                self._prev_buttons[key] = pressed
            self._state = new_state
            self._last_rx_time = time.monotonic()
            self._rx_count += 1

    def _serve_loop(self) -> None:
        assert self._server_sock is not None
        while not self._stop_event.is_set():
            try:
                conn, addr = self._server_sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break

            print(f"[TeleopReceiver] クライアント接続: {addr}")
            with self._lock:
                self._connected = True
                self._last_rx_time = time.monotonic()

            try:
                conn.settimeout(0.5)
                buf = b""
                while not self._stop_event.is_set():
                    try:
                        chunk = conn.recv(4096)
                    except TimeoutError:
                        continue
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        if not line.strip():
                            continue
                        try:
                            st = DualSenseState.from_json_line(line)
                            self._update_state(st)
                        except (ValueError, KeyError, TypeError):
                            # ブラウザからの HTTP リクエスト等の不正接続で待ち受けが詰まるのを防ぐ
                            if line.lstrip().startswith((b"GET ", b"POST ", b"HEAD ", b"HTTP/")):
                                print("[TeleopReceiver] HTTP 等非対応の接続を検出したため切断します")
                                conn.close()
                                break
                            continue
                    else:
                        continue
                    break
            except OSError:
                pass
            finally:
                try:
                    conn.close()
                except OSError:
                    pass
                with self._lock:
                    self._connected = False
                print("[TeleopReceiver] クライアント切断（再接続を待機中）")
