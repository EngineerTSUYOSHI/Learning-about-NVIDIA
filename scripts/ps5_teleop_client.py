"""Mac ローカル側で PS5 DualSense の入力を読み取り、EC2 へ 60 Hz で送信するクライアント。

【使い方（Mac ローカル）】
1. 依存インストール（初回のみ）:
   pip install pygame

2. EC2 へ SSH ポートフォワーディング（別ターミナル）:
   ssh -L 8765:127.0.0.1:8765 <あなたのEC2ホスト>

3. このクライアントを起動:
   python scripts/ps5_teleop_client.py --host 127.0.0.1 --port 8765

   ※ボタン番号や軸番号を確認したい場合:
   python scripts/ps5_teleop_client.py --debug

   ※PS5 コントローラ無しで接続テストしたい場合（キーボード簡易モード）:
   python scripts/ps5_teleop_client.py --keyboard
"""

from __future__ import annotations

import argparse
import socket
import sys
import time
from pathlib import Path

# リポジトリの src/ を直接 import できるようにする（Mac ローカル単体実行対応）
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from isaaclab_tutorial.teleop.protocol import DualSenseState


def _axis_presets(preset: str) -> dict[str, int]:
    """OS/ドライバごとの DualSense 軸番号プリセットを返す。"""
    if preset == "linux":
        # Linux evdev / SDL2 でよくある配置
        return {"lx": 0, "ly": 1, "l2": 2, "rx": 3, "ry": 4, "r2": 5}
    # macOS pygame(SDL2) の標準 DualSense 配置
    return {"lx": 0, "ly": 1, "rx": 2, "ry": 3, "l2": 4, "r2": 5}


def _safe_axis(js, idx: int, default: float = 0.0) -> float:
    if idx < js.get_numaxes():
        return float(js.get_axis(idx))
    return default


def _safe_button(js, idx: int) -> bool:
    if idx < js.get_numbuttons():
        return bool(js.get_button(idx))
    return False


def _trigger_to_unit(raw: float) -> float:
    """pygame のトリガー軸 [-1.0(離) .. +1.0(押)] を [0.0 .. 1.0] へ変換する。"""
    return min(max((raw + 1.0) * 0.5, 0.0), 1.0)


def _read_dualsense(js, axes_map: dict[str, int]) -> DualSenseState:
    """pygame Joystick から DualSenseState を読み取る。"""
    lx = _safe_axis(js, axes_map["lx"])
    ly = -_safe_axis(js, axes_map["ly"])  # 上倒しを +1.0 に反転
    rx = _safe_axis(js, axes_map["rx"])
    ry = -_safe_axis(js, axes_map["ry"])  # 上倒しを +1.0 に反転
    l2 = _trigger_to_unit(_safe_axis(js, axes_map["l2"], default=-1.0))
    r2 = _trigger_to_unit(_safe_axis(js, axes_map["r2"], default=-1.0))

    # macOS SDL2 DualSense 標準ボタン番号
    btn_cross = _safe_button(js, 0)
    btn_triangle = _safe_button(js, 3)
    btn_create = _safe_button(js, 4)
    btn_ps = _safe_button(js, 5)
    btn_options = _safe_button(js, 6)
    btn_l1 = _safe_button(js, 9)
    btn_r1 = _safe_button(js, 10)
    btn_dpad_up = _safe_button(js, 11)
    btn_dpad_down = _safe_button(js, 12)
    btn_touchpad = _safe_button(js, 15)

    dpad_y = (1 if btn_dpad_up else 0) - (1 if btn_dpad_down else 0)
    if dpad_y == 0 and js.get_numhats() > 0:
        _, hat_y = js.get_hat(0)
        dpad_y = int(hat_y)

    tri_cross = (1 if btn_triangle else 0) - (1 if btn_cross else 0)

    return DualSenseState(
        lx=lx,
        ly=ly,
        rx=rx,
        ry=ry,
        l2=l2,
        r2=r2,
        l1=btn_l1,
        r1=btn_r1,
        dpad_y=dpad_y,
        tri_cross=tri_cross,
        save_btn=btn_options,
        discard_btn=btn_create,
        home_btn=btn_touchpad,
        pause_btn=btn_ps,
        timestamp=time.time(),
    )


def _connect_tcp(host: str, port: int) -> socket.socket:
    """EC2 側テレオペ受信サーバーへ接続する（起動待ちリトライ付き）。"""
    while True:
        try:
            sock = socket.create_connection((host, port), timeout=3.0)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            print(f"[PS5 Client] 接続成功: {host}:{port}")
            return sock
        except OSError:
            print(f"[PS5 Client] {host}:{port} への接続待機中... (SSH トンネルと EC2 側スクリプトを確認してください)")
            time.sleep(1.5)


def _run_keyboard_mode(host: str, port: int, hz: float) -> int:
    """PS5 コントローラ無しで疎通確認するための簡易キーボードモード（pygame ウィンドウ）。"""
    import pygame

    pygame.init()
    screen = pygame.display.set_mode((460, 180))
    pygame.display.set_caption("SO-101 Bimanual Keyboard Teleop (Fallback)")
    font = pygame.font.SysFont(None, 22)
    sock = _connect_tcp(host, port)
    period = 1.0 / hz

    try:
        while True:
            t0 = time.monotonic()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return 0
            keys = pygame.key.get_pressed()
            state = DualSenseState(
                lx=float(keys[pygame.K_d]) - float(keys[pygame.K_a]),
                ly=float(keys[pygame.K_w]) - float(keys[pygame.K_s]),
                rx=float(keys[pygame.K_l]) - float(keys[pygame.K_j]),
                ry=float(keys[pygame.K_i]) - float(keys[pygame.K_k]),
                l1=bool(keys[pygame.K_LSHIFT]),
                r1=bool(keys[pygame.K_RSHIFT]),
                l2=1.0 if keys[pygame.K_q] else 0.0,
                r2=1.0 if keys[pygame.K_u] else 0.0,
                save_btn=bool(keys[pygame.K_RETURN]),
                discard_btn=bool(keys[pygame.K_BACKSPACE]),
                home_btn=bool(keys[pygame.K_h]),
                pause_btn=bool(keys[pygame.K_SPACE]),
                timestamp=time.time(),
            )
            screen.fill((25, 28, 34))
            lines = [
                "Left: WASD (LShift=Z/Roll, Q=Grip)",
                "Right: IJKL (RShift=Z/Roll, U=Grip)",
                "Enter=Save | Backspace=Discard | H=Home | Space=Pause",
            ]
            for idx, line in enumerate(lines):
                screen.blit(font.render(line, True, (230, 235, 240)), (16, 24 + idx * 42))
            pygame.display.flip()

            try:
                sock.sendall(state.to_json_line())
            except OSError:
                sock.close()
                sock = _connect_tcp(host, port)

            sleep_s = period - (time.monotonic() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        return 0
    finally:
        sock.close()
        pygame.quit()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mac ローカル PS5 DualSense → EC2 テレオペ入力送信クライアント")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="接続先ホスト（SSH トンネル経由なら 127.0.0.1）")
    parser.add_argument("--port", type=int, default=8765, help="接続先 TCP ポート")
    parser.add_argument("--hz", type=float, default=60.0, help="送信周波数 [Hz]")
    parser.add_argument("--axis-preset", choices=("mac", "linux"), default="mac", help="DualSense 軸番号プリセット")
    parser.add_argument("--debug", action="store_true", help="EC2 へ接続せず、生軸・生ボタン番号をリアルタイム表示する")
    parser.add_argument("--keyboard", action="store_true", help="PS5 無しでキーボードから疎通テストする")
    args = parser.parse_args(argv)

    try:
        import pygame
    except ImportError:
        print("エラー: pygame がインストールされていません。`pip install pygame` を実行してください。")
        return 1

    if args.keyboard:
        return _run_keyboard_mode(args.host, args.port, args.hz)

    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        print("エラー: PS5 コントローラ（DualSense）が見つかりません。Bluetooth または USB で接続してください。")
        return 1

    js = pygame.joystick.Joystick(0)
    js.init()
    print(f"[PS5 Client] 検出コントローラ: {js.get_name()} (軸={js.get_numaxes()}, ボタン={js.get_numbuttons()})")
    axes_map = _axis_presets(args.axis_preset)

    if args.debug:
        print("[PS5 Client] デバッグモード（Ctrl+C で終了）")
        try:
            while True:
                pygame.event.pump()
                axes = [round(js.get_axis(i), 2) for i in range(js.get_numaxes())]
                pressed = [i for i in range(js.get_numbuttons()) if js.get_button(i)]
                hats = [js.get_hat(i) for i in range(js.get_numhats())]
                print(f"\rAxes={axes}  Buttons={pressed}  Hats={hats}    ", end="", flush=True)
                time.sleep(0.05)
        except KeyboardInterrupt:
            print()
            return 0
        finally:
            pygame.quit()

    sock = _connect_tcp(args.host, args.port)
    period = 1.0 / max(args.hz, 1.0)
    print(
        "[PS5 Client] 送信開始 (60 Hz)\n"
        "  左スティック=左腕XY / L1+左スティック=左腕Z・回転 / L2=左グリッパ\n"
        "  右スティック=右腕XY / R1+右スティック=右腕Z・回転 / R2=右グリッパ\n"
        "  Options=成功保存＆リセット / Create=破棄＆リセット / Touchpad=ホーム復帰 / PS=一時停止"
    )
    try:
        while True:
            t0 = time.monotonic()
            pygame.event.pump()
            state = _read_dualsense(js, axes_map)
            try:
                sock.sendall(state.to_json_line())
            except OSError:
                print("\n[PS5 Client] 接続が切れました。再接続します...")
                sock.close()
                sock = _connect_tcp(args.host, args.port)

            sleep_s = period - (time.monotonic() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        print("\n[PS5 Client] 終了します。")
        return 0
    finally:
        sock.close()
        pygame.quit()


if __name__ == "__main__":
    raise SystemExit(main())
