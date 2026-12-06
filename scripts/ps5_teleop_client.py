"""Mac / Windows ローカル側で PS5 DualSense の入力を読み取り、EC2 へ 60 Hz で送信するクライアント。

【一番簡単な使い方（1コマンド起動・Mac / Windows 共通）】
  python scripts/ps5_teleop_client.py --ssh ubuntu@<EC2のIP> --ssh-key ~/.ssh/<鍵.pem>

  ※1コマンドで「SSH ポート転送 (8765) ＋ EC2 側テレオペ＆DCVビューア起動 ＋ PS5 送信」をまとめて実行し、
    Ctrl+C で EC2 側も含めて一括終了します。

【手動で別々に起動する場合】
1. EC2 へ SSH ポートフォワーディング（別ターミナル）:
   ssh -i ~/.ssh/<鍵.pem> -N -L 8765:127.0.0.1:8765 ubuntu@<EC2のIP>
2. EC2 側でテレオペ起動:
   uv run python scripts/teleop_bimanual.py --output demos/bimanual_pack.hdf5 --visualizer newton presets=newton_mjwarp,newton_renderer
3. ローカル側でこのクライアントを起動:
   python scripts/ps5_teleop_client.py --host 127.0.0.1 --port 8765

【デバッグ・キーボード代替】
- ボタン番号や軸番号を確認:
  python scripts/ps5_teleop_client.py --debug
- PS5 コントローラ無しでキーボード操作テスト:
  python scripts/ps5_teleop_client.py --keyboard
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

# macOS / Windows でウィンドウ非表示・背面（DCV 閲覧中など）でも DualSense 入力を受け取るために必須
os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")

# リポジトリの src/ を直接 import できるようにする（ローカル単体実行対応）
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from isaaclab_tutorial.teleop.protocol import DualSenseState


def _resolve_axis_preset(preset: str) -> str:
    if preset != "auto":
        return preset
    if sys.platform == "win32":
        return "windows"
    if sys.platform.startswith("linux"):
        return "linux"
    return "mac"


def _controller_presets(preset: str) -> tuple[dict[str, int], dict[str, int]]:
    """OS / ドライバごとの DualSense (軸マップ, ボタンマップ) プリセットを返す。"""
    resolved = _resolve_axis_preset(preset)
    if resolved == "linux":
        # Linux evdev / SDL2 でよくある配置
        axes = {"lx": 0, "ly": 1, "l2": 2, "rx": 3, "ry": 4, "r2": 5}
        buttons = {
            "cross": 0,
            "triangle": 2,
            "l1": 4,
            "r1": 5,
            "create": 8,
            "options": 9,
            "ps": 10,
            "dpad_up": -1,
            "dpad_down": -1,
            "touchpad": 13,
        }
        return axes, buttons
    if resolved == "windows_dinput":
        # Windows DirectInput / 一部 Bluetooth ドライバでの DualSense 配置
        axes = {"lx": 0, "ly": 1, "rx": 2, "l2": 3, "r2": 4, "ry": 5}
        buttons = {
            "cross": 1,
            "triangle": 3,
            "l1": 4,
            "r1": 5,
            "create": 8,
            "options": 9,
            "ps": 12,
            "touchpad": 13,
            "dpad_up": -1,
            "dpad_down": -1,
        }
        return axes, buttons
    # macOS / Windows (SDL2 GameController・HIDAPI) の標準 DualSense 配置
    axes = {"lx": 0, "ly": 1, "rx": 2, "ry": 3, "l2": 4, "r2": 5}
    buttons = {
        "cross": 0,
        "triangle": 3,
        "create": 4,
        "ps": 5,
        "options": 6,
        "l1": 9,
        "r1": 10,
        "dpad_up": 11,
        "dpad_down": 12,
        "touchpad": 15,
    }
    return axes, buttons


def _axis_presets(preset: str) -> dict[str, int]:
    """互換ヘルパー: 軸マップのみ返す。"""
    return _controller_presets(preset)[0]


def load_controller_mapping(
    preset: str,
    mapping_file: str | Path | None = None,
) -> tuple[dict[str, int], dict[str, int]]:
    """プリセットをベースに、任意 JSON マッピングファイルで軸・ボタン番号を上書きする。"""
    axes, buttons = _controller_presets(preset)
    if mapping_file is not None:
        raw = json.loads(Path(mapping_file).expanduser().read_text(encoding="utf-8"))
        for k, v in raw.get("axes", {}).items():
            axes[str(k)] = int(v)
        for k, v in raw.get("buttons", {}).items():
            buttons[str(k)] = int(v)
    return axes, buttons


def _posix_cd_expr(remote_dir: str) -> str:
    """リモート Linux シェル向けに `~` 展開を保ちつつ安全にクォートした cd 引数を返す。"""
    if remote_dir == "~":
        return '"$HOME"'
    if remote_dir.startswith("~/"):
        return '"$HOME"/' + shlex.quote(remote_dir[2:])
    return shlex.quote(remote_dir)


def build_remote_ssh_command(
    *,
    ssh_target: str,
    port: int = 8765,
    ssh_key: str | None = None,
    remote_dir: str = "~/isaac/Learning-about-NVIDIA",
    output: str | None = None,
    task_prompt: str | None = None,
    warehouse: str | None = None,
    warehouse_pos: str | None = None,
    warehouse_yaw: float | None = None,
    visualizer: str = "newton",
    display: str | None = None,
    presets: str = "newton_mjwarp,newton_renderer",
    no_cameras: bool = False,
    no_record: bool = False,
) -> list[str]:
    """Mac / Windows 共通で使える SSH トンネル＋EC2 側テレオペ一括起動コマンドを構築する。"""
    teleop_argv = [
        "uv",
        "run",
        "python",
        "scripts/teleop_bimanual.py",
        "--host",
        "127.0.0.1",
        "--port",
        str(int(port)),
    ]
    if output:
        teleop_argv.extend(["--output", output])
    if task_prompt:
        teleop_argv.extend(["--task-prompt", task_prompt])
    if no_cameras:
        teleop_argv.append("--no-cameras")
    if no_record:
        teleop_argv.append("--no-record")
    if visualizer:
        teleop_argv.extend(["--visualizer", visualizer])
    if presets:
        teleop_argv.append(f"presets={presets}")

    if display:
        display_setup = f"export DISPLAY={shlex.quote(display)}"
    else:
        # GDM の :0（別ユーザー所有）より先に、ログイン中ユーザー所有の X ソケット（DCV の :1 等）を優先検出
        display_setup = (
            'if [ -z "$DISPLAY" ]; then '
            "for _s in /tmp/.X11-unix/X*; do "
            '[ -S "$_s" ] && [ -O "$_s" ] && export DISPLAY=":${_s##*/X}" && break; '
            "done; "
            'if [ -z "$DISPLAY" ] && [ -S /tmp/.X11-unix/X1 ]; then export DISPLAY=:1; fi; '
            'if [ -z "$DISPLAY" ]; then '
            "for _s in /tmp/.X11-unix/X*; do "
            '[ -S "$_s" ] && export DISPLAY=":${_s##*/X}" && break; '
            "done; fi; "
            'export DISPLAY="${DISPLAY:-:1}"; '
            "fi"
        )

    env_exports: list[str] = []
    if warehouse is not None:
        env_exports.append(f"export BIMANUAL_WAREHOUSE_USD={shlex.quote(warehouse)}; ")
    if warehouse_pos:
        env_exports.append(f"export BIMANUAL_WAREHOUSE_POS={shlex.quote(warehouse_pos)}; ")
    if warehouse_yaw is not None:
        env_exports.append(f"export BIMANUAL_WAREHOUSE_YAW_DEG={shlex.quote(str(warehouse_yaw))}; ")

    remote_script = (
        'export PATH="$HOME/.local/bin:$PATH"; '
        f"{display_setup}; "
        'if [ -z "$XAUTHORITY" ] && [ -f "/run/user/$(id -u)/gdm/Xauthority" ]; then '
        'export XAUTHORITY="/run/user/$(id -u)/gdm/Xauthority"; fi; '
        f"{''.join(env_exports)}"
        f"cd {_posix_cd_expr(remote_dir)} && "
        "exec " + " ".join(shlex.quote(tok) for tok in teleop_argv)
    )

    cmd = [
        "ssh",
        "-tt",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=3",
        "-L",
        f"{int(port)}:127.0.0.1:{int(port)}",
    ]
    if ssh_key:
        cmd.extend(["-i", os.path.expanduser(ssh_key)])
    cmd.extend([ssh_target, remote_script])
    return cmd


class _RemoteTeleopLauncher:
    """SSH トンネルと EC2 側 ``teleop_bimanual.py`` の起動・ログ転送・終了クリーンアップを管理する。"""

    def __init__(self, cmd: list[str]) -> None:
        self.cmd = cmd
        self.proc: subprocess.Popen[bytes] | None = None
        self._reader_thread: threading.Thread | None = None
        self.ready_event = threading.Event()

    def start(self) -> None:
        print(f"[SSH Launcher] EC2 接続＆テレオペ起動中: {self.cmd[-2]}")
        try:
            self.proc = subprocess.Popen(
                self.cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                "`ssh` コマンドが見つかりません。OpenSSH クライアントを有効化してください。"
            ) from exc

        self._reader_thread = threading.Thread(target=self._stream_output, name="ec2-ssh-log", daemon=True)
        self._reader_thread.start()

    def _stream_output(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        for raw_line in self.proc.stdout:
            text = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not text.strip():
                continue
            if "PS5 入力待ち受け開始" in text or "[Teleop] 起動完了" in text:
                self.ready_event.set()
            # 1秒ごとのキャリッジリターン進捗行はローカル側ステータスと重ならないよう間引く
            if "\r" in text:
                text = text.rsplit("\r", 1)[-1].strip()
                if not text:
                    continue
            print(f"\n[EC2] {text}", flush=True)

    def wait_until_listening(self, timeout_s: float = 30.0) -> None:
        """EC2 側がポート待ち受けを開始するまで待機する。"""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.ready_event.is_set():
                return
            if not self.is_alive():
                code = self.proc.returncode if self.proc is not None else -1
                raise RuntimeError(
                    f"EC2 側 SSH プロセスが起動途中で終了しました (exit={code})。"
                    "上の [EC2] ログ、SSH 鍵パス、EC2 の IP・セキュリティグループを確認してください。"
                )
            time.sleep(0.2)

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        if self.proc is None:
            return
        if self.proc.poll() is None:
            print("\n[SSH Launcher] EC2 側テレオペを終了しています...")
            try:
                if self.proc.stdin is not None:
                    self.proc.stdin.write(b"\x03")
                    self.proc.stdin.flush()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=4.0)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
        if self.proc.stdin is not None:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=1.0)
        self.proc = None


def _safe_axis(js, idx: int, default: float = 0.0) -> float:
    if 0 <= idx < js.get_numaxes():
        return float(js.get_axis(idx))
    return default


def _safe_button(js, idx: int) -> bool:
    if 0 <= idx < js.get_numbuttons():
        return bool(js.get_button(idx))
    return False


def _trigger_to_unit(raw: float) -> float:
    """pygame のトリガー軸 [-1.0(離) .. +1.0(押)] を [0.0 .. 1.0] へ変換する。"""
    return min(max((raw + 1.0) * 0.5, 0.0), 1.0)


def _read_dualsense(js, axes_map: dict[str, int], buttons_map: dict[str, int]) -> DualSenseState:
    """pygame Joystick から DualSenseState を読み取る。"""
    lx = _safe_axis(js, axes_map["lx"])
    ly = -_safe_axis(js, axes_map["ly"])  # 上倒しを +1.0 に反転
    rx = _safe_axis(js, axes_map["rx"])
    ry = -_safe_axis(js, axes_map["ry"])  # 上倒しを +1.0 に反転
    l2 = _trigger_to_unit(_safe_axis(js, axes_map["l2"], default=-1.0))
    r2 = _trigger_to_unit(_safe_axis(js, axes_map["r2"], default=-1.0))

    btn_cross = _safe_button(js, buttons_map["cross"])
    btn_triangle = _safe_button(js, buttons_map["triangle"])
    btn_create = _safe_button(js, buttons_map["create"])
    btn_ps = _safe_button(js, buttons_map["ps"])
    btn_options = _safe_button(js, buttons_map["options"])
    btn_l1 = _safe_button(js, buttons_map["l1"])
    btn_r1 = _safe_button(js, buttons_map["r1"])
    btn_dpad_up = _safe_button(js, buttons_map.get("dpad_up", -1))
    btn_dpad_down = _safe_button(js, buttons_map.get("dpad_down", -1))
    btn_touchpad = _safe_button(js, buttons_map.get("touchpad", -1))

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


def _connect_tcp(
    host: str,
    port: int,
    remote_launcher: _RemoteTeleopLauncher | None = None,
) -> socket.socket:
    """EC2 側テレオペ受信サーバーへ接続する（起動待ちリトライ付き）。"""
    while True:
        if remote_launcher is not None and not remote_launcher.is_alive():
            raise RuntimeError("EC2 側 SSH プロセスが終了したため接続を中断しました。")
        try:
            sock = socket.create_connection((host, port), timeout=3.0)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            print(f"[PS5 Client] 接続成功: {host}:{port}")
            return sock
        except OSError:
            print(f"[PS5 Client] {host}:{port} への接続待機中... (SSH トンネルと EC2 側スクリプトを確認してください)")
            time.sleep(1.5)


def _run_keyboard_mode(
    host: str,
    port: int,
    hz: float,
    remote_launcher: _RemoteTeleopLauncher | None = None,
) -> int:
    """PS5 コントローラ無しで疎通確認するための簡易キーボードモード（pygame ウィンドウ）。"""
    import pygame

    pygame.init()
    screen = pygame.display.set_mode((460, 180))
    pygame.display.set_caption("SO-101 Bimanual Keyboard Teleop (Fallback)")
    font = pygame.font.SysFont(None, 22)
    sock = _connect_tcp(host, port, remote_launcher=remote_launcher)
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
                time.sleep(0.5)
                sock = _connect_tcp(host, port, remote_launcher=remote_launcher)

            sleep_s = period - (time.monotonic() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        return 0
    finally:
        sock.close()
        pygame.quit()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mac / Windows ローカル PS5 DualSense → EC2 テレオペ入力送信クライアント"
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="接続先ホスト（SSH トンネル経由なら 127.0.0.1）")
    parser.add_argument("--port", type=int, default=8765, help="接続先 TCP ポート")
    parser.add_argument("--hz", type=float, default=60.0, help="送信周波数 [Hz]")
    parser.add_argument(
        "--axis-preset",
        choices=("auto", "mac", "windows", "windows_dinput", "linux"),
        default="auto",
        help="DualSense 軸・ボタン番号プリセット（既定: auto。Windows Bluetooth 等でズレる場合は windows_dinput）",
    )
    parser.add_argument(
        "--mapping-file",
        type=str,
        default=None,
        help="軸・ボタン番号を任意に上書きする JSON ファイルパス（例: {'axes': {...}, 'buttons': {...}}）",
    )
    parser.add_argument("--debug", action="store_true", help="EC2 へ接続せず、生軸・生ボタン番号をリアルタイム表示する")
    parser.add_argument("--keyboard", action="store_true", help="PS5 無しでキーボードから疎通テストする")

    # 1コマンド起動（SSH トンネル＋EC2 側テレオペ一括起動）オプション
    ssh_group = parser.add_argument_group("1コマンド自動起動オプション（Mac / Windows 共通）")
    ssh_group.add_argument(
        "--ssh",
        type=str,
        default=os.environ.get("TELEOP_SSH_HOST"),
        help="EC2 の SSH 接続先（例: ubuntu@13.197.136.98 または ~/.ssh/config のホスト名）。指定時はトンネル＋EC2起動を自動化",
    )
    ssh_group.add_argument(
        "--ssh-key",
        type=str,
        default=os.environ.get("TELEOP_SSH_KEY"),
        help="SSH 秘密鍵パス（例: ~/.ssh/isaac-sim-dev.pem）",
    )
    ssh_group.add_argument(
        "--remote-dir",
        type=str,
        default=os.environ.get("TELEOP_REMOTE_DIR", "~/isaac/Learning-about-NVIDIA"),
        help="EC2 上のリポジトリパス",
    )
    ssh_group.add_argument(
        "--output",
        type=str,
        default=None,
        help="EC2 側の HDF5 保存先（未指定時は日時付き自動ファイル名）",
    )
    ssh_group.add_argument(
        "--task-prompt",
        type=str,
        default=None,
        help="VLA 学習用に HDF5 へ記録するタスク言語指示テキスト",
    )
    ssh_group.add_argument(
        "--warehouse",
        type=str,
        default=None,
        help="EC2 側の背景 USD 切替（例: none / default / forklifts / local/my_warehouse/scene.usd）",
    )
    ssh_group.add_argument(
        "--warehouse-pos",
        type=str,
        default=None,
        help="EC2 側の倉庫背景オフセット 'x,y,z'（例: '1.5,-2.0,-0.78'）",
    )
    ssh_group.add_argument(
        "--warehouse-yaw",
        type=float,
        default=None,
        help="EC2 側の倉庫背景 Z 軸回転角 [deg]（例: 90）",
    )
    ssh_group.add_argument(
        "--visualizer",
        type=str,
        default="newton",
        help="EC2 側のビューア種別（既定: newton。画面不要時は none）",
    )
    ssh_group.add_argument(
        "--display",
        type=str,
        default=None,
        help="EC2 側の DISPLAY 明示指定（未指定時は DCV の X ソケットを自動検出）",
    )
    ssh_group.add_argument(
        "--presets",
        type=str,
        default="newton_mjwarp,newton_renderer",
        help="EC2 側の Isaac Lab プリセット",
    )
    ssh_group.add_argument("--no-cameras", action="store_true", help="EC2 側を3カメラ無し軽量モードで起動")
    ssh_group.add_argument("--no-record", action="store_true", help="EC2 側を録画OFFで起動")
    args = parser.parse_args(argv)

    try:
        import pygame
    except ImportError:
        print("エラー: pygame がインストールされていません。`pip install pygame` を実行してください。")
        return 1

    remote_launcher: _RemoteTeleopLauncher | None = None

    def _start_remote_if_requested() -> None:
        nonlocal remote_launcher
        if not args.ssh or args.debug:
            return
        cmd = build_remote_ssh_command(
            ssh_target=args.ssh,
            port=args.port,
            ssh_key=args.ssh_key,
            remote_dir=args.remote_dir,
            output=args.output,
            task_prompt=args.task_prompt,
            warehouse=args.warehouse,
            warehouse_pos=args.warehouse_pos,
            warehouse_yaw=args.warehouse_yaw,
            visualizer=args.visualizer,
            display=args.display,
            presets=args.presets,
            no_cameras=args.no_cameras,
            no_record=args.no_record,
        )
        remote_launcher = _RemoteTeleopLauncher(cmd)
        remote_launcher.start()
        remote_launcher.wait_until_listening()

    if args.keyboard:
        try:
            _start_remote_if_requested()
            return _run_keyboard_mode(args.host, args.port, args.hz, remote_launcher=remote_launcher)
        except (KeyboardInterrupt, RuntimeError) as exc:
            if isinstance(exc, RuntimeError):
                print(f"\nエラー: {exc}")
                return 1
            return 0
        finally:
            if remote_launcher is not None:
                remote_launcher.stop()

    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        print("エラー: PS5 コントローラ（DualSense）が見つかりません。Bluetooth または USB で接続してください。")
        pygame.quit()
        return 1

    js = pygame.joystick.Joystick(0)
    js.init()
    resolved_preset = _resolve_axis_preset(args.axis_preset)
    print(
        f"[PS5 Client] 検出コントローラ: {js.get_name()} "
        f"(軸={js.get_numaxes()}, ボタン={js.get_numbuttons()}, preset={resolved_preset})"
    )
    axes_map, buttons_map = load_controller_mapping(resolved_preset, args.mapping_file)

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

    sock: socket.socket | None = None
    try:
        _start_remote_if_requested()
        sock = _connect_tcp(args.host, args.port, remote_launcher=remote_launcher)
        period = 1.0 / max(args.hz, 1.0)
        print(
            "[PS5 Client] 送信開始 (60 Hz)\n"
            "  左スティック=左腕XY / L1+左スティック=左腕Z・回転 / L2=左グリッパ\n"
            "  右スティック=右腕XY / R1+右スティック=右腕Z・回転 / R2=右グリッパ\n"
            "  Options=成功保存＆リセット / Create=破棄＆リセット / Touchpad=ホーム復帰 / PS=一時停止"
        )
        last_print_t = 0.0
        while True:
            t0 = time.monotonic()
            if remote_launcher is not None and not remote_launcher.is_alive():
                print("\n[PS5 Client] EC2 側プロセスが終了したためクライアントを終了します。")
                return 0
            pygame.event.pump()
            state = _read_dualsense(js, axes_map, buttons_map)
            try:
                sock.sendall(state.to_json_line())
            except OSError:
                print("\n[PS5 Client] 接続が切れました。再接続します...")
                sock.close()
                time.sleep(0.5)
                sock = _connect_tcp(args.host, args.port, remote_launcher=remote_launcher)

            now = time.monotonic()
            if now - last_print_t >= 0.5:
                print(
                    f"\r[PS5 Client] L=({state.lx:+.2f},{state.ly:+.2f},L2={state.l2:.2f}) "
                    f"R=({state.rx:+.2f},{state.ry:+.2f},R2={state.r2:.2f})   ",
                    end="",
                    flush=True,
                )
                last_print_t = now

            sleep_s = period - (time.monotonic() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        print("\n[PS5 Client] 終了します。")
        return 0
    except RuntimeError as exc:
        print(f"\nエラー: {exc}")
        return 1
    finally:
        if sock is not None:
            sock.close()
        if remote_launcher is not None:
            remote_launcher.stop()
        pygame.quit()


if __name__ == "__main__":
    raise SystemExit(main())
