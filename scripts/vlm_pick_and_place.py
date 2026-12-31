"""VLM 3 層ハイブリッド / Pure LLM ピック＆プレース統合実行スクリプト。

本リポジトリ標準の ``launch_simulation``（Newton MJWarp + Newton Renderer）で起動します。
詳細な実行例は ``docs/RUNBOOK.md`` または ``Makefile``（``make vlm``, ``make vlm-agent`` 等）を参照してください。
"""

from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time
from collections.abc import Callable

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.cli import load_external_tasks


# ---------------------------------------------------------------------------
# 1. CLI 引数・設定・シナリオ解決
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VLM連携によるピック＆プレース検証スクリプト（タスク指定／YAMLシナリオ対応）")

    # モデル・タスク・シナリオ設定
    parser.add_argument("--checkpoint", type=str, default=None, help="学習済み強化学習モデル（.pt）のパス")
    parser.add_argument("--task", type=str, default="IsaacTutorial-Place-Ball-VLM-SO101", help="タスク名（--scenario 未指定時に使用）")
    parser.add_argument(
        "--scenario",
        type=str,
        default=None,
        help="YAMLシナリオファイルまたは短縮名（例: scenarios/three_color_boxes.yaml / nut / screw / shapes_cube）",
    )
    parser.add_argument("--list_scenarios", action="store_true", help="利用可能なシナリオ一覧を表示して終了する")
    parser.add_argument("--box_height", type=float, default=None, help="シナリオ内の箱の高さを一時上書き [m]（例: 0.10）")
    parser.add_argument("--object_shape", type=str, default=None, help="シナリオ内の主対象形状を一時上書き（ball/cube/cylinder/cone/triangular_pyramid/nut/screw）")
    parser.add_argument("--object_diameter", type=float, default=None, help="シナリオ内の主対象サイズ（直径）を一時上書き [m]")

    # 背景 USD 設定（工場・倉庫シーン取り込み用）
    parser.add_argument(
        "--background_usd",
        type=str,
        default=None,
        help="工場・倉庫などの見た目専用背景 USD パスまたはプリセット（warehouse / forklifts / none / ローカルUSDパス）",
    )
    parser.add_argument("--background_pos", type=str, default=None, help="背景 USD の配置オフセット 'x,y,z' [m]（例: '0,0,-0.78'）")
    parser.add_argument("--background_yaw_deg", type=float, default=None, help="背景 USD の Z 軸回転角度 [deg]")
    parser.add_argument("--background_scale", type=str, default=None, help="背景 USD のスケール（単一数値または 'sx,sy,sz'、例: '1.0'）")
    parser.add_argument(
        "--hide_desk",
        action="store_true",
        default=False,
        help="背景 USD 側に机がある場合、既存の机の見た目だけを非表示にして物理天板のみ残す",
    )

    # VLM・検出器設定
    parser.add_argument(
        "--vlm_provider",
        type=str,
        default="auto",
        choices=("auto", "ollama", "gemini", "openai"),
        help="VLMプロバイダ（auto / ollama / gemini / openai。auto は URL・モデル名から自動判定）",
    )
    parser.add_argument("--vlm_url", type=str, default="http://localhost:11434/api/chat", help="VLM API の URL（gemini / openai 時は未指定で公式エンドポイントを使用）")
    parser.add_argument("--vlm_model", type=str, default=None, help="使用する VLM モデル名（未指定時: ollama=gemma4:12b, gemini=gemini-robotics-er-2-preview, openai=gpt-4o）")
    parser.add_argument("--mock_vlm", action="store_true", help="VLMを呼ばず、環境が把握している空きスロットで動作テストする")
    parser.add_argument(
        "--detector",
        type=str,
        default="auto",
        choices=("auto", "yolo", "rgb"),
        help="机上・トレー内物体検出バックエンド（auto=ultralytics導入済みならYOLO-World/未導入時はRGB, yolo=YOLO-World強制, rgb=純RGB）",
    )
    parser.add_argument("--detector_model", type=str, default="yolov8s-worldv2.pt", help="YOLO-World 検出モデル名または重みパス（既定: yolov8s-worldv2.pt）")
    parser.add_argument("--detector_device", type=str, default="cpu", help="YOLO 検出器の実行デバイス（既定: cpu で VRAM 消費 0 MB。cuda / 0 なども指定可）")
    parser.add_argument("--vlm_every_turn", action="store_true", help="毎ターン VLM に番号選択を問い合わせる旧モードを有効化（既定は初回 VLM プランニング＋自律実行の案 3）")

    # 実行モード・指示・リトライ設定
    parser.add_argument("--closed_loop", action="store_true", help="Phase 5 クローズドループモード（VLM状況判断→原子スキル実行→失敗時自動リカバリ→完了確認）を有効化する")
    parser.add_argument("--pure_llm", action="store_true", help="Pure LLM ツール呼び出しモード（RL モデルを使わず、LLM が move_eef/set_gripper 等を直接呼んで制御する）")
    parser.add_argument("--tool_calling", action="store_true", help="統一 Function Calling モード（--checkpoint 指定時は RL ツール有効、未指定時は RL なしで実行）")
    parser.add_argument("--max_llm_turns", type=int, default=12, help="Pure LLM / Function Calling モード時の最大対話ターン数")
    parser.add_argument("--instruction", type=str, default=None, help="クローズドループ実行時の自然文指示（未指定時は対話入力。例: '赤いボールを箱に入れて'）")
    parser.add_argument("--max_retries", type=int, default=3, help="クローズドループ実行時の失敗リトライ上限回数")
    parser.add_argument("--simulate_drop", action="store_true", help="リカバリ検証用: 初回把持直後に故意に落下させて自動リトライ動作を確認する")
    parser.add_argument("--target_box", type=str, default=None, help="MultiBox時の投入先箱の色（red/blue/yellow または 赤/青/黄、自然文も可。'prompt' で毎エピソード対話入力）")
    parser.add_argument("--interactive", action="store_true", help="各エピソード開始前にターミナルから投入先の箱の色を対話指示する")

    # エピソード・動画・プリセット設定
    parser.add_argument("--episodes", type=int, default=5, help="テストするエピソード数")
    parser.add_argument("--video", action="store_true", default=False, help="推論実行時の動画を録画する")
    parser.add_argument("--video_length", type=int, default=900, help="録画する動画の長さ（ステップ数、既定 900 = 30秒）")
    parser.add_argument("--video_interval", type=int, default=None, help="録画間隔（ステップ数）")
    parser.add_argument("--video_folder", type=str, default=None, help="動画保存先のベースディレクトリ（未指定時はチェックポイントの親ディレクトリ）")
    parser.add_argument("--hold_after_finish", type=float, default=3.0, help="エピソード終了後に最終盤面を保持・描画する秒数（既定 3.0秒、0 で無効化）")
    parser.add_argument("--presets", default="newton_mjwarp,newton_renderer", help="カンマ区切りのプリセット")

    add_launcher_args(parser)
    args, unknown = parser.parse_known_args(argv)
    for token in unknown:
        if token.startswith("presets="):
            args.presets = token.removeprefix("presets=")
        else:
            parser.error(f"不明な引数です（カンマの前後にスペースを入れないでください）: {token}")
    return args


def _print_available_scenarios() -> int:
    from isaaclab_tutorial.scenarios import list_scenarios, load_scenario

    paths = list_scenarios()
    if not paths:
        print("シナリオが見つかりませんでした。")
        return 0
    print("利用可能なシナリオ一覧:")
    for p in paths:
        sc = load_scenario(p)
        print(f"  - {sc.name:<28s} ({p.relative_to(p.parents[1])}): {sc.description}")
    return 0


def _configure_env_vars(args: argparse.Namespace) -> None:
    """既定の VLM モデルを補完し、環境変数へ設定を反映する。"""
    if args.vlm_model is None:
        default_models = {
            "gemini": "gemini-robotics-er-2-preview",
            "openai": "gpt-4o",
        }
        args.vlm_model = default_models.get(args.vlm_provider, "gemma4:12b")

    os.environ["SO101_VLM_MODE"] = "mock" if args.mock_vlm else "auto"
    os.environ["SO101_VLM_PROVIDER"] = args.vlm_provider
    os.environ["SO101_VLM_URL"] = args.vlm_url
    os.environ["SO101_VLM_MODEL"] = args.vlm_model

    if args.background_usd is not None:
        os.environ["SO101_BACKGROUND_USD"] = args.background_usd
    if args.background_pos is not None:
        os.environ["SO101_BACKGROUND_POS"] = args.background_pos
    if args.background_yaw_deg is not None:
        os.environ["SO101_BACKGROUND_YAW_DEG"] = str(args.background_yaw_deg)
    if args.background_scale is not None:
        os.environ["SO101_BACKGROUND_SCALE"] = args.background_scale
    if args.hide_desk:
        os.environ["SO101_HIDE_DESK"] = "1"
    if args.target_box and args.target_box != "prompt":
        os.environ["SO101_TARGET_BOX"] = args.target_box


def _parse_vec3_arg(raw: str | None, *, flag: str, allow_scalar: bool = False) -> tuple[float, float, float] | None:
    if raw is None:
        return None
    parts = [float(tok.strip()) for tok in raw.split(",")]
    if allow_scalar and len(parts) == 1:
        return (parts[0], parts[0], parts[0])
    if len(parts) == 3:
        return (parts[0], parts[1], parts[2])
    expected = "単一数値または 'sx,sy,sz'" if allow_scalar else "'x,y,z' の 3 数値"
    raise ValueError(f"{flag} は {expected} で指定してください: {raw!r}")


def _load_scenario_with_overrides(args: argparse.Namespace):
    """--scenario 指定時に YAML を読み込み、CLI 上書きを適用して返す。"""
    if not args.scenario:
        return None
    from isaaclab_tutorial.scenarios import apply_cli_overrides, load_scenario

    bg_pos = _parse_vec3_arg(args.background_pos, flag="--background_pos")
    bg_scale = _parse_vec3_arg(args.background_scale, flag="--background_scale", allow_scalar=True)
    scenario = load_scenario(args.scenario)
    scenario = apply_cli_overrides(
        scenario,
        box_height=args.box_height,
        object_shape=args.object_shape,
        object_diameter=args.object_diameter,
        background_usd=args.background_usd,
        background_pos=bg_pos,
        background_yaw_deg=args.background_yaw_deg,
        background_scale=bg_scale,
        hide_desk=True if args.hide_desk else None,
    )
    print(f"[Scenario] {scenario.name}: {scenario.description}")
    return scenario


def _build_env_and_agent_cfg(args: argparse.Namespace, scenario):
    """シナリオまたはタスク名から env_cfg / agent_cfg を構築する。"""
    load_external_tasks()
    from isaaclab_tasks.utils.hydra import resolve_presets
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    import isaaclab_tutorial.tasks  # noqa: F401

    presets = [p.strip() for p in args.presets.split(",") if p.strip()]
    is_agent_mode = bool(args.closed_loop or args.pure_llm or args.tool_calling)

    if scenario is not None:
        from isaaclab_tutorial.tasks.place_vial.config.so101.worktable_env_cfg import build_worktable_env_cfg

        env_cfg = resolve_presets(
            build_worktable_env_cfg(
                scenario,
                closed_loop=is_agent_mode,
                enable_wrist_camera=is_agent_mode,
            ),
            presets,
        )
        agent_cfg = load_cfg_from_registry("IsaacTutorial-Worktable-SO101", "rsl_rl_cfg_entry_point")
    else:
        env_cfg = resolve_presets(load_cfg_from_registry(args.task, "env_cfg_entry_point"), presets)
        agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
        if is_agent_mode:
            env_cfg.terminations.ball_dropped = None
            env_cfg.terminations.ball_out_of_bounds = None
            env_cfg.terminations.time_out = None
            env_cfg.rewards.ball_lost = None

    if hasattr(env_cfg, "play_mode"):
        env_cfg.play_mode()
    if getattr(args, "device", None):
        env_cfg.sim.device = args.device
    return env_cfg, agent_cfg


# ---------------------------------------------------------------------------
# 2. ビューア描画・対話プロンプト・ユーザー介入ハンドラ
# ---------------------------------------------------------------------------


def _render_initial_frames(raw_env, num_frames: int = 5) -> None:
    """リセット直後のシーンをビューアへ描画し、入力待ち前に盤面を確認できるようにする。"""
    for _ in range(num_frames):
        if not raw_env.sim.is_running():
            break
        raw_env.sim.render()


def _hold_and_render_after_finish(raw_env, seconds: float = 3.0, *, skills=None) -> bool:
    """エピソード終了後、最終盤面を ``seconds`` 秒間（既定 3 秒）描画・録画保持する。"""
    if seconds <= 0.0:
        return True
    print(f"[描画保持] 終了後の最終盤面を {seconds:.1f} 秒間表示します...")
    if skills is not None and hasattr(skills, "hold_and_render"):
        st = skills.hold_and_render(duration_s=seconds)
        return bool(st.ok)
    deadline = time.monotonic() + float(seconds)
    while time.monotonic() < deadline:
        if not raw_env.sim.is_running():
            return False
        raw_env.sim.render()
        time.sleep(1.0 / 30.0)
    return True


def _prompt_while_rendering(raw_env, prompt: str) -> str | None:
    """メインスレッドでビューア描画を継続しながら、別スレッドで標準入力を受け取る。

    Newton ビューアのカメラ回転・ズーム操作をブロックせずにターミナルから指示を入力できる。
    EOF またはビューア終了時は ``None`` を返す。
    """
    sys.stdout.write(prompt)
    sys.stdout.flush()

    result_queue: queue.Queue[str | None] = queue.Queue(maxsize=1)

    def _reader() -> None:
        try:
            line = sys.stdin.readline()
        except Exception:
            result_queue.put(None)
            return
        result_queue.put(None if line == "" else line.strip())

    threading.Thread(target=_reader, name="vlm-stdin-reader", daemon=True).start()

    while raw_env.sim.is_running():
        try:
            return result_queue.get_nowait()
        except queue.Empty:
            pass
        raw_env.sim.render()
        time.sleep(1.0 / 30.0)
    return None


def _make_limit_reached_handler(raw_env) -> Callable[[dict], str]:
    def _on_limit_reached(info: dict) -> str:
        kind = info.get("kind", "limit")
        reason = info.get("reason", "")
        completed = info.get("completed", 0)
        retries = info.get("retries", 0)
        print(f"\n[継続判断] ({kind}) {reason} (完了={completed}, リトライ={retries})")
        while True:
            ans = _prompt_while_rendering(
                raw_env,
                "操作を選んでください ([c]継続 / [r]盤面そのまま再指示 / [n]リセットして次へ / [q]終了) > ",
            )
            if ans is None:
                return "quit"
            low = ans.strip().lower()
            if low in ("c", "continue", "y", "yes", "継続"):
                return "continue"
            if low in ("r", "reprompt", "retry", "再指示", "再入力"):
                return "reprompt"
            if low in ("n", "next", "reset", "リセット"):
                return "reset"
            if low in ("q", "quit", "exit", "終了"):
                return "quit"
            print("c / r / n / q のいずれかを入力してください。")

    return _on_limit_reached


def _make_slot_uncertain_handler(raw_env) -> Callable[[dict], dict]:
    short_map = {"tl": "top_left", "tr": "top_right", "bl": "bottom_left", "br": "bottom_right"}

    def _on_slot_uncertain(info: dict) -> dict:
        box_id = info.get("box_id", "box")
        box_shape = info.get("box_shape", "square")
        valid_slots = list(info.get("valid_slots") or ())
        suggested = info.get("suggested_slot", "")
        rgb_occ = info.get("rgb_occupancy") or {}
        reason = info.get("reason", "")
        slot_hint = "1/2/3/4" if box_shape == "rectangle" else "tl/tr/bl/br"
        print(
            f"\n[空きスロット任意介入] box={box_id} の空きスロット判断が曖昧です\n"
            f"  理由: {reason}\n"
            f"  RGB 占有率: {rgb_occ} / 推奨={suggested}"
        )
        while True:
            ans = _prompt_while_rendering(
                raw_env,
                f"投入先を指定してください ([{slot_hint}]スロット指定 / [a/Enter]推奨 '{suggested}' で投入 / [r]机上へ戻す / [q]終了) > ",
            )
            if ans is None:
                return {"action": "quit"}
            low = ans.strip().lower()
            if low in ("", "a", "auto", "y", "yes"):
                return {"action": "auto"}
            if low in ("r", "release", "return", "戻す"):
                return {"action": "release"}
            if low in ("q", "quit", "exit", "終了"):
                return {"action": "quit"}
            resolved = short_map.get(low, low)
            if resolved in valid_slots:
                return {"action": "slot", "slot_key": resolved}
            print(f"{slot_hint} / a / r / q のいずれかを入力してください。")

    return _on_slot_uncertain


# ---------------------------------------------------------------------------
# 3. モード別エピソード実行ループ
# ---------------------------------------------------------------------------


def _run_agent_episodes(
    raw_env,
    skills,
    agent,
    args: argparse.Namespace,
    *,
    prompt_template: str,
    format_start: Callable[[int, str], str],
    format_result: Callable[[int, object], str],
) -> int:
    """Pure LLM / 主軸 VLM+RL で共通のエピソード実行ループ。"""
    for ep in range(args.episodes):
        skills.reset_episode()
        _render_initial_frames(raw_env, num_frames=5)
        if not raw_env.sim.is_running():
            break

        pending_instruction = args.instruction
        while True:
            if pending_instruction:
                instruction = pending_instruction
                pending_instruction = None
            else:
                user_in = _prompt_while_rendering(
                    raw_env,
                    prompt_template.format(ep=ep + 1, total=args.episodes),
                )
                if user_in is None:
                    return 0
                if not user_in:
                    continue
                if user_in.lower() in ("q", "quit", "exit"):
                    print("終了します。")
                    return 0
                instruction = user_in

            print(format_start(ep + 1, instruction))
            result = agent.run_instruction(instruction)
            print(format_result(ep + 1, result))

            if result.status == "stopped":
                return 0
            if result.status == "reset":
                print("[盤面リセット] 盤面を初期化して次の指示入力へ戻ります。")
                skills.reset_episode()
                _render_initial_frames(raw_env, num_frames=5)
                continue
            if result.status in ("rejected", "reprompt", "vlm_error"):
                print(f"[再指示のお願い] {result.reason}")
                continue
            if not _hold_and_render_after_finish(raw_env, args.hold_after_finish, skills=skills):
                return 0
            break
    return 0


def _run_legacy_open_loop(
    raw_env,
    vec_env,
    policy,
    args: argparse.Namespace,
    *,
    interactive_box: bool,
    is_multi_box_task: bool,
) -> int:
    """旧オープンループモード（--interactive / --target_box 用）。"""
    import torch

    from isaaclab_tutorial.perception import ask_local_vlm_target_box, resolve_target_box_color

    def _resolve_box_with_vlm(instruction: str) -> tuple[str | None, str]:
        if args.mock_vlm or "overhead_camera" not in raw_env.scene.sensors:
            try:
                return resolve_target_box_color(instruction), "モック判定"
            except ValueError as err:
                return None, f"モック判定で色を理解できませんでした（赤/青/黄を含めて入力してください）: {err}"
        raw_env.scene.sensors["overhead_camera"].update(dt=raw_env.step_dt)
        rgb = raw_env.scene.sensors["overhead_camera"].data.output["rgb"].torch
        try:
            return ask_local_vlm_target_box(
                rgb,
                instruction=instruction,
                vlm_url=args.vlm_url,
                vlm_model=args.vlm_model,
            )
        except Exception as err:
            return None, f"VLM 呼び出しに失敗しました（モック自動切替無効）: {err}"

    for ep in range(args.episodes):
        vec_env.reset()
        obs = vec_env.get_observations()
        _render_initial_frames(raw_env, num_frames=5)
        if not raw_env.sim.is_running():
            break

        if interactive_box:
            while True:
                user_in = _prompt_while_rendering(
                    raw_env,
                    f"\n[エピソード {ep + 1}/{args.episodes}] 投入先の箱を自由に指示してください（例: あお / 一番左の箱 / 赤にいれて、qで終了）> ",
                )
                if user_in is None:
                    return 0
                if not user_in:
                    continue
                if user_in.lower() in ("q", "quit", "exit"):
                    print("終了します。")
                    return 0
                color_key, reason = _resolve_box_with_vlm(user_in)
                if color_key is None:
                    print(f"[再指示のお願い] {reason}")
                    continue
                raw_env._so101_target_box = color_key
                print(f"[指示確定] 投入先の箱 = {color_key}（理由: {reason}）")
                break
        elif is_multi_box_task and args.target_box and args.target_box != "prompt":
            color_key, reason = _resolve_box_with_vlm(args.target_box)
            if color_key is None:
                print(f"[再指示のお願い] 指示「{args.target_box}」は実行できません: {reason}")
                return 1
            raw_env._so101_target_box = color_key
            print(f"[指示確定] 投入先の箱 = {color_key}（理由: {reason}）")

        active_box_label = getattr(raw_env, "_so101_target_box", os.environ.get("SO101_TARGET_BOX", "default"))
        print(f"\n=== エピソード {ep + 1}/{args.episodes} 開始 (target_box={active_box_label}) ===")
        done = False
        step = 0
        while not done and raw_env.sim.is_running():
            with torch.inference_mode():
                actions = policy(obs)
            obs, _, dones, _ = vec_env.step(actions)
            done = bool(dones[0].item())
            step += 1
        print(f"=== エピソード {ep + 1} 終了 (ステップ数: {step}) ===")
        if not _hold_and_render_after_finish(raw_env, args.hold_after_finish):
            break
    return 0


# ---------------------------------------------------------------------------
# 4. エントリーポイント
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    from isaaclab_tutorial.perception.vlm_client import load_dotenv_if_present

    load_dotenv_if_present()
    args = _parse_args(argv)
    if args.list_scenarios:
        return _print_available_scenarios()

    if not args.checkpoint and not (args.pure_llm or args.tool_calling):
        print("エラー: --checkpoint を指定してください（例: --checkpoint models/model_latest.pt）", file=sys.stderr)
        return 2

    _configure_env_vars(args)
    scenario = _load_scenario_with_overrides(args)
    is_multi_box_task = scenario.is_multi_box if scenario is not None else ("MultiBox" in args.task)
    default_interactive = scenario.default_interactive if scenario is not None else is_multi_box_task
    interactive_box = args.interactive or (args.target_box == "prompt") or (
        default_interactive and args.target_box is None and "SO101_TARGET_BOX" not in os.environ and sys.stdin.isatty()
    )

    env_cfg, agent_cfg = _build_env_and_agent_cfg(args, scenario)
    from isaaclab_rl.entrypoints.common import apply_video_recording, pre_launch_video_config

    pre_launch_video_config(env_cfg, args)

    with launch_simulation(env_cfg, args):
        import torch

        from isaaclab.envs import ManagerBasedRLEnv
        from isaaclab_rl.rsl_rl import (
            RslRlVecEnvWrapper,
            check_rsl_rl_version,
            create_rsl_rl_runner,
            handle_deprecated_rsl_rl_cfg,
        )

        if args.video:
            video_log_dir = args.video_folder or (
                os.path.dirname(os.path.abspath(args.checkpoint)) if args.checkpoint else "outputs/vlm_videos"
            )
            apply_video_recording(
                env_cfg,
                log_dir=video_log_dir,
                args_cli=args,
                subdir="play",
                checkpoint_path=args.checkpoint,
            )

        raw_env = ManagerBasedRLEnv(env_cfg)
        vec_env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
        try:
            if (args.pure_llm or args.tool_calling) and not args.checkpoint:
                action_dim = vec_env.num_actions
                policy = lambda _obs: torch.zeros((raw_env.num_envs, action_dim), device=raw_env.device)
            else:
                agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
                runner = create_rsl_rl_runner(vec_env, agent_cfg)
                runner.load(args.checkpoint)
                policy = runner.get_inference_policy(device=raw_env.device)

            # モード 1: Pure LLM（RL なし・直接 EEF / グリッパー制御）
            if args.pure_llm or (args.tool_calling and not args.checkpoint):
                from isaaclab_tutorial.planning import PureLLMToolAgent, RobotSkills

                skills = RobotSkills(vec_env, raw_env, policy)
                agent = PureLLMToolAgent(
                    skills,
                    vlm_url=args.vlm_url,
                    vlm_model=args.vlm_model,
                    vlm_provider=args.vlm_provider,
                    mock_vlm=args.mock_vlm,
                    max_turns=args.max_llm_turns,
                    on_limit_reached=_make_limit_reached_handler(raw_env),
                )
                return _run_agent_episodes(
                    raw_env,
                    skills,
                    agent,
                    args,
                    prompt_template="\n[PureLLM {ep}/{total}] 指示を入力してください（qで終了）> ",
                    format_start=lambda ep, _inst: f"\n=== エピソード {ep}/{args.episodes} PureLLM 開始 (model={args.vlm_model}) ===",
                    format_result=lambda ep, r: (
                        f"=== エピソード {ep} 結果: status={r.status} "
                        f"(turns={r.turns}, tool_calls={r.tool_calls}, 理由={r.reason}) ==="
                    ),
                )

            # モード 2: 主軸 VLM+RL（--closed_loop / --tool_calling --checkpoint 共通）
            if args.closed_loop or args.tool_calling:
                from isaaclab_tutorial.planning import RobotSkills, SimpleRobotAgent

                skills = RobotSkills(vec_env, raw_env, policy)
                agent = SimpleRobotAgent(
                    skills,
                    vlm_url=args.vlm_url,
                    vlm_model=args.vlm_model,
                    vlm_provider=args.vlm_provider,
                    mock_vlm=args.mock_vlm,
                    max_retries=args.max_retries,
                    max_turns=args.max_llm_turns,
                    simulate_drop_once=args.simulate_drop,
                    on_limit_reached=_make_limit_reached_handler(raw_env),
                    on_slot_uncertain=_make_slot_uncertain_handler(raw_env),
                    detector=args.detector,
                    detector_model=args.detector_model,
                    detector_device=args.detector_device,
                    plan_once=not args.vlm_every_turn,
                )
                return _run_agent_episodes(
                    raw_env,
                    skills,
                    agent,
                    args,
                    prompt_template="\n[VLM+RL {ep}/{total}] 指示を入力してください（例: 赤を2個、青を2個入れて、qで終了）> ",
                    format_start=lambda ep, inst: (
                        f"\n=== エピソード {ep}/{args.episodes} VLM+RL 開始 "
                        f"(provider={args.vlm_provider}, model={args.vlm_model}, "
                        f"detector={agent.detector.name}, plan_once={agent.plan_once}, 指示={inst}) ==="
                    ),
                    format_result=lambda ep, r: (
                        f"=== エピソード {ep} 結果: status={r.status} "
                        f"(turns={r.turns}, 完了={r.completed_placements}, "
                        f"リトライ={r.retries}, 理由={r.reason}) ==="
                    ),
                )

            # モード 3: 旧オープンループ実行
            return _run_legacy_open_loop(
                raw_env,
                vec_env,
                policy,
                args,
                interactive_box=interactive_box,
                is_multi_box_task=is_multi_box_task,
            )
        finally:
            vec_env.close()


if __name__ == "__main__":
    raise SystemExit(main())
