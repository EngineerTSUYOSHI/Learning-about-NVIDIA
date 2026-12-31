---
name: repo
type: repo
agent: CodeActAgent
---

# OpenHands Repository Guide (`Learning-about-NVIDIA`)

このリポジトリは NVIDIA Isaac Lab 3.0.0（Newton MJWarp バックエンド）上で動作する **SO-101 単腕 RL・手首カメラ蒸留・VLM 3 層ハイブリッド制御** の開発リポジトリです。
詳細コンテキストはルートの `AGENTS.md`、進行中の改修計画は `ToDo.md`、標準コマンドは `docs/RUNBOOK.md` と `Makefile` を参照してください。

## 必須ルール
- 回答・コミット方針の説明・ドキュメントは **日本語** で記述する。
- 作業対象ブランチは **`develop`**（`main` は公式原本として変更しない）。
- 単腕 RL ＋ VLM 系統（制御 30 Hz / 描画 60 FPS）に専念する（テレオペ関連は `archive/teleop-and-bimanual` ブランチに退避済み）。
- ユーザーの明示的な許可なしに不要なファイル削除や大規模な破壊的変更を行わないこと。

## 環境・Isaac Lab 3.0.0（Newton）の制約
- **GPU**: AWS EC2 Tesla T4（VRAM 15 GB）。並列学習は `--num_envs 2048` 程度が安全上限。
- **プリセットの使い分け**:
  - 状態タスク（`IsaacTutorial-Place-Ball-SO101`、カメラ無し）: **`presets=newton_mjwarp` のみ**（`newton_renderer` を付けるとエラー）。
  - カメラ付き VLM / ワークテーブル / 蒸留タスク（`IsaacTutorial-Worktable-SO101`, `IsaacTutorial-Place-Ball-VLM-SO101`, `IsaacTutorial-Place-Ball-MultiBox-SO101`, `IsaacTutorial-Place-Ball-SO101-Camera`）: **`presets=newton_mjwarp,newton_renderer`**。
- **アーキテクチャ構成**:
  - `src/isaaclab_tutorial/perception/`（カメラ幾何・VLM クライアント）、`control/`（FK テーブル・軌道生成）、`planning/`（状態機械・原子スキル・クローズドループプランナー）、`scenarios/`（YAML ローダー）
  - シナリオ YAML は `scenarios/` 配下（`make scenarios` で一覧確認）。汎用環境は `tasks/place_vial/config/so101/worktable_env_cfg.py`。
  - 実行コマンド例: `make vlm` / `make vlm-scenario SCENARIO=nut` / `make vlm-agent SCENARIO=multi_color_balls`。
- **Newton MJWarp の制約**:
  - `replicate_physics=False` および 1 プロセス内での異種プリミティブ形状（Sphere / Cube / Cylinder）混在は `SolverMuJoCo` 非対応。複数形状の学習は交互サイクル学習で行う。
  - `with launch_simulation(env_cfg, args):` の中で `isaaclab.envs` を遅延 import すること（起動前 import 禁止）。
  - 状態書き込みは `write_root_pose_to_sim_index` / `write_joint_position_to_sim_index` / `set_masses_index` / `set_inertias_index` を使用する。
  - RSL-RL 3.x のランナー生成時は `handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())` の後に `create_rsl_rl_runner(vec_env, agent_cfg)` を呼ぶこと。
- **ローカル VLM（Ollama）**:
  - `gemma4:12b` 使用時は `"think": False` と十分な HTTP タイムアウト（90 秒）を付与すること。
- **GUI（NICE DCV）**:
  - X11 表示が必要な場合は `DISPLAY=:1 XAUTHORITY=/run/user/1000/gdm/Xauthority` を使用する。

## テスト・検証コマンド
- CPU 単体テスト（GPU 不要・数秒）:
  `make test`（`tests/test_closed_loop.py tests/test_scenarios.py tests/test_vlm_hybrid.py tests/test_vlm_providers.py tests/test_pure_llm_agent.py`）
- 構文チェック:
  `uv run python -m py_compile <modified_files>`
- 最新学習済みモデル: `models/model_latest.pt`（2〜7 cm・広範囲・3 形状・プレグラスプ開始対応）
