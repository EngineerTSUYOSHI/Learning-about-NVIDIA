# AGENTS.md — AI エージェント向けリポジトリコンテキスト

このファイルは、新しいセッションや別ブランチで作業を始める AI エージェントに対して、**「このリポジトリで何を目指しているか・ブランチごとの方針と仕様の違い・環境制約・主要ファイル」** を 1 ページで伝えるためのコンテキスト資料です。

> **重要（AI への最初の確認事項）**:
> 現在の統合開発ブランチは **`develop`** です（`main` は NVIDIA 公式チュートリアルの原本として触らずに維持）。
> `develop` は **「単腕 SO-101 強化学習（RL）・手首カメラ蒸留・VLM 3 層ハイブリッド（制御 30 Hz / 描画 60 FPS）」** に特化しています。過去のテレオペ・双腕模倣学習コード一式は `archive/teleop-and-bimanual` ブランチに退避済みです。

---

## 1. プロジェクトの目的と現在の主軸

- **ベース**: NVIDIA 公式 Isaac Lab チュートリアル（単腕 SO-101 バイアル把持）をフォーク・拡張したリポジトリ。
- **現在の主軸（最優先）**:
  - **`develop` ブランチ上の強化学習（RL）系統（単腕 SO-101・制御 30 Hz / 描画 60 FPS）** を使い、下記の **レベル分けされたゴール** の検証と、**手首カメラ蒸留・実機移行** を進めること。
  - 単体 RL だけでなく、必要に応じて **3 層ハイブリッド制御（VLM で状況判断・計画 ＋ 関数で空間移動 ＋ RL/蒸留モデルで把持特化）** を組み合わせて課題をクリアする方針。
  - 将来の実機実行・VLA 学習は別リポジトリへ分離する方針（本リポジトリは Sim・RL・蒸留・自動データ生成に専念）。

---

## 2. 現在目指しているレベル別ゴール（RL 検証ロードマップ）

詳細の設計背景は [docs/question.md](docs/question.md) および [docs/修正内容まとめ.md](docs/修正内容まとめ.md) を参照。

### ボールの課題レベル
| レベル | 内容 | 位置づけ |
|---|---|---|
| **Lv1** | 直径 5cm のボールを箱の空きスペースへ配置する | 基礎検証 |
| **Lv2** | 直径 1〜6cm のランダムなサイズのボールを箱の空きスペースへ配置する | サイズ汎化 |
| **Lv3** | アームが届くランダムな場所に配置したボールを箱の空きスペースへ配置する | 位置汎化 |
| **Lv4** | 複数の色のボールから、指定した色のボールを箱へ入れる | **★最低達成目標** |
| **Lv5** | ボール以外の形状（四角・三角・星型など）を箱のスペースへ配置する | 異形状汎化 |

### 箱の課題レベル
| レベル | 内容 |
|---|---|
| **Lv1** | 10〜12cm の正方形の箱 |
| **Lv2** | 20cm の正方形の箱 |
| **Lv3** | アームが届く範囲でランダムな位置 |

### RL 系統で採用している 3 層ハイブリッドの役割分担（`ball_pick_ver4`）
- **① VLM（大脳・状況判断）**: 全体カメラから「対象ボールの位置・色」「箱の空きスペース」「必要持ち上げ高さ」を判断（ローカル VLM `qwen2.5vl:7b` 等）。
- **② 関数軌道制御（空間移動）**: 等速軌道追従（`_so101_vlm_cmd_q`＋FK テーブル）でボール真上への接近・垂直上昇・水平運搬・降下・リリースを実行。
- **③ 強化学習モデル（把持特化・RSL-RL PPO）**: 目の前（爪の下）にある物体を滑らず弾かずに掴んで持ち上げるスキルに特化。

---

## 3. ブランチ構成と系統ごとの仕様対比

- **`develop`（★現在の統合メインブランチ）**: 単腕 RL（30 Hz 制御 / 60 FPS 描画）＋ 手首カメラ蒸留 ＋ VLM 3 層ハイブリッド。今後の拡張は原則ここから分岐・集約する。
- **`main`**: NVIDIA 公式チュートリアル原本（基準線として変更しない）。
- **`archive/teleop-and-bimanual`**: 双腕・単腕テレオペおよび模倣学習（ACT / LeRobot 変換）コード一式の退避ブランチ。
- **`ball_pick` 〜 `ball_pick_ver4` / `bimanual_teleop`**: 過去履歴ブランチ。

| 項目 | `develop`（単腕 RL・蒸留・VLM ハイブリッド） | `main`（公式原本） |
|---|---|---|
| **目的** | 単腕 SO-101 の強化学習（RL）・手首カメラ蒸留・VLM 3 層ハイブリッド・自動データ生成 | NVIDIA 公式チュートリアル原本（バイアル把持） |
| **ロボット構成** | 単腕 SO-101（1 台） | 単腕 SO-101（1 台） |
| **制御・描画周波数** | **制御 30 Hz / 描画 60 FPS**（`sim.dt = 1/120`, `decimation = 4`, `render_interval = 2`） | 制御・描画 30 Hz |
| **アクション表現** | 相対関節位置（`RelativeJointPositionActionCfg`・6 次元） | 相対関節位置（6 次元） |
| **学習手法** | 強化学習（RSL-RL PPO）＋ 手首カメラ蒸留 | PPO ＋ 蒸留 |

---

## 4. 開発・実行環境の前提（AI が誤解しやすい点）

| 環境 | 役割 | 制約・注意点 |
|---|---|---|
| **ローカル PC（Mac / 仕事用 Windows）** | コード閲覧・編集、Git 操作 | **Isaac Lab / `torch` / GPU / `pytest` 等は未導入の場合が多い。** ローカルでは `py_compile` 構文チェックや純粋 Python 部分の軽量確認のみ可能。学習・Sim 実行・フル `pytest` は EC2 側で行う。 |
| **AWS EC2（Ubuntu + Tesla T4 / VRAM 15 GB）** | Isaac Lab 3.0.0（Newton MJWarp + Newton Renderer）の実行、PPO 学習・手首カメラ蒸留・Play、`pytest` 実行 | **VRAM 15 GB 制約**: 大規模環境や大型モデルのメモリ上限に注意すること。GUI 画面は **NICE DCV**（`DISPLAY=:1` 等）で閲覧。 |

---

## 5. 主要ファイルマップ

### 強化学習（RL）・VLM ハイブリッド系統（`develop` に統合済み）
- **ドメイン別パッケージ（3 層ハイブリッドの中核）**:
  - `src/isaaclab_tutorial/perception/`: カメラ幾何・ピンホール逆投影（`camera_geometry.py`）、YOLO-World / 純 RGB 共通検出バックエンド（`detector.py`）、純 RGB 影耐性検出・`TraySpec`・投入前後箱内画像差分確認（`table_detector.py`）、マルチプロバイダ VLM クライアント・`.env` 自動読込（`vlm_client.py`）
  - `src/isaaclab_tutorial/control/`: FK テーブル（標準／遠距離分離）・等速軌道追従・動的高さ計算（`fk_trajectory.py`）
  - `src/isaaclab_tutorial/planning/`: 状態機械（`vlm_state_machine.py`）、原子スキル `go_home`/`look_around`/`observe`/`pick`/`place`（`skills.py`）、色・部品種別・個数の独立目標管理（`goal_tracker.py`）、クローズドループ VLM プランナー＆別候補ローテーション・把持アプローチ自動切替（`closed_loop_planner.py`）、ネイティブ Function Calling / Pure LLM エージェント（`pure_llm_agent.py`）
  - `src/isaaclab_tutorial/scenarios/`: 宣言的 YAML シナリオのスキーマ・ローダー（`schema.py`, `loader.py`）
- **シナリオ定義（`scenarios/`）**: 単箱 3 形状・3 色箱・複数色ボール（9 色含む）・異形状 4 種・異形状混在・六角ナット・六角ボルト・工業部品キッティング `parts_kitting`（全 14 本、独自 CAD USD の `usd_path` 指定対応）
- **タスク環境**:
  - `src/isaaclab_tutorial/tasks/place_vial/config/so101/env_cfg.py`: 単腕 SO-101 学習用環境（制御 30 Hz / 描画 60 FPS）
  - `src/isaaclab_tutorial/tasks/place_vial/config/so101/camera_env_cfg.py`: 手首カメラ蒸留用環境（`IsaacTutorial-Place-Ball-SO101-Camera`）
  - `src/isaaclab_tutorial/tasks/place_vial/config/so101/worktable_env_cfg.py`: シナリオ YAML から動的構築する汎用ワークテーブル環境（`IsaacTutorial-Worktable-SO101`、背景 USD / `hide_desk` / 手首カメラ対応）
  - `src/isaaclab_tutorial/tasks/place_vial/config/so101/vlm_env_cfg.py`: レガシー互換 VLM 環境（単箱・3 色箱）
  - `src/isaaclab_tutorial/tasks/place_vial/mdp/`: `task.py`（把持・接触・動的箱検出）、`rewards.py`、`terminations.py`、`observations.py`、`events.py`、`vlm_control.py`（ActionTerm ラッパー＆後方互換ファサード）
- **実行口・テスト**:
  - `scripts/vlm_pick_and_place.py`: `--scenario` / `--closed_loop` / `--tool_calling` / `--interactive` / `--pure_llm` / `--detector` / `--background_usd` / `--video` 対応の統合実行スクリプト（短縮コマンド: `make vlm`, `make vlm-scenario`, `make vlm-agent`, `make vlm-tools`, `make vlm-kitting`, `make vlm-tools-kitting`, `make scenarios`）
  - `tests/`: `test_vlm_hybrid.py` / `test_scenarios.py` / `test_closed_loop.py` / `test_vlm_providers.py` / `test_pure_llm_agent.py`（`make test` で CPU 実行可能）
  - `models/model_latest.pt`: 最新学習済み RL モデル（2〜7cm・広範囲・3 形状・プレグラスプ対応）

### 共通
- `pyproject.toml` / `uv.lock`: Python 3.12、`isaaclab==3.0.0`、`torch==2.11.0` 等を管理。
- `.gitignore` 済みデータ領域: `demos/`、`datasets/`、`outputs/`、`local/`（独自倉庫 USD 等）。

---

## 6. Isaac Lab 3.0.0（Newton backend）特有の注意点

- `with launch_simulation(env_cfg, args):` の中で `isaaclab.envs` を遅延 import する（起動前 import 禁止）。
- 姿勢・関節の直接書き込みは `write_root_pose_to_sim_index` / `write_joint_position_to_sim_index` を使用する。
- Newton / PhysX 両対応を保つため、PhysX 専用のヤコビアン API 等には依存しない。

---

## 7. 関連ドキュメントの役割分担

- **標準コマンド集・実行手順（最優先参照）**: [docs/RUNBOOK.md](docs/RUNBOOK.md) / [Makefile](Makefile)
- **RL 系統の改修履歴・報酬設計・VLM 制御の詳細**: [docs/修正内容まとめ.md](docs/修正内容まとめ.md)
- **レベル別ゴールと 3 層アーキテクチャの設計 Q&A**: [docs/question.md](docs/question.md)
- **公式単腕 Sim2Real 資料**: [docs/SIM2REAL.md](docs/SIM2REAL.md) / [README.md](README.md)

---

## 8. AI エージェント向け作業ルール

- 回答・説明・ドキュメントは **日本語** で記述すること。
- **作業開始時に現在のブランチを確認**すること（`develop` が統合メイン、`main` は公式原本）。
- **コードの修正・ファイルの編集は、ユーザーの明示的な許可を得てから行うこと**（調査・検索・読み取り・設計提案は許可不要）。
- Mac ローカルで編集した場合は、`py_compile` 等で確認できた範囲と、EC2（Isaac Lab / `pytest`）で未確認の範囲を区別して正直に報告すること。
