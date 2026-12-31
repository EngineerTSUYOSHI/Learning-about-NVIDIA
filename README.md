# Learning-about-NVIDIA — SO-101 単腕 強化学習・手首カメラ蒸留・VLM 3 層ハイブリッド

NVIDIA 公式の Isaac Lab 3.0.0 チュートリアル（[Getting Started With Isaac Lab](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/index.html)）をベースに、**単腕 SO-ARM101 向けの強化学習（RL）・手首カメラ蒸留・VLM 3 層ハイブリッド制御**へ拡張したシミュレーション＆Sim2Real 開発リポジトリです。

物理演算には **Newton MJWarp**、カメラ描画には **Newton Renderer** を使用しています（制御 30 Hz / 描画 60 FPS）。

---

## 3 層ハイブリッドアーキテクチャ

```text
ユーザー指示 / 俯瞰カメラ画像
        │
        ▼
┌─────────────────────────────────────────────┐
│ ① VLM（大脳・状況判断）                      │  Ollama / Gemini API / OpenAI 互換 API
│    対象物体の特定・箱の空きスペース判断・     │  クローズドループ自動リカバリ対応
│    サブタスク計画                            │
└─────────────────────────────────────────────┘
        │ 目標座標・スキル指示
        ▼
┌─────────────────────────────────────────────┐
│ ② 関数軌道制御（空間移動）                   │  FK テーブル + 等速軌道追従
│    真上への接近・安全高さ上昇・運搬・配置     │
└─────────────────────────────────────────────┘
        │ プレグラスプ位置へ到達
        ▼
┌─────────────────────────────────────────────┐
│ ③ 強化学習 / 手首カメラ蒸留モデル（把持特化） │  RSL-RL PPO / 手首カメラ蒸留（30 Hz）
│    爪の下にある物体を滑らず把持・持ち上げ     │
└─────────────────────────────────────────────┘
```

---

## 主な機能

- **単腕 SO-101 強化学習（RSL-RL PPO）**:
  - 直径 2〜7 cm・広範囲配置・3 形状（球・立方体・円柱）・プレグラスプ開始対応の学習済みモデル（`models/model_latest.pt`）を同梱。
- **手首カメラ蒸留（Sim2Real）**:
  - 状態教師モデル（`models/model_latest.pt`）から、手首 RGB カメラ（2 フレーム 64×48）＋関節角度のみで把持できる生徒モデルへ蒸留（`IsaacTutorial-Place-Ball-SO101-Camera`、`sim2real` プリセット対応）。
- **宣言的 YAML シナリオ & 工場背景 USD 対応**:
  - `scenarios/` 配下の YAML 定義（全 14 本）だけで、単箱・3 色箱・複数色ボール（9 色含む）・異形状・工業部品キッティング（ボルト/ナット/ペグ 3 トレー山積み＋空箱）のシーンを切り替え可能。
  - `--background_usd` / `--hide_desk` により、工場・倉庫などの外部 USD シーンを背景として取り込み可能。
- **マルチプロバイダ VLM & クローズドループ / Function Calling 制御**:
  - ローカル Ollama（`gemma4:12b` 等）、Google Gemini API、OpenAI 互換 API を統一インターフェースで切り替え可能（`.env` 自動読込対応）。
  - **初回 VLM プランニング ＋ YOLO-World / 純 RGB 影耐性検出（`--detector auto|yolo|rgb`）＋ 投入前後箱内画像差分確認 ＋ 失敗時の別候補ローテーション＆把持アプローチ自動切替**による堅牢なクローズドループ実行。
  - ネイティブ Function Calling + RL 統一ツールモード（`--tool_calling`）および検証用 Pure LLM モード（`--pure_llm`）を搭載。

---

## セットアップ

### 前提環境
- **OS**: Ubuntu Linux (x86_64) または Windows 11（学習・Sim 実行には CUDA 13 対応 NVIDIA GPU が必要）
- **Python**: 3.12（`uv` で管理）

### インストール & 単体テスト
```bash
uv sync --locked
make test
```

> 外部 VLM API（Gemini / OpenAI 等）を使う場合は `.env.example` を `.env` にコピーして API キーを設定してください（`.env` は `.gitignore` 済みです）。
> ```bash
> cp .env.example .env
> ```

> YOLO-World 検出バックエンドを使う場合はオプション依存を追加します：
> ```bash
> uv sync --extra detector
> ```

---

## クイックスタート

主要な実行コマンドは `Makefile` に短縮登録されています（詳細オプションや工場 USD・外部 VLM 実行例は [docs/RUNBOOK.md](docs/RUNBOOK.md) を参照）。

```bash
# 1. 利用可能な YAML シナリオ一覧を表示
make scenarios

# 2. VLM 3 層ハイブリッド対話実行（3 色箱 + gemma4:12b + Newton GUI）
make vlm

# 3. クローズドループ実行（失敗時自動リカバリ・別候補ローテーション付き）
make vlm-agent SCENARIO=three_color_boxes

# 4. ネイティブ Function Calling + RL 統一ツール実行
make vlm-tools SCENARIO=nine_color_balls
make vlm-tools-kitting

# 5. 工業部品キッティングデモ（ボルト/ナット/ペグ 3 トレー山積み＋空箱）
make vlm-kitting

# 6. 任意シナリオ実行（nut / screw / shapes_cube 等）
make vlm-scenario SCENARIO=nut

# 7. 最新 RL モデルの厳密評価（ヘッドレス）
make eval-latest SHAPE=ball
```

### 学習・手首カメラ蒸留コマンド例
```bash
# 状態教師（PPO）の学習
uv run isaaclab train \
  --rl_library rsl_rl \
  --task IsaacTutorial-Place-Ball-SO101 \
  --num_envs 2048 \
  --visualizer none \
  presets=newton_mjwarp

# 手首カメラ生徒モデルの蒸留（models/model_latest.pt → 手首カメラ、Sim2Real ランダム化付き）
uv run isaaclab train \
  --rl_library rsl_rl \
  --task IsaacTutorial-Place-Ball-SO101-Camera \
  --num_envs 128 \
  --max_iterations 1600 \
  --checkpoint models/model_latest.pt \
  --visualizer none \
  presets=newton_mjwarp,newton_renderer,sim2real
```

---

## 登録タスク一覧

| タスク ID | 入力観測 | 用途 | 必須プリセット |
| --- | --- | --- | --- |
| `IsaacTutorial-Place-Ball-SO101` | 状態ベクトル（Sim 真値） | 単腕 PPO 学習・評価（`Place-Vial` はエイリアス） | `presets=newton_mjwarp` |
| `IsaacTutorial-Place-Ball-SO101-Camera` | 手首 RGB（2 フレーム 64×48）＋関節角度 | 手首カメラ蒸留（Sim2Real 用） | `presets=newton_mjwarp,newton_renderer`（実機向けは `,sim2real` 追加） |
| `IsaacTutorial-Worktable-SO101` | 俯瞰カメラ（＋任意で手首カメラ） | シナリオ YAML ベースの汎用ワークテーブル環境 | `presets=newton_mjwarp,newton_renderer` |
| `IsaacTutorial-Place-Ball-VLM-SO101` / `MultiBox` | 俯瞰カメラ | レガシー互換 VLM 環境（単箱・3 色箱） | `presets=newton_mjwarp,newton_renderer` |

---

## ディレクトリ構成

```text
.
├── config/                          # 実機 SO-101 初期姿勢・関節マップ設定
├── docs/                            # 実行手順書・Sim2Real 資料・設計メモ
├── models/model_latest.pt           # 最新学習済み RL モデル（教師チェックポイント）
├── scenarios/                       # 宣言的 YAML シナリオ定義群
├── scripts/
│   └── vlm_pick_and_place.py        # VLM 3 層ハイブリッド / Pure LLM 統合実行スクリプト
├── src/isaaclab_tutorial/
│   ├── assets/workshop/             # ボール・異形状・ボルト/ナット/ペグ等の USD アセット
│   ├── control/                     # FK テーブル・等速軌道追従・高さ計算
│   ├── perception/                  # ピンホール幾何・YOLO-World/純RGB影耐性検出・箱内確認・マルチプロバイダVLM
│   ├── planning/                    # 状態機械・原子スキル・目標管理(goal_tracker)・クローズドループ・Function Calling/Pure LLM
│   ├── scenarios/                   # YAML シナリオスキーマ・ローダー
│   ├── tasks/place_vial/            # 環境設定（PPO / 蒸留 / Worktable / VLM）と MDP 定義
│   └── utils/                       # 厳密評価・LEAPP エクスポート・実機デプロイ支援ツール
├── tests/                           # CPU 単体テスト群（make test で実行）
├── Makefile                         # 標準短縮コマンド集
└── AGENTS.md                        # AI エージェント向けリポジトリコンテキスト
```

---

## ブランチ構成

| ブランチ | 役割 |
| --- | --- |
| **`develop`** | **現在の統合開発ブランチ**（単腕 RL・手首カメラ蒸留・VLM 3 層ハイブリッド） |
| **`main`** | NVIDIA 公式チュートリアル原本（比較用の基準線として維持） |
| **`archive/teleop-and-bimanual`** | 過去の双腕・単腕テレオペおよび模倣学習（ACT / LeRobot 変換）コード一式の退避ブランチ |

---

## ドキュメント

- **[docs/RUNBOOK.md](docs/RUNBOOK.md)** — 標準実行コマンド集（VLM / 工場 USD / 外部 API / 蒸留 / 学習 / 評価）
- **[docs/SIM2REAL.md](docs/SIM2REAL.md)** — 実機 SO-101 への Sim2Real 移行・キャリブレーションガイド
- **[docs/question.md](docs/question.md)** — レベル別ゴールと 3 層ハイブリッド設計の背景 Q&A
- **[docs/修正内容まとめ.md](docs/修正内容まとめ.md)** — 強化学習・報酬設計・VLM 制御の改修履歴詳細
- **[AGENTS.md](AGENTS.md)** — AI エージェント向けコンテキスト＆作業ルール
