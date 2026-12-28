# RUNBOOK — 標準実行コマンド集

本リポジトリ（`develop` ブランチ）でよく使う **VLM 3 層ハイブリッド実行・RL 学習・厳密評価・動画録画・テスト・双腕テレオペ** の標準コマンドをまとめた手順書です。
短縮コマンドはルートの [`Makefile`](../Makefile) でも実行できます（例: `make vlm`, `make test`）。

> **DCV（GUI）表示について**:
> SSH ターミナルから Newton ビューアを開く場合は、事前に `DISPLAY=:1 XAUTHORITY=/run/user/1000/gdm/Xauthority` を環境変数にセットしてください（`~/.bashrc` へ設定済みの場合は省略可）。

---

## 1. テスト（CPU で数秒）

```bash
# 全 CPU 単体テスト
make test
# 直接実行する場合
uv run python -m pytest tests/test_scenarios.py tests/test_vlm_hybrid.py tests/test_bimanual_teleop.py -v
```

---

## 2. VLM 3 層ハイブリッド実行（最新モデル `models/model_latest.pt`）

### 2-1. 3 箱マルチボックス（対話指示・`gemma4:12b`・GUI 付き）
```bash
make vlm
```
直接実行する場合:
```bash
uv run python scripts/vlm_pick_and_place.py \
  --task IsaacTutorial-Place-Ball-MultiBox-SO101 \
  --checkpoint models/model_latest.pt \
  --vlm_model gemma4:12b \
  --interactive \
  --episodes 5 \
  --visualizer newton \
  presets=newton_mjwarp,newton_renderer
```

### 2-2. 動画録画付き VLM 実行（`--video --video_length`）
```bash
make vlm-video
```
直接実行する場合:
```bash
uv run python scripts/vlm_pick_and_place.py \
  --task IsaacTutorial-Place-Ball-MultiBox-SO101 \
  --checkpoint models/model_latest.pt \
  --vlm_model gemma4:12b \
  --interactive \
  --episodes 3 \
  --video --video_length 900 --video_folder outputs/vlm_videos \
  --visualizer newton \
  presets=newton_mjwarp,newton_renderer
```
保存先: `outputs/vlm_videos/videos/play/clip_0000.mp4`

### 2-3. YAML シナリオ指定実行（全 14 シナリオ: 3 形状箱・9 ボールデモ・3 トレー部品山積み・異形状・ナット・ねじ等）
```bash
# 利用可能なシナリオ一覧を表示
make scenarios

# 短縮名またはファイルパスで実行
make vlm-scenario SCENARIO=three_color_boxes
make vlm-scenario SCENARIO=shapes_cube
make vlm-scenario SCENARIO=nut
make vlm-scenario SCENARIO=screw

# 任意シナリオでクローズドループ（俯瞰＋指先2カメラ・マルチターン履歴・失敗時自動リカバリ付）実行
make vlm-agent SCENARIO=three_color_boxes
make vlm-agent SCENARIO=multi_color_balls
make vlm-agent SCENARIO=nine_color_balls
make vlm-agent SCENARIO=mixed_shapes

# 9ボール1空箱デモ（赤3・青3・黄3から指定色を4個投入）を gemma4:26b で実行する例
make vlm-agent SCENARIO=nine_color_balls VLM_MODEL=gemma4:26b

# 同デモを Gemini プロバイダで実行する例（指示例:「赤いボールを2個、青いボールを2個、計4個箱に入れて」）
uv run python scripts/vlm_pick_and_place.py \
  --scenario nine_color_balls \
  --checkpoint models/model_latest.pt \
  --closed_loop \
  --vlm_provider gemini \
  --vlm_model gemini-3.1-pro-preview \
  --visualizer newton \
  presets=newton_mjwarp,newton_renderer

# 3トレー部品キッティングデモ（ボルト・ナット・ペグ各15個山積み＋空箱1つ）
make vlm-kitting
make vlm-kitting VLM_MODEL=gemma4:26b CHECKPOINT=models/model_latest.pt

# 同デモを Gemini プロバイダで実行する例（EC2 DCV 表示時は先頭に DISPLAY=:1 XAUTHORITY=/run/user/1000/gdm/Xauthority を付与）
uv run python scripts/vlm_pick_and_place.py \
  --scenario parts_kitting \
  --checkpoint models/model_latest.pt \
  --closed_loop \
  --vlm_provider gemini \
  --vlm_model gemini-3.1-pro-preview \
  --episodes 5 \
  --visualizer newton \
  presets=newton_mjwarp,newton_renderer

# VLM なしで山積みシーン・把持動作だけを確認する例（--mock_vlm）
uv run python scripts/vlm_pick_and_place.py \
  --scenario parts_kitting \
  --checkpoint models/model_latest.pt \
  --closed_loop \
  --mock_vlm \
  --episodes 2 \
  --visualizer newton \
  presets=newton_mjwarp,newton_renderer

# 箱の高さだけ一時的に 10cm にして試す例（YAML を編集せずに上書き可能）
uv run python scripts/vlm_pick_and_place.py \
  --scenario single_box_square --box_height 0.10 \
  --checkpoint models/model_latest.pt --vlm_model gemma4:12b \
  --episodes 3 --visualizer newton presets=newton_mjwarp,newton_renderer
```

### 2-4. 単箱・3 形状切替（旧 Task 互換: `square` / `rectangle` / `circle`）
```bash
SO101_BOX_SHAPE=rectangle uv run python scripts/vlm_pick_and_place.py \
  --task IsaacTutorial-Place-Ball-VLM-SO101 \
  --checkpoint models/model_latest.pt \
  --vlm_model gemma4:12b \
  --episodes 3 \
  --visualizer newton \
  presets=newton_mjwarp,newton_renderer
```

### 2-5. VLM なしモック実行（動作確認・デバッグ用）
```bash
uv run python scripts/vlm_pick_and_place.py \
  --task IsaacTutorial-Place-Ball-MultiBox-SO101 \
  --checkpoint models/model_latest.pt \
  --mock_vlm --target_box blue --episodes 2 \
  --visualizer newton \
  presets=newton_mjwarp,newton_renderer
```

### 2-6. 工場・倉庫シーン USD 取り込みデモ（`--background_usd` / `--hide_desk`）
単腕ワークテーブル環境（`--scenario`）に、NVIDIA 公式倉庫または Isaac Sim で作成した独自工場 USD を**見た目専用背景（物理コライダ自動除去）**として読み込めます。既存モデル（`models/model_latest.pt`）をそのまま再学習なしでデモ可能です。

```bash
# NVIDIA 公式倉庫 USD を背景にして試す
uv run python scripts/vlm_pick_and_place.py \
  --scenario single_box_square \
  --checkpoint models/model_latest.pt \
  --background_usd warehouse \
  --background_pos 0,0,-0.78 \
  --mock_vlm --episodes 3 \
  --visualizer newton \
  presets=newton_mjwarp,newton_renderer

# 現場で作った独自工場 USD を取り込む（工場 USD 側に机がある場合は --hide_desk を付与）
uv run python scripts/vlm_pick_and_place.py \
  --scenario single_box_square \
  --checkpoint models/model_latest.pt \
  --background_usd local/factory/scene.usd \
  --background_pos 0,0,-0.78 \
  --background_yaw_deg 0 \
  --hide_desk \
  --mock_vlm --episodes 3 \
  --visualizer newton \
  presets=newton_mjwarp,newton_renderer
```

> **補足**: シナリオ YAML に `background_usd` / `background_pos` / `background_yaw_deg` / `background_scale` / `hide_desk` を直接記述するか、環境変数 `SO101_BACKGROUND_USD` 等でも指定できます。`--hide_desk` を付けると、物理天板の接触判定だけを残して既存机の見た目のみ非表示になります。

### 2-7. マルチプロバイダ VLM（Ollama / Gemini API / OpenAI 互換）＆ Pure LLM モード（`--pure_llm`）
`--vlm_provider` でローカル Ollama / Gemini API / OpenAI 互換 API（Astra 6.3 等）を切り替えられます。  
さらに `--pure_llm` を指定すると、**RL モデル（`--checkpoint`）なしで、マルチビュー（座標グリッド付き俯瞰カメラ＋赤十字クロスヘア付き手首カメラ）とマルチターン会話によるツール呼び出し（`move_to_pixel` / `move_eef` / `move_eef_delta` / `set_gripper` / `go_home`）のみ**で操作検証できます。

#### 事前準備（外部 API キーを `.env` に設定）
リポジトリルートに `.env` を作成してキーを記入しておけば、起動時に自動で読み込まれます（`.env` は `.gitignore` 対象）。

```bash
cp .env.example .env
# .env に GEMINI_API_KEY=... または OPENAI_API_KEY=... を記入
```

#### 実行例
```bash
# 1. ローカル LLM (Ollama) で Pure LLM ツール呼び出しを試す（RL モデル不要・無料）
uv run python scripts/vlm_pick_and_place.py \
  --scenario single_box_square \
  --pure_llm \
  --vlm_provider ollama --vlm_model gemma4:12b \
  --instruction "箱の外にある青いボールを箱の空きスペースに入れて" \
  --max_llm_turns 10 --episodes 1 --visualizer newton \
  presets=newton_mjwarp,newton_renderer

# 2. Gemini Robotics ER 2（または gemini-3.8-flash）でハイブリッド（--closed_loop）を試す
uv run python scripts/vlm_pick_and_place.py \
  --scenario three_color_boxes \
  --checkpoint models/model_latest.pt \
  --closed_loop \
  --vlm_provider gemini --vlm_model gemini-robotics-er-2-preview \
  --instruction "青い箱に入れて" \
  --episodes 1 --visualizer newton \
  presets=newton_mjwarp,newton_renderer

# 3. Gemini 最上位（gemini-3.1-pro-preview-customtools / gemini-3.8-flash / gemini-robotics-er-2-preview）で Pure LLM（RL なし）を試す
SO101_GEMINI_THINKING_BUDGET=2048 \
uv run python scripts/vlm_pick_and_place.py \
  --scenario single_box_square \
  --pure_llm \
  --vlm_provider gemini --vlm_model gemini-3.1-pro-preview-customtools \
  --instruction "箱の外にある青いボールを箱の空きスペースに入れて" \
  --max_llm_turns 15 --episodes 1 --visualizer newton \
  presets=newton_mjwarp,newton_renderer

# 4. OpenAI 互換 API（gpt-6.3-astra 等）で Pure LLM（RL なし）を試す
uv run python scripts/vlm_pick_and_place.py \
  --scenario single_box_square \
  --pure_llm \
  --vlm_provider openai --vlm_model gpt-6.3-astra \
  --instruction "箱の外にある青いボールを箱の空きスペースに入れて" \
  --max_llm_turns 10 --episodes 1 --visualizer newton \
  presets=newton_mjwarp,newton_renderer
```

> **補足**: Gemini 3.x の思考トークン上限は `SO101_GEMINI_THINKING_BUDGET`（既定 `512`、高速化は `0`、Pro の深い推論は `2048`）で調整できます。OpenAI 推論系（`gpt-6.3-astra` 等）では非対応の `temperature=0.0` を自動省略して送信します。

### 2-8. 統一 Function Calling モード（`--tool_calling` / `make vlm-tools`：外部・ローカル共通＆RL あり／なし切替）
外部 LLM（Gemini / OpenAI 互換）でもローカル LLM（Ollama: `gemma4:26b` 等）でも、**同一のネイティブ Function Calling（`tools` / `functionDeclarations`）ループ**でロボットを制御するモードです（`tools` 非対応モデルでは自動で JSON ツール呼び出しへフォールバック）。

- **`--checkpoint` を指定した場合（RL ハイブリッド）**: **YOLO-World 物体検出（`--detector auto|yolo|rgb`）＋初回 VLM プランニング（案 3）＋投入前後箱内画像差分確認＋RL 把持**で動作します。
  - **YOLO-World 導入（EC2 推奨・VRAM 消費 0 MB の CPU 推論が既定）**:
    ```bash
    uv pip install ultralytics   # または uv sync --extra detector
    ```
    導入後は `--detector auto`（既定）で自動的に `yolov8s-worldv2.pt`（CPU 実行・0.2〜0.3 秒/回）が使われます。未導入時は純 RGB 検出へ自動フォールバックします（`--detector yolo` で強制、`--detector rgb` で純 RGB 明示、`--detector_device cuda` で GPU 推論）。
  - **初回 VLM プランニング（既定）**: 開始時に 1 回 VLM で指示解釈・箱決定・不可能指示の拒否を行い、目標数が確定した後は検出器＋投入前後箱差分で自律実行します（毎ターン VLM を呼ぶ旧動作へ戻す場合は `--vlm_every_turn` を指定）。
- **`--checkpoint` を省略した場合（Pure LLM / RL なし）**: RL ツールを除いた共通ツールのみで動作します。
- **モック自動切替なし＆上限時の継続判断**: `--mock_vlm` 明示時以外はモックへ自動切替せず、リトライ/ターン上限や VLM エラー時は `[c]継続 / [r]盤面そのまま再指示 / [n]リセット / [q]終了` を対話選択できます。
- **終了判定**: 目標数をすべて投入した時点、または VLM が実行不可と判断したタイミングで終了します。

```bash
# 1. ローカル Ollama (gemma4:26b) + RL ハイブリッド（9ボール1空箱デモ）
make vlm-tools SCENARIO=nine_color_balls VLM_MODEL=gemma4:26b

# 2. ローカル Ollama (gemma4:26b) + RL ハイブリッド（3トレー部品山積みデモ・YOLO-World 自動使用）
make vlm-tools-kitting VLM_MODEL=gemma4:26b

# 2-b. YOLO-World を明示指定して部品山積みデモを実行する例
uv run python scripts/vlm_pick_and_place.py \
  --scenario parts_kitting \
  --checkpoint models/model_latest.pt \
  --tool_calling \
  --detector yolo --detector_device cpu \
  --vlm_provider ollama --vlm_model gemma4:26b \
  --visualizer newton \
  presets=newton_mjwarp,newton_renderer

# 3. Gemini API + RL ハイブリッド（ネイティブ functionDeclarations 使用）
uv run python scripts/vlm_pick_and_place.py \
  --scenario nine_color_balls \
  --checkpoint models/model_latest.pt \
  --tool_calling \
  --vlm_provider gemini \
  --vlm_model gemini-3.1-pro-preview \
  --max_llm_turns 12 --episodes 3 \
  --visualizer newton \
  presets=newton_mjwarp,newton_renderer

# 4. 同じ --tool_calling で RL なし（Pure LLM）として動かす場合（--checkpoint を外すだけ）
uv run python scripts/vlm_pick_and_place.py \
  --scenario single_box_square \
  --tool_calling \
  --vlm_provider gemini \
  --vlm_model gemini-3.1-pro-preview \
  --max_llm_turns 15 --episodes 1 \
  --visualizer newton \
  presets=newton_mjwarp,newton_renderer

# 5. モック動作確認（VLM なしで RL ツール呼び出し＋terminate を検証）
uv run python scripts/vlm_pick_and_place.py \
  --scenario nine_color_balls \
  --checkpoint models/model_latest.pt \
  --tool_calling --mock_vlm --episodes 1 \
  --visualizer newton \
  presets=newton_mjwarp,newton_renderer
```

---

## 3. 単腕 RL 把持モデルの評価・再生・学習（状態タスク・`presets=newton_mjwarp` のみ）

> **注意**: `IsaacTutorial-Place-Ball-SO101` はカメラ無しの状態タスクのため、`presets=newton_mjwarp` のみを指定します（`newton_renderer` を付けると `Unknown preset` エラーになります）。

### 3-1. 最新モデルの GUI 再生（形状切替: `ball` / `cube` / `cylinder`）
```bash
make play-latest SHAPE=ball
```
直接実行する場合:
```bash
SO101_OBJECT_SHAPE=cube \
SO101_BALL_DIAMETER_RANGE=0.020,0.070 \
SO101_BALL_POS_CENTER=0.30,0.00 \
SO101_BALL_POS_NOISE=0.08,0.18 \
SO101_GRASP_PROB=0.0 \
SO101_PREGRASP_PROB=0.85 \
uv run isaaclab play \
  --rl_library rsl_rl \
  --task IsaacTutorial-Place-Ball-SO101 \
  --num_envs 4 \
  --checkpoint models/model_latest.pt \
  --visualizer newton \
  presets=newton_mjwarp
```

### 3-2. 厳密評価（512〜1024 エピソード・ヘッドレス）
```bash
make eval-latest SHAPE=ball
```
直接実行する場合:
```bash
SO101_OBJECT_SHAPE=ball \
SO101_BALL_DIAMETER_RANGE=0.020,0.070 \
SO101_BALL_DIAMETER_STEP=0.005 \
SO101_BALL_POS_CENTER=0.30,0.00 \
SO101_BALL_POS_NOISE=0.08,0.18 \
SO101_GRASP_PROB=0.0 \
SO101_PREGRASP_PROB=1.0 \
SO101_PREGRASP_XY_NOISE=0.07 \
SO101_EVALUATION_EPISODES=512 \
uv run isaaclab play \
  --rl_library rsl_rl \
  --task IsaacTutorial-Place-Ball-SO101 \
  --num_envs 512 \
  --checkpoint models/model_latest.pt \
  --visualizer none \
  --external_callback isaaclab_tutorial.utils.evaluation.install_episode_counter \
  presets=newton_mjwarp
```

### 3-3. 追加学習（チェックポイント引き継ぎ・2048 環境）
```bash
SO101_OBJECT_SHAPE=ball \
SO101_BALL_DIAMETER_RANGE=0.020,0.070 \
SO101_BALL_DIAMETER_STEP=0.005 \
SO101_BALL_POS_CENTER=0.30,0.00 \
SO101_BALL_POS_NOISE=0.08,0.18 \
SO101_GRASP_PROB=0.0 \
SO101_PREGRASP_PROB=0.85 \
SO101_PREGRASP_XY_NOISE=0.07 \
uv run isaaclab train \
  --rl_library rsl_rl \
  --task IsaacTutorial-Place-Ball-SO101 \
  --num_envs 2048 \
  --max_iterations 200 \
  --checkpoint models/model_latest.pt \
  --no-resume_optimizer_state \
  --run_name finetune_run \
  --visualizer none \
  presets=newton_mjwarp
```

### 3-3b. `models/model_latest.pt` の 5 段階カリキュラム学習手順（ゼロから再現する場合）
最初から「サイズ 2〜7cm × 広範囲 × プレグラスプ」を一括でゼロ学習すると 9,000 Iter 回しても局所解にハマりやすいため、以下の **5 段階カリキュラム** で 1 要素ずつ難易度を上げます。

- **2048 環境（T4）**: 合計約 **3,500〜4,000 Iter**
- **4096 環境（L4 / A10G 等の現場機）**: 1 Iter あたりのサンプル数が 2 倍になるため、各ステージの目安 Iter は **約 60〜70%（合計約 2,200〜2,800 Iter）** で十分到達します（9,000 Iter は不要）。
- 各ステージ終了時に `3-2` の厳密評価で **成功率 80〜85% 以上** を確認してから次ステージへ進みます。

```bash
# 現場の 4096 環境なら NUM_ENVS=4096（T4 は 2048）
NUM_ENVS=4096

# --- Stage 1: 5cm ボール固定・狭範囲で「掴んで 2 秒保持する型」を作る ---
# 目安: 2048環境 600 Iter / 4096環境 400 Iter
SO101_OBJECT_SHAPE=ball \
SO101_BALL_DIAMETER_RANGE=0.050,0.050 \
SO101_BALL_POS_CENTER=0.33,0.08 \
SO101_BALL_POS_NOISE=0.03,0.04 \
SO101_GRASP_PROB=0.0 SO101_PREGRASP_PROB=0.0 \
uv run isaaclab train --rl_library rsl_rl --task IsaacTutorial-Place-Ball-SO101 \
  --num_envs $NUM_ENVS --max_iterations 400 --run_name stage1_5cm \
  --visualizer none presets=newton_mjwarp

# --- Stage 2a: サイズ拡大（3.5〜6.0cm） ---
# 目安: 2048環境 400 Iter / 4096環境 300 Iter
CKPT=logs/rsl_rl/so101_vial_state/<stage1_dir>/model_XXXX.pt
SO101_OBJECT_SHAPE=ball \
SO101_BALL_DIAMETER_RANGE=0.035,0.060 SO101_BALL_DIAMETER_STEP=0.005 \
SO101_BALL_POS_CENTER=0.33,0.08 SO101_BALL_POS_NOISE=0.03,0.04 \
SO101_GRASP_PROB=0.0 SO101_PREGRASP_PROB=0.0 \
uv run isaaclab train --rl_library rsl_rl --task IsaacTutorial-Place-Ball-SO101 \
  --num_envs $NUM_ENVS --max_iterations 300 --checkpoint "$CKPT" --no-resume_optimizer_state \
  --run_name stage2a_35to60mm --visualizer none presets=newton_mjwarp

# --- Stage 2b: サイズ全範囲（2.0〜7.0cm） ---
# 目安: 2048環境 600 Iter / 4096環境 400 Iter（大径6〜7cmが弱ければ一時的に 0.060,0.070 で 200 Iter 挟む）
CKPT=logs/rsl_rl/so101_vial_state/<stage2a_dir>/model_XXXX.pt
SO101_OBJECT_SHAPE=ball \
SO101_BALL_DIAMETER_RANGE=0.020,0.070 SO101_BALL_DIAMETER_STEP=0.005 \
SO101_BALL_POS_CENTER=0.33,0.08 SO101_BALL_POS_NOISE=0.03,0.04 \
SO101_GRASP_PROB=0.0 SO101_PREGRASP_PROB=0.0 \
uv run isaaclab train --rl_library rsl_rl --task IsaacTutorial-Place-Ball-SO101 \
  --num_envs $NUM_ENVS --max_iterations 400 --checkpoint "$CKPT" --no-resume_optimizer_state \
  --run_name stage2b_20to70mm --visualizer none presets=newton_mjwarp

# --- Stage 3a → 3b: 出現範囲を段階的に拡大（中範囲 → 広範囲） ---
# Stage 3a: NOISE=0.05,0.10（300 Iter） → Stage 3b: NOISE=0.08,0.18（400 Iter）
CKPT=logs/rsl_rl/so101_vial_state/<stage2b_dir>/model_XXXX.pt
SO101_OBJECT_SHAPE=ball \
SO101_BALL_DIAMETER_RANGE=0.020,0.070 SO101_BALL_DIAMETER_STEP=0.005 \
SO101_BALL_POS_CENTER=0.30,0.00 SO101_BALL_POS_NOISE=0.05,0.10 \
SO101_GRASP_PROB=0.0 SO101_PREGRASP_PROB=0.0 \
uv run isaaclab train --rl_library rsl_rl --task IsaacTutorial-Place-Ball-SO101 \
  --num_envs $NUM_ENVS --max_iterations 300 --checkpoint "$CKPT" --no-resume_optimizer_state \
  --run_name stage3a_mid_range --visualizer none presets=newton_mjwarp

CKPT=logs/rsl_rl/so101_vial_state/<stage3a_dir>/model_XXXX.pt
SO101_OBJECT_SHAPE=ball \
SO101_BALL_DIAMETER_RANGE=0.020,0.070 SO101_BALL_DIAMETER_STEP=0.005 \
SO101_BALL_POS_CENTER=0.30,0.00 SO101_BALL_POS_NOISE=0.08,0.18 \
SO101_GRASP_PROB=0.0 SO101_PREGRASP_PROB=0.0 \
uv run isaaclab train --rl_library rsl_rl --task IsaacTutorial-Place-Ball-SO101 \
  --num_envs $NUM_ENVS --max_iterations 400 --checkpoint "$CKPT" --no-resume_optimizer_state \
  --run_name stage3b_wide_range --visualizer none presets=newton_mjwarp

# --- Stage 4: 3 形状（cube → cylinder → ball）を短く交互サイクル（2 周・忘却防止） ---
# 各 120〜180 Iter ずつ、直前のチェックポイントを引き継ぎながら 6 回回す
# （SO101_OBJECT_SHAPE を cube → cylinder → ball → cube → cylinder → ball と切替）

# --- Stage 5: VLM Phase 0 連携用プレグラスプ仕上げ（85% ボール真上±7cm 開始、15% ホーム開始） ---
# ball → cube → cylinder → ball を各 100〜150 Iter ずつ回して完了
CKPT=logs/rsl_rl/so101_vial_state/<stage4_last_dir>/model_XXXX.pt
SO101_OBJECT_SHAPE=ball \
SO101_BALL_DIAMETER_RANGE=0.020,0.070 SO101_BALL_DIAMETER_STEP=0.005 \
SO101_BALL_POS_CENTER=0.30,0.00 SO101_BALL_POS_NOISE=0.08,0.18 \
SO101_GRASP_PROB=0.0 SO101_PREGRASP_PROB=0.85 SO101_PREGRASP_XY_NOISE=0.07 \
uv run isaaclab train --rl_library rsl_rl --task IsaacTutorial-Place-Ball-SO101 \
  --num_envs $NUM_ENVS --max_iterations 120 --checkpoint "$CKPT" --no-resume_optimizer_state \
  --run_name stage5_pregrasp_ball --visualizer none presets=newton_mjwarp
```

### 3-3c. キッティング部品 3 種（ボルト・ナット・ペグ）ランダム出現の追加学習
`SO101_OBJECT_SHAPE=kitting_parts` を指定すると、各エピソード開始時に **ボルト（直立/横倒しランダム）・ナット（平置き）・ペグ（直径 2 倍・横倒し）** の 3 種類がランダムに出現します（`models/model_latest.pt` と観測・行動次元が完全互換のためそのままファインチューニング可能）。

```bash
# 2048〜4096 環境で models/model_latest.pt から追加学習（VLM Phase 0 連携用プレグラスプ 85%）
SO101_OBJECT_SHAPE=kitting_parts \
SO101_BALL_POS_CENTER=0.32,0.00 SO101_BALL_POS_NOISE=0.10,0.22 \
SO101_GRASP_PROB=0.0 SO101_PREGRASP_PROB=0.85 SO101_PREGRASP_XY_NOISE=0.07 \
uv run isaaclab train --rl_library rsl_rl --task IsaacTutorial-Place-Ball-SO101 \
  --num_envs 2048 --max_iterations 500 \
  --checkpoint models/model_latest.pt --no-resume_optimizer_state \
  --run_name finetune_kitting_parts --visualizer none presets=newton_mjwarp

# 個別の部品で GUI 再生確認したい場合（bolt / nut_real / peg / kitting_parts）
DISPLAY=:1 XAUTHORITY=/run/user/1000/gdm/Xauthority \
SO101_OBJECT_SHAPE=peg \
uv run isaaclab play --rl_library rsl_rl --task IsaacTutorial-Place-Ball-SO101 \
  --num_envs 4 --checkpoint logs/rsl_rl/so101_vial_state/<run_dir>/model_XXXX.pt \
  --visualizer newton presets=newton_mjwarp
```

### 3-4. 手首カメラ蒸留（状態教師 `models/model_latest.pt` → 実機展開用カメラ生徒モデル）
状態ベースの教師モデル（`models/model_latest.pt`）をラベル生成器として、**手首カメラ RGB（64×48・2フレーム履歴）＋関節状態のみ** で把持する生徒モデルを DAgger 蒸留します。

```bash
# 標準蒸留（EC2 T4 / VRAM 15GB 向けの推奨並列数: 128〜256）
SO101_BALL_DIAMETER_RANGE=0.020,0.070 \
SO101_BALL_POS_CENTER=0.30,0.00 \
SO101_BALL_POS_NOISE=0.08,0.18 \
SO101_PREGRASP_PROB=0.85 \
uv run isaaclab train \
  --rl_library rsl_rl \
  --task IsaacTutorial-Place-Ball-SO101-Camera \
  --num_envs 128 \
  --max_iterations 1600 \
  --checkpoint /abs/path/to/models/model_latest.pt \
  --visualizer none \
  presets=newton_mjwarp,newton_renderer

# 実機展開向け（物理・外観・カメラ配置の Sim2Real ランダム化付き）
uv run isaaclab train \
  --rl_library rsl_rl \
  --task IsaacTutorial-Place-Ball-SO101-Camera \
  --num_envs 128 \
  --max_iterations 1600 \
  --checkpoint /abs/path/to/models/model_latest.pt \
  --visualizer none \
  presets=newton_mjwarp,newton_renderer,sim2real

# 蒸留済み生徒モデルの GUI 再生確認
uv run isaaclab play \
  --rl_library rsl_rl \
  --task IsaacTutorial-Place-Ball-SO101-Camera \
  --num_envs 4 \
  --checkpoint /abs/path/to/logs/rsl_rl/so101_ball_camera_distillation/<run>/model_XXXX.pt \
  --visualizer newton \
  presets=newton_mjwarp,newton_renderer
```

---

## 4. 環境変数リファレンス（単腕 RL / VLM）

| 環境変数 | 既定値 | 説明 |
|---|---|---|
| `SO101_OBJECT_SHAPE` | `ball` | 把持対象の形状（`ball` / `cube` / `cylinder` / `cone` / `triangular_pyramid`） |
| `SO101_BALL_DIAMETER_RANGE` | `0.05,0.05` | 物体サイズ範囲 [m]（例: `0.020,0.070`） |
| `SO101_BALL_DIAMETER_STEP` | `0.005` | サイズ刻み幅 [m] |
| `SO101_BALL_POS_CENTER` | `0.33,0.08` | 出現範囲中心 XY [m]（広範囲: `0.30,0.00`） |
| `SO101_BALL_POS_NOISE` | `0.03,0.04` | 出現範囲半径 XY [m]（広範囲: `0.08,0.18`） |
| `SO101_GRASP_PROB` | `0.0` | 把持状態スタート確率（机スタート 100% は `0.0`） |
| `SO101_PREGRASP_PROB` | `0.0` | プレグラスプ開始確率（Phase 0 模擬学習時は `0.85`） |
| `SO101_PREGRASP_XY_NOISE` | `0.07` | プレグラスプ開始時の XY 誤差範囲 [m]（VLM 誤差模擬） |
| `SO101_BOX_SHAPE` | `square` | 単箱タスクの箱形状（`square` / `rectangle` / `circle`） |
| `SO101_TARGET_BOX` | `blue` | MultiBox 時の投入先箱（`red` / `blue` / `yellow` 等） |
| `SO101_VLM_MODEL` | `gemma4:12b` | Ollama の VLM モデル名 |
| `SO101_OLLAMA_NUM_CTX` | `24576` | Ollama のコンテキスト長 `num_ctx`（既定 24k） |
| `SO101_VLM_MODE` | `auto` | `mock` 指定で VLM を使わず正解座標で動作確認 |

---

## 5. 双腕テレオペ・模倣学習（別系統・60 Hz）

詳細な実行手順・PS5/キーボード操作表・ACT 学習手順は [`docs/テレオペ実施手順書.md`](テレオペ実施手順書.md) を参照してください。


---

## 6. 実機 SO-ARM101（1台・LeRobot キャリブレーション済）→ Sim リアルタイム連動テレオペ

実機の SO-ARM101 をローカル PC（Mac / Windows）に USB 接続し、トルク OFF で手で動かして EC2 上の単腕 Sim（60 Hz・2 カメラ）をリアルタイム同期・HDF5 録画します。

### 6-1. ローカル PC で角度読み取りのみ確認（`--dry-run`）
```bash
# Mac の例（フォロワーをトルクOFFでリーダー利用する場合は --robot-type so101_follower）
python scripts/so101_leader_client.py --port /dev/tty.usbmodemXXXX --robot-id my_so101 --dry-run

# Windows の例
python scripts/so101_leader_client.py --port COM3 --robot-id my_so101 --dry-run
```

### 6-2. EC2 の Sim と連動してテレオペ＆録画
1. **EC2 側（DCV 表示）**:
   ```bash
   make teleop-single
   ```
2. **ローカル PC 側（別ターミナルで SSH トンネル）**:
   ```bash
   ssh -i ~/.ssh/isaac-sim-dev.pem -N -L 8765:127.0.0.1:8765 ubuntu@<EC2_IP>
   ```
3. **ローカル PC 側（実機クライアント起動）**:
   ```bash
   python scripts/so101_leader_client.py --port /dev/tty.usbmodemXXXX --robot-id my_so101
   ```
   - 回転方向が逆の関節があれば `--invert-joints shoulder_pan` 等で反転可能
   - 操作キー: `Enter`/`s`（保存＆リセット）/ `r`（破棄＆リセット）/ `p`（一時停止）/ `h`（ホーム）/ `q`（終了）
