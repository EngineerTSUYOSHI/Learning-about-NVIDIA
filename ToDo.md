# リファクタリング・機能拡張ロードマップ（ToDo）

プロトタイプとして動作実績のできた「単腕 SO-101 強化学習（2〜7cm・広範囲・3形状）＋ VLM 3層ハイブリッド」および「双腕テレオペ」の基盤を、**保守性・再利用性・実機展開性が高く、Antigravity / OpenHands どちらのエージェントでも安全に作業できる構成**へ段階的に整備するためのタスクリストです。

> **進め方のルール**:
> - 1 Phase（または 1 サブタスク）ごとに動作確認・テストを通してから次へ進む（一気に全部書き換えない）。
> - 既存の学習済みチェックポイント（`models/model_latest.pt`）および既存 CLI の後方互換は極力維持する。

---

## Phase 1: ディレクトリ・ドキュメント・OpenHands 基盤整備（コード非破壊）

Python ロジックには触れず、人間・エージェント双方が迷わず作業できる土台を整える。

- [x] **1-1. `docs/` ディレクトリ整理**
  - ルートに散在しているドキュメント（`修正内容まとめ.md`, `question.md`, `テレオペ実施手順書.md`）を `docs/` 配下へ整理し、`AGENTS.md` / `README.md` からのリンクを更新する。
- [x] **1-2. コマンド集 `docs/RUNBOOK.md` と `Makefile` の作成**
  - 学習・評価・VLM 実行・動画録画・テレオペの標準コマンドを `docs/RUNBOOK.md` に集約する。
  - `Makefile` に短縮コマンド（例: `make vlm`, `make vlm-video`, `make eval-latest`, `make test`）を用意し、長いコマンドを毎回確認せずに済むようにする。
- [x] **1-3. OpenHands 対応マイクロエージェント整備 & `AGENTS.md` 更新**
  - `.openhands/microagents/repo.md` を作成し、環境制約（Tesla T4 VRAM 15GB、Newton MJWarp の homogeneous 制約、`presets=newton_mjwarp` / `newton_renderer` の使い分け、DCV の `DISPLAY=:1`、テスト実行方法）を明記する。
  - `AGENTS.md` に新ディレクトリ構成・`ToDo.md`・`docs/RUNBOOK.md` への導線を追記する。

**完了条件 (DoD)**: 既存の実行コマンド・テストがすべてそのまま動作し、`make test` / `docs/RUNBOOK.md` から主要操作が辿れること。

---

## Phase 2: リファクタリング用テスト（CPU 単体テストの安全網）整備

以降のコード分割・再設計でデグレを起こさないための軽量テスト（GPU / Isaac Lab 不要、`pytest` で数秒）を追加する。

- [x] **2-1. `tests/test_vlm_hybrid.py` の新規作成**
  - VLM 応答 JSON パース（ボール bbox 検出・空きスロット判定・対象箱選択＋`none` 拒否）
  - ピンホールカメラ逆投影（ピクセル座標 ↔ ローカル XY 座標）と箱内外誤検出ガード
  - `resolve_target_box_color`（英語・漢字・ひらがな・自然文フォールバック）
  - スロットオフセット計算（`square` / `rectangle` / `circle`）と高さ計算（`compute_pregrasp_z` / `compute_safe_lift_z`）
- [x] **2-2. 既存テスト含めた全 CPU テストのグリーン確認**
  - `uv run python -m pytest tests/test_vlm_hybrid.py tests/test_bimanual_teleop.py -v` が通ることを確認する。

**完了条件 (DoD)**: GPU なしで主要ロジックの単体テストが 100% パスすること。

---

## Phase 3: ドメイン分割リファクタリング ＋ 3-1（描画後・カメラ操作しながらの対話入力）

約 1,000 行の `vlm_control.py` をロボティクス向けドメイン（知覚・計画・制御）に分割し、あわせて初回描画前の入力待ち不具合を解消する。

- [x] **3-1. ドメイン別パッケージへ責務分割**
  ```text
  src/isaaclab_tutorial/
    perception/   # カメラ画像クロップ、ピンホール逆投影、VLMクライアント＆プロンプト
    control/      # FKテーブル（標準/遠距離分離）、等速軌道追従、グリッパー制御
    planning/     # ユーザー指示解釈、フェーズ状態機械（Phase 0〜6）
  ```
  - 既存の `tasks/place_vial/mdp/vlm_control.py` は薄いファサード（re-export＋Isaac Lab ActionTerm ラッパー）にして既存 import 互換を維持する。
- [x] **3-2. 画面描画後の対話入力対応（不具合 3-1 修正）**
  - `scripts/vlm_pick_and_place.py` で `vec_env.reset()` 後に数フレーム描画を回してシーンを表示したうえで、**メインスレッドでビューア描画ループ（`sim.render()`）を回しながら別スレッドで `input()` を待つ**構成へ変更する。
  - ユーザーが Newton ビューアで机上を回転・確認しながらターミナルへ指示入力できるようにする。
- [x] **3-3. 回帰検証**
  - 単体テスト全パス ＋ `models/model_latest.pt` × `gemma4:12b` で赤・青・黄の 3 箱投入が従来通り完遂することを確認する。

**完了条件 (DoD)**: `vlm_control.py` の肥大化が解消され、DCV 画面上でシーンを見ながら指示入力→3 箱投入が動作すること。

---

## Phase 4: シナリオ設定化（Task 増殖の解消・宣言的シーン構成）

箱の数・形状・色・高さ、および物体の数・色・形状・サイズをコードや環境変数の直書きではなく、**YAML / JSON シナリオファイル**で宣言的に切り替えられるようにする。

- [x] **4-1. シナリオスキーマとローダーの実装**
  - `scenarios/` ディレクトリを作成し、箱リスト（`id`, `shape`, `size_x/y`, `height`, `color`, `pos`, `initial_balls`）と対象物体リスト（`shape`, `usd_path`, `color`, `diameter`, `scale`, `pos/noise`）を定義できる設定クラスを実装する。
  - サンプルシナリオを作成（計 12 本）:
    - 基本・箱形状: `single_box_square.yaml` / `single_box_rect.yaml` / `single_box_circle.yaml` / `three_color_boxes.yaml` / `multi_color_balls.yaml`
    - 異形状（Lv5）: `shapes_cube.yaml` / `shapes_cylinder.yaml` / `shapes_cone.yaml` / `shapes_triangular_pyramid.yaml` / `mixed_shapes.yaml`
    - 工業部品（独自 USD 差し替え対応）: `nut.yaml`（六角ナット）/ `screw.yaml`（六角ボルト・ねじ）
- [x] **4-2. 汎用ワークテーブル環境（`SO101WorktableEnvCfg`）への統合**
  - `--scenario scenarios/three_color_boxes.yaml`（短縮名 `nut` / `screw` 等も可）や `--box_height 0.10` で 1 つの実行口から任意のシーン構成を起動できるようにする。
  - 既存の Task ID（`IsaacTutorial-Place-Ball-VLM-SO101` / `IsaacTutorial-Place-Ball-MultiBox-SO101`）も互換エイリアスとして残す。

**完了条件 (DoD)**: コード編集なしでシナリオファイルを差し替えるだけで、単箱（3 形状・任意高さ）・3 箱・複数色ボールのシーンを起動できること。

---

## Phase 5: クローズドループ化（VLM 状況判断・原子スキル実行・失敗時リカバリ）

「開始時に 1 回だけ VLM に聞いてオープンループ実行」から脱却し、**どんなシーン構成でも VLM が状況判断 → スキル実行 → 成否確認 → 失敗時リカバリ** できる本格的な 3 層アーキテクチャへ刷新する。

- [x] **5-1. ロボット原子スキル（Tools）のインターフェース化**
  - `observe()`（ホーム姿勢へ退避して俯瞰カメラ撮影）
  - `pick(target_xy)`（関数で真上へ接近 → RL モデルで把持・持ち上げ → 把持成否を返す）
  - `place(target_xy, drop_z)`（関数で安全高さ運搬 → 降下 → リリース → 退避）
  - `go_home()`（ホーム姿勢復帰）
- [x] **5-2. VLM プランナー＆モニタリングループの実装**
  - **計画**: 俯瞰画像＋ユーザー指示から「次に掴む対象（位置・色）」と「置き先（位置・高さ）」を VLM が判断（実行不可・曖昧な指示は `reject`＋理由で再指示を促す）。
  - **実行中失敗リカバリ**: `pick()` 失敗や運搬中のボール落下を物理センサー（`ball_is_holding`）で検知したら、`go_home()` → `observe()` に戻って **VLM が現在位置を再認識して自動リトライ**（最大リトライ回数上限付き）。
  - **完了確認＆複数ステップ対応**: `place()` 後に投入確認（Sim 上では物理座標判定＋次サイクルの `observe()` による VLM 視覚確認。実機フェーズでは VLM 視覚確認＋把持センサーへ切替想定）を行い、複数ボールの連続投入（例:「赤いボールと青いボールを全部箱に入れて」）にも対応する。
- [x] **5-3. 総合動作検証**
  - 単箱・3 箱・複数色ボール・故意の失敗ケース（落下／存在しない色指示）でリカバリと完遂を確認する。

**完了条件 (DoD)**: 単一の VLM エージェントループで、複数シナリオ（単箱・3 箱・複数色ボール）の指示実行・失敗リトライ・異常指示拒否が動作すること。
