.PHONY: help test scenarios vlm vlm-scenario vlm-agent vlm-tools vlm-tools-kitting vlm-kitting vlm-video vlm-single teleop-single play-latest eval-latest

CHECKPOINT ?= models/model_latest.pt
VLM_MODEL ?= gemma4:12b
SCENARIO ?= three_color_boxes
SHAPE ?= ball
BOX_SHAPE ?= square
EPISODES ?= 5
VIDEO_LENGTH ?= 900
EVAL_EPISODES ?= 512

help:
	@echo "=== Learning-about-NVIDIA 標準コマンド ==="
	@echo "  make test                                 : CPU単体テストを実行"
	@echo "  make scenarios                            : 利用可能なYAMLシナリオ一覧を表示"
	@echo "  make vlm                                  : 3箱VLM対話実行 (gemma4:12b + Newton GUI)"
	@echo "  make vlm-scenario SCENARIO=nut            : 任意シナリオでVLM実行 (nut/screw/shapes_cube等)"
	@echo "  make vlm-agent SCENARIO=three_color_boxes : クローズドループVLM実行（失敗時自動リカバリ付）"
	@echo "  make vlm-tools SCENARIO=nine_color_balls  : Function Calling + RL 統一ツール実行"
	@echo "  make vlm-tools-kitting                    : Function Calling + RL で3トレー山積みデモ実行"
	@echo "  make vlm-kitting                          : 3トレー(ボルト/ナット/ペグ各15個山積み)+空箱デモ"
	@echo "  make vlm-video                            : 3箱VLM対話実行 + 動画録画 (outputs/vlm_videos)"
	@echo "  make vlm-single BOX_SHAPE=rectangle       : 単箱VLM実行 (square/rectangle/circle)"
	@echo "  make teleop-single                        : 単腕60Hz実機リーダー連動テレオペ (EC2側起動)"
	@echo "  make play-latest SHAPE=cube               : 最新RLモデルをGUI再生 (ball/cube/cylinder)"
	@echo "  make eval-latest SHAPE=ball               : 最新RLモデルの厳密評価 (プレグラスプ100%)"
	@echo "詳細は docs/RUNBOOK.md を参照してください。"

test:
	uv run python -m pytest tests/test_closed_loop.py tests/test_scenarios.py tests/test_vlm_hybrid.py tests/test_bimanual_teleop.py -v

scenarios:
	uv run python scripts/vlm_pick_and_place.py --list_scenarios

vlm-scenario:
	uv run python scripts/vlm_pick_and_place.py \
		--scenario $(SCENARIO) \
		--checkpoint $(CHECKPOINT) \
		--vlm_model $(VLM_MODEL) \
		--episodes $(EPISODES) \
		--visualizer newton \
		presets=newton_mjwarp,newton_renderer

vlm-agent:
	uv run python scripts/vlm_pick_and_place.py \
		--scenario $(SCENARIO) \
		--checkpoint $(CHECKPOINT) \
		--vlm_model $(VLM_MODEL) \
		--closed_loop \
		--episodes $(EPISODES) \
		--visualizer newton \
		presets=newton_mjwarp,newton_renderer

vlm-tools:
	uv run python scripts/vlm_pick_and_place.py \
		--scenario $(SCENARIO) \
		--checkpoint $(CHECKPOINT) \
		--vlm_model $(VLM_MODEL) \
		--tool_calling \
		--episodes $(EPISODES) \
		--visualizer newton \
		presets=newton_mjwarp,newton_renderer

vlm-tools-kitting:
	uv run python scripts/vlm_pick_and_place.py \
		--scenario parts_kitting \
		--checkpoint $(CHECKPOINT) \
		--vlm_model $(VLM_MODEL) \
		--tool_calling \
		--episodes $(EPISODES) \
		--visualizer newton \
		presets=newton_mjwarp,newton_renderer

vlm-kitting:
	uv run python scripts/vlm_pick_and_place.py \
		--scenario parts_kitting \
		--checkpoint $(CHECKPOINT) \
		--vlm_model $(VLM_MODEL) \
		--closed_loop \
		--episodes $(EPISODES) \
		--visualizer newton \
		presets=newton_mjwarp,newton_renderer

vlm:
	uv run python scripts/vlm_pick_and_place.py \
		--task IsaacTutorial-Place-Ball-MultiBox-SO101 \
		--checkpoint $(CHECKPOINT) \
		--vlm_model $(VLM_MODEL) \
		--interactive \
		--episodes $(EPISODES) \
		--visualizer newton \
		presets=newton_mjwarp,newton_renderer

vlm-video:
	uv run python scripts/vlm_pick_and_place.py \
		--task IsaacTutorial-Place-Ball-MultiBox-SO101 \
		--checkpoint $(CHECKPOINT) \
		--vlm_model $(VLM_MODEL) \
		--interactive \
		--episodes $(EPISODES) \
		--video --video_length $(VIDEO_LENGTH) --video_folder outputs/vlm_videos \
		--visualizer newton \
		presets=newton_mjwarp,newton_renderer

vlm-single:
	SO101_BOX_SHAPE=$(BOX_SHAPE) uv run python scripts/vlm_pick_and_place.py \
		--task IsaacTutorial-Place-Ball-VLM-SO101 \
		--checkpoint $(CHECKPOINT) \
		--vlm_model $(VLM_MODEL) \
		--episodes $(EPISODES) \
		--visualizer newton \
		presets=newton_mjwarp,newton_renderer

teleop-single:
	uv run python scripts/teleop_single_arm.py \
		--output demos/single_arm_leader.hdf5 \
		--visualizer newton \
		presets=newton_mjwarp,newton_renderer

play-latest:
	SO101_OBJECT_SHAPE=$(SHAPE) \
	SO101_BALL_DIAMETER_RANGE=0.020,0.070 \
	SO101_BALL_POS_CENTER=0.30,0.00 \
	SO101_BALL_POS_NOISE=0.08,0.18 \
	SO101_GRASP_PROB=0.0 \
	SO101_PREGRASP_PROB=0.85 \
	uv run isaaclab play \
		--rl_library rsl_rl \
		--task IsaacTutorial-Place-Ball-SO101 \
		--num_envs 4 \
		--checkpoint $(CHECKPOINT) \
		--visualizer newton \
		presets=newton_mjwarp

eval-latest:
	SO101_OBJECT_SHAPE=$(SHAPE) \
	SO101_BALL_DIAMETER_RANGE=0.020,0.070 \
	SO101_BALL_DIAMETER_STEP=0.005 \
	SO101_BALL_POS_CENTER=0.30,0.00 \
	SO101_BALL_POS_NOISE=0.08,0.18 \
	SO101_GRASP_PROB=0.0 \
	SO101_PREGRASP_PROB=1.0 \
	SO101_PREGRASP_XY_NOISE=0.07 \
	SO101_EVALUATION_EPISODES=$(EVAL_EPISODES) \
	uv run isaaclab play \
		--rl_library rsl_rl \
		--task IsaacTutorial-Place-Ball-SO101 \
		--num_envs $(EVAL_EPISODES) \
		--checkpoint $(CHECKPOINT) \
		--visualizer none \
		--external_callback isaaclab_tutorial.utils.evaluation.install_episode_counter \
		presets=newton_mjwarp
