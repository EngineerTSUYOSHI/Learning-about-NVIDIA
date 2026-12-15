"""シナリオ YAML から動的構築する汎用ワークテーブル環境（``SO101WorktableEnvCfg``）。

単箱（正方形・長方形・丸型・任意高さ）、複数色箱、複数色ボール、異形状（立方体・円柱・円錐・三角錐）、
工業部品（六角ナット・六角ボルト／ねじ・独自 CAD USD）をすべて 1 つの環境ファクトリで構築します。
"""

from __future__ import annotations

import os
from typing import Any

from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim import PinholeCameraCfg
from isaaclab.utils.configclass import configclass

from isaaclab_tutorial.assets import BALL_USD
from isaaclab_tutorial.scenarios import WorktableScenarioCfg, load_scenario
from isaaclab_tutorial.tasks.place_vial.mdp.events import reset_extra_worktable_objects
from isaaclab_tutorial.tasks.place_vial.mdp.observations import active_object_state_b

from .env_cfg import BallSpawnCfg, OpenBoxSpawnCfg, SO101SceneCfg, SO101VialEnvCfg
from .vlm_env_cfg import VLMActionsCfg, _overhead_renderer_cfg


def _make_overhead_camera_cfg() -> CameraCfg:
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/OverheadCamera",
        spawn=PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955),
        offset=CameraCfg.OffsetCfg(
            pos=(0.28, 0.0, 0.65),
            rot=(0.7071068, -0.7071068, 0.0, 0.0),
            convention="ros",
        ),
        data_types=["rgb"],
        width=640,
        height=480,
        update_period=0.0,
        renderer_cfg=_overhead_renderer_cfg(),
        background_color=(0.3, 0.3, 0.3),
    )


def _camel(name: str) -> str:
    return "".join(part.capitalize() for part in name.replace("-", "_").split("_") if part)


def build_worktable_env_cfg(scenario: WorktableScenarioCfg, *, closed_loop: bool = False) -> SO101VialEnvCfg:
    """``WorktableScenarioCfg`` から汎用ワークテーブル環境設定（``SO101WorktableEnvCfg``）を生成する。

    Args:
        scenario: ワークテーブルシナリオ設定。
        closed_loop: ``True`` の場合、終了条件（``ball_dropped`` / ``ball_out_of_bounds`` / ``time_out``）を
            無効化し、失敗検知とリカバリをクローズドループ・プランナー側へ一本化する。
    """
    primary_obj = scenario.objects[0]
    primary_z = (
        0.035 + primary_obj.rest_z_offset
        if primary_obj.rest_z_offset is not None
        else 0.035 + 0.5 * primary_obj.diameter
    )

    scene_attrs: dict[str, Any] = {}

    # 1. 主対象オブジェクト（既存 RL ポリシーの観測・報酬と互換を保つためエンティティ名は "ball"）
    scene_attrs["ball"] = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        spawn=BallSpawnCfg(
            usd_path=str(primary_obj.usd_path),
            scale=primary_obj.resolved_scale,
            color=primary_obj.rgb,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(primary_obj.pos_center[0], primary_obj.pos_center[1], primary_z),
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
    )

    # 2. 追加の机上オブジェクト（複数色ボール・異形状混在シナリオ用）
    extra_specs: list[tuple[str, tuple[float, float], tuple[float, float], float]] = []
    extra_prim_paths: list[str] = []
    for idx, obj in enumerate(scenario.objects[1:], start=1):
        entity_name = f"extra_obj_{idx}"
        prim_path = f"{{ENV_REGEX_NS}}/ExtraObj{idx}"
        extra_prim_paths.append(prim_path)
        z_offset = obj.rest_z_offset if obj.rest_z_offset is not None else 0.5 * obj.diameter
        scene_attrs[entity_name] = RigidObjectCfg(
            prim_path=prim_path,
            spawn=BallSpawnCfg(
                usd_path=str(obj.usd_path),
                scale=obj.resolved_scale,
                color=obj.rgb,
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=(obj.pos_center[0], obj.pos_center[1], 0.035 + z_offset),
                rot=(0.0, 0.0, 0.0, 1.0),
            ),
        )
        extra_specs.append((entity_name, obj.pos_center, obj.pos_noise, float(z_offset)))

    if extra_prim_paths:
        from isaaclab.sensors import ContactSensorCfg

        # 可動爪の接触センサーフィルタに追加オブジェクト（ExtraObj1...）も含め、どの対象を掴んでも把持検知できるようにする
        scene_attrs["moving_jaw_contact"] = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/moving_jaw_so101_v1",
            filter_prim_paths_expr=["{ENV_REGEX_NS}/Ball", *extra_prim_paths],
            history_length=4,
        )

    # 3. 箱と箱内初期ボール
    single_box = len(scenario.boxes) == 1
    for box in scenario.boxes:
        entity_name = "box" if single_box else box.id
        prim_name = "Box" if single_box else _camel(box.id)
        scene_attrs[entity_name] = RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{prim_name}",
            spawn=OpenBoxSpawnCfg(
                shape=box.shape,
                size=box.size_x,
                size_x=box.size_x,
                size_y=box.size_y,
                height=box.height,
                wall_thickness=box.wall_thickness,
                color=box.rgb,
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=box.pos,
                rot=(0.0, 0.0, 0.0, 1.0),
            ),
        )
        for j in range(box.initial_balls):
            ball_entity = f"{entity_name}_ball_{j}"
            ball_prim = f"{prim_name}Ball{j}"
            scene_attrs[ball_entity] = RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/{ball_prim}",
                spawn=BallSpawnCfg(usd_path=str(BALL_USD), color=box.initial_ball_rgb),
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=(box.pos[0], box.pos[1], box.pos[2] + 0.031),
                    rot=(0.0, 0.0, 0.0, 1.0),
                ),
            )

    # 4. 全体俯瞰カメラ
    scene_attrs["overhead_camera"] = _make_overhead_camera_cfg()

    # 動的に @configclass シーンクラスを生成（Isaac Lab の InteractiveSceneCfg はクラス属性からエンティティを収集する）
    scene_cls = configclass(type("DynamicWorktableSceneCfg", (SO101SceneCfg,), scene_attrs))
    scene_cfg = scene_cls(num_envs=1, env_spacing=0.9, replicate_physics=True)

    @configclass
    class DynamicWorktableEnvCfg(SO101VialEnvCfg):
        scene: Any = scene_cfg
        actions: VLMActionsCfg = VLMActionsCfg()

        def __post_init__(self):
            super().__post_init__()
            self.terminations.success.params = {"terminate": False}
            # ワークテーブル検証では落下や机外移動による自動リセットを止め、失敗リカバリをプランナー側で制御する
            self.terminations.ball_dropped = None
            self.terminations.ball_out_of_bounds = None
            self.rewards.ball_lost = None
            if closed_loop:
                self.terminations.time_out = None
            self.episode_length_s = float(scenario.episode_length_s)
            if len(scenario.objects) > 1:
                # 複数オブジェクトシナリオでは実行時に把持対象（ball / extra_obj_1 ...）を動的切替できるようにする
                dyn_ball_obs = ObsTerm(
                    func=active_object_state_b,
                    params={"base_asset_cfg": SceneEntityCfg("robot")},
                )
                self.observations.policy.ball = dyn_ball_obs
                self.observations.critic.ball = dyn_ball_obs

        def play_mode(self):
            super().play_mode()
            self.scene.num_envs = 1
            self.events.reset_ball.params["ball_pos_center"] = primary_obj.pos_center
            self.events.reset_ball.params["ball_pos_noise"] = primary_obj.pos_noise
            self.events.reset_ball.params["grasp_prob"] = 0.0
            if primary_obj.rest_z_offset is not None:
                self.events.reset_ball.params["rest_z_offset"] = primary_obj.rest_z_offset
            if single_box:
                b0 = scenario.boxes[0]
                self.events.reset_ball.params["box_pos_center"] = (b0.pos[0], b0.pos[1])
                self.events.reset_ball.params["box_pos_noise"] = (0.0, 0.0)
            if extra_specs:
                self.events.reset_extra_objects = EventTerm(
                    func=reset_extra_worktable_objects,
                    mode="reset",
                    params={"object_specs": tuple(extra_specs)},
                )

    env_cfg = DynamicWorktableEnvCfg()
    # グローバル _ENV_BALL_RADII を書き換えず、環境設定の属性として既定対象半径を保持する
    env_cfg._so101_default_object_radius = 0.5 * float(primary_obj.diameter)  # type: ignore[attr-defined]
    env_cfg._scenario = scenario  # type: ignore[attr-defined]
    return env_cfg


def SO101WorktableEnvCfg() -> SO101VialEnvCfg:
    """``IsaacTutorial-Worktable-SO101`` タスクのエントリポイント（環境変数 ``SO101_SCENARIO`` で切替）。"""
    scenario_ref = os.environ.get("SO101_SCENARIO", "scenarios/three_color_boxes.yaml")
    scenario = load_scenario(scenario_ref)
    return build_worktable_env_cfg(scenario)
