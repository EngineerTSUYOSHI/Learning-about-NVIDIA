"""ロボット原子スキル（Tools）インターフェース（Phase 5-1）。

クローズドループ VLM プランナーから呼び出される 4 つの基本スキルを提供する:
  - ``go_home()``: ホーム姿勢へ退避し、俯瞰カメラの視界をクリアにする
  - ``observe()``: 俯瞰カメラから最新 RGB フレームを取得する
  - ``pick(target_xy)``: 関数接近（Phase 0）→ RL 把持（Phase 1）→ 垂直持ち上げ（Phase 2）を実行し、把持成否を返す
  - ``place(box_name, slot_offset)``: 水平運搬（Phase 3）→ 降下（Phase 4）→ リリース（Phase 5）→ 退避（Phase 6）を実行し、落下検知と成否を返す
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import torch

from isaaclab_tutorial.tasks.place_vial.mdp.progress import ball_place_progress
from isaaclab_tutorial.tasks.place_vial.mdp.task import (
    BOX_SHAPES,
    _ball_in_single_box,
    ball_is_holding,
    discover_scene_boxes,
)

from .vlm_state_machine import ensure_vlm_state


@dataclass
class SkillStatus:
    """原子スキルの実行結果。"""

    ok: bool
    reason: str
    steps: int = 0
    details: dict[str, Any] = field(default_factory=dict)


class RobotSkills:
    """Isaac Lab 環境と RL ポリシーをラップする原子スキル実行器。"""

    def __init__(self, vec_env: Any, raw_env: Any, policy: Any) -> None:
        self.vec_env = vec_env
        self.raw_env = raw_env
        self.policy = policy
        self.obs: Any = None
        self.total_steps: int = 0
        # 外部クローズドループ制御モードを有効化（step 0 の自動ワンショット VLM 問い合わせを停止）
        self.raw_env._so101_vlm_external_control = True
        ensure_vlm_state(self.raw_env)

    def reset_episode(self) -> None:
        """環境をリセットして初期観測を取得する（部品山積みシナリオ時は重力で落ち着くまで数ステップ進める）。"""
        self.raw_env._so101_active_object_name = "ball"
        self.vec_env.reset()
        self.obs = self.vec_env.get_observations()
        self.raw_env._so101_vlm_external_control = True
        self.raw_env._so101_vlm_queried[:] = True
        self.raw_env._so101_vlm_phase[:] = -1  # 開始時はホーム姿勢維持
        self.total_steps = 0
        scenario = getattr(getattr(self.raw_env, "cfg", None), "_scenario", None)
        if scenario is not None and getattr(scenario, "part_piles", None):
            # 3トレーの部品群を重力でトレー内へ完全に落ち着かせる（約1.3秒）
            for _ in range(40):
                if not self._step_once():
                    break

    def _step_once(self) -> bool:
        """1 制御ステップ（30 Hz）進める。シミュレータ終了時は False を返す。"""
        if not self.raw_env.sim.is_running():
            return False
        if self.obs is None:
            self.obs = self.vec_env.get_observations()
        with torch.inference_mode():
            actions = self.policy(self.obs)
        # クローズドループ実行中はエピソード時間切れによる勝手なリセットを防ぐ
        if hasattr(self.raw_env, "episode_length_buf") and hasattr(self.raw_env, "max_episode_length"):
            if int(self.raw_env.episode_length_buf[0].item()) >= int(self.raw_env.max_episode_length) - 2:
                self.raw_env.episode_length_buf[:] = 1
        self.obs, _, _, _ = self.vec_env.step(actions)
        self.total_steps += 1
        return True

    def list_tabletop_objects(self) -> list[str]:
        """シーン内の把持対象オブジェクト名（``ball`` / ``extra_obj_*`` / ``part_*``）を返す。"""
        keys = set(self.raw_env.scene.keys())  # noqa: SIM118
        names = ["ball"] if "ball" in keys else []
        extras = sorted(k for k in keys if k.startswith("extra_obj_"))
        parts = sorted(k for k in keys if k.startswith("part_"))
        return names + extras + parts

    def find_nearest_tabletop_object(
        self,
        target_xy: tuple[float, float],
        *,
        exclude_in_box: bool = True,
    ) -> tuple[str, float]:
        """指定したローカル XY に最も近い机上オブジェクト名と距離 [m] を返す。

        ``exclude_in_box=True``（既定）のときは既にいずれかの箱に入っている物体を候補から除外し、
        投入済みオブジェクトの誤再把持を防ぐ。山積み（多段に重なった部品群）では、最近傍から
        2.5cm 以内の候補のうち **最も高い位置（山の上層）にある部品** を優先して選ぶ。
        """
        origins = self.raw_env.scene.env_origins[0]
        box_names = discover_scene_boxes(self.raw_env) if exclude_in_box else []
        candidates: list[tuple[str, float, float]] = []
        for name in self.list_tabletop_objects():
            if exclude_in_box and any(self.is_object_in_box(name, bname) for bname in box_names):
                continue
            pos = self.raw_env.scene[name].data.root_pos_w.torch[0] - origins
            px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
            if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)):
                continue
            d = math.hypot(px - target_xy[0], py - target_xy[1])
            candidates.append((name, d, pz))
        if not candidates:
            return "ball", float("inf")
        min_dist = min(c[1] for c in candidates)
        near_top = [c for c in candidates if c[1] <= min_dist + 0.025]
        # 最も上にある（Z が最大の）部品を優先
        best_name, best_dist, _ = max(near_top, key=lambda c: c[2])
        return best_name, best_dist

    def get_object_category(self, entity_name: str) -> str:
        """エンティティ名から色・部品種別の正規カテゴリキーを返す（未登録時はエンティティ名）。"""
        cfg = getattr(self.raw_env, "cfg", None)
        meta_map = getattr(cfg, "_so101_object_meta_by_entity", None)
        if isinstance(meta_map, dict) and entity_name in meta_map:
            cat = str(meta_map[entity_name].get("category", "")).strip().lower()
            if cat:
                return cat
        part_map = getattr(cfg, "_so101_part_type_by_entity", None)
        if isinstance(part_map, dict) and entity_name in part_map:
            return str(part_map[entity_name]).strip().lower()
        return str(entity_name).strip().lower()

    def inventory_outside_boxes(self) -> dict[str, int]:
        """まだどの箱にも入っていない机上オブジェクトをカテゴリ別に集計して返す。"""
        counts: dict[str, int] = {}
        for obj_name, _ in self.list_remaining_objects_outside_boxes():
            cat = self.get_object_category(obj_name)
            counts[cat] = counts.get(cat, 0) + 1
        return counts

    def counts_in_box_by_category(self, box_name: str) -> dict[str, int]:
        """指定箱の内部に入っている投入対象オブジェクトをカテゴリ別に集計して返す。"""
        counts: dict[str, int] = {}
        for obj_name in self.list_tabletop_objects():
            if self.is_object_in_box(obj_name, box_name):
                cat = self.get_object_category(obj_name)
                counts[cat] = counts.get(cat, 0) + 1
        return counts

    def identify_actually_held_object(self, max_dist_m: float = 0.055) -> str | None:
        """現在グリッパー爪中心に最も近く、かつ机上から浮いている実エンティティ名を返す。"""
        from isaaclab_tutorial.tasks.place_vial.mdp.task import grasp_center_w

        origins = self.raw_env.scene.env_origins[0]
        tcp_local = grasp_center_w(self.raw_env)[0] - origins
        tx, ty, tz = float(tcp_local[0].item()), float(tcp_local[1].item()), float(tcp_local[2].item())
        best_name: str | None = None
        best_dist = float("inf")
        for name in self.list_tabletop_objects():
            pos = self.raw_env.scene[name].data.root_pos_w.torch[0] - origins
            px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
            if pz <= 0.045:
                continue
            d = math.sqrt((px - tx) ** 2 + (py - ty) ** 2 + (pz - tz) ** 2)
            if d < best_dist and d <= max_dist_m:
                best_dist = d
                best_name = name
        return best_name

    def is_holding_any_object(self) -> bool:
        """いずれかの机上オブジェクトを現在グリッパーで把持して浮かせているかを返す。"""
        if bool(ball_is_holding(self.raw_env)[0].item()):
            return True
        return self.identify_actually_held_object() is not None

    def is_object_in_box(self, object_name: str, box_name: str) -> bool:
        """指定オブジェクトが指定箱の内部に入っているかを物理座標で判定する。"""
        prev = getattr(self.raw_env, "_so101_active_object_name", "ball")
        try:
            self.raw_env._so101_active_object_name = object_name
            return bool(_ball_in_single_box(self.raw_env, box_name)[0].item())
        finally:
            self.raw_env._so101_active_object_name = prev

    def list_remaining_objects_outside_boxes(self) -> list[tuple[str, tuple[float, float]]]:
        """まだどの箱にも入っていない机上オブジェクトの ``(entity_name, (x, y))`` 一覧を返す。"""
        origins = self.raw_env.scene.env_origins[0]
        box_names = discover_scene_boxes(self.raw_env)

        remaining: list[tuple[str, tuple[float, float]]] = []
        for obj_name in self.list_tabletop_objects():
            if any(self.is_object_in_box(obj_name, bname) for bname in box_names):
                continue
            pos = self.raw_env.scene[obj_name].data.root_pos_w.torch[0] - origins
            remaining.append((obj_name, (float(pos[0]), float(pos[1]))))
        return remaining

    def count_objects_in_box(self, box_name: str) -> int:
        """指定箱の内部に現在入っている物体数（初期ボール＋投入済みオブジェクト）を物理座標で数える。"""
        scene_keys = set(self.raw_env.scene.keys())  # noqa: SIM118
        initial_in_box = sum(
            1
            for j in range(3)
            if f"{box_name}_ball_{j}" in scene_keys and self.is_object_in_box(f"{box_name}_ball_{j}", box_name)
        )
        placed_count = sum(1 for obj_name in self.list_tabletop_objects() if self.is_object_in_box(obj_name, box_name))
        return initial_in_box + placed_count

    def get_box_capacity(self, box_name: str) -> int:
        """指定箱の最大収容個数を返す（小型部品山積みシナリオでは 25 個まで許容）。"""
        scenario = getattr(getattr(self.raw_env, "cfg", None), "_scenario", None)
        if scenario is not None and getattr(scenario, "part_piles", None):
            return 25
        if box_name in self.raw_env.scene.keys():  # noqa: SIM118
            shape = str(getattr(self.raw_env.scene[box_name].cfg.spawn, "shape", "square"))
            spec = BOX_SHAPES.get(shape)
            if spec and "slots" in spec:
                return len(spec["slots"])  # type: ignore[arg-type]
        return 4

    def find_free_slot_offset(self, box_name: str, slot_offsets: tuple[tuple[float, float], ...]) -> tuple[float, float]:
        """空トレイ／複数投入時に、すでに物体があるスロットを避けて最も空いているスロットの ``(dx, dy)`` を返す。"""
        origins = self.raw_env.scene.env_origins[0]
        box_xy = (self.raw_env.scene[box_name].data.root_pos_w.torch[0] - origins)[:2]
        occupied_xy: list[tuple[float, float]] = []
        for obj_name in self.list_tabletop_objects():
            if self.is_object_in_box(obj_name, box_name):
                p = (self.raw_env.scene[obj_name].data.root_pos_w.torch[0] - origins)[:2]
                occupied_xy.append((float(p[0] - box_xy[0]), float(p[1] - box_xy[1])))
        for dx, dy in slot_offsets:
            if all(math.hypot(dx - ox, dy - oy) > 0.032 for ox, oy in occupied_xy):
                return (dx, dy)
        # 全スロットが占有済み（5個目以降の小型部品投入など）の場合は占有数が最小のスロットへ分散する
        def _slot_score(slot: tuple[float, float]) -> tuple[int, float]:
            dx, dy = slot
            nearby = sum(1 for ox, oy in occupied_xy if math.hypot(dx - ox, dy - oy) <= 0.032)
            nearest_d = min((math.hypot(dx - ox, dy - oy) for ox, oy in occupied_xy), default=1.0)
            return (nearby, -nearest_d)

        return min(slot_offsets, key=_slot_score)

    def look_around(self, max_steps: int = 60) -> SkillStatus:
        """アームを横へ大きく退避させ、アーム直下の死角を俯瞰カメラから確認できるようにする。"""
        ensure_vlm_state(self.raw_env)
        arm_ids = self.raw_env._so101_vlm_arm_joint_ids
        current_q = self.raw_env.scene["robot"].data.joint_pos.torch[:, arm_ids]
        look_q = torch.tensor([1.15, -1.35, 1.25, 0.80, -0.8044], device=self.raw_env.device).unsqueeze(0)
        self.raw_env._so101_vlm_phase[:] = -2
        self.raw_env._so101_vlm_phase_timer[:] = 0
        self.raw_env._so101_vlm_cmd_q[:] = current_q
        self.raw_env._so101_vlm_target_q[:] = look_q

        steps = 0
        for _ in range(max_steps):
            if not self._step_once():
                return SkillStatus(ok=False, reason="sim_stopped", steps=steps)
            steps += 1
            q_now = self.raw_env.scene["robot"].data.joint_pos.torch[:, arm_ids]
            if float((q_now - look_q).abs().amax().item()) < 0.08:
                break
        return SkillStatus(ok=True, reason="looked_around", steps=steps)

    def go_home(self, max_steps: int = 55) -> SkillStatus:
        """アームをホーム姿勢へ退避し、グリッパーを開く。"""
        from isaaclab_tutorial.tasks.place_vial.config.so101.env_cfg import WORKSHOP_INITIAL_JOINT_POSITION

        ensure_vlm_state(self.raw_env)
        arm_ids = self.raw_env._so101_vlm_arm_joint_ids
        current_q = self.raw_env.scene["robot"].data.joint_pos.torch[:, arm_ids]
        home_q = torch.tensor(WORKSHOP_INITIAL_JOINT_POSITION[:5], device=self.raw_env.device).unsqueeze(0)
        self.raw_env._so101_vlm_phase[:] = -1
        self.raw_env._so101_vlm_phase_timer[:] = 0
        self.raw_env._so101_vlm_cmd_q[:] = current_q
        self.raw_env._so101_vlm_target_q[:] = home_q

        steps = 0
        for _ in range(max_steps):
            if not self._step_once():
                return SkillStatus(ok=False, reason="sim_stopped", steps=steps)
            steps += 1
            q_now = self.raw_env.scene["robot"].data.joint_pos.torch[:, arm_ids]
            if float((q_now - home_q).abs().amax().item()) < 0.06:
                break
        return SkillStatus(ok=True, reason="at_home", steps=steps)

    def settle(self, steps: int = 12) -> SkillStatus:
        """直前の動作後（リリース後など）に物体が静止するまで現在フェーズのまま数ステップ進める。"""
        done_steps = 0
        for _ in range(max(0, int(steps))):
            if not self._step_once():
                return SkillStatus(ok=False, reason="sim_stopped", steps=done_steps)
            done_steps += 1
        return SkillStatus(ok=True, reason="settled", steps=done_steps)

    def hold_and_render(self, duration_s: float = 3.0, *, control_hz: float = 30.0) -> SkillStatus:
        """終了後の最終盤面をホーム姿勢のまま ``duration_s`` 秒間（既定 3 秒）実時間ペースで描画・録画保持する。"""
        if duration_s <= 0.0:
            return SkillStatus(ok=True, reason="held_0s", steps=0)
        ensure_vlm_state(self.raw_env)
        self.raw_env._so101_vlm_phase[:] = -1
        hz = max(1.0, float(control_hz))
        dt = 1.0 / hz
        n_steps = max(1, int(round(float(duration_s) * hz)))
        steps = 0
        t_start = time.monotonic()
        for i in range(n_steps):
            if not self._step_once():
                return SkillStatus(ok=False, reason="sim_stopped", steps=steps)
            try:
                self.raw_env.sim.render()
            except Exception:
                pass
            steps += 1
            target_t = t_start + (i + 1) * dt
            sleep_s = target_t - time.monotonic()
            if sleep_s > 0.0:
                time.sleep(sleep_s)
        return SkillStatus(ok=True, reason="held_after_finish", steps=steps)

    def observe(self) -> torch.Tensor:
        """全体俯瞰カメラを更新・描画して最新 RGB テンソル ``(1, H, W, 3)`` を返す。"""
        self.raw_env.sim.render()
        cam = self.raw_env.scene.sensors["overhead_camera"]
        cam.update(dt=self.raw_env.step_dt)
        return cam.data.output["rgb"].torch.clone()

    def observe_wrist(self) -> torch.Tensor | None:
        """手首カメラがシーンに存在する場合、最新 RGB テンソル ``(1, H, W, 3)`` を返す。"""
        if "wrist_camera" not in self.raw_env.scene.sensors:
            return None
        self.raw_env.sim.render()
        cam = self.raw_env.scene.sensors["wrist_camera"]
        cam.update(dt=self.raw_env.step_dt)
        return cam.data.output["rgb"].torch.clone()

    # リトライ時に同じ軌道・同じ手首角度で失敗を繰り返さないためのアプローチ切替テーブル:
    # (wrist_roll_rad, dx_m, dy_m, pregrasp_clearance_m, label)
    _PICK_APPROACH_PATTERNS: tuple[tuple[float, float, float, float, str], ...] = (
        (-0.8044, 0.0, 0.0, 0.045, "標準"),
        (-0.8044 + 0.5 * math.pi, 0.0, 0.0, 0.045, "手首+90°"),
        (-0.8044 - 0.25 * math.pi, 0.012, 0.0, 0.032, "手首-45°・手前低め"),
        (-0.8044 + 0.25 * math.pi, -0.012, 0.0, 0.032, "手首+45°・奥低め"),
    )

    def pick(
        self,
        target_xy: tuple[float, float],
        *,
        approach_timeout: int = 130,
        grasp_timeout: int = 210,
        lift_timeout: int = 100,
        drop_grace_steps: int = 12,
        max_snap_dist: float = 0.060,
        simulate_drop_once: bool = False,
        attempt_index: int = 0,
    ) -> SkillStatus:
        """指定座標の対象オブジェクトへ接近（Phase 0）→ RL 把持（Phase 1）→ 垂直持ち上げ（Phase 2）を行う。

        VLM がアーム本体や何もない場所を指した際に別色の物体へ誤って吸着しないよう、
        ``max_snap_dist`` [m] 以内に机上オブジェクトが無い場合は ``no_object_near_target`` で失敗を返す。
        リトライ時（``attempt_index >= 1``）は手首角度（+90° / -45° / +45°）・微オフセット・接近高さを
        自動で切り替えて別アプローチで把持する。
        """
        ensure_vlm_state(self.raw_env)
        obj_name, dist_m = self.find_nearest_tabletop_object(target_xy)
        if dist_m > max_snap_dist:
            return SkillStatus(
                ok=False,
                reason="no_object_near_target",
                steps=0,
                details={
                    "target_xy": target_xy,
                    "nearest_object": obj_name,
                    "nearest_dist_m": round(dist_m, 4),
                    "max_snap_dist_m": max_snap_dist,
                },
            )
        self.raw_env._so101_active_object_name = obj_name
        # 対象部品ごとの把持半径を反映（ボルト・ナット・ペグのサイズ差に追従）
        radius_map = getattr(getattr(self.raw_env, "cfg", None), "_so101_part_radius_by_entity", None)
        if isinstance(radius_map, dict) and obj_name in radius_map and hasattr(self.raw_env, "_so101_ball_radius"):
            self.raw_env._so101_ball_radius[:] = float(radius_map[obj_name])
        # 2個目以降の把持開始時に、前回把持で張り付いた進捗フラグ (grasped/lifted) と手首角度を確実にリセットする
        ball_place_progress(self.raw_env).reset()

        pat_idx = max(0, int(attempt_index)) % len(self._PICK_APPROACH_PATTERNS)
        wrist_roll, off_x, off_y, clearance, pat_label = self._PICK_APPROACH_PATTERNS[pat_idx]
        self.raw_env._so101_vlm_saved_wrist_roll[:] = wrist_roll
        self.raw_env._so101_vlm_pregrasp_clearance = clearance
        if pat_idx > 0:
            print(
                f"[Pick 別アプローチ] attempt={attempt_index} ({pat_label}: "
                f"wrist_roll={wrist_roll:+.2f}rad, offset=({off_x:+.3f},{off_y:+.3f}), clearance={clearance:.3f}m)"
            )

        arm_ids = self.raw_env._so101_vlm_arm_joint_ids
        current_q = self.raw_env.scene["robot"].data.joint_pos.torch[:, arm_ids]
        self.raw_env._so101_vlm_ball_xy[:, 0] = float(target_xy[0]) + off_x
        self.raw_env._so101_vlm_ball_xy[:, 1] = float(target_xy[1]) + off_y
        self.raw_env._so101_vlm_queried[:] = True
        self.raw_env._so101_vlm_phase[:] = 0
        self.raw_env._so101_vlm_phase_timer[:] = 0
        self.raw_env._so101_vlm_cmd_q[:] = current_q
        self.raw_env._so101_vlm_target_q[:] = current_q

        steps = 0
        phase0_steps = 0
        phase1_steps = 0
        phase2_steps = 0
        not_holding_streak = 0
        dropped_injected = False
        max_total = approach_timeout + grasp_timeout + lift_timeout

        for _ in range(max_total):
            if not self._step_once():
                return SkillStatus(ok=False, reason="sim_stopped", steps=steps, details={"object": obj_name})
            steps += 1
            phase = int(self.raw_env._so101_vlm_phase[0].item())

            if phase == 0:
                phase0_steps += 1
                if phase0_steps > approach_timeout:
                    return SkillStatus(
                        ok=False,
                        reason="approach_timeout",
                        steps=steps,
                        details={"object": obj_name, "target_xy": target_xy, "nearest_dist_m": dist_m},
                    )
            elif phase == 1:
                phase1_steps += 1
                if phase1_steps > grasp_timeout:
                    return SkillStatus(
                        ok=False,
                        reason="grasp_timeout",
                        steps=steps,
                        details={"object": obj_name, "target_xy": target_xy, "nearest_dist_m": dist_m},
                    )
            elif phase == 2:
                phase2_steps += 1
                # リカバリ検証用の故意の落下（グリッパーを開いて 15 ステップ進め、実際に机上へ落としてから失敗を返す）
                if simulate_drop_once and not dropped_injected and phase2_steps == 5:
                    dropped_injected = True
                    self.raw_env._so101_vlm_phase[:] = 5  # RELEASE: 指を開いて落とす
                    for _ in range(15):
                        if not self._step_once():
                            return SkillStatus(ok=False, reason="sim_stopped", steps=steps, details={"object": obj_name})
                        steps += 1
                    return SkillStatus(
                        ok=False,
                        reason="dropped_during_lift",
                        steps=steps,
                        details={"object": obj_name, "simulated": True},
                    )
                if not bool(ball_is_holding(self.raw_env)[0].item()):
                    not_holding_streak += 1
                    if not_holding_streak >= drop_grace_steps:
                        return SkillStatus(
                            ok=False,
                            reason="dropped_during_lift",
                            steps=steps,
                            details={"object": obj_name},
                        )
                else:
                    not_holding_streak = 0
                if phase2_steps > lift_timeout:
                    return SkillStatus(
                        ok=False,
                        reason="lift_timeout",
                        steps=steps,
                        details={"object": obj_name},
                    )
            elif phase >= 3:
                # Phase 2 垂直持ち上げ完了（Phase 3 遷移直後）で pick スキル成功！
                # 直後に move_eef / release_at_table (phase=-3) が呼ばれても勝手に開かないよう閉じ状態を同期
                if not hasattr(self.raw_env, "_so101_vlm_gripper_open"):
                    self.raw_env._so101_vlm_gripper_open = torch.zeros(
                        self.raw_env.num_envs, dtype=torch.bool, device=self.raw_env.device
                    )
                else:
                    self.raw_env._so101_vlm_gripper_open[:] = False
                return SkillStatus(
                    ok=True,
                    reason="picked",
                    steps=steps,
                    details={"object": obj_name, "target_xy": target_xy},
                )

        return SkillStatus(ok=False, reason="pick_timeout", steps=steps, details={"object": obj_name})

    def place(
        self,
        box_color_or_name: str | None,
        slot_offset: tuple[float, float],
        *,
        transport_timeout: int = 130,
        drop_timeout: int = 40,
        retract_steps: int = 25,
        drop_grace_steps: int = 12,
    ) -> SkillStatus:
        """把持中のオブジェクトを指定箱・指定スロットへ運搬（Phase 3）→ 降下（4）→ 解放（5）→ 退避（6）する。"""
        ensure_vlm_state(self.raw_env)
        if box_color_or_name:
            self.raw_env._so101_target_box = box_color_or_name
        self.raw_env._so101_vlm_slot_offset[:, 0] = float(slot_offset[0])
        self.raw_env._so101_vlm_slot_offset[:, 1] = float(slot_offset[1])
        self.raw_env._so101_vlm_phase[:] = 3
        self.raw_env._so101_vlm_phase_timer[:] = 0

        steps = 0
        phase3_steps = 0
        phase4_steps = 0
        phase6_steps = 0
        not_holding_streak = 0
        max_total = transport_timeout + drop_timeout + retract_steps + 30

        for _ in range(max_total):
            if not self._step_once():
                return SkillStatus(ok=False, reason="sim_stopped", steps=steps)
            steps += 1
            phase = int(self.raw_env._so101_vlm_phase[0].item())

            if phase == 3:
                phase3_steps += 1
                if not bool(ball_is_holding(self.raw_env)[0].item()):
                    not_holding_streak += 1
                    if not_holding_streak >= drop_grace_steps:
                        return SkillStatus(ok=False, reason="dropped_during_transport", steps=steps)
                else:
                    not_holding_streak = 0
                if phase3_steps > transport_timeout:
                    return SkillStatus(ok=False, reason="transport_timeout", steps=steps)
            elif phase == 4:
                phase4_steps += 1
                if phase4_steps > drop_timeout:
                    self.raw_env._so101_vlm_phase[:] = 5
                    self.raw_env._so101_vlm_phase_timer[:] = 0
            elif phase == 6:
                phase6_steps += 1
                if phase6_steps >= retract_steps:
                    return SkillStatus(ok=True, reason="placed", steps=steps)

        return SkillStatus(ok=False, reason="place_timeout", steps=steps)

    def release_at_table(self, drop_xy: tuple[float, float] | None = None) -> SkillStatus:
        """誤把持検知時に、箱へ運ばず机上（元位置付近または現在 XY）へ降ろして解放・退避する。

        机上降下位置へ到達するまでグリッパーを閉じたまま運び、降下完了後に指を開いて解放する。
        """
        ex, ey, _ = self.get_eef_pos()
        tx, ty = (float(drop_xy[0]), float(drop_xy[1])) if drop_xy is not None else (ex, ey)
        total_steps = 0
        st1 = self.move_eef(tx, ty, 0.095, max_steps=65, refine_iters=2, keep_gripper_closed=True)
        total_steps += st1.steps
        if not st1.ok:
            return SkillStatus(ok=False, reason=st1.reason, steps=total_steps)
        st2 = self.set_gripper(open_gripper=True, hold_steps=20)
        total_steps += st2.steps
        if not st2.ok:
            return SkillStatus(ok=False, reason=st2.reason, steps=total_steps)
        st3 = self.move_eef(tx, ty, 0.16, max_steps=50, refine_iters=1, keep_gripper_closed=False)
        total_steps += st3.steps
        if not st3.ok:
            return SkillStatus(ok=False, reason=st3.reason, steps=total_steps)
        return SkillStatus(ok=True, reason="released_at_table", steps=total_steps, details={"drop_xy": (tx, ty)})

    # ------------------------------------------------------------------
    # Pure LLM ツール呼び出し用プリミティブ（RL モデル非依存）
    # ------------------------------------------------------------------
    def get_eef_pos(self) -> tuple[float, float, float]:
        """現在の両爪中心（TCP）のロボット基準ローカル座標 ``(x, y, z)`` [m] を返す。"""
        from isaaclab_tutorial.tasks.place_vial.mdp.task import grasp_center_w

        origins = self.raw_env.scene.env_origins[0]
        tcp = grasp_center_w(self.raw_env)[0] - origins
        return (float(tcp[0].item()), float(tcp[1].item()), float(tcp[2].item()))

    def move_eef(
        self,
        x: float,
        y: float,
        z: float,
        *,
        max_steps: int = 85,
        tol_m: float = 0.010,
        refine_iters: int = 3,
        keep_gripper_closed: bool | None = None,
    ) -> SkillStatus:
        """FK テーブル＋閉ループ位置補正で、手先（TCP）を任意のローカル 3D 座標 ``(x, y, z)`` へ高精度移動する。"""
        from isaaclab_tutorial.control.fk_trajectory import solve_arm_joints_from_table

        ensure_vlm_state(self.raw_env)
        # 安全ワークスペース内へクランプ（机突き抜け・可動域外を防止）
        cx = max(0.14, min(0.44, float(x)))
        cy = max(-0.26, min(0.26, float(y)))
        cz = max(0.038, min(0.28, float(z)))

        device = self.raw_env.device
        arm_ids = self.raw_env._so101_vlm_arm_joint_ids
        if not hasattr(self.raw_env, "_so101_vlm_gripper_open"):
            self.raw_env._so101_vlm_gripper_open = torch.ones(self.raw_env.num_envs, dtype=torch.bool, device=device)
        if keep_gripper_closed is not None:
            self.raw_env._so101_vlm_gripper_open[:] = not bool(keep_gripper_closed)

        vx, vy, vz = cx, cy, cz
        total_steps = 0
        for it in range(max(1, refine_iters)):
            current_q = self.raw_env.scene["robot"].data.joint_pos.torch[:, arm_ids]
            target_xyz = torch.tensor([[vx, vy, vz]], dtype=torch.float32, device=device)
            target_q = solve_arm_joints_from_table(self.raw_env, target_xyz).clone()

            self.raw_env._so101_vlm_phase[:] = -3
            self.raw_env._so101_vlm_phase_timer[:] = 0
            self.raw_env._so101_vlm_cmd_q[:] = current_q
            self.raw_env._so101_vlm_target_q[:] = target_q

            iter_budget = max_steps if it == 0 else 40
            for _ in range(iter_budget):
                if not self._step_once():
                    return SkillStatus(ok=False, reason="sim_stopped", steps=total_steps)
                total_steps += 1
                q_now = self.raw_env.scene["robot"].data.joint_pos.torch[:, arm_ids]
                if float((q_now - target_q).abs().amax().item()) < 0.03:
                    break

            ex, ey, ez = self.get_eef_pos()
            err_x, err_y, err_z = cx - ex, cy - ey, cz - ez
            err_m = math.sqrt(err_x**2 + err_y**2 + err_z**2)
            if err_m <= tol_m:
                break
            # 重力たわみ・FK テーブル誤差を閉ループ補正（暴走防止のため補正幅を ±3cm へ制限）
            vx = max(0.10, min(0.48, vx + max(-0.03, min(0.03, 0.7 * err_x))))
            vy = max(-0.30, min(0.30, vy + max(-0.03, min(0.03, 0.7 * err_y))))
            vz = max(0.030, min(0.32, vz + max(-0.03, min(0.03, 0.7 * err_z))))

        ex, ey, ez = self.get_eef_pos()
        err_cm = math.sqrt((ex - cx) ** 2 + (ey - cy) ** 2 + (ez - cz) ** 2) * 100.0
        holding = bool(ball_is_holding(self.raw_env)[0].item())
        return SkillStatus(
            ok=True,
            reason="moved_eef",
            steps=total_steps,
            details={
                "target_xyz": (round(cx, 3), round(cy, 3), round(cz, 3)),
                "actual_xyz": (round(ex, 3), round(ey, 3), round(ez, 3)),
                "err_cm": round(err_cm, 2),
                "holding": holding,
            },
        )

    def move_eef_delta(
        self,
        dx: float,
        dy: float,
        dz: float,
        *,
        max_steps: int = 65,
        tol_m: float = 0.012,
    ) -> SkillStatus:
        """現在の手先位置から相対オフセット ``(dx, dy, dz)`` [m] だけ微調整移動する。"""
        ex, ey, ez = self.get_eef_pos()
        return self.move_eef(ex + float(dx), ey + float(dy), ez + float(dz), max_steps=max_steps, tol_m=tol_m)

    def set_gripper(self, open_gripper: bool, *, hold_steps: int = 25) -> SkillStatus:
        """現在のアーム姿勢を維持したままグリッパーを開閉する（``True=開く``, ``False=閉じる``）。"""
        ensure_vlm_state(self.raw_env)
        device = self.raw_env.device
        arm_ids = self.raw_env._so101_vlm_arm_joint_ids
        current_q = self.raw_env.scene["robot"].data.joint_pos.torch[:, arm_ids]

        if not hasattr(self.raw_env, "_so101_vlm_gripper_open"):
            self.raw_env._so101_vlm_gripper_open = torch.ones(self.raw_env.num_envs, dtype=torch.bool, device=device)
        self.raw_env._so101_vlm_gripper_open[:] = bool(open_gripper)
        self.raw_env._so101_vlm_phase[:] = -3
        self.raw_env._so101_vlm_phase_timer[:] = 0
        self.raw_env._so101_vlm_cmd_q[:] = current_q
        self.raw_env._so101_vlm_target_q[:] = current_q

        steps = 0
        for _ in range(hold_steps):
            if not self._step_once():
                return SkillStatus(ok=False, reason="sim_stopped", steps=steps)
            steps += 1
        holding = bool(ball_is_holding(self.raw_env)[0].item())
        return SkillStatus(
            ok=True,
            reason="gripper_opened" if open_gripper else "gripper_closed",
            steps=steps,
            details={"open": bool(open_gripper), "holding": holding},
        )
