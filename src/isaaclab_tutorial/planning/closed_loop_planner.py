"""クローズドループ VLM プランナー＆モニタリングループ（Phase 5-2 強化版）。

1. 開始時に VLM で指示の実行可否と色・種別ごとの目標個数（``GoalTracker``）を確定（意味不明・不可能指示は即 reject）
2. ``go_home()`` → ``observe()`` + ``observe_wrist()`` で机上全体と手首カメラを撮影
3. VLM が色・種別ごとの進捗を踏まえ「次に掴む対象（位置・期待ラベル）・投入先の箱・完了/拒否」を判断（モック自動フォールバックなし）
4. ``pick(target_xy)`` → ``place(target_box, slot_offset)`` → ``go_home()``（アーム退避）
5. ホーム退避後の遮蔽がない俯瞰カメラ画像から VLM で箱内の色・種別別個数を確認し、全目標を達成した場合のみ完了
6. リトライ上限・連続 VLM エラー到達時は ``on_limit_reached`` コールバックで継続／再指示／終了のユーザー判断に対応
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from isaaclab_tutorial.perception import (
    SLOT_OFFSETS,
    SLOT_OFFSETS_BY_SHAPE,
    ask_local_vlm_empty_slot,
    ask_local_vlm_plan_step,
    ask_vlm_count_objects_in_box,
    ask_vlm_parse_instruction_goal,
    get_overhead_camera_params,
    resolve_target_box_color,
)
from isaaclab_tutorial.tasks.place_vial.mdp.task import BOX_HEIGHT, BOX_SIZE, discover_scene_boxes

from .goal_tracker import GoalTracker
from .skills import RobotSkills
from .vlm_state_machine import resolve_active_box


@dataclass
class PlannerResult:
    """1 ユーザー指示に対するクローズドループ実行結果。"""

    status: str  # "done" | "rejected" | "failed" | "vlm_error" | "reprompt" | "stopped"
    reason: str
    completed_placements: int = 0
    retries: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)


class ClosedLoopVLMPlanner:
    """VLM 状況判断・原子スキル実行・投入後の俯瞰箱内確認・失敗時リカバリを統合するクローズドループ実行器。"""

    def __init__(
        self,
        skills: RobotSkills,
        *,
        vlm_url: str = "http://localhost:11434/api/chat",
        vlm_model: str = "gemma4:12b",
        vlm_provider: str | None = None,
        mock_vlm: bool = False,
        max_retries: int = 3,
        max_placements: int = 4,
        simulate_drop_once: bool = False,
        validate_goal_with_vlm: bool = True,
        verify_box_with_vlm: bool = True,
        max_consecutive_vlm_errors: int = 2,
        on_limit_reached: Callable[[dict[str, Any]], str] | None = None,
    ) -> None:
        self.skills = skills
        self.vlm_url = vlm_url
        self.vlm_model = vlm_model
        self.vlm_provider = vlm_provider
        self.mock_vlm = mock_vlm
        self.max_retries = max_retries
        self.max_placements = max_placements
        self._simulate_drop_remaining = simulate_drop_once
        self.validate_goal_with_vlm = validate_goal_with_vlm
        self.verify_box_with_vlm = verify_box_with_vlm
        self.max_consecutive_vlm_errors = max(1, int(max_consecutive_vlm_errors))
        self.on_limit_reached = on_limit_reached

    def _collect_available_boxes(self) -> list[tuple[str, str]]:
        """シーン内に存在する箱の ``(entity_name, label)`` 一覧をシナリオ／シーンから動的に収集する。"""
        env = self.skills.raw_env
        box_names = discover_scene_boxes(env)
        boxes: list[tuple[str, str]] = []
        for name in box_names:
            if name == "box":
                boxes.append((name, "tabletop box"))
            else:
                boxes.append((name, name.removeprefix("box_")))
        return boxes

    def _safe_inventory_outside(self) -> dict[str, int]:
        fn = getattr(self.skills, "inventory_outside_boxes", None)
        if callable(fn):
            return dict(fn())
        counts: dict[str, int] = {}
        part_map = getattr(getattr(self.skills.raw_env, "cfg", None), "_so101_part_type_by_entity", {}) or {}
        for name, _ in self.skills.list_remaining_objects_outside_boxes():
            cat = str(part_map.get(name, name)).strip().lower()
            counts[cat] = counts.get(cat, 0) + 1
        return counts

    def _safe_counts_in_box(self, box_name: str | None) -> dict[str, int] | None:
        if not box_name:
            return None
        fn = getattr(self.skills, "counts_in_box_by_category", None)
        if callable(fn):
            return dict(fn(box_name))
        return None

    def _safe_object_category(self, entity_name: str) -> str:
        fn = getattr(self.skills, "get_object_category", None)
        if callable(fn):
            return str(fn(entity_name))
        part_map = getattr(getattr(self.skills.raw_env, "cfg", None), "_so101_part_type_by_entity", {}) or {}
        return str(part_map.get(entity_name, entity_name)).strip().lower()

    def _box_remaining_capacities(self) -> dict[str, int]:
        caps: dict[str, int] = {}
        for bid, _ in self._collect_available_boxes():
            cap = int(self.skills.get_box_capacity(bid))
            used = int(self.skills.count_objects_in_box(bid))
            caps[bid] = max(0, cap - used)
        return caps

    def _build_scene_context(self) -> str | None:
        """供給トレーと山積み部品の対応説明（VLM プロンプト補足用）をシナリオから自動生成する。"""
        scenario = getattr(getattr(self.skills.raw_env, "cfg", None), "_scenario", None)
        if scenario is None:
            return None
        part_piles = getattr(scenario, "part_piles", None) or []
        trays = getattr(scenario, "trays", None) or []
        if not part_piles:
            return None
        tray_by_id = {t.id: t for t in trays}
        items: list[str] = []
        for pile in part_piles:
            label = f"{pile.label_ja} ({pile.id})" if pile.label_ja else pile.id
            tray = tray_by_id.get(pile.tray_id) if pile.tray_id else None
            if tray is not None:
                tray_color = str(tray.color) if isinstance(tray.color, str) else tray.id
                items.append(f"{tray_color} tray ({tray.id}) = {label}")
            else:
                items.append(label)
        if not items:
            return None
        return (
            "Parts supply trays on the table (pick from these trays and place into the destination box; "
            "do NOT treat supply trays as destination boxes): "
            + ", ".join(items)
            + ". When the user requests a specific part type, select an object inside the matching tray."
        )

    def _mock_plan_step(self, instruction: str, completed_count: int) -> dict[str, Any]:
        """``--mock_vlm`` 明示指定時のみの決定論的プランナー（CPU テスト・オフライン検証用）。"""
        available_boxes = self._collect_available_boxes()
        box_ids = [b[0] for b in available_boxes]
        if len(box_ids) > 1:
            target_box: str | None = None
            low = instruction.lower()
            for bid, label in available_boxes:
                if bid.lower() in low or label.lower() in low:
                    target_box = bid
                    break
            if target_box is None:
                try:
                    color = resolve_target_box_color(instruction)
                    cand = f"box_{color}"
                    if cand in box_ids:
                        target_box = cand
                except ValueError:
                    pass
            if target_box is None:
                return {
                    "action": "reject",
                    "target_box": None,
                    "target_xy": None,
                    "target_label": None,
                    "reason": f"指定された箱はシーンに存在しません（候補: {box_ids}）。",
                }
        else:
            if any(bad in instruction for bad in ("緑の箱", "紫の箱", "存在しない")):
                return {
                    "action": "reject",
                    "target_box": None,
                    "target_xy": None,
                    "target_label": None,
                    "reason": "指定された箱はシーンに存在しません。",
                }
            target_box = box_ids[0]

        remaining = self.skills.list_remaining_objects_outside_boxes()
        if not remaining:
            return {
                "action": "done",
                "target_box": None,
                "target_xy": None,
                "target_label": None,
                "reason": "すべての対象オブジェクトが箱に入りました。",
            }

        part_type_map = getattr(getattr(self.skills.raw_env, "cfg", None), "_so101_part_type_by_entity", None)
        if isinstance(part_type_map, dict) and any(n.startswith("part_") for n, _ in remaining):
            import re

            m_cnt = re.search(r"(\d+)\s*(個|本|つ)?", instruction)
            want_count = int(m_cnt.group(1)) if m_cnt else 1
            if completed_count >= want_count:
                return {
                    "action": "done",
                    "target_box": None,
                    "target_xy": None,
                    "target_label": None,
                    "reason": f"指定された {want_count} 個の投入が完了しました。",
                }
            wanted_type: str | None = None
            for key, aliases in (
                ("bolt", ("ボルト", "ねじ", "ネジ", "bolt", "screw")),
                ("nut", ("ナット", "nut")),
                ("peg", ("ペグ", "ピン", "棒", "peg", "pin")),
            ):
                if any(a in instruction.lower() for a in aliases):
                    wanted_type = key
                    break
            filtered = [
                (n, xy) for n, xy in remaining if wanted_type is None or part_type_map.get(n) == wanted_type
            ]
            if not filtered:
                return {
                    "action": "reject",
                    "target_box": None,
                    "target_xy": None,
                    "target_label": None,
                    "reason": "指定された部品が見つかりません。",
                }
            obj_name, xy = filtered[0]
            return {
                "action": "pick_and_place",
                "target_box": target_box,
                "target_xy": xy,
                "target_label": wanted_type,
                "reason": f"モック計画: {obj_name} を {target_box} へ投入します（{completed_count + 1}/{want_count}）。",
            }

        wants_all = any(tok in instruction.lower() for tok in ("全部", "すべて", "全て", "all", "両方"))
        if completed_count >= 1 and not wants_all:
            return {
                "action": "done",
                "target_box": None,
                "target_xy": None,
                "target_label": None,
                "reason": "指定された投入が完了しました。",
            }

        obj_name, xy = remaining[0]
        return {
            "action": "pick_and_place",
            "target_box": target_box,
            "target_xy": xy,
            "target_label": None,
            "reason": f"モック計画: {obj_name} を {target_box} へ投入します。",
        }

    def _resolve_slot_offset(self, rgb: Any, target_box: str) -> tuple[float, float]:
        """対象箱の空きスロットオフセット ``(dx, dy)`` を解決する（VLM 失敗時の暗黙モック切替は行わない）。"""
        env = self.skills.raw_env
        env._so101_target_box = target_box
        box_name, box_color_key, box_local, (box_shape, box_size_x, box_size_y, box_height), _ = resolve_active_box(
            env, env.scene.env_origins
        )
        has_initial_balls = f"{box_name}_ball_0" in env.scene.keys()  # noqa: SIM118
        if not has_initial_balls:
            if len(self.skills.list_tabletop_objects()) > 1:
                slot_table = SLOT_OFFSETS_BY_SHAPE.get(box_shape, SLOT_OFFSETS)
                return self.skills.find_free_slot_offset(box_name, tuple(slot_table.values()))
            return (0.0, 0.0)

        if self.mock_vlm:
            if hasattr(env, "_so101_multibox_empty_slots") and (
                box_name in env._so101_multibox_empty_slots
                or (box_color_key is not None and box_color_key in env._so101_multibox_empty_slots)
            ):
                s_key = box_name if box_name in env._so101_multibox_empty_slots else box_color_key
                default_t = env._so101_multibox_empty_slots[s_key][0]
                return (float(default_t[0]), float(default_t[1]))
            if hasattr(env, "_so101_empty_slot_offset"):
                default_t = env._so101_empty_slot_offset[0]
                return (float(default_t[0]), float(default_t[1]))
            return (0.0, 0.0)

        cam_pos, focal_length, horizontal_aperture = get_overhead_camera_params(env)
        slot_key = ask_local_vlm_empty_slot(
            rgb,
            box_local_xy=(float(box_local[0, 0]), float(box_local[0, 1])),
            cam_pos=cam_pos,
            focal_length=focal_length,
            horizontal_aperture=horizontal_aperture,
            vlm_url=self.vlm_url,
            vlm_model=self.vlm_model,
            vlm_provider=self.vlm_provider,
            box_shape=box_shape,
            box_size_x=box_size_x,
            box_size_y=box_size_y,
            box_height=box_height,
            box_color_key=box_color_key,
        )
        slot_table = SLOT_OFFSETS_BY_SHAPE.get(box_shape, SLOT_OFFSETS)
        dx, dy = slot_table[slot_key]
        print(f"[ClosedLoop] 空きスロット判定: {box_name} -> {slot_key} ({dx:+.3f}, {dy:+.3f})")
        return (dx, dy)

    def _ask_limit_action(
        self,
        *,
        kind: str,
        reason: str,
        completed: int,
        retries: int,
        goal: GoalTracker,
    ) -> str:
        """上限到達・VLM エラー時にコールバックへ継続可否を問い合わせる（未設定時は ``'abort'``）。"""
        if self.on_limit_reached is None:
            return "abort"
        current_in_box = self._safe_counts_in_box(goal.target_box)
        ev = goal.evaluate(current_in_box)
        choice = self.on_limit_reached(
            {
                "kind": kind,
                "reason": reason,
                "completed": completed,
                "retries": retries,
                "target_counts": dict(goal.target_counts),
                "placed": dict(ev["placed"]),  # type: ignore[arg-type]
                "remaining": dict(ev["remaining"]),  # type: ignore[arg-type]
                "unexpected": dict(ev["unexpected"]),  # type: ignore[arg-type]
            }
        )
        return str(choice or "abort").strip().lower()

    def _count_box_objects_visually(
        self,
        rgb: Any,
        target_box: str,
        goal: GoalTracker,
    ) -> dict[str, object]:
        """投入・ホーム退避後の俯瞰カメラ画像（＋箱クロップ）から VLM で箱内の色・種別別個数を数える。"""
        env = self.skills.raw_env
        cam_pos, focal_length, horizontal_aperture = get_overhead_camera_params(env)
        box_local_xy: tuple[float, float] | None = None
        box_shape = "square"
        box_size_x = BOX_SIZE
        box_size_y = BOX_SIZE
        box_height = BOX_HEIGHT
        try:
            scene = env.scene
            if target_box in scene:
                ent = scene[target_box]
                origins = scene.env_origins[0]
                pos = ent.data.root_pos_w.torch[0] - origins
                box_local_xy = (float(pos[0]), float(pos[1]))
                spawn = getattr(getattr(ent, "cfg", None), "spawn", None)
                if spawn is not None:
                    box_shape = str(getattr(spawn, "shape", "square"))
                    base_sz = float(getattr(spawn, "size", BOX_SIZE))
                    box_size_x = float(getattr(spawn, "size_x", None) or base_sz)
                    box_size_y = float(getattr(spawn, "size_y", None) or base_sz)
                    box_height = float(getattr(spawn, "height", BOX_HEIGHT))
        except Exception:
            box_local_xy = None

        known_cats = sorted(
            {
                str(c).strip().lower()
                for c in (
                    list(self._safe_inventory_outside().keys())
                    + list((self._safe_counts_in_box(target_box) or {}).keys())
                    + list(goal.target_counts.keys())
                )
                if c and str(c).strip()
            }
        )
        return ask_vlm_count_objects_in_box(
            rgb,
            box_id=target_box,
            box_local_xy=box_local_xy,
            cam_pos=cam_pos,
            focal_length=focal_length,
            horizontal_aperture=horizontal_aperture,
            box_shape=box_shape,
            box_size_x=box_size_x,
            box_size_y=box_size_y,
            box_height=box_height,
            known_categories=known_cats or None,
            vlm_url=self.vlm_url,
            vlm_model=self.vlm_model,
            vlm_provider=self.vlm_provider,
        )

    def _release_wrong_object(self, target_xy: tuple[float, float]) -> bool:
        """スロット判定失敗時等に、把持中の物体を箱へ運ばず机上へ戻して解放する。"""
        release_fn = getattr(self.skills, "release_at_table", None)
        if callable(release_fn):
            st = release_fn(target_xy)
            if not st.ok and st.reason == "sim_stopped":
                return False
            return True
        home_st = self.skills.go_home()
        return home_st.ok

    def run_instruction(self, instruction: str) -> PlannerResult:
        """ユーザー指示をクローズドループで計画・実行・投入後の俯瞰箱内確認・リカバリ・完了確認する。"""
        retries = 0
        retry_budget = max(0, int(self.max_retries))
        completed = 0
        consecutive_vlm_errors = 0
        done_pushbacks = 0
        looked_around = False
        skip_next_go_home = False
        history: list[dict[str, Any]] = []
        conversation: list[dict[str, object]] = []
        last_feedback: str | None = None
        latest_visual_box_counts: dict[str, int] | None = None

        available_boxes = self._collect_available_boxes()
        scene_context = self._build_scene_context()
        goal = GoalTracker()

        # 0. 初回ホーム復帰＆指示バリデーション／目標仕様（色・個数）の構造化
        home_res = self.skills.go_home()
        if not home_res.ok:
            return PlannerResult(status="stopped", reason=home_res.reason, history=history)
        skip_next_go_home = True

        if not self.mock_vlm and self.validate_goal_with_vlm:
            parsed_goal: dict[str, object] | None = None
            while parsed_goal is None:
                rgb_init = self.skills.observe()
                inventory = self._safe_inventory_outside()
                caps = self._box_remaining_capacities()
                try:
                    parsed_goal = ask_vlm_parse_instruction_goal(
                        rgb_init,
                        instruction=instruction,
                        available_boxes=available_boxes,
                        available_inventory=inventory,
                        box_capacity_by_id=caps,
                        vlm_url=self.vlm_url,
                        vlm_model=self.vlm_model,
                        vlm_provider=self.vlm_provider,
                        scene_context=scene_context,
                    )
                except Exception as err:
                    msg = f"指示解析の VLM 呼び出しに失敗しました（モック自動切替なし）: {err}"
                    print(f"[ClosedLoop エラー] {msg}")
                    history.append({"event": "goal_parse_vlm_error", "error": str(err)})
                    choice = self._ask_limit_action(
                        kind="vlm_error", reason=msg, completed=completed, retries=retries, goal=goal
                    )
                    if choice == "continue":
                        # 検証を飛ばさずに目標解析を再試行する
                        continue
                    if choice == "reprompt":
                        return PlannerResult("reprompt", msg, completed, retries, history)
                    if choice == "quit":
                        return PlannerResult("stopped", msg, completed, retries, history)
                    return PlannerResult("vlm_error", msg, completed, retries, history)

            history.append({"event": "goal_parsed", "goal": parsed_goal})
            if not parsed_goal["executable"]:
                if parsed_goal.get("needs_look_around") and not looked_around:
                    looked_around = True
                    look_res = self.skills.look_around()
                    if not look_res.ok:
                        return PlannerResult("stopped", look_res.reason, completed, retries, history)
                    parsed_after_look: dict[str, object] | None = None
                    while parsed_after_look is None:
                        rgb_after_look = self.skills.observe()
                        try:
                            parsed_after_look = ask_vlm_parse_instruction_goal(
                                rgb_after_look,
                                instruction=instruction,
                                available_boxes=available_boxes,
                                available_inventory=self._safe_inventory_outside(),
                                box_capacity_by_id=self._box_remaining_capacities(),
                                vlm_url=self.vlm_url,
                                vlm_model=self.vlm_model,
                                vlm_provider=self.vlm_provider,
                                scene_context=scene_context,
                            )
                        except Exception as err:
                            msg = f"死角確認後の指示再解析に失敗しました（モック自動切替なし）: {err}"
                            print(f"[ClosedLoop エラー] {msg}")
                            history.append({"event": "goal_parse_after_look_error", "error": str(err)})
                            choice = self._ask_limit_action(
                                kind="vlm_error", reason=msg, completed=completed, retries=retries, goal=goal
                            )
                            if choice == "continue":
                                continue
                            if choice == "reprompt":
                                return PlannerResult("reprompt", msg, completed, retries, history)
                            if choice == "quit":
                                return PlannerResult("stopped", msg, completed, retries, history)
                            return PlannerResult("vlm_error", msg, completed, retries, history)
                    parsed_goal = parsed_after_look
                    history.append({"event": "goal_parsed_after_look_around", "goal": parsed_goal})
                if not parsed_goal["executable"]:
                    return PlannerResult(
                        status="rejected",
                        reason=str(parsed_goal["reason"]),
                        completed_placements=0,
                        retries=0,
                        history=history,
                    )
            tbox = str(parsed_goal["target_box"]) if parsed_goal.get("target_box") else None
            goal = GoalTracker(
                target_box=tbox,
                target_counts=dict(parsed_goal.get("target_counts") or {}),  # type: ignore[arg-type]
                any_count=int(parsed_goal["any_count"]) if parsed_goal.get("any_count") else None,
                baseline_counts=self._safe_counts_in_box(tbox) or {},
            )
            print(f"[ClosedLoop 目標確定] box={goal.target_box} {goal.format_progress_text(self._safe_counts_in_box(goal.target_box))}")

        # 動的な最大投入上限（固定値 4 による早期打ち切りを防ぐ）
        total_box_cap = sum(int(self.skills.get_box_capacity(bid)) for bid, _ in available_boxes)
        if goal.has_structured_goal:
            effective_max_placements = max(goal.total_required, 1)
        else:
            effective_max_placements = max(self.max_placements, total_box_cap)

        def _current_box_counts(box_name: str | None) -> dict[str, int] | None:
            if not self.mock_vlm and self.verify_box_with_vlm and latest_visual_box_counts is not None:
                return dict(latest_visual_box_counts)
            return self._safe_counts_in_box(box_name)

        cycle = 0
        cycle_budget = effective_max_placements + retry_budget + 5

        while cycle < cycle_budget:
            if not skip_next_go_home:
                home_res = self.skills.go_home()
                if not home_res.ok:
                    return PlannerResult(
                        status="stopped",
                        reason=home_res.reason,
                        completed_placements=completed,
                        retries=retries,
                        history=history,
                    )
            skip_next_go_home = False

            rgb = self.skills.observe()
            observe_wrist = getattr(self.skills, "observe_wrist", None)
            wrist_rgb = observe_wrist() if callable(observe_wrist) else None

            current_in_box = _current_box_counts(goal.target_box)
            progress_text = goal.format_progress_text(current_in_box)

            if self.mock_vlm:
                decision = self._mock_plan_step(instruction, completed)
            else:
                env = self.skills.raw_env
                cam_pos, focal_length, horizontal_aperture = get_overhead_camera_params(env)
                _, _, _, _, footprints = resolve_active_box(env, env.scene.env_origins)
                try:
                    decision = ask_local_vlm_plan_step(
                        rgb,
                        instruction=instruction,
                        available_boxes=available_boxes,
                        cam_pos=cam_pos,
                        focal_length=focal_length,
                        horizontal_aperture=horizontal_aperture,
                        vlm_url=self.vlm_url,
                        vlm_model=self.vlm_model,
                        vlm_provider=self.vlm_provider,
                        exclude_boxes=footprints,
                        completed_count=completed,
                        wrist_rgb_tensor=wrist_rgb,
                        conversation=conversation,
                        turn_feedback=last_feedback,
                        scene_context=scene_context,
                        goal_progress_text=progress_text or None,
                    )
                except Exception as err:
                    consecutive_vlm_errors += 1
                    msg = f"VLM計画呼び出しに失敗しました（モック自動切替なし, {consecutive_vlm_errors}/{self.max_consecutive_vlm_errors}）: {err}"
                    print(f"[ClosedLoop エラー] {msg}")
                    history.append({"cycle": cycle, "event": "vlm_error", "error": str(err)})
                    last_feedback = f"Previous VLM output was invalid ({err}). Output valid JSON only."
                    if consecutive_vlm_errors >= self.max_consecutive_vlm_errors:
                        choice = self._ask_limit_action(
                            kind="vlm_error", reason=msg, completed=completed, retries=retries, goal=goal
                        )
                        if choice == "continue":
                            consecutive_vlm_errors = 0
                            cycle_budget += 3
                            cycle += 1
                            continue
                        if choice == "reprompt":
                            return PlannerResult("reprompt", msg, completed, retries, history)
                        if choice == "quit":
                            return PlannerResult("stopped", msg, completed, retries, history)
                        return PlannerResult("vlm_error", msg, completed, retries, history)
                    cycle += 1
                    continue

            action = decision["action"]
            reason = str(decision["reason"])
            history.append({"cycle": cycle, "decision": decision})
            print(f"[ClosedLoop] cycle={cycle + 1} action={action} reason={reason}")

            if action == "look_around":
                consecutive_vlm_errors = 0
                if not looked_around:
                    looked_around = True
                    print(f"[ClosedLoop] アームを横へ避けて死角を再確認します ({reason})")
                    look_res = self.skills.look_around()
                    if not look_res.ok:
                        return PlannerResult("stopped", look_res.reason, completed, retries, history)
                    last_feedback = "Moved the arm aside (look_around) to reveal the blind spot. Inspect the updated image(s)."
                    skip_next_go_home = True
                    cycle += 1
                    continue
                if goal.has_structured_goal:
                    ev = goal.evaluate(_current_box_counts(goal.target_box))
                    if ev["satisfied"]:
                        return PlannerResult("done", f"目標を達成しました（{completed} 個投入）。", completed, retries, history)
                    return PlannerResult(
                        "failed",
                        f"アームを退避して再確認しましたが、目標未達のまま対象が見つかりませんでした（不足: {ev['remaining']}）。",
                        completed,
                        retries,
                        history,
                    )
                if completed > 0:
                    return PlannerResult("done", f"{completed} 個の投入を完了しました。", completed, retries, history)
                return PlannerResult(
                    status="rejected",
                    reason=f"アームを退避して再確認しましたが、対象が見つかりませんでした（{reason}）",
                    completed_placements=completed,
                    retries=retries,
                    history=history,
                )

            if action == "reject":
                consecutive_vlm_errors = 0
                if not looked_around and any(k in instruction for k in ("アームの下", "アームの陰", "隠れ", "探して")):
                    looked_around = True
                    print("[ClosedLoop] アーム直下の確認指示を検知 -> アームを横へ避けて再確認します")
                    look_res = self.skills.look_around()
                    if not look_res.ok:
                        return PlannerResult("stopped", look_res.reason, completed, retries, history)
                    last_feedback = "Moved the arm aside (look_around) to check under the arm. Inspect the updated image(s)."
                    skip_next_go_home = True
                    cycle += 1
                    continue
                return PlannerResult("rejected", reason, completed, retries, history)

            if action == "done":
                consecutive_vlm_errors = 0
                if goal.has_structured_goal:
                    ev = goal.evaluate(_current_box_counts(goal.target_box))
                    if not ev["satisfied"]:
                        # 目標未達での早すぎる完了を防止（1回は差し戻して続行を促す）
                        if done_pushbacks < 1 and self.skills.list_remaining_objects_outside_boxes():
                            done_pushbacks += 1
                            last_feedback = (
                                f"Goal is NOT satisfied yet! Remaining needed: {ev['remaining']}, "
                                f"remaining_any={ev['remaining_any']}, unexpected_in_box={ev['unexpected']}. "
                                "Do NOT return action='done' until all requested color/type counts are satisfied."
                            )
                            print(f"[ClosedLoop 完了ガード] 目標未達のため継続を要求: {ev}")
                            cycle += 1
                            continue
                        return PlannerResult(
                            status="failed",
                            reason=f"目標未達のまま終了判断されました（不足: {ev['remaining']}, 誤投入: {ev['unexpected']}）。",
                            completed_placements=completed,
                            retries=retries,
                            history=history,
                        )
                return PlannerResult("done", reason, completed, retries, history)

            target_box = str(decision["target_box"])
            target_xy = decision["target_xy"]

            # 目標箱ガード: 指示で指定された箱と異なる箱が選ばれた場合は把持・投入せず差し戻す
            if goal.target_box and target_box != goal.target_box:
                consecutive_vlm_errors = 0
                retries += 1
                msg = f"指定外の箱（{target_box}）が選択されました。目標箱は '{goal.target_box}' です。"
                print(f"[ClosedLoop 箱ガード {retries}/{retry_budget}] {msg}")
                history.append(
                    {
                        "cycle": cycle,
                        "event": "wrong_target_box",
                        "requested_box": target_box,
                        "expected_box": goal.target_box,
                    }
                )
                last_feedback = (
                    f"Wrong target_box '{target_box}'! You MUST place into '{goal.target_box}', "
                    f"not any other box. Output target_box='{goal.target_box}'."
                )
                if retries > retry_budget:
                    choice = self._ask_limit_action(
                        kind="retry_limit",
                        reason=f"リトライ上限超過 ({msg})",
                        completed=completed,
                        retries=retries,
                        goal=goal,
                    )
                    if choice == "continue":
                        retry_budget += max(1, self.max_retries)
                        cycle_budget += max(2, self.max_retries + 1)
                        cycle += 1
                        continue
                    if choice == "reprompt":
                        return PlannerResult("reprompt", msg, completed, retries, history)
                    if choice == "quit":
                        return PlannerResult("stopped", "ユーザー終了", completed, retries, history)
                    return PlannerResult("failed", f"リトライ上限超過 ({msg})", completed, retries, history)
                cycle += 1
                continue

            eval_box = goal.target_box or target_box

            # 満杯ガード: 対象箱がすでに収容上限に達している場合
            if self.skills.count_objects_in_box(target_box) >= self.skills.get_box_capacity(target_box):
                consecutive_vlm_errors = 0
                if goal.has_structured_goal:
                    ev = goal.evaluate(_current_box_counts(eval_box))
                    if ev["satisfied"]:
                        return PlannerResult("done", f"目標を達成しました（{target_box} 満杯）。", completed, retries, history)
                    msg = (
                        f"対象箱（{target_box}）は満杯ですが目標未達です"
                        f"（不足: {ev['remaining']}, 誤投入: {ev['unexpected']}）。"
                    )
                    print(f"[ClosedLoop] {msg}")
                    return PlannerResult("failed", msg, completed, retries, history)
                msg = f"対象箱（{target_box}）はすでに満杯のため、これ以上入れられません。"
                print(f"[ClosedLoop] {msg}")
                return PlannerResult(
                    status="done" if completed > 0 else "rejected",
                    reason=msg,
                    completed_placements=completed,
                    retries=retries,
                    history=history,
                )

            inject_drop = self._simulate_drop_remaining
            self._simulate_drop_remaining = False

            pick_res = self.skills.pick(target_xy, simulate_drop_once=inject_drop)
            history.append({"cycle": cycle, "pick": pick_res.__dict__})
            if not pick_res.ok:
                if pick_res.reason == "sim_stopped":
                    return PlannerResult("stopped", "sim_stopped", completed, retries, history)
                consecutive_vlm_errors = 0
                retries += 1
                last_feedback = (
                    f"Pick failed at ({target_xy[0]:.3f}, {target_xy[1]:.3f}) with reason='{pick_res.reason}'. "
                    "Re-observe the table and choose an accurate target bbox."
                )
                print(
                    f"[リカバリ {retries}/{retry_budget}] 把持/持ち上げ失敗 ({pick_res.reason}) "
                    "-> ホーム復帰して再認識・リトライします"
                )
                if retries > retry_budget:
                    choice = self._ask_limit_action(
                        kind="retry_limit",
                        reason=f"リトライ上限超過 ({pick_res.reason})",
                        completed=completed,
                        retries=retries,
                        goal=goal,
                    )
                    if choice == "continue":
                        retry_budget += max(1, self.max_retries)
                        cycle_budget += max(2, self.max_retries + 1)
                        cycle += 1
                        continue
                    if choice == "reprompt":
                        return PlannerResult("reprompt", f"リトライ上限到達 ({pick_res.reason})", completed, retries, history)
                    if choice == "quit":
                        return PlannerResult("stopped", "ユーザー終了", completed, retries, history)
                    return PlannerResult("failed", f"リトライ上限超過 ({pick_res.reason})", completed, retries, history)
                cycle += 1
                continue

            try:
                slot_offset = self._resolve_slot_offset(rgb, target_box)
            except Exception as err:
                print(f"[ClosedLoop エラー] 空きスロットVLM判定に失敗したため安全のため戻します: {err}")
                if not self._release_wrong_object(target_xy):
                    return PlannerResult("stopped", "sim_stopped", completed, retries, history)
                consecutive_vlm_errors += 1
                last_feedback = f"Free-slot VLM check failed ({err}); released object back on table."
                if consecutive_vlm_errors >= self.max_consecutive_vlm_errors:
                    choice = self._ask_limit_action(
                        kind="vlm_error", reason=f"空きスロット判定VLM失敗: {err}", completed=completed, retries=retries, goal=goal
                    )
                    if choice == "continue":
                        consecutive_vlm_errors = 0
                        cycle_budget += 3
                        cycle += 1
                        continue
                    if choice == "reprompt":
                        return PlannerResult("reprompt", f"空きスロット判定VLM失敗: {err}", completed, retries, history)
                    if choice == "quit":
                        return PlannerResult("stopped", "ユーザー終了", completed, retries, history)
                    return PlannerResult("vlm_error", f"空きスロット判定VLM失敗: {err}", completed, retries, history)
                cycle += 1
                continue

            if self.mock_vlm or not self.verify_box_with_vlm:
                consecutive_vlm_errors = 0

            place_res = self.skills.place(target_box, slot_offset)
            history.append({"cycle": cycle, "place": place_res.__dict__})
            if not place_res.ok:
                if place_res.reason == "sim_stopped":
                    return PlannerResult("stopped", "sim_stopped", completed, retries, history)
                consecutive_vlm_errors = 0
                retries += 1
                last_feedback = (
                    f"Transport/place into {target_box} failed with reason='{place_res.reason}'. "
                    "Re-observe the table and retry."
                )
                print(
                    f"[リカバリ {retries}/{retry_budget}] 運搬/投入失敗 ({place_res.reason}) "
                    "-> ホーム復帰して再認識・リトライします"
                )
                if retries > retry_budget:
                    choice = self._ask_limit_action(
                        kind="retry_limit",
                        reason=f"リトライ上限超過 ({place_res.reason})",
                        completed=completed,
                        retries=retries,
                        goal=goal,
                    )
                    if choice == "continue":
                        retry_budget += max(1, self.max_retries)
                        cycle_budget += max(2, self.max_retries + 1)
                        cycle += 1
                        continue
                    if choice == "reprompt":
                        return PlannerResult("reprompt", f"リトライ上限到達 ({place_res.reason})", completed, retries, history)
                    if choice == "quit":
                        return PlannerResult("stopped", "ユーザー終了", completed, retries, history)
                    return PlannerResult("failed", f"リトライ上限超過 ({place_res.reason})", completed, retries, history)
                cycle += 1
                continue

            picked_obj = str(pick_res.details.get("object", "ball"))
            in_box = self.skills.is_object_in_box(picked_obj, target_box)
            actual_cat = self._safe_object_category(picked_obj)

            # ★ 箱入れ完了後にホーム退避し、遮蔽ゼロの俯瞰カメラから箱内の色・個数を確認する
            if not self.mock_vlm and self.verify_box_with_vlm:
                home_after_place = self.skills.go_home()
                if not home_after_place.ok:
                    return PlannerResult(
                        status="stopped",
                        reason=home_after_place.reason,
                        completed_placements=completed,
                        retries=retries,
                        history=history,
                    )
                skip_next_go_home = True
                rgb_after_place = self.skills.observe()
                prev_total = (
                    sum(latest_visual_box_counts.values())
                    if latest_visual_box_counts is not None
                    else sum(goal.baseline_counts.values())
                )
                try:
                    box_check = self._count_box_objects_visually(rgb_after_place, eval_box, goal)
                except Exception as err:
                    consecutive_vlm_errors += 1
                    msg = f"投入後の俯瞰カメラ箱内確認に失敗しました（モック自動切替なし, {consecutive_vlm_errors}/{self.max_consecutive_vlm_errors}）: {err}"
                    print(f"[ClosedLoop 箱内確認エラー] {msg}")
                    history.append({"cycle": cycle, "event": "box_verify_vlm_error", "error": str(err)})
                    last_feedback = f"Post-place overhead box verification failed due to VLM error ({err}). Re-observe the box."
                    if consecutive_vlm_errors >= self.max_consecutive_vlm_errors:
                        choice = self._ask_limit_action(
                            kind="vlm_error", reason=msg, completed=completed, retries=retries, goal=goal
                        )
                        if choice == "continue":
                            consecutive_vlm_errors = 0
                            cycle_budget += 3
                            cycle += 1
                            continue
                        if choice == "reprompt":
                            return PlannerResult("reprompt", msg, completed, retries, history)
                        if choice == "quit":
                            return PlannerResult("stopped", "ユーザー終了", completed, retries, history)
                        return PlannerResult("vlm_error", msg, completed, retries, history)
                    cycle += 1
                    continue

                consecutive_vlm_errors = 0
                visual_counts: dict[str, int] = dict(box_check["counts"])  # type: ignore[arg-type]
                visual_total = int(box_check["total"])  # type: ignore[arg-type]
                latest_visual_box_counts = visual_counts
                placed_detected = (visual_total > prev_total) or in_box
                history.append(
                    {
                        "cycle": cycle,
                        "verified_in_box": placed_detected,
                        "object": picked_obj,
                        "category": actual_cat,
                        "box": target_box,
                        "box_visual_check": box_check,
                    }
                )
                if placed_detected:
                    completed += 1
                    if not goal.target_box or target_box == goal.target_box:
                        goal.record_placement(actual_cat)
                    ev = goal.evaluate(visual_counts)
                    progress_summary = goal.format_progress_text(visual_counts)
                    last_feedback = (
                        f"Overhead box check after placing into {target_box}: "
                        f"counts={visual_counts} ({box_check.get('reason', '')}). {progress_summary}"
                    )
                    print(f"[ClosedLoop 箱内確認 OK] box={eval_box} counts={visual_counts} | {progress_summary}")

                    if goal.has_structured_goal:
                        if ev["satisfied"]:
                            return PlannerResult(
                                status="done",
                                reason=f"俯瞰カメラ確認で全目標を達成しました（{progress_summary}）。",
                                completed_placements=completed,
                                retries=retries,
                                history=history,
                            )
                        cycle += 1
                        continue
                else:
                    retries += 1
                    last_feedback = (
                        f"Overhead box check found no new object in {target_box} (counts={visual_counts}). "
                        "Re-observe the table and retry."
                    )
                    print(
                        f"[リカバリ {retries}/{retry_budget}] 投入後の俯瞰箱内確認で新規投入が確認できませんでした "
                        f"(counts={visual_counts}) -> 再認識してリトライします"
                    )
                    if retries > retry_budget:
                        choice = self._ask_limit_action(
                            kind="retry_limit",
                            reason="投入確認失敗（リトライ上限超過）",
                            completed=completed,
                            retries=retries,
                            goal=goal,
                        )
                        if choice == "continue":
                            retry_budget += max(1, self.max_retries)
                            cycle_budget += max(2, self.max_retries + 1)
                            cycle += 1
                            continue
                        if choice == "reprompt":
                            return PlannerResult("reprompt", "投入確認失敗により再指示待ち", completed, retries, history)
                        if choice == "quit":
                            return PlannerResult("stopped", "ユーザー終了", completed, retries, history)
                        return PlannerResult("failed", "投入確認失敗（リトライ上限超過）", completed, retries, history)
                    cycle += 1
                    continue
            else:
                history.append(
                    {
                        "cycle": cycle,
                        "verified_in_box": in_box,
                        "object": picked_obj,
                        "category": actual_cat,
                        "box": target_box,
                    }
                )
                if in_box:
                    completed += 1
                    if not goal.target_box or target_box == goal.target_box:
                        goal.record_placement(actual_cat)
                    post_in_box = self._safe_counts_in_box(eval_box)
                    ev = goal.evaluate(post_in_box)
                    progress_summary = goal.format_progress_text(post_in_box)
                    last_feedback = (
                        f"Placed 1 '{actual_cat}' ({picked_obj}) into {target_box}. "
                        f"Total placements={completed}. {progress_summary}"
                    )
                    print(f"[ClosedLoop] 投入確認 OK: {picked_obj}({actual_cat}) -> {target_box} | {progress_summary}")

                    if goal.has_structured_goal:
                        if ev["satisfied"]:
                            self.skills.go_home()
                            return PlannerResult(
                                status="done",
                                reason=f"指定された全目標を達成しました（{progress_summary}）。",
                                completed_placements=completed,
                                retries=retries,
                                history=history,
                            )
                        cycle += 1
                        continue
                else:
                    retries += 1
                    last_feedback = (
                        f"Placement verification failed: {picked_obj} was found outside {target_box}. "
                        "Re-observe the table and retry."
                    )
                    print(
                        f"[リカバリ {retries}/{retry_budget}] 投入確認で {picked_obj} が {target_box} 外に検出されました "
                        "-> 再認識してリトライします"
                    )
                    if retries > retry_budget:
                        choice = self._ask_limit_action(
                            kind="retry_limit",
                            reason="投入確認失敗（リトライ上限超過）",
                            completed=completed,
                            retries=retries,
                            goal=goal,
                        )
                        if choice == "continue":
                            retry_budget += max(1, self.max_retries)
                            cycle_budget += max(2, self.max_retries + 1)
                            cycle += 1
                            continue
                        if choice == "reprompt":
                            return PlannerResult("reprompt", "投入確認失敗により再指示待ち", completed, retries, history)
                        if choice == "quit":
                            return PlannerResult("stopped", "ユーザー終了", completed, retries, history)
                        return PlannerResult("failed", "投入確認失敗（リトライ上限超過）", completed, retries, history)
                    cycle += 1
                    continue

            # 構造化目標が無い場合（モック／validate無効時のみ）のフォールバック完了条件
            remaining = self.skills.list_remaining_objects_outside_boxes()
            if not remaining or completed >= effective_max_placements:
                if not skip_next_go_home:
                    self.skills.go_home()
                return PlannerResult(
                    status="done",
                    reason=f"{completed} 個の投入を完了しました。",
                    completed_placements=completed,
                    retries=retries,
                    history=history,
                )
            cycle += 1

        # サイクル予算超過時
        if goal.has_structured_goal:
            ev = goal.evaluate(_current_box_counts(goal.target_box))
            if ev["satisfied"]:
                return PlannerResult("done", f"目標を達成しました（完了={completed}）。", completed, retries, history)
            return PlannerResult(
                status="failed",
                reason=f"最大サイクル到達・目標未達（不足: {ev['remaining']}, 誤投入: {ev['unexpected']}）",
                completed_placements=completed,
                retries=retries,
                history=history,
            )
        return PlannerResult(
            status="done" if completed > 0 else "failed",
            reason=f"最大サイクル到達（完了={completed}, リトライ={retries}）",
            completed_placements=completed,
            retries=retries,
            history=history,
        )
