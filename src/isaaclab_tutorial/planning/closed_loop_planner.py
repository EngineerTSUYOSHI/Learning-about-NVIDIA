"""クローズドループ VLM プランナー＆モニタリングループ（Phase 5-2）。

1. ``go_home()`` → ``observe()`` で机上全体を撮影
2. VLM が「次に掴む対象（位置）・投入先の箱・完了/拒否」を判断
3. ``pick(target_xy)`` → 失敗時は ``go_home()`` → ``observe()`` で現在位置を再認識して自動リトライ（上限付き）
4. ``place(target_box, slot_offset)`` → 運搬中落下時も自動リトライ
5. 完了確認（物理判定＋複数物体時は次ステップへ継続）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from isaaclab_tutorial.perception import (
    SLOT_OFFSETS,
    SLOT_OFFSETS_BY_SHAPE,
    ask_local_vlm_empty_slot,
    ask_local_vlm_plan_step,
    get_overhead_camera_params,
    resolve_target_box_color,
)
from isaaclab_tutorial.tasks.place_vial.mdp.task import discover_scene_boxes

from .skills import RobotSkills
from .vlm_state_machine import resolve_active_box


@dataclass
class PlannerResult:
    """1 ユーザー指示に対するクローズドループ実行結果。"""

    status: str  # "done" | "rejected" | "failed" | "stopped"
    reason: str
    completed_placements: int = 0
    retries: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)


class ClosedLoopVLMPlanner:
    """VLM 状況判断・原子スキル実行・失敗時リカバリを統合するクローズドループ実行器。"""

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
    ) -> None:
        self.skills = skills
        self.vlm_url = vlm_url
        self.vlm_model = vlm_model
        self.vlm_provider = vlm_provider
        self.mock_vlm = mock_vlm
        self.max_retries = max_retries
        self.max_placements = max_placements
        self._simulate_drop_remaining = simulate_drop_once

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
        """``--mock_vlm`` 時の決定論的プランナー（CPU テスト・オフライン検証用）。"""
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
                    "reason": f"指定された箱はシーンに存在しません（候補: {box_ids}）。",
                }
        else:
            # 単箱時でも明らかに存在しない色を要求されたら拒否する
            if any(bad in instruction for bad in ("緑の箱", "紫の箱", "存在しない")):
                return {
                    "action": "reject",
                    "target_box": None,
                    "target_xy": None,
                    "reason": "指定された箱はシーンに存在しません。",
                }
            target_box = box_ids[0]

        remaining = self.skills.list_remaining_objects_outside_boxes()
        if not remaining:
            return {"action": "done", "target_box": None, "target_xy": None, "reason": "すべての対象オブジェクトが箱に入りました。"}

        # 部品山積みシナリオ（ボルト・ナット・ペグ）のモック計画: 部品種別と個数を簡易抽出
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
                return {"action": "reject", "target_box": None, "target_xy": None, "reason": "指定された部品が見つかりません。"}
            obj_name, xy = filtered[0]
            return {
                "action": "pick_and_place",
                "target_box": target_box,
                "target_xy": xy,
                "reason": f"モック計画: {obj_name} を {target_box} へ投入します（{completed_count + 1}/{want_count}）。",
            }

        # 「全部 / all」指示でなければ 1 個配置完了時点で終了
        wants_all = any(tok in instruction.lower() for tok in ("全部", "すべて", "全て", "all", "両方"))
        if completed_count >= 1 and not wants_all:
            return {"action": "done", "target_box": None, "target_xy": None, "reason": "指定された投入が完了しました。"}

        obj_name, xy = remaining[0]
        return {
            "action": "pick_and_place",
            "target_box": target_box,
            "target_xy": xy,
            "reason": f"モック計画: {obj_name} を {target_box} へ投入します。",
        }

    def _resolve_slot_offset(self, rgb: Any, target_box: str) -> tuple[float, float]:
        """対象箱の空きスロットオフセット ``(dx, dy)`` を解決する（空トレイなら中央 ``(0, 0)``）。"""
        env = self.skills.raw_env
        env._so101_target_box = target_box
        box_name, box_color_key, box_local, (box_shape, box_size_x, box_size_y, box_height), _ = resolve_active_box(
            env, env.scene.env_origins
        )
        has_initial_balls = f"{box_name}_ball_0" in env.scene.keys()  # noqa: SIM118
        if not has_initial_balls:
            # 空トレイ／複数オブジェクト投入時は4スロットへ分散配置（単体ナット・ねじは中央(0,0)）
            if len(self.skills.list_tabletop_objects()) > 1:
                slot_table = SLOT_OFFSETS_BY_SHAPE.get(box_shape, SLOT_OFFSETS)
                return self.skills.find_free_slot_offset(box_name, tuple(slot_table.values()))
            return (0.0, 0.0)

        # デフォルト（環境が知っている正解スロット）
        if hasattr(env, "_so101_multibox_empty_slots") and (
            box_name in env._so101_multibox_empty_slots
            or (box_color_key is not None and box_color_key in env._so101_multibox_empty_slots)
        ):
            s_key = box_name if box_name in env._so101_multibox_empty_slots else box_color_key
            default_t = env._so101_multibox_empty_slots[s_key][0]
            default_offset = (float(default_t[0]), float(default_t[1]))
        elif hasattr(env, "_so101_empty_slot_offset"):
            default_t = env._so101_empty_slot_offset[0]
            default_offset = (float(default_t[0]), float(default_t[1]))
        else:
            default_offset = (0.0, 0.0)

        if self.mock_vlm:
            return default_offset

        cam_pos, focal_length, horizontal_aperture = get_overhead_camera_params(env)
        try:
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
        except Exception as err:
            print(f"[ClosedLoop] 空きスロット判定失敗のため環境既定値を使用: {err}")
            return default_offset

    def run_instruction(self, instruction: str) -> PlannerResult:
        """ユーザー指示をクローズドループで計画・実行・リカバリ・完了確認する。"""
        retries = 0
        completed = 0
        completed_by_type: dict[str, int] = {}
        looked_around = False
        skip_next_go_home = False
        history: list[dict[str, Any]] = []
        conversation: list[dict[str, object]] = []
        last_feedback: str | None = None
        scenario = getattr(getattr(self.skills.raw_env, "cfg", None), "_scenario", None)
        part_type_map = getattr(getattr(self.skills.raw_env, "cfg", None), "_so101_part_type_by_entity", {}) or {}
        effective_max_placements = max(self.max_placements, 15) if (scenario and getattr(scenario, "part_piles", None)) else self.max_placements
        max_cycles = effective_max_placements + self.max_retries + 3

        for cycle in range(max_cycles):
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

            if self.mock_vlm:
                decision = self._mock_plan_step(instruction, completed)
            else:
                available_boxes = self._collect_available_boxes()
                env = self.skills.raw_env
                cam_pos, focal_length, horizontal_aperture = get_overhead_camera_params(env)
                _, _, _, _, footprints = resolve_active_box(env, env.scene.env_origins)
                scene_context = self._build_scene_context()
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
                    )
                except Exception as err:
                    print(f"[ClosedLoop] VLM計画失敗のためモックフォールバック判定を使用: {err}")
                    decision = self._mock_plan_step(instruction, completed)

            action = decision["action"]
            reason = decision["reason"]
            history.append({"cycle": cycle, "decision": decision})
            print(f"[ClosedLoop] cycle={cycle + 1} action={action} reason={reason}")

            if action == "look_around":
                if not looked_around:
                    looked_around = True
                    print(f"[ClosedLoop] アームを横へ避けて死角を再確認します ({reason})")
                    look_res = self.skills.look_around()
                    if not look_res.ok:
                        return PlannerResult("stopped", look_res.reason, completed, retries, history)
                    last_feedback = "Moved the arm aside (look_around) to reveal the blind spot. Inspect the updated image(s)."
                    skip_next_go_home = True
                    continue
                if completed > 0:
                    return PlannerResult(
                        status="done",
                        reason=f"{completed} 個の投入を完了しました。",
                        completed_placements=completed,
                        retries=retries,
                        history=history,
                    )
                return PlannerResult(
                    status="rejected",
                    reason=f"アームを退避して再確認しましたが、対象が見つかりませんでした（{reason}）",
                    completed_placements=completed,
                    retries=retries,
                    history=history,
                )

            if action == "reject":
                # ユーザーが「アームの下」等と明示している場合は1回だけアームを退避して再確認する
                if not looked_around and any(k in instruction for k in ("アームの下", "アームの陰", "隠れ", "探して")):
                    looked_around = True
                    print("[ClosedLoop] アーム直下の確認指示を検知 -> アームを横へ避けて再確認します")
                    look_res = self.skills.look_around()
                    if not look_res.ok:
                        return PlannerResult("stopped", look_res.reason, completed, retries, history)
                    last_feedback = "Moved the arm aside (look_around) to check under the arm. Inspect the updated image(s)."
                    skip_next_go_home = True
                    continue
                return PlannerResult(
                    status="rejected",
                    reason=reason,
                    completed_placements=completed,
                    retries=retries,
                    history=history,
                )
            if action == "done":
                return PlannerResult(
                    status="done",
                    reason=reason,
                    completed_placements=completed,
                    retries=retries,
                    history=history,
                )

            target_box = decision["target_box"]
            target_xy = decision["target_xy"]

            # 満杯ガード: 対象箱がすでに収容上限に達している場合は無理に投入しない
            if self.skills.count_objects_in_box(target_box) >= self.skills.get_box_capacity(target_box):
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
                retries += 1
                last_feedback = (
                    f"Pick failed at ({target_xy[0]:.3f}, {target_xy[1]:.3f}) with reason='{pick_res.reason}'. "
                    "Re-observe the table and choose an accurate target bbox."
                )
                print(
                    f"[リカバリ {retries}/{self.max_retries}] 把持/持ち上げ失敗 ({pick_res.reason}) "
                    "-> ホーム復帰して再認識・リトライします"
                )
                if retries > self.max_retries:
                    return PlannerResult(
                        status="failed",
                        reason=f"リトライ上限超過 ({pick_res.reason})",
                        completed_placements=completed,
                        retries=retries,
                        history=history,
                    )
                continue

            slot_offset = self._resolve_slot_offset(rgb, target_box)
            place_res = self.skills.place(target_box, slot_offset)
            history.append({"cycle": cycle, "place": place_res.__dict__})
            if not place_res.ok:
                if place_res.reason == "sim_stopped":
                    return PlannerResult("stopped", "sim_stopped", completed, retries, history)
                retries += 1
                last_feedback = (
                    f"Transport/place into {target_box} failed with reason='{place_res.reason}'. "
                    "Re-observe the table and retry."
                )
                print(
                    f"[リカバリ {retries}/{self.max_retries}] 運搬/投入失敗 ({place_res.reason}) "
                    "-> ホーム復帰して再認識・リトライします"
                )
                if retries > self.max_retries:
                    return PlannerResult(
                        status="failed",
                        reason=f"リトライ上限超過 ({place_res.reason})",
                        completed_placements=completed,
                        retries=retries,
                        history=history,
                    )
                continue

            picked_obj = str(pick_res.details.get("object", "ball"))
            in_box = self.skills.is_object_in_box(picked_obj, target_box)
            history.append({"cycle": cycle, "verified_in_box": in_box, "object": picked_obj, "box": target_box})
            if in_box:
                completed += 1
                ptype = str(part_type_map.get(picked_obj, picked_obj))
                completed_by_type[ptype] = completed_by_type.get(ptype, 0) + 1
                counts_str = ", ".join(f"{k}={v}" for k, v in sorted(completed_by_type.items()))
                last_feedback = (
                    f"Successfully picked and placed 1 '{ptype}' ({picked_obj}) into {target_box} "
                    f"(previous plan reason: {reason}). Total completed placements: {completed} "
                    f"(counts by type: {counts_str}). Decide if more parts are needed or return action='done'."
                )
                print(f"[ClosedLoop] 投入確認 OK: {picked_obj}({ptype}) -> {target_box} (累計完了={completed}: {counts_str})")
            else:
                retries += 1
                last_feedback = (
                    f"Placement verification failed: {picked_obj} was found outside {target_box}. "
                    "Re-observe the table and retry."
                )
                print(
                    f"[リカバリ {retries}/{self.max_retries}] 投入確認で {picked_obj} が {target_box} 外に検出されました "
                    "-> 再認識してリトライします"
                )
                if retries > self.max_retries:
                    return PlannerResult(
                        status="failed",
                        reason="投入確認失敗（リトライ上限超過）",
                        completed_placements=completed,
                        retries=retries,
                        history=history,
                    )
                continue

            # 単体指示かつ机上残りがなければ即完了（不要な追加 VLM 問い合わせを省く）
            remaining = self.skills.list_remaining_objects_outside_boxes()
            if not remaining or completed >= effective_max_placements:
                self.skills.go_home()
                return PlannerResult(
                    status="done",
                    reason=f"{completed} 個の投入を完了しました。",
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
