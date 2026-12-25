"""実機互換のシンプル VLM+RL ロボットエージェント（Set-of-Mark ＋ 1 ターン 1 VLM 呼び出し）。

上位の知覚・計画・箱空きスロット選定は **100% 俯瞰カメラ RGB 画像＋カメラキャリブレーション**
のみで完結し、シミュレータの真値座標（``root_pos_w``）には一切依存しない。

1 ターンの流れ:
  1. ``go_home()`` でアームを退避し、遮蔽ゼロの俯瞰 RGB 画像を取得
  2. ``detect_tabletop_candidates()`` で箱外の候補物体を検出し ``[1] [2] [3]...`` 番号を描画
  3. 番号付き俯瞰画像＋箱拡大画像を VLM へ **1 回だけ** 送り、3 択（``pick_and_place(item_id, box_id)`` /
     ``look_around()`` / ``finish(status, reason)``）を決定（モック自動切替なし）
  4. ``pick(target_xy)`` → 画像ベース ``find_empty_slot_from_image()`` → ``place(box_id, slot_offset)`` → ``go_home()``
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from isaaclab_tutorial.perception import (
    BoxSpec,
    DetectedCandidate,
    annotate_candidates_image,
    ask_vlm_som_step,
    crop_box_image,
    detect_tabletop_candidates,
    find_empty_slot_from_image,
    get_overhead_camera_params,
)
from isaaclab_tutorial.tasks.place_vial.mdp.task import BOX_HEIGHT, BOX_SIZE, discover_scene_boxes

from .skills import RobotSkills


@dataclass
class PlannerResult:
    """1 ユーザー指示に対する実行結果。"""

    status: str  # "done" | "rejected" | "failed" | "vlm_error" | "reprompt" | "max_turns" | "stopped"
    reason: str
    completed_placements: int = 0
    retries: int = 0
    turns: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)


class SimpleRobotAgent:
    """Set-of-Mark（番号選択）＋ 1 ターン 1 VLM 呼び出しの統一ロボットエージェント。"""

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
        max_turns: int = 12,
        simulate_drop_once: bool = False,
        use_native_tools: bool = True,
        max_image_turns: int = 1,
        max_consecutive_vlm_errors: int = 2,
        box_specs: list[BoxSpec] | None = None,
        on_limit_reached: Callable[[dict[str, Any]], str] | None = None,
    ) -> None:
        self.skills = skills
        self.vlm_url = vlm_url
        self.vlm_model = vlm_model
        self.vlm_provider = vlm_provider
        self.mock_vlm = mock_vlm
        self.max_retries = max(0, int(max_retries))
        self.max_placements = max(1, int(max_placements))
        self.max_turns = max(1, int(max_turns))
        self._simulate_drop_remaining = simulate_drop_once
        self.use_native_tools = use_native_tools
        self.max_image_turns = max(1, int(max_image_turns))
        self.max_consecutive_vlm_errors = max(1, int(max_consecutive_vlm_errors))
        self._explicit_box_specs = list(box_specs) if box_specs is not None else None
        self.on_limit_reached = on_limit_reached

    def _resolve_box_specs(self) -> list[BoxSpec]:
        """箱の位置・形状仕様を取得する（実機では ``box_specs`` 引数で固定キャリブ値を渡す）。"""
        if self._explicit_box_specs is not None:
            return list(self._explicit_box_specs)
        env = self.skills.raw_env
        box_names = discover_scene_boxes(env)
        specs: list[BoxSpec] = []
        origins = getattr(getattr(env, "scene", None), "env_origins", None)
        for name in box_names:
            label = "tabletop box" if name == "box" else name.removeprefix("box_")
            local_xy = (0.35, -0.15)
            shape = "square"
            size_x, size_y, height = BOX_SIZE, BOX_SIZE, BOX_HEIGHT
            try:
                ent = env.scene[name]
                pos = ent.data.root_pos_w.torch[0]
                if origins is not None:
                    pos = pos - origins[0]
                local_xy = (float(pos[0]), float(pos[1]))
                spawn = getattr(getattr(ent, "cfg", None), "spawn", None)
                if spawn is not None:
                    shape = str(getattr(spawn, "shape", "square"))
                    base_sz = float(getattr(spawn, "size", BOX_SIZE))
                    size_x = float(getattr(spawn, "size_x", None) or base_sz)
                    size_y = float(getattr(spawn, "size_y", None) or base_sz)
                    height = float(getattr(spawn, "height", BOX_HEIGHT))
            except Exception:
                pass
            specs.append(
                BoxSpec(
                    box_id=name,
                    label=label,
                    local_xy=local_xy,
                    shape=shape,
                    size_x=size_x,
                    size_y=size_y,
                    height=height,
                )
            )
        return specs

    def _ask_limit_action(self, *, kind: str, reason: str, turns: int, completed: int, retries: int) -> str:
        if self.on_limit_reached is None:
            return "abort"
        choice = self.on_limit_reached(
            {
                "kind": kind,
                "reason": reason,
                "turns": turns,
                "completed": completed,
                "retries": retries,
            }
        )
        return str(choice or "abort").strip().lower()

    def _mock_decide(
        self,
        candidates: list[DetectedCandidate],
        boxes: list[BoxSpec],
        completed: int,
    ) -> dict[str, object]:
        """``--mock_vlm`` 明示指定時のみの決定論モック（本番では呼ばれない）。"""
        if completed >= self.max_placements or not candidates:
            return {"action": "done", "item_id": None, "box_id": None, "reason": f"モック完了（{completed}個）"}
        preferred = [c for c in candidates if not c.recently_failed] or candidates
        chosen = preferred[0]
        target_box = boxes[0].box_id if boxes else "box"
        return {
            "action": "pick_and_place",
            "item_id": chosen.item_id,
            "box_id": target_box,
            "reason": f"モック選択: [{chosen.item_id}] -> {target_box}",
        }

    def run_instruction(self, instruction: str) -> PlannerResult:
        """ユーザー指示を Set-of-Mark ＋ 1 ターン 1 VLM 呼び出しループで実行する。"""
        boxes = self._resolve_box_specs()
        box_map = {b.box_id: b for b in boxes}
        available_boxes = [(b.box_id, b.label) for b in boxes]

        cam_pos, focal_length, horizontal_aperture = get_overhead_camera_params(self.skills.raw_env)

        completed = 0
        retries = 0
        retry_budget = self.max_retries
        consecutive_vlm_errors = 0
        looked_around = False
        skip_next_go_home = False

        failed_xy: list[tuple[float, float]] = []
        turn_logs: list[str] = []
        history: list[dict[str, Any]] = []
        conversation: list[dict[str, object]] = []
        last_feedback: str | None = None

        turn = 0
        turn_budget = max(self.max_turns, self.max_placements + self.max_retries + 4)

        while True:
            if turn >= turn_budget:
                msg = f"最大ターン数（{turn_budget}）に達しました。"
                choice = self._ask_limit_action(
                    kind="turn_limit", reason=msg, turns=turn, completed=completed, retries=retries
                )
                if choice == "continue":
                    turn_budget += max(4, self.max_turns // 2)
                elif choice == "reprompt":
                    return PlannerResult("reprompt", msg, completed, retries, turn, history)
                elif choice == "quit":
                    return PlannerResult("stopped", "ユーザー終了", completed, retries, turn, history)
                else:
                    return PlannerResult("max_turns", msg, completed, retries, turn, history)

            if not skip_next_go_home:
                home_res = self.skills.go_home()
                if not home_res.ok:
                    return PlannerResult("stopped", home_res.reason, completed, retries, turn, history)
            skip_next_go_home = False

            turn += 1
            rgb = self.skills.observe()

            # 1. 純 RGB 画像から箱外の候補物体を検出し [1][2][3]... 番号付け（Sim 真値座標ゼロ）
            candidates = detect_tabletop_candidates(
                rgb,
                boxes=boxes,
                cam_pos=cam_pos,
                focal_length=focal_length,
                horizontal_aperture=horizontal_aperture,
                failed_xy=failed_xy,
            )
            # --mock_vlm の単体テスト等で真っ黒ダミー画像が渡された場合のみ、残存リストを候補化
            if self.mock_vlm and not candidates:
                rem = self.skills.list_remaining_objects_outside_boxes()
                candidates = [
                    DetectedCandidate(
                        item_id=i + 1,
                        u_px=320.0,
                        v_px=240.0,
                        local_xy=(float(xy[0]), float(xy[1])),
                        area_px=200,
                        mean_rgb=(200, 50, 50),
                    )
                    for i, (_, xy) in enumerate(rem)
                ]

            cand_by_id = {c.item_id: c for c in candidates}
            valid_ids = [c.item_id for c in candidates]
            failed_ids = [c.item_id for c in candidates if c.recently_failed]

            # 2. VLM へ番号付き俯瞰画像＋箱拡大画像を 1 回だけ送って次の行動を決定
            if self.mock_vlm:
                decision = self._mock_decide(candidates, boxes, completed)
            else:
                annotated_pil = annotate_candidates_image(
                    rgb,
                    candidates,
                    boxes=boxes,
                    failed_xy=failed_xy,
                    cam_pos=cam_pos,
                    focal_length=focal_length,
                    horizontal_aperture=horizontal_aperture,
                )
                box_crops = [
                    (
                        b.box_id,
                        crop_box_image(
                            rgb,
                            box_local_xy=b.local_xy,
                            cam_pos=cam_pos,
                            focal_length=focal_length,
                            horizontal_aperture=horizontal_aperture,
                            box_shape=b.shape,
                            box_size_x=b.size_x,
                            box_size_y=b.size_y,
                            box_height=b.height,
                        ),
                    )
                    for b in boxes
                ]
                try:
                    decision = ask_vlm_som_step(
                        annotated_pil,
                        instruction=instruction,
                        available_boxes=available_boxes,
                        valid_item_ids=valid_ids,
                        box_crop_pils=box_crops,
                        failed_item_ids=failed_ids,
                        turn_logs=turn_logs,
                        turn_feedback=last_feedback,
                        conversation=conversation,
                        vlm_url=self.vlm_url,
                        vlm_model=self.vlm_model,
                        vlm_provider=self.vlm_provider,
                        use_native_tools=self.use_native_tools,
                        max_image_turns=self.max_image_turns,
                    )
                    consecutive_vlm_errors = 0
                except Exception as err:
                    consecutive_vlm_errors += 1
                    msg = f"VLM判断に失敗しました（モック自動切替なし, {consecutive_vlm_errors}/{self.max_consecutive_vlm_errors}）: {err}"
                    print(f"[Agent エラー] {msg}")
                    history.append({"turn": turn, "event": "vlm_error", "error": str(err)})
                    last_feedback = f"Previous VLM output was invalid ({err}). Call one valid tool with valid item_id from {valid_ids}."
                    if consecutive_vlm_errors >= self.max_consecutive_vlm_errors:
                        choice = self._ask_limit_action(
                            kind="vlm_error", reason=msg, turns=turn, completed=completed, retries=retries
                        )
                        if choice == "continue":
                            consecutive_vlm_errors = 0
                            turn_budget += 4
                            continue
                        if choice == "reprompt":
                            return PlannerResult("reprompt", msg, completed, retries, turn, history)
                        if choice == "quit":
                            return PlannerResult("stopped", "ユーザー終了", completed, retries, turn, history)
                        return PlannerResult("vlm_error", msg, completed, retries, turn, history)
                    continue

            action = str(decision["action"])
            reason = str(decision.get("reason", ""))
            history.append({"turn": turn, "candidates": valid_ids, "decision": decision})
            print(f"[Agent] turn={turn} action={action} item_id={decision.get('item_id')} box={decision.get('box_id')} reason={reason}")

            if action in ("done", "rejected"):
                return PlannerResult(action, reason, completed, retries, turn, history)

            if action == "look_around":
                if not looked_around:
                    looked_around = True
                    look_res = self.skills.look_around()
                    if not look_res.ok:
                        return PlannerResult("stopped", look_res.reason, completed, retries, turn, history)
                    turn_logs.append("look_around() -> OK")
                    last_feedback = "Moved arm aside to check blind spot. Inspect the updated image."
                    skip_next_go_home = True
                    continue
                last_feedback = "Already looked around once. Either pick a candidate ID from Image 1 or call finish."
                continue

            # 3. pick_and_place(item_id, box_id) 実行
            item_id = int(decision["item_id"])  # type: ignore[arg-type]
            box_id = str(decision["box_id"])
            cand = cand_by_id[item_id]
            target_xy = cand.local_xy

            inject_drop = self._simulate_drop_remaining
            self._simulate_drop_remaining = False
            pick_res = self.skills.pick(target_xy, simulate_drop_once=inject_drop)
            history.append({"turn": turn, "pick": pick_res.__dict__, "item_id": item_id})
            if not pick_res.ok:
                if pick_res.reason == "sim_stopped":
                    return PlannerResult("stopped", "sim_stopped", completed, retries, turn, history)
                retries += 1
                failed_xy.append(target_xy)
                turn_logs.append(f"pick_and_place(item_id={item_id}, box_id='{box_id}') -> PICK FAILED ({pick_res.reason})")
                last_feedback = (
                    f"Pick failed for item [{item_id}] (reason='{pick_res.reason}'). "
                    "Marked with red 'X' on the table. Choose a different candidate ID or finish if none match."
                )
                print(f"[Agent リトライ {retries}/{retry_budget}] 把持失敗 ({pick_res.reason}) -> 失敗箇所を×マークして再観察")
                if retries > retry_budget:
                    choice = self._ask_limit_action(
                        kind="retry_limit",
                        reason=f"リトライ上限超過 ({pick_res.reason})",
                        turns=turn,
                        completed=completed,
                        retries=retries,
                    )
                    if choice == "continue":
                        retry_budget += max(1, self.max_retries)
                        turn_budget += max(2, self.max_retries + 1)
                        continue
                    if choice == "reprompt":
                        return PlannerResult("reprompt", f"リトライ上限到達 ({pick_res.reason})", completed, retries, turn, history)
                    if choice == "quit":
                        return PlannerResult("stopped", "ユーザー終了", completed, retries, turn, history)
                    return PlannerResult("failed", f"リトライ上限超過 ({pick_res.reason})", completed, retries, turn, history)
                continue

            # 4. 純 RGB 画像から対象箱の最も空いているスロットを自動選択（Sim 真値ゼロ・VLM 呼び出しゼロ）
            target_box_spec = box_map[box_id]
            slot_key, slot_offset, slot_occ = find_empty_slot_from_image(
                rgb,
                target_box_spec,
                cam_pos=cam_pos,
                focal_length=focal_length,
                horizontal_aperture=horizontal_aperture,
            )
            print(f"[Agent 空きスロット] box={box_id} -> slot={slot_key} offset={slot_offset} occ={slot_occ}")

            place_res = self.skills.place(box_id, slot_offset)
            history.append({"turn": turn, "place": place_res.__dict__, "box_id": box_id, "slot": slot_key})
            if not place_res.ok:
                if place_res.reason == "sim_stopped":
                    return PlannerResult("stopped", "sim_stopped", completed, retries, turn, history)
                retries += 1
                turn_logs.append(f"pick_and_place(item_id={item_id}, box_id='{box_id}') -> PLACE FAILED ({place_res.reason})")
                last_feedback = f"Place into '{box_id}' failed ({place_res.reason}). Re-observe and retry."
                if retries > retry_budget:
                    choice = self._ask_limit_action(
                        kind="retry_limit",
                        reason=f"リトライ上限超過 ({place_res.reason})",
                        turns=turn,
                        completed=completed,
                        retries=retries,
                    )
                    if choice == "continue":
                        retry_budget += max(1, self.max_retries)
                        turn_budget += max(2, self.max_retries + 1)
                        continue
                    if choice == "reprompt":
                        return PlannerResult("reprompt", f"リトライ上限到達 ({place_res.reason})", completed, retries, turn, history)
                    if choice == "quit":
                        return PlannerResult("stopped", "ユーザー終了", completed, retries, turn, history)
                    return PlannerResult("failed", f"リトライ上限超過 ({place_res.reason})", completed, retries, turn, history)
                continue

            # 5. 投入完了 -> アームをホーム退避（次ターンの遮蔽ゼロ観察へそのまま引き継ぐ）
            completed += 1
            failed_xy.clear()
            turn_logs.append(f"pick_and_place(item_id={item_id}, box_id='{box_id}') -> PLACED OK (total={completed})")
            last_feedback = f"Placed item [{item_id}] into '{box_id}' (slot={slot_key}). Inspect the updated box image."
            home_after = self.skills.go_home()
            if not home_after.ok:
                return PlannerResult("stopped", home_after.reason, completed, retries, turn, history)
            skip_next_go_home = True


# 後方互換エイリアス
ClosedLoopVLMPlanner = SimpleRobotAgent
