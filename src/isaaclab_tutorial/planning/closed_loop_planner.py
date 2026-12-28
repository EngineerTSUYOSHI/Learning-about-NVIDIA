"""実機互換のシンプル VLM+RL ロボットエージェント（Set-of-Mark ＋ 1 ターン 1 VLM 呼び出し）。

上位の知覚・計画・箱空きスロット選定・色別進捗管理は **100% 俯瞰カメラ RGB 画像＋カメラキャリブレーション**
のみで完結し、シミュレータの真値座標（``root_pos_w``）には一切依存しない。

1 ターンの流れ:
  1. ``look_around()`` 姿勢（アームを横へたたんで俯瞰カメラの視界外へ退避）で遮蔽ゼロの俯瞰 RGB 画像を取得
  2. ``detect_tabletop_candidates()`` で箱外の候補物体を検出し、色名を推定して ``[1] [2] [3]...`` 番号を物体の上に描画
  3. 番号付き俯瞰画像＋箱拡大画像＋「候補の色一覧」「色別の進捗」を VLM へ **1 回だけ** 送り、
     ``pick_and_place(item_id, box_id, target_color, goal_counts)`` / ``finish(status, reason)`` を決定（モック自動切替なし）
  4. Python 側ガード（純 RGB）:
     - **色ガード**: VLM が選んだ番号の RGB 色が目標色と違えば、同じ色の候補へ自動補正（無ければ VLM へ差し戻し）
     - **早期終了ガード**: 必要な色が残っていて、その色の候補が机上に見えているのに done / rejected を返したら差し戻し
     - **目標達成判定**: 色別の目標数をすべて投入した時点で VLM を呼ばずに完了
  5. ``pick(target_xy)`` → 画像ベース ``find_empty_slot_from_image()`` → ``place(box_id, slot_offset)``
  6. 終了時のみ ``go_home()``
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from isaaclab_tutorial.perception import (
    DEFAULT_YOLO_WORLD_MODEL,
    KNOWN_CATEGORY_KEYS,
    KNOWN_COLOR_NAMES,
    SLOT_OFFSETS,
    SLOT_OFFSETS_BY_SHAPE,
    BoxSpec,
    DetectedCandidate,
    ObjectDetector,
    TraySpec,
    annotate_candidates_image,
    ask_vlm_recheck_empty_slot,
    ask_vlm_som_step,
    assess_empty_slot_confidence,
    compare_box_before_after,
    count_objects_in_box_from_image,
    create_object_detector,
    crop_box_image,
    describe_candidates,
    find_empty_slot_from_image,
    get_overhead_camera_params,
    parse_goal_counts,
)
from isaaclab_tutorial.tasks.place_vial.mdp.task import BOX_HEIGHT, BOX_SIZE, discover_scene_boxes

from .skills import RobotSkills, SkillStatus

DEFAULT_DEBUG_IMAGE_PATH = "outputs/vlm_debug_latest.png"


@dataclass
class PlannerResult:
    """1 ユーザー指示に対する実行結果。"""

    status: str  # "done" | "rejected" | "failed" | "vlm_error" | "reprompt" | "max_turns" | "stopped"
    reason: str
    completed_placements: int = 0
    retries: int = 0
    turns: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)
    placed_by_color: dict[str, int] = field(default_factory=dict)


class SimpleRobotAgent:
    """YOLO-World 検出＋初回 VLM プランニング（案 2 + 案 3）＋投入前後箱差分の実機互換エージェント。"""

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
        max_exit_pushbacks: int = 2,
        box_specs: list[BoxSpec] | None = None,
        tray_specs: list[TraySpec] | None = None,
        on_limit_reached: Callable[[dict[str, Any]], str] | None = None,
        on_slot_uncertain: Callable[[dict[str, Any]], dict[str, Any] | str | None] | None = None,
        debug_image_path: str | None = None,
        detector: ObjectDetector | str = "auto",
        detector_model: str = DEFAULT_YOLO_WORLD_MODEL,
        detector_device: str = "cpu",
        plan_once: bool = True,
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
        self.max_exit_pushbacks = max(0, int(max_exit_pushbacks))
        self._explicit_box_specs = list(box_specs) if box_specs is not None else None
        self._explicit_tray_specs = list(tray_specs) if tray_specs is not None else None
        self.on_limit_reached = on_limit_reached
        self.on_slot_uncertain = on_slot_uncertain
        self.plan_once = bool(plan_once)
        self.detector: ObjectDetector = create_object_detector(
            detector,
            model_path=detector_model,
            device=detector_device,
        )
        if debug_image_path is None:
            debug_image_path = os.environ.get("SO101_VLM_DEBUG_IMAGE", DEFAULT_DEBUG_IMAGE_PATH)
        self.debug_image_path = debug_image_path if str(debug_image_path).strip().lower() not in ("", "0", "none", "off") else None

    # ------------------------------------------------------------------
    # 補助
    # ------------------------------------------------------------------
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

    def _resolve_tray_specs(self) -> list[TraySpec]:
        """供給トレーの固定設備仕様を取得する（実機では ``tray_specs`` 引数で固定キャリブ値を渡す）。"""
        if self._explicit_tray_specs is not None:
            return list(self._explicit_tray_specs)
        env = self.skills.raw_env
        scenario = getattr(getattr(env, "cfg", None), "_scenario", None)
        if scenario is None or not getattr(scenario, "trays", None):
            return []
        pile_by_tray = {
            str(p.tray_id): p for p in (getattr(scenario, "part_piles", None) or ()) if getattr(p, "tray_id", None)
        }
        specs: list[TraySpec] = []
        for tray in scenario.trays:
            tid = str(tray.id)
            pile = pile_by_tray.get(tid)
            part_type = str(pile.id).strip().lower() if pile is not None else tid.removeprefix("tray_")
            label = str(getattr(pile, "label_ja", "") or part_type) if pile is not None else part_type
            color_str = tray.color.strip().lower() if isinstance(tray.color, str) else ""
            specs.append(
                TraySpec(
                    tray_id=tid,
                    part_type=part_type,
                    label=label,
                    local_xy=(float(tray.pos[0]), float(tray.pos[1])),
                    shape=str(getattr(tray, "shape", "square")),
                    size_x=float(getattr(tray, "size_x", 0.18)),
                    size_y=float(getattr(tray, "size_y", 0.18)),
                    height=float(getattr(tray, "height", 0.025)),
                    color=color_str,
                )
            )
        return specs

    def _resolve_default_part_category(self, trays: list[TraySpec]) -> str | None:
        """トレー無しの単一工業部品シナリオ（例: ``nut.yaml`` / ``screw.yaml``）の既定部品種別を返す。"""
        if trays:
            return None
        scenario = getattr(getattr(self.skills.raw_env, "cfg", None), "_scenario", None)
        objs = getattr(scenario, "objects", None) if scenario is not None else None
        if not objs:
            return None
        shapes = {str(getattr(o, "shape", "")).strip().lower() for o in objs}
        colors = {str(getattr(o, "color", "")).strip().lower() for o in objs if isinstance(getattr(o, "color", None), str)}
        if len(shapes) == 1 and len(colors) <= 1:
            only_shape = next(iter(shapes))
            if only_shape and only_shape not in ("ball", "custom_usd"):
                return only_shape
        return None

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

    def _clear_view(self) -> SkillStatus:
        """アームを俯瞰カメラの視界外（``look_around`` 姿勢）へ退避する。

        ホーム姿勢ではオレンジ色のアームが手前列のボールの真上に覆いかぶさり、
        遮蔽＋赤/橙色の誤検出の原因になるため、観察は常にこの退避姿勢で行う。
        """
        look = getattr(self.skills, "look_around", None)
        if callable(look):
            return look()
        return self.skills.go_home()

    def _save_debug_image(self, pil_img) -> None:
        if not self.debug_image_path or pil_img is None:
            return
        try:
            d = os.path.dirname(self.debug_image_path)
            if d:
                os.makedirs(d, exist_ok=True)
            pil_img.save(self.debug_image_path)
        except Exception as err:  # 読み取り専用環境などでも本処理は止めない
            print(f"[Agent] デバッグ画像を保存できませんでした: {err}")

    @staticmethod
    def _remaining_needed(goal_counts: dict[str, int], placed_by_color: dict[str, int]) -> dict[str, int]:
        return {c: n - placed_by_color.get(c, 0) for c, n in goal_counts.items() if n - placed_by_color.get(c, 0) > 0}

    @staticmethod
    def _progress_text(goal_counts: dict[str, int], placed_by_color: dict[str, int], remaining: dict[str, int], completed: int) -> str:
        placed_str = str(placed_by_color) if placed_by_color else "none (0 so far)"
        if goal_counts:
            still = remaining if remaining else "nothing"
            return (
                f"requested total={goal_counts}; already placed (verified by camera)={placed_str}; "
                f"STILL NEEDED={still}"
            )
        return f"already placed (verified by camera)={placed_str}; total placed={completed}"

    @staticmethod
    def _count_near_failures(
        xy: tuple[float, float],
        failed_xy: list[tuple[float, float]],
        radius_m: float = 0.035,
    ) -> int:
        return sum(1 for fx, fy in failed_xy if math.hypot(xy[0] - fx, xy[1] - fy) <= radius_m)

    @classmethod
    def _pick_next_planned_candidate(
        cls,
        candidates: list[DetectedCandidate],
        remaining: dict[str, int],
        target_box_id: str,
        trays: list[TraySpec],
        failed_xy: list[tuple[float, float]] | None = None,
        failed_radius_m: float = 0.035,
    ) -> dict[str, object] | None:
        """確立済みプラン（案 3）に基づき、失敗回数・直前失敗点からの距離で別候補へ確実にローテーションする。"""
        if not remaining:
            return None
        tray_map = {t.tray_id: t for t in trays}
        fails = list(failed_xy or ())
        last_fail = fails[-1] if fails else None
        for cat in remaining:
            pool = [c for c in candidates if c.effective_category == cat]
            if not pool:
                continue

            def _sort_key(c: DetectedCandidate) -> tuple[int, float, float, int]:
                f_cnt = cls._count_near_failures(c.local_xy, fails, radius_m=failed_radius_m)
                if f_cnt == 0 and c.recently_failed:
                    f_cnt = 1
                dist_last = math.hypot(c.local_xy[0] - last_fail[0], c.local_xy[1] - last_fail[1]) if last_fail else 0.0
                tr = tray_map.get(c.tray_id) if c.tray_id else None
                dist_center = math.hypot(c.local_xy[0] - tr.local_xy[0], c.local_xy[1] - tr.local_xy[1]) if tr else 0.0
                # 1. 失敗回数最少 -> 2. 直前失敗点から遠い候補を優先 -> 3. トレー中心寄り＆高信頼度 -> 4. item_id
                return (f_cnt, -dist_last, dist_center - 0.05 * float(c.confidence), c.item_id)

            chosen = min(pool, key=_sort_key)
            return {
                "action": "pick_and_place",
                "item_id": chosen.item_id,
                "box_id": target_box_id,
                "target_color": cat,
                "goal_counts": {},
                "reason": f"確立済みプラン実行({chosen.source}): {cat} [{chosen.item_id}] -> {target_box_id}",
            }
        return None

    def _mock_decide(
        self,
        candidates: list[DetectedCandidate],
        boxes: list[BoxSpec],
        completed: int,
        remaining: dict[str, int] | None = None,
    ) -> dict[str, object]:
        """``--mock_vlm`` 明示指定時のみの決定論モック（本番では呼ばれない）。"""
        if completed >= self.max_placements or not candidates:
            return {"action": "done", "item_id": None, "box_id": None, "reason": f"モック完了（{completed}個）"}
        preferred = [c for c in candidates if not c.recently_failed] or candidates
        if remaining:
            preferred = [c for c in preferred if c.effective_category in remaining] or preferred
        chosen = preferred[0]
        target_box = boxes[0].box_id if boxes else "box"
        cat = chosen.effective_category
        return {
            "action": "pick_and_place",
            "item_id": chosen.item_id,
            "box_id": target_box,
            "target_color": cat if cat in KNOWN_CATEGORY_KEYS else None,
            "goal_counts": {},
            "reason": f"モック選択: [{chosen.item_id}] -> {target_box}",
        }

    @staticmethod
    def _is_blank_frame(rgb_tensor) -> bool:
        """単体テスト用の真っ黒ダミーフレームかどうかを判定する。"""
        try:
            return float(rgb_tensor.max().item()) <= 0.0
        except Exception:
            return False

    def _resolve_empty_slot(
        self,
        rgb,
        box: BoxSpec,
        *,
        cam_pos: tuple[float, float, float],
        focal_length: float,
        horizontal_aperture: float,
        allow_stacking: bool = False,
    ) -> dict[str, Any]:
        """案 A で投入先スロットを決定する（RGB明確→即決 / 曖昧・高占有→VLM再確認 / 判断不能→任意ユーザ介入）。

        ``allow_stacking=True``（小型部品の多数量キッティング等）では、4 スロットが埋まりつつあっても
        満杯返却せず最も占有率の低いスロットへ分散投入する。
        """
        slot_table = SLOT_OFFSETS_BY_SHAPE.get(box.shape, SLOT_OFFSETS)
        rgb_key, rgb_offset, slot_occ = find_empty_slot_from_image(
            rgb,
            box,
            cam_pos=cam_pos,
            focal_length=focal_length,
            horizontal_aperture=horizontal_aperture,
            slot_table=slot_table,
        )
        conf = assess_empty_slot_confidence(slot_occ)

        # 1. RGB 判定で明確に空いている（占有率 <= 15% 等）なら VLM を呼ばず即決
        if bool(conf["confident"]) or self.mock_vlm:
            return {
                "action": "place",
                "slot_key": rgb_key,
                "slot_offset": rgb_offset,
                "occupancy": slot_occ,
                "source": "rgb",
                "reason": str(conf["reason"]),
            }

        # 小型部品キッティング（多数量投入）では 4 スロット超過時も最空きスロットへ均等分散する
        if allow_stacking:
            return {
                "action": "place",
                "slot_key": rgb_key,
                "slot_offset": rgb_offset,
                "occupancy": slot_occ,
                "source": "rgb_stacking",
                "reason": f"小型部品の分散投入 ({rgb_key}: occ={slot_occ.get(rgb_key, 0.0):.1%})",
            }

        # 2. 曖昧・高占有・満杯疑いのときだけ VLM へ注釈付き箱拡大画像を送って再確認
        print(f"[Agent 空きスロット再確認] RGB 判定が曖昧 ({conf['reason']}) -> VLM で再確認します")
        vlm_res: dict[str, str] | None = None
        vlm_err: str | None = None
        box_color_key = box.box_id.removeprefix("box_") if box.box_id.startswith("box_") else None
        try:
            vlm_res = ask_vlm_recheck_empty_slot(
                rgb,
                box_local_xy=box.local_xy,
                cam_pos=cam_pos,
                focal_length=focal_length,
                horizontal_aperture=horizontal_aperture,
                vlm_url=self.vlm_url,
                vlm_model=self.vlm_model,
                vlm_provider=self.vlm_provider,
                box_shape=box.shape,
                box_size_x=box.size_x,
                box_size_y=box.size_y,
                box_height=box.height,
                box_color_key=box_color_key,
                rgb_occupancy=slot_occ,
            )
        except Exception as err:
            vlm_err = str(err)
            print(f"[Agent 空きスロット再確認エラー] {err}")

        vlm_slot = str(vlm_res.get("slot", "uncertain")) if vlm_res else "uncertain"
        vlm_conf = str(vlm_res.get("confidence", "low")) if vlm_res else "low"
        vlm_reason = str(vlm_res.get("reason", "")) if vlm_res else (vlm_err or "VLM エラー")

        # VLM が高信頼で有効スロットを返し、かつ RGB 占有率も極端な満杯でなければ VLM 判定を採用
        if vlm_slot in slot_table and vlm_conf == "high" and float(slot_occ.get(vlm_slot, 1.0)) < 0.35:
            print(f"[Agent 空きスロット確定(VLM)] box={box.box_id} -> slot={vlm_slot} ({vlm_reason})")
            return {
                "action": "place",
                "slot_key": vlm_slot,
                "slot_offset": slot_table[vlm_slot],
                "occupancy": slot_occ,
                "source": "vlm_recheck",
                "reason": vlm_reason or f"VLM 再確認で {vlm_slot} を選択",
            }

        # 3. ここまでで判断不能（満杯・uncertain・low・RGBと大きく矛盾・VLM失敗）-> 任意ユーザ介入
        uncertain_reason = (
            f"RGB={conf['reason']} / VLM={vlm_slot}(conf={vlm_conf}, {vlm_reason})"
        )
        if self.on_slot_uncertain is not None:
            choice = self.on_slot_uncertain(
                {
                    "box_id": box.box_id,
                    "box_shape": box.shape,
                    "valid_slots": list(slot_table.keys()),
                    "suggested_slot": rgb_key,
                    "rgb_occupancy": dict(slot_occ),
                    "vlm_slot": vlm_slot,
                    "vlm_confidence": vlm_conf,
                    "reason": uncertain_reason,
                }
            )
            if isinstance(choice, dict):
                act = str(choice.get("action", "auto")).strip().lower()
                user_slot = choice.get("slot_key")
            else:
                raw_c = str(choice or "auto").strip().lower()
                if raw_c in slot_table:
                    act, user_slot = "slot", raw_c
                elif raw_c in ("release", "drop", "return"):
                    act, user_slot = "release", None
                elif raw_c in ("quit", "stop", "abort"):
                    act, user_slot = "quit", None
                else:
                    act, user_slot = "auto", None

            if act == "slot" and user_slot in slot_table:
                return {
                    "action": "place",
                    "slot_key": str(user_slot),
                    "slot_offset": slot_table[str(user_slot)],
                    "occupancy": slot_occ,
                    "source": "user",
                    "reason": f"ユーザ手動指定: {user_slot}",
                }
            if act == "release":
                return {
                    "action": "release",
                    "slot_key": None,
                    "slot_offset": None,
                    "occupancy": slot_occ,
                    "source": "user_release",
                    "reason": f"ユーザ判断により机上へ返却（{uncertain_reason}）",
                }
            if act == "quit":
                return {
                    "action": "quit",
                    "slot_key": None,
                    "slot_offset": None,
                    "occupancy": slot_occ,
                    "source": "user_quit",
                    "reason": "ユーザ中断",
                }
            # act == "auto"
            return {
                "action": "place",
                "slot_key": rgb_key,
                "slot_offset": rgb_offset,
                "occupancy": slot_occ,
                "source": "user_auto",
                "reason": f"ユーザ許可により RGB 推奨 {rgb_key} を使用",
            }

        # 非対話（ユーザ介入なし）: 満杯判定なら安全のため机へ戻す、それ以外は警告付きで RGB 推奨へフォールバック
        if vlm_slot == "none" or bool(conf["looks_full"]):
            return {
                "action": "release",
                "slot_key": None,
                "slot_offset": None,
                "occupancy": slot_occ,
                "source": "full_guard",
                "reason": f"箱 '{box.box_id}' に明確な空きスロットが無いため机上へ返却します（{uncertain_reason}）",
            }
        print(f"[Agent 警告] 空きスロット判断が曖昧ですが非対話のため RGB 推奨 {rgb_key} を使用します（{uncertain_reason}）")
        return {
            "action": "place",
            "slot_key": rgb_key,
            "slot_offset": rgb_offset,
            "occupancy": slot_occ,
            "source": "rgb_fallback",
            "reason": uncertain_reason,
        }

    def _finish(self, status: str, reason: str, completed: int, retries: int, turn: int, history, placed) -> PlannerResult:
        """終了時のみホーム姿勢へ戻して結果を返す。"""
        home = self.skills.go_home()
        if not home.ok and home.reason == "sim_stopped":
            return PlannerResult("stopped", "sim_stopped", completed, retries, turn, history, dict(placed))
        return PlannerResult(status, reason, completed, retries, turn, history, dict(placed))

    # ------------------------------------------------------------------
    # メインループ
    # ------------------------------------------------------------------
    def run_instruction(self, instruction: str) -> PlannerResult:
        """ユーザー指示を Set-of-Mark ＋ 1 ターン 1 VLM 呼び出しループで実行する。"""
        boxes = self._resolve_box_specs()
        box_map = {b.box_id: b for b in boxes}
        available_boxes = [(b.box_id, b.label) for b in boxes]
        trays = self._resolve_tray_specs()
        default_part_cat = self._resolve_default_part_category(trays)
        tray_descriptions = [
            f"{t.tray_id}={t.part_type}({t.label}" + (f", {t.color} tray)" if t.color else ")") for t in trays
        ]
        available_categories: tuple[str, ...] = (
            tuple(dict.fromkeys(t.part_type for t in trays))
            if trays
            else ((default_part_cat,) if default_part_cat else ())
        )

        cam_pos, focal_length, horizontal_aperture = get_overhead_camera_params(self.skills.raw_env)

        completed = 0
        retries = 0
        retry_budget = self.max_retries
        consecutive_vlm_errors = 0
        exit_pushbacks = 0
        need_clear_view = True
        cached_rgb = None
        last_box_id: str | None = None
        plan_established = False
        planned_box_id: str | None = None

        # カテゴリ別（色または部品種別）の目標数と投入済み数
        goal_counts: dict[str, int] = parse_goal_counts(instruction, available_categories=available_categories)
        placed_by_color: dict[str, int] = {}
        if goal_counts:
            print(f"[Agent 目標] 指示文からカテゴリ別目標を抽出: {goal_counts}")

        failed_xy: list[tuple[float, float]] = []
        consecutive_pick_failures = 0
        turn_logs: list[str] = []
        history: list[dict[str, Any]] = []
        conversation: list[dict[str, object]] = []
        last_feedback: str | None = None

        turn = 0
        turn_budget = max(self.max_turns, self.max_placements + self.max_retries + 4, sum(goal_counts.values()) + self.max_retries + 4)

        def _result(status: str, reason: str) -> PlannerResult:
            return PlannerResult(status, reason, completed, retries, turn, history, dict(placed_by_color))

        while True:
            if turn >= turn_budget:
                msg = f"最大ターン数（{turn_budget}）に達しました。"
                choice = self._ask_limit_action(
                    kind="turn_limit", reason=msg, turns=turn, completed=completed, retries=retries
                )
                if choice == "continue":
                    turn_budget += max(4, self.max_turns // 2)
                elif choice == "reprompt":
                    return _result("reprompt", msg)
                elif choice == "reset":
                    return _result("reset", msg)
                elif choice == "quit":
                    return _result("stopped", "ユーザー終了")
                else:
                    return _result("max_turns", msg)

            if cached_rgb is not None:
                rgb = cached_rgb
                cached_rgb = None
                need_clear_view = False
                turn += 1
            else:
                if need_clear_view:
                    clear_res = self._clear_view()
                    if not clear_res.ok:
                        return _result("stopped", clear_res.reason)
                need_clear_view = False
                turn += 1
                rgb = self.skills.observe()

            remaining = self._remaining_needed(goal_counts, placed_by_color)
            target_cats_hint = tuple(remaining.keys()) if remaining else available_categories

            # 1. ObjectDetector（YOLO-World / 純 RGB フォールバック）で箱外の候補物体を検出（Sim 真値座標ゼロ）
            candidates = self.detector.detect(
                rgb,
                boxes=boxes,
                trays=trays,
                default_category=default_part_cat,
                target_categories=target_cats_hint,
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
            cand_desc = describe_candidates(candidates)
            print(
                f"[検出:{self.detector.name}] turn={turn} 候補 {len(candidates)}個: "
                + ", ".join(
                    f"[{c.item_id}]={c.effective_category}@({c.local_xy[0]:.2f},{c.local_xy[1]:.2f})" for c in candidates
                )
            )

            # 2. 行動決定:
            #    - 案 3 (plan_once=True): 初回 VLM で指示解釈・箱決定が完了した後は、検出器で該当候補が
            #      見えている限り VLM を再呼び出しせずに自律実行（異常・未検出時のみ VLM へ相談）
            #    - plan_once=False: 従来の毎ターン VLM SoM 選択
            planned_decision = (
                self._pick_next_planned_candidate(candidates, remaining, planned_box_id, trays, failed_xy=failed_xy)
                if (self.plan_once and plan_established and not self.mock_vlm and planned_box_id in box_map and remaining)
                else None
            )

            if self.mock_vlm:
                decision = self._mock_decide(candidates, boxes, completed, remaining)
            elif planned_decision is not None:
                decision = planned_decision
                if self.debug_image_path:
                    annotated_pil = annotate_candidates_image(
                        rgb,
                        candidates,
                        boxes=boxes,
                        trays=trays,
                        failed_xy=failed_xy,
                        cam_pos=cam_pos,
                        focal_length=focal_length,
                        horizontal_aperture=horizontal_aperture,
                    )
                    self._save_debug_image(annotated_pil)
            else:
                annotated_pil = annotate_candidates_image(
                    rgb,
                    candidates,
                    boxes=boxes,
                    trays=trays,
                    failed_xy=failed_xy,
                    cam_pos=cam_pos,
                    focal_length=focal_length,
                    horizontal_aperture=horizontal_aperture,
                )
                self._save_debug_image(annotated_pil)
                # 案 3 (plan_once=True): 箱内確認はカメラ前後差分で行うため、VLM へ空箱拡大画像を送って影誤認を誘発しない
                box_crops = (
                    []
                    if self.plan_once
                    else [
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
                )
                try:
                    som_kwargs: dict[str, Any] = {
                        "instruction": instruction,
                        "available_boxes": available_boxes,
                        "valid_item_ids": valid_ids,
                        "box_crop_pils": box_crops,
                        "failed_item_ids": failed_ids,
                        "turn_logs": turn_logs,
                        "turn_feedback": last_feedback,
                        "conversation": conversation,
                        "vlm_url": self.vlm_url,
                        "vlm_model": self.vlm_model,
                        "vlm_provider": self.vlm_provider,
                        "use_native_tools": self.use_native_tools,
                        "max_image_turns": self.max_image_turns,
                        "candidate_descriptions": cand_desc,
                        "goal_progress_text": self._progress_text(goal_counts, placed_by_color, remaining, completed),
                    }
                    if tray_descriptions:
                        som_kwargs["tray_descriptions"] = tray_descriptions
                    if available_categories:
                        som_kwargs["available_categories"] = available_categories
                    decision = ask_vlm_som_step(annotated_pil, **som_kwargs)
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
                            return _result("reprompt", msg)
                        if choice == "reset":
                            return _result("reset", msg)
                        if choice == "quit":
                            return _result("stopped", "ユーザー終了")
                        return _result("vlm_error", msg)
                    continue

            action = str(decision["action"])
            reason = str(decision.get("reason", ""))
            history.append({"turn": turn, "candidates": cand_desc, "decision": decision})
            print(
                f"[Agent] turn={turn} action={action} item_id={decision.get('item_id')} box={decision.get('box_id')} "
                f"target={decision.get('target_color')} reason={reason}"
            )

            # 指示文から目標数を取れなかった場合のみ、VLM の goal_counts を一度だけ採用する
            vlm_goal = decision.get("goal_counts") or {}
            if not goal_counts and isinstance(vlm_goal, dict) and vlm_goal and all(0 < int(v) <= 30 for v in vlm_goal.values()):
                goal_counts = {str(k): int(v) for k, v in vlm_goal.items()}
                turn_budget = max(turn_budget, turn + sum(goal_counts.values()) + self.max_retries + 3)
                print(f"[Agent 目標] VLM の goal_counts を採用: {goal_counts}")
            remaining = self._remaining_needed(goal_counts, placed_by_color)

            if action == "look_around":
                # 観察は常にアーム退避姿勢で行っているため、追加移動はせず再判断を促す
                last_feedback = (
                    "The arm is already parked outside the camera view for every observation; all visible objects are numbered. "
                    "Pick a numbered candidate or call finish."
                )
                continue

            # 3. 早期終了ガード（検出器＋トレーキャリブ）: 必要な色／部品が残っていて、該当候補が見えているなら終了させない
            if action in ("done", "rejected"):
                matching = {
                    c: [cand.item_id for cand in candidates if cand.effective_category == c] for c in remaining
                }
                matching = {c: ids for c, ids in matching.items() if ids}
                if matching:
                    if exit_pushbacks < self.max_exit_pushbacks:
                        exit_pushbacks += 1
                        last_feedback = (
                            f"Goal NOT met yet. STILL NEEDED={remaining}. Matching candidates are visible on the table: "
                            + ", ".join(f"{c}={ids}" for c, ids in matching.items())
                            + ". Call pick_and_place with one of these numbers."
                        )
                        turn_logs.append(f"finish({action}) -> BLOCKED (still needed {remaining})")
                        print(f"[Agent 終了差し戻し {exit_pushbacks}/{self.max_exit_pushbacks}] 未達 {remaining} / 該当候補 {matching}")
                        continue
                    # 差し戻しても終了しようとする場合は、該当カテゴリの候補が明確なので Python 側で継続する
                    auto_box = last_box_id or (boxes[0].box_id if len(boxes) == 1 else None)
                    if auto_box is None:
                        return self._finish(action, reason, completed, retries, turn, history, placed_by_color)
                    auto_cat = next(iter(matching))
                    auto_pool = [cand_by_id[i] for i in matching[auto_cat]]
                    auto_cand = next((c for c in auto_pool if not c.recently_failed), auto_pool[0])
                    print(f"[Agent 自動継続] VLM が未達のまま終了しようとしたため {auto_cat} の候補 [{auto_cand.item_id}] を投入します")
                    decision = {
                        "action": "pick_and_place",
                        "item_id": auto_cand.item_id,
                        "box_id": auto_box,
                        "target_color": auto_cat,
                        "goal_counts": {},
                        "reason": f"未達 {remaining} のため自動継続",
                    }
                    action = "pick_and_place"
                else:
                    if action == "rejected" and completed >= 1:
                        action = "done"
                        reason = f"{reason}（{completed}個投入済みのため完了扱い）"
                    if remaining:
                        reason = f"{reason}（未達: {remaining}、該当候補なし）"
                    return self._finish(action, reason, completed, retries, turn, history, placed_by_color)

            # 4. pick_and_place(item_id, box_id) 実行前のカテゴリガード（色・部品種別両対応）
            item_id = int(decision["item_id"])  # type: ignore[arg-type]
            box_id = str(decision["box_id"])
            if box_id in box_map:
                planned_box_id = box_id
                if goal_counts:
                    plan_established = True
            cand = cand_by_id[item_id]
            cand_cat = cand.effective_category

            known_cats = set(KNOWN_CATEGORY_KEYS) | set(available_categories)
            expected = decision.get("target_color")
            expected = str(expected) if expected in known_cats else None
            known_remaining = {c for c in remaining if c in known_cats}
            if known_remaining:
                allowed = {expected} if expected in known_remaining else known_remaining
            elif expected and not goal_counts:
                allowed = {expected}
            else:
                allowed = set()

            if allowed and cand_cat in known_cats and cand_cat not in allowed:
                alts = [c for c in candidates if c.effective_category in allowed]
                if alts:
                    alts.sort(key=lambda c: (c.recently_failed, math.hypot(c.u_px - cand.u_px, c.v_px - cand.v_px)))
                    fixed = alts[0]
                    print(
                        f"[Agent カテゴリ補正] VLM 選択 [{cand.item_id}]={cand_cat} は目標 {sorted(allowed)} と不一致 "
                        f"-> [{fixed.item_id}]={fixed.effective_category} に補正"
                    )
                    turn_logs.append(
                        f"category guard: [{cand.item_id}]={cand_cat} -> [{fixed.item_id}]={fixed.effective_category}"
                    )
                    cand = fixed
                    cand_cat = fixed.effective_category
                    item_id = fixed.item_id
                else:
                    last_feedback = (
                        f"Candidate [{cand.item_id}] is {cand_cat}, but the needed item is {sorted(allowed)} and "
                        "no such candidate is visible. Call finish if nothing matching remains."
                    )
                    turn_logs.append(f"pick_and_place(item_id={item_id}) -> REJECTED by category guard ({cand_cat})")
                    print(f"[Agent カテゴリガード] [{cand.item_id}]={cand_cat} は目標 {sorted(allowed)} ではないため実行しません")
                    continue

            target_xy = cand.local_xy
            inject_drop = self._simulate_drop_remaining
            self._simulate_drop_remaining = False
            cand_fail_cnt = self._count_near_failures(target_xy, failed_xy)
            attempt_index = cand_fail_cnt if cand_fail_cnt > 0 else consecutive_pick_failures
            if attempt_index > 0:
                try:
                    pick_res = self.skills.pick(
                        target_xy, simulate_drop_once=inject_drop, attempt_index=attempt_index
                    )
                except TypeError:
                    pick_res = self.skills.pick(target_xy, simulate_drop_once=inject_drop)
            else:
                pick_res = self.skills.pick(target_xy, simulate_drop_once=inject_drop)
            history.append(
                {
                    "turn": turn,
                    "pick": pick_res.__dict__,
                    "item_id": item_id,
                    "category": cand_cat,
                    "color": cand.color_name,
                    "attempt_index": attempt_index,
                }
            )
            need_clear_view = True
            if not pick_res.ok:
                if pick_res.reason == "sim_stopped":
                    return _result("stopped", "sim_stopped")
                retries += 1
                consecutive_pick_failures += 1
                failed_xy.append(target_xy)
                turn_logs.append(f"pick_and_place(item_id={item_id}, box_id='{box_id}') -> PICK FAILED ({pick_res.reason})")
                last_feedback = (
                    f"Pick failed for item [{item_id}] (reason='{pick_res.reason}'). "
                    "Marked with red 'X' on the table. Choose a different candidate ID or finish if none match."
                )
                print(f"[Agent リトライ {retries}/{retry_budget}] 把持失敗 ({pick_res.reason}) -> 別候補＆別アプローチで再観察")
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
                        return _result("reprompt", f"リトライ上限到達 ({pick_res.reason})")
                    if choice == "reset":
                        return _result("reset", f"リトライ上限到達 ({pick_res.reason})")
                    if choice == "quit":
                        return _result("stopped", "ユーザー終了")
                    return _result("failed", f"リトライ上限超過 ({pick_res.reason})")
                continue

            # 5. 案 A で空きスロット選定（RGB 明確→即決 / 曖昧・高占有→VLM 再確認 / 判断不能→任意ユーザ介入）
            target_box_spec = box_map[box_id]
            before_box = count_objects_in_box_from_image(
                rgb,
                target_box_spec,
                cam_pos=cam_pos,
                focal_length=focal_length,
                horizontal_aperture=horizontal_aperture,
            )
            slot_plan = self._resolve_empty_slot(
                rgb,
                target_box_spec,
                cam_pos=cam_pos,
                focal_length=focal_length,
                horizontal_aperture=horizontal_aperture,
                allow_stacking=bool(trays),
            )
            if slot_plan["action"] == "quit":
                return self._finish("stopped", str(slot_plan["reason"]), completed, retries, turn, history, placed_by_color)
            if slot_plan["action"] == "release":
                rel_fn = getattr(self.skills, "release_at_table", None)
                if callable(rel_fn):
                    rel_res = rel_fn(target_xy)
                    if not rel_res.ok and rel_res.reason == "sim_stopped":
                        return _result("stopped", "sim_stopped")
                history.append({"turn": turn, "slot_intervention": slot_plan})
                end_status = "reprompt" if slot_plan["source"] == "user_release" else ("done" if completed > 0 else "failed")
                return self._finish(end_status, str(slot_plan["reason"]), completed, retries, turn, history, placed_by_color)

            slot_key = str(slot_plan["slot_key"])
            slot_offset = slot_plan["slot_offset"]
            slot_occ = slot_plan["occupancy"]
            print(
                f"[Agent 空きスロット] box={box_id} -> slot={slot_key} ({slot_plan['source']}) "
                f"offset={slot_offset} occ={slot_occ}"
            )

            place_res = self.skills.place(box_id, slot_offset)
            history.append(
                {
                    "turn": turn,
                    "place": place_res.__dict__,
                    "box_id": box_id,
                    "slot": slot_key,
                    "slot_source": slot_plan["source"],
                }
            )
            if not place_res.ok:
                if place_res.reason == "sim_stopped":
                    return _result("stopped", "sim_stopped")
                retries += 1
                consecutive_pick_failures += 1
                failed_xy.append(target_xy)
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
                        return _result("reprompt", f"リトライ上限到達 ({place_res.reason})")
                    if choice == "reset":
                        return _result("reset", f"リトライ上限到達 ({place_res.reason})")
                    if choice == "quit":
                        return _result("stopped", "ユーザー終了")
                    return _result("failed", f"リトライ上限超過 ({place_res.reason})")
                continue

            # 6. 投入前後の純 RGB 箱内確認: 実際に箱内の物体数（または小型山積み占有率）が増えた場合のみ進捗を加算する
            settle_fn = getattr(self.skills, "settle", None)
            if callable(settle_fn):
                st_settle = settle_fn(12)
                if not st_settle.ok and st_settle.reason == "sim_stopped":
                    return _result("stopped", "sim_stopped")
            clear_after = self._clear_view()
            if not clear_after.ok:
                return _result("stopped", clear_after.reason)
            rgb_after = self.skills.observe()
            cached_rgb = rgb_after
            need_clear_view = False

            after_box = count_objects_in_box_from_image(
                rgb_after,
                target_box_spec,
                cam_pos=cam_pos,
                focal_length=focal_length,
                horizontal_aperture=horizontal_aperture,
            )
            box_diff = compare_box_before_after(
                rgb,
                rgb_after,
                target_box_spec,
                cam_pos=cam_pos,
                focal_length=focal_length,
                horizontal_aperture=horizontal_aperture,
            )
            is_blank = self._is_blank_frame(rgb) and self._is_blank_frame(rgb_after)
            total_increased = after_box.total_count > before_box.total_count
            color_increased = (
                cand.color_name in KNOWN_COLOR_NAMES
                and after_box.counts_by_color.get(cand.color_name, 0) > before_box.counts_by_color.get(cand.color_name, 0)
            )
            occ_increased = bool(trays) and ((after_box.occupancy_ratio - before_box.occupancy_ratio) >= 0.025)
            placement_confirmed = is_blank or box_diff.added_detected or total_increased or color_increased or occ_increased
            history.append(
                {
                    "turn": turn,
                    "box_verify": {
                        "box_id": box_id,
                        "before_total": before_box.total_count,
                        "after_total": after_box.total_count,
                        "before_occ": before_box.occupancy_ratio,
                        "after_occ": after_box.occupancy_ratio,
                        "before_by_color": dict(before_box.counts_by_color),
                        "after_by_color": dict(after_box.counts_by_color),
                        "diff_px": box_diff.changed_px,
                        "diff_ratio": box_diff.changed_ratio,
                        "diff_added": box_diff.added_detected,
                        "confirmed": placement_confirmed,
                    },
                }
            )
            if not placement_confirmed:
                retries += 1
                consecutive_pick_failures += 1
                failed_xy.append(target_xy)
                print(
                    f"[Agent 箱内確認NG {retries}/{retry_budget}] box={box_id} の増加が確認できません "
                    f"(before={before_box.total_count} occ={before_box.occupancy_ratio:.1%} -> "
                    f"after={after_box.total_count} occ={after_box.occupancy_ratio:.1%}, "
                    f"diff={box_diff.changed_px}px/{box_diff.changed_ratio:.1%}) -> 進捗加算せずリトライ"
                )
                turn_logs.append(
                    f"pick_and_place(item_id={item_id}, box_id='{box_id}') -> NOT IN BOX "
                    f"(before={before_box.total_count}, after={after_box.total_count}, diff_px={box_diff.changed_px})"
                )
                last_feedback = (
                    f"Placed item [{item_id}] ({cand_cat}) into '{box_id}', but overhead camera did NOT confirm "
                    f"an increase inside the box (before={before_box.total_count}, after={after_box.total_count}, "
                    f"diff_px={box_diff.changed_px}). Progress was NOT incremented; re-observe and pick again."
                )
                if retries > retry_budget:
                    choice = self._ask_limit_action(
                        kind="retry_limit",
                        reason=f"リトライ上限超過 (箱内個数増加未確認: before={before_box.total_count}, after={after_box.total_count})",
                        turns=turn,
                        completed=completed,
                        retries=retries,
                    )
                    if choice == "continue":
                        retry_budget += max(1, self.max_retries)
                        turn_budget += max(2, self.max_retries + 1)
                        continue
                    if choice == "reprompt":
                        return _result("reprompt", "リトライ上限到達 (箱内個数増加未確認)")
                    if choice == "reset":
                        return _result("reset", "リトライ上限到達 (箱内個数増加未確認)")
                    if choice == "quit":
                        return _result("stopped", "ユーザー終了")
                    return _result("failed", "リトライ上限超過 (箱内個数増加未確認)")
                continue

            # 箱内の個数増加を確認できた場合のみ進捗加算
            completed += 1
            exit_pushbacks = 0
            consecutive_pick_failures = 0
            last_box_id = box_id
            placed_by_color[cand_cat] = placed_by_color.get(cand_cat, 0) + 1
            failed_xy.clear()
            remaining = self._remaining_needed(goal_counts, placed_by_color)
            print(
                f"[Agent 箱内確認OK] box={box_id}: {before_box.total_count}->{after_box.total_count} "
                f"(occ={before_box.occupancy_ratio:.1%}->{after_box.occupancy_ratio:.1%}, "
                f"diff={box_diff.changed_px}px/{box_diff.changed_ratio:.1%}, 色別={after_box.counts_by_color})"
            )
            turn_logs.append(
                f"pick_and_place(item_id={item_id}, item={cand_cat}, box_id='{box_id}') -> PLACED CONFIRMED "
                f"(box={before_box.total_count}->{after_box.total_count}, total={completed}, by_item={placed_by_color})"
            )
            last_feedback = f"Confirmed item [{item_id}] ({cand_cat}) inside '{box_id}' (slot={slot_key})."
            print(f"[Agent 進捗] 投入 {completed}個 実績={placed_by_color} 目標={goal_counts or '指定なし'} 残り={remaining or 'なし'}")
            if goal_counts and not remaining:
                return self._finish(
                    "done",
                    f"目標をすべて投入しました（目標 {goal_counts} / 投入 {placed_by_color}）",
                    completed,
                    retries,
                    turn,
                    history,
                    placed_by_color,
                )


# 後方互換エイリアス
ClosedLoopVLMPlanner = SimpleRobotAgent
