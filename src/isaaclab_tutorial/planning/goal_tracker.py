"""色・部品種別ごとの目標個数と箱内投入実績を独立管理するゴールトラッカー。

総数一致だけで誤色・誤物体を完了扱いしてしまう不具合を防ぎ、
毎ターン VLM へ正確な不足数・誤投入数をフィードバックする。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GoalTracker:
    """1 指示あたりの目標仕様（色/種別別目標個数）と投入進捗を独立追跡する。"""

    target_box: str | None = None
    target_counts: dict[str, int] = field(default_factory=dict)
    any_count: int | None = None
    baseline_counts: dict[str, int] = field(default_factory=dict)
    placed_counts: dict[str, int] = field(default_factory=dict)

    @property
    def has_structured_goal(self) -> bool:
        return bool(self.target_counts) or (self.any_count is not None and self.any_count > 0)

    @property
    def total_required(self) -> int:
        return sum(self.target_counts.values()) + (self.any_count or 0)

    def record_placement(self, category: str) -> None:
        key = str(category).strip().lower()
        if not key:
            return
        self.placed_counts[key] = self.placed_counts.get(key, 0) + 1

    def compute_delta(self, current_in_box: dict[str, int] | None = None) -> dict[str, int]:
        """指示開始時点から新たに箱へ入ったカテゴリ別個数を返す。"""
        if current_in_box is not None:
            delta: dict[str, int] = {}
            for k, v in current_in_box.items():
                diff = int(v) - int(self.baseline_counts.get(k, 0))
                if diff > 0:
                    delta[k] = diff
            return delta
        return dict(self.placed_counts)

    def evaluate(self, current_in_box: dict[str, int] | None = None) -> dict[str, object]:
        """目標に対する達成状況（不足分・誤投入分・完了可否）を返す。"""
        delta = self.compute_delta(current_in_box)
        if not self.has_structured_goal:
            return {
                "satisfied": False,
                "placed": delta,
                "remaining": {},
                "remaining_any": 0,
                "unexpected": {},
            }

        remaining: dict[str, int] = {}
        matched_total = 0
        excess_pool = 0
        unexpected: dict[str, int] = {}

        for key, req in self.target_counts.items():
            got = delta.get(key, 0)
            if got < req:
                remaining[key] = req - got
            matched_total += min(got, req)
            if got > req:
                extra = got - req
                if self.any_count:
                    excess_pool += extra
                else:
                    unexpected[key] = extra

        for key, got in delta.items():
            if key not in self.target_counts:
                if self.any_count:
                    excess_pool += got
                else:
                    unexpected[key] = got

        remaining_any = 0
        if self.any_count:
            remaining_any = max(0, self.any_count - excess_pool)

        satisfied = (not remaining) and (remaining_any == 0)
        return {
            "satisfied": satisfied,
            "placed": delta,
            "remaining": remaining,
            "remaining_any": remaining_any,
            "unexpected": unexpected,
        }

    def needed_labels(self, current_in_box: dict[str, int] | None = None) -> list[str]:
        """まだ目標個数に達していないカテゴリ一覧を返す。"""
        ev = self.evaluate(current_in_box)
        rem: dict[str, int] = ev["remaining"]  # type: ignore[assignment]
        return sorted(rem.keys())

    def next_needed_label(self, current_in_box: dict[str, int] | None = None) -> str | None:
        """まだ不足しているカテゴリが 1 種類だけ残っている場合、そのキーを返す。"""
        ev = self.evaluate(current_in_box)
        rem: dict[str, int] = ev["remaining"]  # type: ignore[assignment]
        if len(rem) == 1 and int(ev["remaining_any"]) == 0:
            return next(iter(rem.keys()))
        return None

    def format_progress_text(self, current_in_box: dict[str, int] | None = None) -> str:
        """VLM プロンプトへ埋め込む色・種別別進捗サマリ文字列を生成する。"""
        ev = self.evaluate(current_in_box)
        placed: dict[str, int] = ev["placed"]  # type: ignore[assignment]
        unexpected: dict[str, int] = ev["unexpected"]  # type: ignore[assignment]
        if not self.has_structured_goal:
            if not placed:
                return ""
            summary = ", ".join(f"{k}={v}" for k, v in sorted(placed.items()))
            return f"Placed in box so far (by color/type): {summary}."

        parts: list[str] = []
        for k, req in sorted(self.target_counts.items()):
            got = placed.get(k, 0)
            if got >= req:
                parts.append(f"{k}={got}/{req} (DONE)")
            else:
                parts.append(f"{k}={got}/{req} (need {req - got} more)")
        if self.any_count:
            rem_any = int(ev["remaining_any"])
            done_any = self.any_count - rem_any
            parts.append(f"any={done_any}/{self.any_count}" + (" (DONE)" if rem_any == 0 else f" (need {rem_any} more)"))
        text = "Goal progress (tracked independently by color/type): " + ", ".join(parts)
        if unexpected:
            u_str = ", ".join(f"{k}={v}" for k, v in sorted(unexpected.items()))
            text += f" | WARNING unexpected/wrong items already in box (do NOT count toward quota): {u_str}"
        return text
