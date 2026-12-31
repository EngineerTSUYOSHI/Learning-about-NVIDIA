"""知覚ドメイン: ユーザー自然文指示のパース・色/部品ラベル正規化（純粋 Python・通信非依存）。"""

from __future__ import annotations

import json
import os
import re
import unicodedata

# 箱Lv5（3色マルチ箱）の色名エイリアスと日本語表記（--mock_vlm 等のフォールバック用）
TARGET_BOX_ALIASES: dict[str, str] = {
    "red": "red",
    "赤": "red",
    "赤い": "red",
    "あか": "red",
    "あかい": "red",
    "アカ": "red",
    "blue": "blue",
    "青": "blue",
    "青い": "blue",
    "あお": "blue",
    "あおい": "blue",
    "アオ": "blue",
    "yellow": "yellow",
    "黄": "yellow",
    "黄色": "yellow",
    "黄色い": "yellow",
    "きいろ": "yellow",
    "きいろい": "yellow",
    "キイロ": "yellow",
}

BOX_COLOR_LABELS_JA: dict[str, tuple[str, str]] = {
    "red": ("赤い箱", "赤いボール"),
    "blue": ("青い箱", "青いボール"),
    "yellow": ("黄色い箱", "黄色いボール"),
}

_LABEL_ALIAS_MAP: dict[str, tuple[str, ...]] = {
    "red": ("red", "赤", "赤い", "あか", "アカ"),
    "blue": ("blue", "青", "青い", "あお", "アオ"),
    "yellow": ("yellow", "黄", "黄色", "黄色い", "きいろ", "キイロ"),
    "green": ("green", "緑", "みどり", "ミドリ"),
    "orange": ("orange", "オレンジ", "橙"),
    "purple": ("purple", "紫", "むらさき"),
    "cyan": ("cyan", "水色", "シアン"),
    "white": ("white", "白", "しろ"),
    "black": ("black", "黒", "くろ"),
    "silver": ("silver", "銀", "シルバー", "gray", "grey", "灰色", "グレー"),
    "bolt": ("bolt", "ボルト", "screw", "ねじ", "ネジ"),
    "nut": ("nut", "ナット"),
    "peg": ("peg", "ペグ", "pin", "ピン", "棒"),
    "screw": ("screw", "ねじ", "ネジ", "bolt", "ボルト"),
    "ball": ("ball", "ボール", "球"),
    "cube": ("cube", "立方体", "四角", "ブロック", "箱型"),
    "cylinder": ("cylinder", "円柱", "筒"),
    "cone": ("cone", "円錐"),
    "triangular_pyramid": ("triangular_pyramid", "三角錐", "三角"),
}

GOAL_COLOR_KEYS: tuple[str, ...] = ("red", "blue", "yellow", "green", "orange", "purple", "cyan", "white", "black", "silver")
GOAL_PART_KEYS: tuple[str, ...] = ("bolt", "nut", "peg", "screw", "cube", "cylinder", "cone", "triangular_pyramid")
KNOWN_CATEGORY_KEYS: tuple[str, ...] = GOAL_COLOR_KEYS + GOAL_PART_KEYS

_KANJI_NUM = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
_KANA_NUM = {"ひと": 1, "ふた": 2, "みっ": 3, "よっ": 4, "いつ": 5}
_COUNT_RE = re.compile(
    r"(?:(?P<d>\d+)|(?P<k>[一二三四五六七八九十]))\s*(?:個|つ|コ|こ|球|本|枚|pcs?\b)"
    r"|(?P<kana>ひと|ふた|みっ|よっ|いつ)つ"
)


def resolve_target_box_color(raw: str | None = None) -> str:
    """環境変数 ``SO101_TARGET_BOX`` または指定文字列（単語・自然文）から対象箱の色キー（'red'/'blue'/'yellow'）を返す。"""
    value = (raw if raw is not None else os.environ.get("SO101_TARGET_BOX", "blue")).strip().lower()
    if value in ("", "auto"):
        return "blue"
    if value in TARGET_BOX_ALIASES:
        return TARGET_BOX_ALIASES[value]
    for keyword, color_key in (
        ("yellow", "yellow"),
        ("黄色", "yellow"),
        ("きいろ", "yellow"),
        ("キイロ", "yellow"),
        ("黄", "yellow"),
        ("red", "red"),
        ("あか", "red"),
        ("アカ", "red"),
        ("赤", "red"),
        ("blue", "blue"),
        ("あお", "blue"),
        ("アオ", "blue"),
        ("青", "blue"),
    ):
        if keyword in value:
            return color_key
    raise ValueError(
        f"Unknown SO101_TARGET_BOX={value!r}. Choose from ('red', 'blue', 'yellow', '赤', '青', '黄')."
    )


def normalize_object_label(raw: str | None, available_categories: list[str] | tuple[str, ...] | None = ()) -> str | None:
    """VLM やユーザー応答の色・種別表現をシーンの正規カテゴリキーへ正規化する。"""
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if not s or s in ("null", "none", "any", "anything", "どれでも", "何でも", "なんでも"):
        return None
    avail_low = {c.lower(): c for c in (available_categories or ())}
    if s in avail_low:
        return avail_low[s]
    for cat_low, orig_cat in avail_low.items():
        aliases = _LABEL_ALIAS_MAP.get(cat_low, (cat_low,))
        if any(a in s for a in aliases):
            return orig_cat
    for canonical, aliases in _LABEL_ALIAS_MAP.items():
        if any(a in s for a in aliases):
            return canonical
    return s


def _count_from_match(m: re.Match) -> int:
    if m.group("d"):
        return int(m.group("d"))
    if m.group("k"):
        return _KANJI_NUM[m.group("k")]
    return _KANA_NUM[m.group("kana")]


def parse_goal_counts(
    instruction: str,
    *,
    available_categories: list[str] | tuple[str, ...] = (),
) -> dict[str, int]:
    """ユーザー指示から色・部品種別ごとの目標個数を決定論的に抽出する。

    - 色ボール例: 「赤いボールを2個と青いボールを2個」「赤と青を2個ずつ」→ ``{"red": 2, "blue": 2}``
    - 部品キッティング例: 「ナットを2個、ボルトを1本、ペグを2個入れて」→ ``{"nut": 2, "bolt": 1, "peg": 2}``
    - 「赤以外」「ボルトを除いて」など否定表現を含む場合は誤解釈を避けるため ``{}`` を返す。
    """
    if not instruction:
        return {}
    s = unicodedata.normalize("NFKC", str(instruction))
    low = s.lower()
    if any(neg in low for neg in ("以外", "除", "じゃない", "ではない", "except", "other than", "not ")):
        return {}

    avail_norm = tuple(dict.fromkeys(str(c).strip().lower() for c in available_categories if str(c).strip()))
    if avail_norm:
        keys_to_scan = avail_norm + tuple(k for k in KNOWN_CATEGORY_KEYS if k not in avail_norm)
    else:
        keys_to_scan = KNOWN_CATEGORY_KEYS

    mentions: list[tuple[int, int, int, str]] = []
    for prio, key in enumerate(keys_to_scan):
        aliases = _LABEL_ALIAS_MAP.get(key, (key,))
        for alias in aliases:
            for m in re.finditer(re.escape(alias.lower()), low):
                mentions.append((m.start(), m.end(), prio, key))

    mentions.sort(key=lambda t: (t[0], -(t[1] - t[0]), t[2]))
    filtered: list[tuple[int, int, str]] = []
    for st, en, _prio, key in mentions:
        if filtered and st < filtered[-1][1]:
            continue
        if key in GOAL_COLOR_KEYS and re.match(r"\s*(?:い|色|色の|の|い色の)?\s*(?:箱|ボックス|トレー|トレイ|box|tray)", low[en:]):
            continue
        if avail_norm and key not in avail_norm and key in GOAL_COLOR_KEYS and not any(c in GOAL_COLOR_KEYS for c in avail_norm):
            continue
        filtered.append((st, en, key))

    deduped: list[tuple[int, int, str]] = []
    for item in filtered:
        st, en, key = item
        if deduped:
            prev_st, prev_en, prev_key = deduped[-1]
            between = low[prev_en:st].strip()
            if (
                prev_key in GOAL_COLOR_KEYS
                and key in GOAL_PART_KEYS
                and between in ("", "い", "の", "色の", "い色の")
                and not _COUNT_RE.search(between)
            ):
                if avail_norm and key in avail_norm and prev_key not in avail_norm:
                    deduped[-1] = item
                continue
        deduped.append(item)

    counts: dict[str, int] = {}
    pending: list[str] = []
    for i, (_st, en, key) in enumerate(deduped):
        seg_end = deduped[i + 1][0] if i + 1 < len(deduped) else len(low)
        seg = low[en:seg_end]
        m = _COUNT_RE.search(seg)
        if m and "ずつ" not in seg[m.end() : m.end() + 3]:
            counts[key] = counts.get(key, 0) + _count_from_match(m)
        elif key not in counts and key not in pending:
            pending.append(key)

    zutsu = re.search(
        r"(?:(?P<d>\d+)|(?P<k>[一二三四五六七八九十]))\s*(?:個|つ|コ|こ|本|枚)?\s*ずつ|(?P<kana>ひと|ふた|みっ|よっ|いつ)つ\s*ずつ",
        low,
    )
    if zutsu:
        n = _count_from_match(zutsu)
        for key in pending:
            counts[key] = n
        for _st, _en, key in deduped:
            counts.setdefault(key, n)

    en_key_pat = "|".join(re.escape(k) for k in KNOWN_CATEGORY_KEYS)
    for m in re.finditer(rf"(\d+)\s+({en_key_pat})s?\b", low):
        raw_k = m.group(2)
        canon = normalize_object_label(raw_k, avail_norm or None) or raw_k
        if canon not in counts:
            counts[canon] = int(m.group(1))
    return {k: v for k, v in counts.items() if v > 0}


def parse_color_goal_counts(instruction: str) -> dict[str, int]:
    """後方互換ラッパー: 指示文から色ごとの目標個数を抽出する。"""
    return parse_goal_counts(instruction, available_categories=GOAL_COLOR_KEYS)


def _parse_bool(value: object, *, default: bool = False) -> bool:
    """JSON 由来の真偽値を厳密に bool 化する（文字列 ``'false'`` を ``True`` と誤解釈しない）。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off", "", "null", "none"):
            return False
        return default
    return default


def _normalize_goal_counts(
    raw: object,
    *,
    available_categories: list[str] | tuple[str, ...] = (),
) -> dict[str, int]:
    """VLM が返した ``goal_counts``（dict または JSON 文字列）を ``{正規色/種別: 正の整数}`` へ正規化する。"""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, int] = {}
    for k, v in raw.items():
        key = normalize_object_label(str(k), available_categories or None)
        if key is None or isinstance(v, bool):
            continue
        try:
            n = int(v)
        except (TypeError, ValueError):
            continue
        if n > 0:
            out[key] = out.get(key, 0) + n
    return out
