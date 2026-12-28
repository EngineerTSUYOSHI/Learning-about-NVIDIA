"""知覚ドメイン: ローカルVLM（Ollama）への問い合わせ・プロンプト・応答パース。"""

from __future__ import annotations

import base64
import io
import json
import math
import os
from pathlib import Path
import re
import unicodedata
import urllib.request

import torch

from isaaclab_tutorial.tasks.place_vial.mdp.task import BOX_HEIGHT, BOX_SIZE

from .camera_geometry import crop_and_annotate_box_image, crop_box_image

# 俯瞰カメラ画像上の向きに合わせた4スロットのオフセット [m]
# 画像の上 = +X（ロボット前方）、画像の下 = -X（手前）、画像の左 = +Y（左）、画像の右 = -Y（右）
SLOT_OFFSETS: dict[str, tuple[float, float]] = {
    "top_left": (0.027, 0.027),
    "top_right": (0.027, -0.027),
    "bottom_left": (-0.027, 0.027),
    "bottom_right": (-0.027, -0.027),
}

# 箱形状ごとのスロット名 -> ローカルXYオフセット [m]
SLOT_OFFSETS_BY_SHAPE: dict[str, dict[str, tuple[float, float]]] = {
    "square": SLOT_OFFSETS,
    "circle": {
        "top_left": (0.029, 0.029),
        "top_right": (0.029, -0.029),
        "bottom_left": (-0.029, 0.029),
        "bottom_right": (-0.029, -0.029),
    },
    # 長方形（前後X=24cm）: 画像の上(+X)から順に 1, 2, 3, 4
    "rectangle": {
        "1": (0.084, 0.0),
        "2": (0.028, 0.0),
        "3": (-0.028, 0.0),
        "4": (-0.084, 0.0),
    },
}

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


def resolve_target_box_color(raw: str | None = None) -> str:
    """環境変数 ``SO101_TARGET_BOX`` または指定文字列（単語・自然文）から対象箱の色キー（'red'/'blue'/'yellow'）を返す。"""
    value = (raw if raw is not None else os.environ.get("SO101_TARGET_BOX", "blue")).strip().lower()
    if value in ("", "auto"):
        return "blue"
    if value in TARGET_BOX_ALIASES:
        return TARGET_BOX_ALIASES[value]
    # 自然文（「赤い箱に入れて」「あお」「きいろにお願い」「put it in the blue box」等）からの色キーワード抽出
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


def _tensor_to_png_b64(rgb_tensor: torch.Tensor, save_path: str | None = None) -> tuple[str, int, int]:
    from PIL import Image

    img_np = rgb_tensor[0, ..., :3].detach().cpu().numpy()
    if img_np.dtype != "uint8":
        img_np = (img_np.clip(0.0, 1.0) * 255).astype("uint8")
    pil_img = Image.fromarray(img_np)
    w, h = pil_img.size
    if save_path:
        try:
            pil_img.save(save_path)
        except OSError:
            pass
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8"), w, h


DEFAULT_OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_OPENAI_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
_REPO_ROOT = Path(__file__).resolve().parents[3]


def load_dotenv_if_present(env_path: str | Path | None = None) -> Path | None:
    """カレントディレクトリまたはリポジトリルートの ``.env`` から未設定の環境変数を読み込む（外部依存なし）。"""
    candidates = [Path(env_path)] if env_path is not None else [Path.cwd() / ".env", _REPO_ROOT / ".env"]
    target: Path | None = None
    for cand in candidates:
        if cand.is_file():
            target = cand
            break
    if target is None:
        return None
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            os.environ.setdefault(key, val)
    return target


def resolve_vlm_provider(
    vlm_provider: str | None = None,
    vlm_url: str = DEFAULT_OLLAMA_URL,
    vlm_model: str = "gemma4:12b",
) -> str:
    """使用する VLM プロバイダ（``'ollama'`` / ``'gemini'`` / ``'openai'``）を解決する。"""
    raw = (vlm_provider if vlm_provider is not None else os.environ.get("SO101_VLM_PROVIDER", "")).strip().lower()
    if raw in ("ollama", "gemini", "openai"):
        return raw
    if raw not in ("", "auto"):
        raise ValueError(f"Unknown vlm_provider={raw!r}. Choose from ('auto', 'ollama', 'gemini', 'openai').")

    url_low = (vlm_url or "").strip().lower()
    model_low = (vlm_model or "").strip().lower()
    if "generativelanguage.googleapis.com" in url_low or model_low.startswith("gemini"):
        return "gemini"
    if (
        "api.openai.com" in url_low
        or url_low.endswith("/chat/completions")
        or model_low.startswith(("gpt-", "o1", "o3", "o4", "astra"))
    ):
        return "openai"
    return "ollama"


DEFAULT_OLLAMA_NUM_CTX: int = 24576


def _resolve_ollama_num_ctx() -> int:
    """Ollama のコンテキスト長 ``num_ctx`` を返す（既定 24576 = 24k、環境変数 ``SO101_OLLAMA_NUM_CTX`` で上書き可）。"""
    raw = os.environ.get("SO101_OLLAMA_NUM_CTX", "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return DEFAULT_OLLAMA_NUM_CTX


def post_vlm_messages(
    messages: list[dict[str, object]],
    *,
    vlm_url: str = DEFAULT_OLLAMA_URL,
    vlm_model: str = "gemma4:12b",
    vlm_provider: str | None = None,
    timeout: int = 120,
) -> str:
    """マルチターン会話履歴 ``messages`` を Ollama / Gemini API / OpenAI 互換 API へ送信し応答テキストを返す。

    各メッセージは ``{"role": "system" | "user" | "assistant", "text": str, "images": list[str] (任意)}`` 形式。
    """
    import urllib.error

    load_dotenv_if_present()
    provider = resolve_vlm_provider(vlm_provider=vlm_provider, vlm_url=vlm_url, vlm_model=vlm_model)

    if provider == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Gemini API を使用するには環境変数 GEMINI_API_KEY（または GOOGLE_API_KEY）を設定してください。"
            )
        if not vlm_url or vlm_url == DEFAULT_OLLAMA_URL:
            endpoint = f"{DEFAULT_GEMINI_BASE_URL}/{vlm_model}:generateContent"
        else:
            endpoint = vlm_url
        system_texts: list[str] = []
        contents: list[dict[str, object]] = []
        for msg in messages:
            raw_role = str(msg.get("role", "user")).strip().lower()
            text = str(msg.get("text", ""))
            if raw_role == "system":
                if text:
                    system_texts.append(text)
                continue
            role = "model" if raw_role == "assistant" else "user"
            parts: list[dict[str, object]] = []
            if text:
                parts.append({"text": text})
            for b64 in msg.get("images") or []:
                if b64:
                    parts.append({"inline_data": {"mime_type": "image/png", "data": str(b64)}})
            if parts:
                contents.append({"role": role, "parts": parts})
        raw_budget = os.environ.get("SO101_GEMINI_THINKING_BUDGET", "512").strip()
        gen_cfg: dict[str, object] = {"temperature": 0.0}
        if raw_budget and raw_budget.lower() != "none":
            gen_cfg["thinkingConfig"] = {"thinkingBudget": int(raw_budget)}
        payload: dict[str, object] = {"contents": contents, "generationConfig": gen_cfg}
        if system_texts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_texts)}]}
        headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
        try:
            req = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                res_json = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            if err.code == 400 and "thinkingConfig" in gen_cfg:
                gen_cfg.pop("thinkingConfig", None)
                req = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    res_json = json.loads(resp.read().decode("utf-8"))
            else:
                raise
        candidates = res_json.get("candidates") or []
        if not candidates:
            raise ValueError(f"Gemini API の応答に candidates が含まれていません: {res_json}")
        res_parts = candidates[0].get("content", {}).get("parts") or []
        texts = [
            str(p.get("text", ""))
            for p in res_parts
            if isinstance(p, dict) and p.get("text") and not p.get("thought", False)
        ]
        if not texts:
            texts = [str(p.get("text", "")) for p in res_parts if isinstance(p, dict) and p.get("text")]
        return "\n".join(texts).strip()

    if provider == "openai":
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not vlm_url or vlm_url == DEFAULT_OLLAMA_URL:
            endpoint = DEFAULT_OPENAI_URL
        else:
            endpoint = vlm_url
        if "api.openai.com" in endpoint.lower() and not api_key:
            raise RuntimeError("OpenAI API を使用するには環境変数 OPENAI_API_KEY を設定してください。")
        oa_msgs: list[dict[str, object]] = []
        for msg in messages:
            raw_role = str(msg.get("role", "user")).strip().lower()
            role = raw_role if raw_role in ("system", "assistant", "user") else "user"
            text = str(msg.get("text", ""))
            imgs = [str(b) for b in (msg.get("images") or []) if b]
            if imgs and role == "user":
                content_blocks: list[dict[str, object]] = [{"type": "text", "text": text}]
                for b64 in imgs:
                    content_blocks.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
                oa_msgs.append({"role": role, "content": content_blocks})
            else:
                oa_msgs.append({"role": role, "content": text})
        payload: dict[str, object] = {"model": vlm_model, "messages": oa_msgs}
        # OpenAI 推論系（gpt-6 / astra / o1 / o3 / o4 等）は temperature=0.0 非対応のため省略
        m_low = (vlm_model or "").strip().lower()
        if not any(tok in m_low for tok in ("astra", "gpt-6", "gpt-5", "o1", "o3", "o4")):
            payload["temperature"] = 0.0
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            req = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                res_json = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            if err.code == 400 and "temperature" in payload:
                payload.pop("temperature", None)
                req = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    res_json = json.loads(resp.read().decode("utf-8"))
            else:
                detail = err.read().decode("utf-8", errors="ignore")
                raise RuntimeError(f"OpenAI 互換 API HTTP {err.code}: {detail}") from err
        choices = res_json.get("choices") or []
        if not choices:
            raise ValueError(f"OpenAI 互換 API の応答に choices が含まれていません: {res_json}")
        msg_content = choices[0].get("message", {}).get("content", "")
        if isinstance(msg_content, list):
            return "\n".join(str(b.get("text", "")) for b in msg_content if isinstance(b, dict)).strip()
        return str(msg_content).strip()

    # デフォルト: Ollama (/api/chat)
    ol_msgs: list[dict[str, object]] = []
    for msg in messages:
        raw_role = str(msg.get("role", "user")).strip().lower()
        role = raw_role if raw_role in ("system", "assistant", "user") else "user"
        item: dict[str, object] = {"role": role, "content": str(msg.get("text", ""))}
        imgs = [str(b) for b in (msg.get("images") or []) if b]
        if imgs and role == "user":
            item["images"] = imgs
        ol_msgs.append(item)
    payload = {
        "model": vlm_model,
        "messages": ol_msgs,
        "stream": False,
        "think": False,
        "options": {"temperature": 0.0, "num_ctx": _resolve_ollama_num_ctx()},
    }
    req = urllib.request.Request(
        vlm_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        res_json = json.loads(resp.read().decode("utf-8"))
    return str(res_json.get("message", {}).get("content", "")).strip()


def _parse_tool_args(raw_args: object) -> dict[str, object]:
    if isinstance(raw_args, dict):
        return dict(raw_args)
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return {}
    return {}


def post_vlm_tool_turn(
    messages: list[dict[str, object]],
    *,
    tools: list[dict[str, object]],
    vlm_url: str = DEFAULT_OLLAMA_URL,
    vlm_model: str = "gemma4:12b",
    vlm_provider: str | None = None,
    timeout: int = 120,
) -> dict[str, object]:
    """ネイティブ Function Calling（``tools`` / ``functionDeclarations``）で 1 ターン送信する。

    Ollama / Gemini / OpenAI 互換 API すべてに対応し、モデルがネイティブ ``tools`` 非対応（HTTP 400 等）
    の場合は自動で通常の ``post_vlm_messages`` へフォールバックする。

    Returns:
        ``{"text": str, "tool_calls": [{"name": str, "args": dict}, ...]}``
    """
    import urllib.error

    load_dotenv_if_present()
    provider = resolve_vlm_provider(vlm_provider=vlm_provider, vlm_url=vlm_url, vlm_model=vlm_model)

    if provider == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Gemini API を使用するには環境変数 GEMINI_API_KEY（または GOOGLE_API_KEY）を設定してください。"
            )
        endpoint = f"{DEFAULT_GEMINI_BASE_URL}/{vlm_model}:generateContent" if (not vlm_url or vlm_url == DEFAULT_OLLAMA_URL) else vlm_url
        system_texts: list[str] = []
        contents: list[dict[str, object]] = []
        for msg in messages:
            raw_role = str(msg.get("role", "user")).strip().lower()
            text = str(msg.get("text", ""))
            if raw_role == "system":
                if text:
                    system_texts.append(text)
                continue
            role = "model" if raw_role == "assistant" else "user"
            parts: list[dict[str, object]] = []
            if text:
                parts.append({"text": text})
            for b64 in msg.get("images") or []:
                if b64:
                    parts.append({"inline_data": {"mime_type": "image/png", "data": str(b64)}})
            if parts:
                contents.append({"role": role, "parts": parts})
        raw_budget = os.environ.get("SO101_GEMINI_THINKING_BUDGET", "512").strip()
        gen_cfg: dict[str, object] = {"temperature": 0.0}
        if raw_budget and raw_budget.lower() != "none":
            gen_cfg["thinkingConfig"] = {"thinkingBudget": int(raw_budget)}
        func_decls = [
            {
                "name": str(t["name"]),
                "description": str(t.get("description", "")),
                "parameters": t.get("parameters", {"type": "object", "properties": {}}),
            }
            for t in tools
        ]
        payload: dict[str, object] = {
            "contents": contents,
            "generationConfig": gen_cfg,
            "tools": [{"functionDeclarations": func_decls}],
        }
        if system_texts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_texts)}]}
        headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
        try:
            req = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                res_json = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            if err.code == 400:
                fallback = post_vlm_messages(
                    messages, vlm_url=vlm_url, vlm_model=vlm_model, vlm_provider=vlm_provider, timeout=timeout
                )
                return {"text": fallback, "tool_calls": []}
            raise
        candidates = res_json.get("candidates") or []
        if not candidates:
            raise ValueError(f"Gemini API の応答に candidates が含まれていません: {res_json}")
        res_parts = candidates[0].get("content", {}).get("parts") or []
        texts: list[str] = []
        tool_calls: list[dict[str, object]] = []
        for p in res_parts:
            if not isinstance(p, dict):
                continue
            if p.get("functionCall"):
                fc = p["functionCall"]
                tool_calls.append({"name": str(fc.get("name", "")), "args": _parse_tool_args(fc.get("args"))})
            elif p.get("text") and not p.get("thought", False):
                texts.append(str(p["text"]))
        return {"text": "\n".join(texts).strip(), "tool_calls": tool_calls}

    oa_tools = [
        {
            "type": "function",
            "function": {
                "name": str(t["name"]),
                "description": str(t.get("description", "")),
                "parameters": t.get("parameters", {"type": "object", "properties": {}}),
            },
        }
        for t in tools
    ]

    if provider == "openai":
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        endpoint = DEFAULT_OPENAI_URL if (not vlm_url or vlm_url == DEFAULT_OLLAMA_URL) else vlm_url
        if "api.openai.com" in endpoint.lower() and not api_key:
            raise RuntimeError("OpenAI API を使用するには環境変数 OPENAI_API_KEY を設定してください。")
        oa_msgs: list[dict[str, object]] = []
        for msg in messages:
            raw_role = str(msg.get("role", "user")).strip().lower()
            role = raw_role if raw_role in ("system", "assistant", "user") else "user"
            text = str(msg.get("text", ""))
            imgs = [str(b) for b in (msg.get("images") or []) if b]
            if imgs and role == "user":
                content_blocks: list[dict[str, object]] = [{"type": "text", "text": text}]
                for b64 in imgs:
                    content_blocks.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
                oa_msgs.append({"role": role, "content": content_blocks})
            else:
                oa_msgs.append({"role": role, "content": text})
        payload = {"model": vlm_model, "messages": oa_msgs, "tools": oa_tools}
        m_low = (vlm_model or "").strip().lower()
        if not any(tok in m_low for tok in ("astra", "gpt-6", "gpt-5", "o1", "o3", "o4")):
            payload["temperature"] = 0.0
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            req = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                res_json = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            if err.code == 400:
                fallback = post_vlm_messages(
                    messages, vlm_url=vlm_url, vlm_model=vlm_model, vlm_provider=vlm_provider, timeout=timeout
                )
                return {"text": fallback, "tool_calls": []}
            detail = err.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"OpenAI 互換 API HTTP {err.code}: {detail}") from err
        choices = res_json.get("choices") or []
        if not choices:
            raise ValueError(f"OpenAI 互換 API の応答に choices が含まれていません: {res_json}")
        message = choices[0].get("message") or {}
        raw_content = message.get("content") or ""
        if isinstance(raw_content, list):
            text_out = "\n".join(str(b.get("text", "")) for b in raw_content if isinstance(b, dict)).strip()
        else:
            text_out = str(raw_content).strip()
        tool_calls = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function") or {}
            tool_calls.append({"name": str(fn.get("name", "")), "args": _parse_tool_args(fn.get("arguments"))})
        return {"text": text_out, "tool_calls": tool_calls}

    # デフォルト: Ollama (/api/chat)
    ol_msgs: list[dict[str, object]] = []
    for msg in messages:
        raw_role = str(msg.get("role", "user")).strip().lower()
        role = raw_role if raw_role in ("system", "assistant", "user") else "user"
        item: dict[str, object] = {"role": role, "content": str(msg.get("text", ""))}
        imgs = [str(b) for b in (msg.get("images") or []) if b]
        if imgs and role == "user":
            item["images"] = imgs
        ol_msgs.append(item)
    payload = {
        "model": vlm_model,
        "messages": ol_msgs,
        "tools": oa_tools,
        "stream": False,
        "think": False,
        "options": {"temperature": 0.0, "num_ctx": _resolve_ollama_num_ctx()},
    }
    try:
        req = urllib.request.Request(
            vlm_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            res_json = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        if err.code == 400:
            fallback = post_vlm_messages(
                messages, vlm_url=vlm_url, vlm_model=vlm_model, vlm_provider=vlm_provider, timeout=timeout
            )
            return {"text": fallback, "tool_calls": []}
        raise
    msg_obj = res_json.get("message") or {}
    text_out = str(msg_obj.get("content", "")).strip()
    tool_calls = []
    for tc in msg_obj.get("tool_calls") or []:
        fn = tc.get("function") or {}
        tool_calls.append({"name": str(fn.get("name", "")), "args": _parse_tool_args(fn.get("arguments"))})
    return {"text": text_out, "tool_calls": tool_calls}


def post_vlm_chat(
    prompt: str,
    img_b64: str | list[str] | None = None,
    *,
    vlm_url: str = DEFAULT_OLLAMA_URL,
    vlm_model: str = "gemma4:12b",
    vlm_provider: str | None = None,
    timeout: int = 120,
) -> str:
    """単発ターンの画像付きプロンプトを送信し応答テキストを返す（内部で ``post_vlm_messages`` を呼び出す）。"""
    images: list[str] = []
    if isinstance(img_b64, str) and img_b64:
        images = [img_b64]
    elif isinstance(img_b64, list):
        images = [b for b in img_b64 if b]
    return post_vlm_messages(
        [{"role": "user", "text": prompt, "images": images}],
        vlm_url=vlm_url,
        vlm_model=vlm_model,
        vlm_provider=vlm_provider,
        timeout=timeout,
    )


def _post_ollama_chat(vlm_url: str, vlm_model: str, prompt: str, img_b64: str, timeout: int = 90) -> str:
    """後方互換ラッパー（内部で ``post_vlm_chat`` を呼び出し、Ollama / Gemini / OpenAI 互換すべてに対応）。"""
    return post_vlm_chat(prompt, img_b64, vlm_url=vlm_url, vlm_model=vlm_model, timeout=timeout)


def ask_local_vlm_target_box(
    rgb_tensor: torch.Tensor,
    instruction: str,
    vlm_url: str = "http://localhost:11434/api/chat",
    vlm_model: str = "gemma4:12b",
) -> tuple[str | None, str]:
    """俯瞰カメラ画像とユーザーの自然文指示をローカルVLMへ送り、投入先の箱色（'red'/'blue'/'yellow'）または None を返す。

    存在しない色や意味不明・曖昧な指示の場合は ``(None, reason)`` を返し、呼び出し側で再指示を促せるようにする。
    """
    img_b64, _, _ = _tensor_to_png_b64(rgb_tensor)
    prompt = (
        "画像はロボットの作業机を真上から撮影したものです。\n"
        "机の上には、左に赤い箱（red）、中央に青い箱（blue）、右に黄色い箱（yellow）の3つの箱だけが置かれています。\n"
        f"ユーザーからの指示: 「{instruction}」\n\n"
        "ルール:\n"
        "- ユーザーの指示（ひらがな・色名・位置表現「左/真ん中/右」・連想表現などを含む）が、"
        "画像上の3つの箱（red / blue / yellow）のいずれか1つに明確に対応する場合は、その色を target_box に選んでください。\n"
        "- 画像に存在しない色（緑・黒・白・紫・ピンクなど）、箱への投入指示になっていない無関係な文字列、"
        "または3つのうちどれか1つに特定できない曖昧な指示の場合は、必ず target_box を \"none\" にしてください。\n"
        "- reason には判断理由を簡潔な日本語で書いてください（\"none\" の場合は再指示を促す文にしてください）。\n"
        "JSONのみで答えてください:\n"
        '{"target_box": "red" | "blue" | "yellow" | "none", "reason": "日本語の理由"}'
    )
    content = _post_ollama_chat(vlm_url, vlm_model, prompt, img_b64, timeout=90)
    print(f"[VLM箱選択応答] {content}")

    target_box: str | None = None
    reason = ""
    json_match = re.search(r"\{.*\}", content, re.DOTALL)
    if json_match:
        try:
            parsed = json.loads(json_match.group(0))
            raw_box = str(parsed.get("target_box", "")).strip().lower()
            reason = str(parsed.get("reason", "")).strip()
            if raw_box in ("red", "blue", "yellow"):
                target_box = raw_box
            elif raw_box in ("none", "null", ""):
                target_box = None
        except json.JSONDecodeError:
            pass

    if target_box is None and not reason:
        box_match = re.search(r'"target_box"\s*:\s*"(red|blue|yellow|none)"', content, re.IGNORECASE)
        if box_match:
            val = box_match.group(1).lower()
            target_box = None if val == "none" else val
        reason_match = re.search(r'"reason"\s*:\s*"([^"]*)"', content)
        if reason_match:
            reason = reason_match.group(1).strip()

    if target_box is None and not reason:
        reason = "指示に該当する箱を特定できませんでした。赤・青・黄のいずれか、または左・真ん中・右で再度指示してください。"
    return target_box, reason


def ask_local_vlm_ball_position(
    rgb_tensor: torch.Tensor,
    ball_z: float = 0.060,
    box_local_xy: tuple[float, float] = (0.33, -0.10),
    cam_pos: tuple[float, float, float] = (0.28, 0.0, 0.65),
    focal_length: float = 18.0,
    horizontal_aperture: float = 20.955,
    vlm_url: str = "http://localhost:11434/api/chat",
    vlm_model: str = "qwen2.5vl:7b",
    box_shape: str = "square",
    box_size_x: float = BOX_SIZE,
    box_size_y: float = BOX_SIZE,
    exclude_boxes: list[tuple[str, float, float, float, float]] | None = None,
) -> tuple[float, float]:
    """俯瞰カメラの全体RGB画像をローカルVLMへ送り、箱の外にあるターゲットボールのローカルXY座標 [m] を推定する。"""
    img_b64, w, h = _tensor_to_png_b64(rgb_tensor, save_path="/tmp/vlm_last_full_input.png")

    is_multi_box = exclude_boxes is not None and len(exclude_boxes) > 1
    if is_multi_box:
        prompt = (
            f"画像は机を真上から撮影したものです（解像度: 幅{w}px × 高さ{h}px）。\n"
            "机の上には赤・青・黄色の3つの箱（各箱の中に同じ色のボールが3個ずつ入っています）と、"
            "どの箱にも入っていない箱外の青いボールが1個あります。\n"
            "どの箱の【外】にある単独のボール1個の位置を、画像上のピクセル座標（左上原点: xは0〜"
            f"{w}, yは0〜{h}）のバウンディングボックス [x1, y1, x2, y2] で検出し、JSONのみで答えてください:\n"
            '{"bbox_2d": [x1, y1, x2, y2]}'
        )
    else:
        prompt = (
            f"画像は机を真上から撮影したものです（解像度: 幅{w}px × 高さ{h}px）。\n"
            "机の上には緑色の箱（中に青いボールが3個入っています）と、箱の外に単独で置かれた青いボールが1個あります。\n"
            "緑色の箱の【外】にある青いボール1個の位置を、画像上のピクセル座標（左上原点: xは0〜"
            f"{w}, yは0〜{h}）のバウンディングボックス [x1, y1, x2, y2] で検出し、JSONのみで答えてください:\n"
            '{"bbox_2d": [x1, y1, x2, y2]}'
        )
    content = _post_ollama_chat(vlm_url, vlm_model, prompt, img_b64, timeout=90)
    print(f"[VLMボール検出応答] {content}")

    # bbox_2d / bbox の4数値 [x1, y1, x2, y2] を最優先で抽出
    u: float | None = None
    v: float | None = None
    bbox_match = re.search(
        r'"(?:bbox_2d|bbox)"\s*:\s*\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]',
        content,
    )
    if bbox_match:
        x1, y1, x2, y2 = (float(bbox_match.group(i)) for i in range(1, 5))
        if max(x1, x2) > w or max(y1, y2) > h:
            x1, x2 = x1 * w / 1000.0, x2 * w / 1000.0
            y1, y2 = y1 * h / 1000.0, y2 * h / 1000.0
        u = 0.5 * (x1 + x2)
        v = 0.5 * (y1 + y2)
    else:
        raw_bbox = re.search(
            r"\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]", content
        )
        if raw_bbox:
            x1, y1, x2, y2 = (float(raw_bbox.group(i)) for i in range(1, 5))
            if max(x1, x2) > w or max(y1, y2) > h:
                x1, x2 = x1 * w / 1000.0, x2 * w / 1000.0
                y1, y2 = y1 * h / 1000.0, y2 * h / 1000.0
            u, v = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        else:
            pt_match = re.search(r"\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]", content)
            if pt_match:
                u, v = float(pt_match.group(1)), float(pt_match.group(2))
                if u > w or v > h:
                    u, v = u * w / 1000.0, v * h / 1000.0

    if u is None or v is None:
        raise ValueError(f"VLMの応答からボール座標を抽出できませんでした: {content}")

    # ピンホール逆投影（画像の右=-Y, 画像の上=+X）でボール中心高さ平面上のローカルXY座標 [m] を算出
    depth = max(cam_pos[2] - ball_z, 0.1)
    fov_w_m = depth * (horizontal_aperture / focal_length)
    px_per_m = w / fov_w_m
    ball_y = cam_pos[1] - (u - w * 0.5) / px_per_m
    ball_x = cam_pos[0] - (v - h * 0.5) / px_per_m

    # 箱の内側を誤検出していないか安全チェック（単箱・3色マルチ箱、正方形・長方形・丸型対応）
    boxes_to_check = exclude_boxes or [(box_shape, box_local_xy[0], box_local_xy[1], box_size_x, box_size_y)]
    for b_shape, b_x, b_y, b_sx, b_sy in boxes_to_check:
        dx_box = ball_x - b_x
        dy_box = ball_y - b_y
        if b_shape == "circle":
            inside_box = math.hypot(dx_box, dy_box) < (0.5 * min(b_sx, b_sy) + 0.005)
        else:
            inside_box = abs(dx_box) < (0.5 * b_sx + 0.005) and abs(dy_box) < (0.5 * b_sy + 0.005)
        if inside_box:
            raise ValueError(
                f"VLMが箱内のボールを誤検出しました (推定: x={ball_x:.3f}, y={ball_y:.3f}, 箱中心: ({b_x:.3f}, {b_y:.3f}))"
            )
    return ball_x, ball_y


def parse_empty_slot_response(content: str, box_shape: str = "square") -> str:
    """VLMの応答テキストから空きスロットキー（長方形は '1'〜'4'、正方形・丸型は 'top_left' 等）を抽出する。"""
    if box_shape == "rectangle":
        match = re.search(r'"empty_slot"\s*:\s*"?([1-4])"?', content)
        if match:
            return match.group(1)
        matches = re.findall(r"(?<![0-9])([1-4])(?![0-9])", content)
        if matches:
            return matches[-1]
        raise ValueError(f"VLMの応答から長方形スロット番号(1〜4)を抽出できませんでした: {content}")

    match = re.search(r'"empty_slot"\s*:\s*"(top_left|top_right|bottom_left|bottom_right)"', content)
    if match:
        return match.group(1)
    matches = re.findall(r"\b(top_left|top_right|bottom_left|bottom_right)\b", content)
    if matches:
        return matches[-1]
    short_map = {"TL": "top_left", "TR": "top_right", "BL": "bottom_left", "BR": "bottom_right"}
    short_matches = re.findall(r"\b(TL|TR|BL|BR)\b", content)
    if short_matches:
        return short_map[short_matches[-1]]
    raise ValueError(f"VLMの応答からスロット名を抽出できませんでした: {content}")


def ask_local_vlm_empty_slot(
    rgb_tensor: torch.Tensor,
    box_local_xy: tuple[float, float] = (0.33, -0.10),
    cam_pos: tuple[float, float, float] = (0.28, 0.0, 0.65),
    focal_length: float = 18.0,
    horizontal_aperture: float = 20.955,
    vlm_url: str = "http://localhost:11434/api/chat",
    vlm_model: str = "qwen2.5vl:7b",
    vlm_provider: str | None = None,
    box_shape: str = "square",
    box_size_x: float = BOX_SIZE,
    box_size_y: float = BOX_SIZE,
    box_height: float = BOX_HEIGHT,
    box_color_key: str | None = None,
) -> str:
    """俯瞰カメラのRGB画像から箱を切り抜いてローカルVLMへ送り、空いているスロットキーを判定させる。"""
    pil_img = crop_and_annotate_box_image(
        rgb_tensor,
        box_local_xy=box_local_xy,
        cam_pos=cam_pos,
        focal_length=focal_length,
        horizontal_aperture=horizontal_aperture,
        box_shape=box_shape,
        box_size_x=box_size_x,
        box_size_y=box_size_y,
        box_height=box_height,
    )
    try:
        pil_img.save("/tmp/vlm_last_input.png")
    except OSError:
        pass

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    box_label, ball_label = BOX_COLOR_LABELS_JA.get(box_color_key or "", ("箱", "既存のボール"))
    if box_shape == "rectangle":
        prompt = (
            f"画像は縦長の{box_label}を真上から拡大し、黄色い横線で上から順に 1, 2, 3, 4 の4つの区画に区切ったものです。\n"
            f"現在3つの区画に{ball_label}が入っており、1つの区画だけボールが無く空いています。\n"
            "ボールが入っていない空いている区画の番号を1つだけ選び、JSONのみで答えてください:\n"
            '{"empty_slot": "1" | "2" | "3" | "4"}'
        )
    else:
        shape_desc = f"丸い{box_label}" if box_shape == "circle" else box_label
        prompt = (
            f"画像は{shape_desc}を真上から拡大し、黄色い十字線で4つの区画に区切ったものです。\n"
            "左上=TL(top_left)、右上=TR(top_right)、左下=BL(bottom_left)、右下=BR(bottom_right)です。\n"
            f"現在3つの区画に{ball_label}が入っており、1つの区画だけボールが無く空いています。\n"
            "ボールが入っていない空いている区画を1つだけ選び、JSONのみで答えてください:\n"
            '{"empty_slot": "top_left" | "top_right" | "bottom_left" | "bottom_right"}'
        )
    content = post_vlm_chat(prompt, img_b64, vlm_url=vlm_url, vlm_model=vlm_model, vlm_provider=vlm_provider, timeout=90)
    print(f"[VLM応答] {content}")
    return parse_empty_slot_response(content, box_shape=box_shape)


def parse_empty_slot_recheck_response(
    content: str,
    *,
    box_shape: str = "square",
) -> dict[str, str]:
    """VLM の空きスロット再確認応答をパースし、``slot``（スロットキー / ``none`` / ``uncertain``）・``confidence``・``reason`` を返す。"""
    valid_slots = ("1", "2", "3", "4") if box_shape == "rectangle" else ("top_left", "top_right", "bottom_left", "bottom_right")
    short_map = {"tl": "top_left", "tr": "top_right", "bl": "bottom_left", "br": "bottom_right"}

    data: dict[str, object] | None = None
    m_json = re.search(r"\{.*\}", content, re.DOTALL)
    if m_json:
        try:
            parsed = json.loads(m_json.group(0))
            if isinstance(parsed, dict):
                data = parsed
        except (json.JSONDecodeError, ValueError):
            data = None

    reason = str((data or {}).get("reason") or "").strip()
    raw_conf = str((data or {}).get("confidence") or "high").strip().lower()
    confidence = "low" if raw_conf in ("low", "uncertain", "unsure", "false", "0") else "high"

    raw_slot_obj = (data or {}).get("empty_slot") if data is not None else None
    if raw_slot_obj is not None:
        raw_slot = str(raw_slot_obj).strip().lower()
        if raw_slot in ("none", "full", "no_empty", "なし", "満杯"):
            return {"slot": "none", "confidence": confidence, "reason": reason or "空きスロットなし"}
        if raw_slot in ("uncertain", "unknown", "unsure", "null", "", "不明"):
            return {"slot": "uncertain", "confidence": "low", "reason": reason or "判断不能"}
        if raw_slot in short_map and box_shape != "rectangle":
            return {"slot": short_map[raw_slot], "confidence": confidence, "reason": reason}
        if raw_slot in valid_slots:
            return {"slot": raw_slot, "confidence": confidence, "reason": reason}

    # JSON に収まらないテキスト応答へのフォールバック
    low = content.lower()
    if any(tok in low for tok in ('"none"', "no empty", "all full", "満杯", "空きなし")):
        return {"slot": "none", "confidence": confidence, "reason": reason or "空きスロットなし"}
    if any(tok in low for tok in ('"uncertain"', "cannot tell", "判断不能", "分からない")):
        return {"slot": "uncertain", "confidence": "low", "reason": reason or "判断不能"}
    try:
        slot_key = parse_empty_slot_response(content, box_shape=box_shape)
        return {"slot": slot_key, "confidence": confidence, "reason": reason}
    except ValueError:
        return {"slot": "uncertain", "confidence": "low", "reason": f"応答を解釈できませんでした: {content!r}"}


def ask_vlm_recheck_empty_slot(
    rgb_tensor: torch.Tensor,
    box_local_xy: tuple[float, float] = (0.33, -0.10),
    cam_pos: tuple[float, float, float] = (0.28, 0.0, 0.65),
    focal_length: float = 18.0,
    horizontal_aperture: float = 20.955,
    vlm_url: str = DEFAULT_OLLAMA_URL,
    vlm_model: str = "gemma4:12b",
    vlm_provider: str | None = None,
    box_shape: str = "square",
    box_size_x: float = BOX_SIZE,
    box_size_y: float = BOX_SIZE,
    box_height: float = BOX_HEIGHT,
    box_color_key: str | None = None,
    rgb_occupancy: dict[str, float] | None = None,
) -> dict[str, str]:
    """注釈付き箱拡大画像を VLM へ送り、0〜4 個の任意状態で空きスロットを再確認する。

    Returns:
        ``{"slot": "<slot_key>|none|uncertain", "confidence": "high|low", "reason": "<str>"}``
    """
    pil_img = crop_and_annotate_box_image(
        rgb_tensor,
        box_local_xy=box_local_xy,
        cam_pos=cam_pos,
        focal_length=focal_length,
        horizontal_aperture=horizontal_aperture,
        box_shape=box_shape,
        box_size_x=box_size_x,
        box_size_y=box_size_y,
        box_height=box_height,
    )
    img_b64 = _pil_to_png_b64(pil_img)

    box_label, _ = BOX_COLOR_LABELS_JA.get(box_color_key or "", ("箱", "物体"))
    occ_note = f"\n参考（RGB画像計測の占有率）: {rgb_occupancy}" if rgb_occupancy else ""
    if box_shape == "rectangle":
        prompt = (
            f"画像は縦長の{box_label}を真上から拡大し、黄色い横線で上から順に 1, 2, 3, 4 の4つの区画に区切ったものです。"
            f"{occ_note}\n"
            "現在この箱には0〜4個の物体が入っています。新たに1個置ける【空いている区画】が明確にあれば1つ選んでください。\n"
            "全区画が埋まっているなら \"none\"、影や重なりで判断できないなら \"uncertain\" を返してください。\n"
            "JSONのみで答えてください:\n"
            '{"empty_slot": "1" | "2" | "3" | "4" | "none" | "uncertain", "confidence": "high" | "low", "reason": "<短い日本語>"}'
        )
    else:
        shape_desc = f"丸い{box_label}" if box_shape == "circle" else box_label
        prompt = (
            f"画像は{shape_desc}を真上から拡大し、黄色い十字線で4つの区画に区切ったものです。\n"
            f"左上=TL(top_left)、右上=TR(top_right)、左下=BL(bottom_left)、右下=BR(bottom_right)です。{occ_note}\n"
            "現在この箱には0〜4個の物体が入っています。新たに1個置ける【空いている区画】が明確にあれば1つ選んでください。\n"
            "全区画が埋まっているなら \"none\"、影や重なりで判断できないなら \"uncertain\" を返してください。\n"
            "JSONのみで答えてください:\n"
            '{"empty_slot": "top_left" | "top_right" | "bottom_left" | "bottom_right" | "none" | "uncertain", '
            '"confidence": "high" | "low", "reason": "<短い日本語>"}'
        )
    content = post_vlm_chat(prompt, img_b64, vlm_url=vlm_url, vlm_model=vlm_model, vlm_provider=vlm_provider, timeout=90)
    print(f"[VLM 空きスロット再確認応答] {content}")
    return parse_empty_slot_recheck_response(content, box_shape=box_shape)


def parse_plan_step_response(
    content: str,
    available_box_ids: list[str],
    *,
    cam_pos: tuple[float, float, float],
    focal_length: float,
    horizontal_aperture: float,
    img_w: int = 640,
    img_h: int = 480,
    object_z: float = 0.06,
    exclude_boxes: list[tuple[str, float, float, float, float]] | None = None,
) -> dict[str, object]:
    """VLM クローズドループ計画応答 JSON をパースし、action / target_box / target_xy / reason を返す。"""
    json_match = re.search(r"\{.*\}", content, re.DOTALL)
    if not json_match:
        raise ValueError(f"VLM計画応答からJSONを取得できませんでした: {content!r}")
    data = json.loads(json_match.group(0))
    action = str(data.get("action", "reject")).strip().lower()
    reason = str(data.get("reason", "")).strip() or "理由未記載"
    if action not in ("pick_and_place", "done", "reject", "look_around"):
        action = "reject"

    if action in ("done", "reject", "look_around"):
        return {"action": action, "target_box": None, "target_xy": None, "reason": reason}

    raw_box = data.get("target_box")
    target_box: str | None = None
    if raw_box is not None:
        raw_box_s = str(raw_box).strip().lower()
        for bid in available_box_ids:
            if raw_box_s in (bid.lower(), bid.lower().removeprefix("box_")):
                target_box = bid
                break
    if target_box is None and len(available_box_ids) == 1:
        target_box = available_box_ids[0]
    if target_box is None:
        return {
            "action": "reject",
            "target_box": None,
            "target_xy": None,
            "reason": f"指定された箱（{raw_box!r}）がシーンに存在しません（候補: {available_box_ids}）",
        }

    bbox = data.get("bbox_2d")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"VLM計画応答に有効な bbox_2d が含まれていません: {data!r}")
    ymin, xmin, ymax, xmax = [float(v) for v in bbox]
    u = 0.5 * (xmin + xmax) / 1000.0 * img_w
    v = 0.5 * (ymin + ymax) / 1000.0 * img_h

    dz = cam_pos[2] - object_z
    fx = (focal_length / horizontal_aperture) * img_w
    fy = fx
    dx_cam = (u - 0.5 * img_w) / fx * dz
    dy_cam = (v - 0.5 * img_h) / fy * dz
    obj_x = cam_pos[0] - dy_cam
    obj_y = cam_pos[1] - dx_cam

    if exclude_boxes:
        for b_shape, bx, by, bsx, bsy in exclude_boxes:
            if b_shape == "circle":
                if math.hypot(obj_x - bx, obj_y - by) < 0.5 * min(bsx, bsy) + 0.01:
                    raise ValueError(f"VLMが箱内のオブジェクトを誤検出しました: ({obj_x:.3f}, {obj_y:.3f})")
            else:
                if abs(obj_x - bx) < 0.5 * bsx + 0.01 and abs(obj_y - by) < 0.5 * bsy + 0.01:
                    raise ValueError(f"VLMが箱内のオブジェクトを誤検出しました: ({obj_x:.3f}, {obj_y:.3f})")

    raw_label = data.get("target_label") or data.get("target_color") or data.get("target_part")
    target_label = str(raw_label).strip().lower() if raw_label not in (None, "", "null") else None

    return {
        "action": "pick_and_place",
        "target_box": target_box,
        "target_xy": (obj_x, obj_y),
        "target_label": target_label,
        "reason": reason,
    }


def _encode_rgb_tensor_png_b64(rgb_tensor: torch.Tensor) -> tuple[str, int, int]:
    """RGB テンソル ``(1, H, W, 3)`` を PNG base64 文字列と ``(width, height)`` へ変換する。"""
    import numpy as np
    from PIL import Image

    img_np = rgb_tensor[0].detach().cpu().numpy()
    if img_np.dtype != np.uint8:
        img_np = np.clip(img_np * 255.0, 0, 255).astype(np.uint8)
    img_h, img_w = img_np.shape[:2]

    buf = io.BytesIO()
    Image.fromarray(img_np).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii"), img_w, img_h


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
    # まず候補カテゴリに合致するエイリアスを優先探索
    for cat_low, orig_cat in avail_low.items():
        aliases = _LABEL_ALIAS_MAP.get(cat_low, (cat_low,))
        if any(a in s for a in aliases):
            return orig_cat
    # 候補外の色/種別も正規名に揃える（存在しない色チェックに使えるようにする）
    for canonical, aliases in _LABEL_ALIAS_MAP.items():
        if any(a in s for a in aliases):
            return canonical
    return s


GOAL_COLOR_KEYS: tuple[str, ...] = ("red", "blue", "yellow", "green", "orange", "purple", "cyan", "white", "black", "silver")
GOAL_PART_KEYS: tuple[str, ...] = ("bolt", "nut", "peg", "screw", "cube", "cylinder", "cone", "triangular_pyramid")
KNOWN_CATEGORY_KEYS: tuple[str, ...] = GOAL_COLOR_KEYS + GOAL_PART_KEYS

_KANJI_NUM = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
_KANA_NUM = {"ひと": 1, "ふた": 2, "みっ": 3, "よっ": 4, "いつ": 5}
_COUNT_RE = re.compile(
    r"(?:(?P<d>\d+)|(?P<k>[一二三四五六七八九十]))\s*(?:個|つ|コ|こ|球|本|枚|pcs?\b)"
    r"|(?P<kana>ひと|ふた|みっ|よっ|いつ)つ"
)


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
    # 利用可能カテゴリが明示されている（例: parts_kitting の bolt/nut/peg）場合はそれらを優先探索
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

    # 開始位置昇順 -> 同じ開始位置なら長い一致＆利用可能カテゴリ優先
    mentions.sort(key=lambda t: (t[0], -(t[1] - t[0]), t[2]))
    filtered: list[tuple[int, int, str]] = []
    for st, en, _prio, key in mentions:
        if filtered and st < filtered[-1][1]:
            continue
        # 「赤い箱」「青トレー」「red box」など箱・トレーの修飾語は個数目標に含めない
        if key in GOAL_COLOR_KEYS and re.match(r"\s*(?:い|色|色の|の|い色の)?\s*(?:箱|ボックス|トレー|トレイ|box|tray)", low[en:]):
            continue
        # 部品専用シーン（available_categories に色が含まれない）ではトレー色の言及を除外
        if avail_norm and key not in avail_norm and key in GOAL_COLOR_KEYS and not any(c in GOAL_COLOR_KEYS for c in avail_norm):
            continue
        filtered.append((st, en, key))

    # 「赤いボールを2個」のように色＋形状が連続したときは avail_norm に一致する側（無ければ色側）を残す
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

    # 英語表現 "2 red balls", "2 nuts", "1 bolt", "3 pegs"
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


SOM_TOOL_SCHEMAS: list[dict[str, object]] = [
    {
        "name": "pick_and_place",
        "description": (
            "Pick ONE labeled object outside the boxes from Image 1 by its number label (item_id) "
            "and place it into target box (box_id)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "item_id": {
                    "type": "integer",
                    "description": "Number label [1], [2], [3]... drawn ON the target object in Image 1.",
                },
                "box_id": {
                    "type": "string",
                    "description": "Target box ID (e.g. 'box', 'box_red', 'box_blue').",
                },
                "target_color": {
                    "type": "string",
                    "description": (
                        "Color/type of the object you are picking NOW, matching the user instruction "
                        "(e.g. 'red', 'blue', 'yellow', 'bolt', or 'any')."
                    ),
                },
                "goal_counts": {
                    "type": "object",
                    "description": (
                        "Total number of objects per color/type requested by the WHOLE user instruction "
                        "(e.g. {\"red\": 2, \"blue\": 2}). Omit if no count was specified."
                    ),
                    "additionalProperties": {"type": "integer"},
                },
                "reason": {
                    "type": "string",
                    "description": "Short Japanese explanation of the chosen action.",
                },
            },
            "required": ["item_id", "box_id", "target_color"],
        },
    },
    {
        "name": "finish",
        "description": (
            "End the task. Use status='done' ONLY when all requested colors/types/counts are inside the target box. "
            "Use status='rejected' immediately if the instruction is nonsensical, impossible, or no matching object exists."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["done", "rejected"]},
                "reason": {"type": "string", "description": "Short Japanese reason."},
            },
            "required": ["status", "reason"],
        },
    },
]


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


def _resolve_box_id_from_text(raw_box: object, available_box_ids: list[str]) -> str:
    if raw_box not in (None, "", "null"):
        rb = str(raw_box).strip().lower()
        for bid in available_box_ids:
            if rb in (bid.lower(), bid.lower().removeprefix("box_")):
                return bid
        raise ValueError(f"指定された箱 '{raw_box}' は存在しません（候補: {available_box_ids}）")
    if len(available_box_ids) == 1:
        return available_box_ids[0]
    raise ValueError(f"複数箱があるため box_id の明示が必要です（候補: {available_box_ids}）")


def _normalize_som_action(
    tool_name: str,
    args: dict[str, object],
    *,
    valid_item_ids: list[int],
    available_box_ids: list[str],
    available_categories: list[str] | tuple[str, ...] = (),
    default_thought: str = "",
) -> dict[str, object]:
    name = str(tool_name).strip().lower()
    reason = str(args.get("reason") or default_thought or "").strip()

    if name in ("finish", "terminate", "done", "reject", "rejected"):
        if name in ("reject", "rejected"):
            status = "rejected"
        elif name == "done":
            status = "done"
        else:
            raw_st = str(args.get("status", "done")).strip().lower()
            status = "rejected" if raw_st in ("reject", "rejected") else "done"
        return {
            "action": status,
            "item_id": None,
            "box_id": None,
            "reason": reason or ("実行不可" if status == "rejected" else "完了"),
        }

    if name == "look_around":
        return {
            "action": "look_around",
            "item_id": None,
            "box_id": None,
            "reason": reason or "死角を確認します",
        }

    if name in ("pick_and_place", "pick"):
        raw_id = args.get("item_id")
        if raw_id is None or isinstance(raw_id, bool):
            raise ValueError(f"item_id が指定されていません: {args!r}")
        try:
            item_id = int(raw_id)
        except (TypeError, ValueError) as err:
            raise ValueError(f"item_id が整数ではありません: {raw_id!r}") from err
        if item_id not in valid_item_ids:
            raise ValueError(f"item_id={item_id} は現在の候補一覧 {valid_item_ids} にありません")
        box_id = _resolve_box_id_from_text(args.get("box_id") or args.get("target_box"), available_box_ids)
        raw_color = (
            args.get("target_color")
            or args.get("target_category")
            or args.get("target_type")
            or args.get("target_label")
            or args.get("color")
        )
        target_color = (
            normalize_object_label(str(raw_color), available_categories or None)
            if raw_color not in (None, "")
            else None
        )
        return {
            "action": "pick_and_place",
            "item_id": item_id,
            "box_id": box_id,
            "target_color": target_color,
            "goal_counts": _normalize_goal_counts(args.get("goal_counts"), available_categories=available_categories),
            "reason": reason or f"番号[{item_id}]を{box_id}へ投入",
        }

    raise ValueError(f"未知のアクション／ツール名です: {tool_name!r}")


def parse_som_decision(
    content: str,
    *,
    valid_item_ids: list[int],
    available_box_ids: list[str],
    available_categories: list[str] | tuple[str, ...] = (),
) -> dict[str, object]:
    """Set-of-Mark VLM テキスト応答（JSON）をパースして正規化アクション辞書を返す。"""
    json_match = re.search(r"\{.*\}", content, re.DOTALL)
    if not json_match:
        raise ValueError(f"VLM応答からJSONを取得できませんでした: {content!r}")
    data = json.loads(json_match.group(0))
    if not isinstance(data, dict):
        raise ValueError(f"VLM応答のJSONがオブジェクトではありません: {content!r}")

    if "tool" in data:
        tool_name = str(data.get("tool", ""))
        args = data.get("args") if isinstance(data.get("args"), dict) else {}
        return _normalize_som_action(
            tool_name,
            args,
            valid_item_ids=valid_item_ids,
            available_box_ids=available_box_ids,
            available_categories=available_categories,
            default_thought=str(data.get("reason") or data.get("thought") or ""),
        )
    action = str(data.get("action", "")).strip()
    if not action:
        raise ValueError(f"VLM応答に action / tool が含まれていません: {content!r}")
    return _normalize_som_action(
        action,
        data,
        valid_item_ids=valid_item_ids,
        available_box_ids=available_box_ids,
        available_categories=available_categories,
    )


def _pil_to_png_b64(pil_img) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def ask_vlm_som_step(
    annotated_pil,
    *,
    instruction: str,
    available_boxes: list[tuple[str, str]],
    valid_item_ids: list[int],
    box_crop_pils: list[tuple[str, object]] = (),
    failed_item_ids: list[int] = (),
    turn_logs: list[str] = (),
    turn_feedback: str | None = None,
    conversation: list[dict[str, object]] | None = None,
    vlm_url: str = DEFAULT_OLLAMA_URL,
    vlm_model: str = "gemma4:12b",
    vlm_provider: str | None = None,
    use_native_tools: bool = True,
    max_image_turns: int = 1,
    candidate_descriptions: list[str] | tuple[str, ...] = (),
    goal_progress_text: str | None = None,
    tray_descriptions: list[str] | tuple[str, ...] = (),
    available_categories: list[str] | tuple[str, ...] = (),
) -> dict[str, object]:
    """番号付き俯瞰画像（Set-of-Mark）＋箱拡大画像から 1 ターン 1 回で次の行動を決定する。

    ``candidate_descriptions``（例: ``["[1]=yellow", "[2]=red"]`` や ``["[1]=bolt (in tray_bolt)"]``）には
    カメラ RGB＋固定トレーキャリブから得た各候補のカテゴリを、``goal_progress_text`` にはカテゴリ別の進捗を渡す。
    """
    available_box_ids = [bid for bid, _ in available_boxes]
    box_desc = ", ".join(f"{bid}({lbl})" for bid, lbl in available_boxes)
    tray_line = (
        "Supply trays (fixed equipment calibration): " + ", ".join(tray_descriptions) + ".\n"
        if tray_descriptions
        else ""
    )

    images_b64: list[str] = [_pil_to_png_b64(annotated_pil)]
    img_desc_lines = [
        "Image 1: Top-down overhead view. Each candidate object OUTSIDE the destination boxes has its number label "
        "[1], [2], [3]... drawn directly ON TOP of the object. "
        "Red 'X' marks indicate positions where a recent pick failed."
    ]
    for bid, crop_pil in box_crop_pils:
        images_b64.append(_pil_to_png_b64(crop_pil))
        img_desc_lines.append(
            f"Image {len(images_b64)}: Close-up view of destination box '{bid}' for visual reference."
        )

    system_prompt = (
        "You control a tabletop robot arm via 2 tools: pick_and_place, finish.\n"
        f"Available destination boxes: {box_desc}.\n"
        f"{tray_line}"
        f'User instruction (ALWAYS obey strictly): "{instruction}"\n'
        "Rules:\n"
        "1. If the instruction is nonsensical, impossible, or asks for colors/parts/boxes that do NOT exist, "
        "IMMEDIATELY call finish(status='rejected', reason='<Japanese>'). "
        "Never reject while candidates of the requested color/part are listed.\n"
        "2. The 'Candidates' list gives the verified color or part type (e.g. red/blue/yellow or bolt/nut/peg) of every numbered object. "
        "Choose ONLY a number whose listed color/type matches a STILL-NEEDED item of the instruction.\n"
        "3. Call pick_and_place(item_id=<int>, box_id='<box_id>', target_color='<color or part type>', "
        "goal_counts={<color or part type>: <total count>, ...}, reason='<Japanese>'). "
        "For part-kitting tasks, set target_color to the part type (e.g. 'bolt', 'nut', 'peg') — NOT the tray color. "
        "goal_counts is the TOTAL per color/part requested by the whole instruction (same every turn). "
        "Avoid recently failed numbers unless no other matching candidate exists.\n"
        "4. Trust 'Goal progress' strictly for how many items have been placed so far — the robot's camera verifies "
        "placements automatically. Do NOT assume an empty box already contains an item due to shadows, wall edges, or labels.\n"
        "5. Call finish(status='done', reason='<Japanese>') only when Goal progress shows nothing still needed, "
        "or when no candidate of a still-needed color/part remains.\n"
        "If responding in text instead of native tool call, respond ONLY with JSON: "
        '{"action": "pick_and_place" | "done" | "rejected", "item_id": <int or null>, '
        '"box_id": "<box_id or null>", "target_color": "<color or part type or null>", '
        '"goal_counts": {"<color or part type>": <int>} or null, "reason": "<short Japanese explanation>"}'
    )

    log_block = ("Recent actions:\n" + "\n".join(f"- {ln}" for ln in turn_logs[-6:]) + "\n") if turn_logs else ""
    fb_line = f"Last step feedback: {turn_feedback}\n" if turn_feedback else ""
    failed_line = f"Recently failed candidate IDs (avoid if possible): {failed_item_ids}\n" if failed_item_ids else ""
    cand_line = (
        f"Candidates outside boxes in Image 1 (number=color/part measured from camera): {', '.join(candidate_descriptions)}\n"
        if candidate_descriptions
        else f"Detected candidate item IDs outside boxes in Image 1: {valid_item_ids}\n"
    )
    progress_line = f"Goal progress: {goal_progress_text}\n" if goal_progress_text else ""
    user_prompt = (
        f'User instruction: "{instruction}"\n'
        f"{cand_line}"
        f"{progress_line}"
        f"{failed_line}"
        f"{log_block}"
        f"{fb_line}"
        + "\n".join(img_desc_lines)
        + "\nCheck the candidate colors/parts and goal progress, then call ONE tool."
    )

    msgs: list[dict[str, object]] = conversation if conversation is not None else []
    added_system = False
    if len(msgs) == 0:
        msgs.append({"role": "system", "text": system_prompt})
        added_system = True
    msgs.append({"role": "user", "text": user_prompt, "images": images_b64})

    user_indices = [i for i, m in enumerate(msgs) if m.get("role") == "user"]
    keep_n = max(1, int(max_image_turns))
    for old_idx in user_indices[:-keep_n]:
        msgs[old_idx] = {"role": "user", "text": msgs[old_idx]["text"], "images": []}

    try:
        if use_native_tools:
            resp = post_vlm_tool_turn(
                msgs,
                tools=SOM_TOOL_SCHEMAS,
                vlm_url=vlm_url,
                vlm_model=vlm_model,
                vlm_provider=vlm_provider,
                timeout=90,
            )
            native_calls = resp.get("tool_calls") or []
            raw_text = str(resp.get("text", "")).strip()
            if native_calls:
                tc = native_calls[0]
                decision = _normalize_som_action(
                    str(tc.get("name", "")),
                    dict(tc.get("args") or {}),
                    valid_item_ids=valid_item_ids,
                    available_box_ids=available_box_ids,
                    available_categories=available_categories,
                    default_thought=raw_text,
                )
                summary = json.dumps(decision, ensure_ascii=False)
                print(f"[VLM SoM応答(tool)] {summary}")
                msgs.append({"role": "assistant", "text": summary})
                return decision
            print(f"[VLM SoM応答(text)] {raw_text}")
            decision = parse_som_decision(
                raw_text,
                valid_item_ids=valid_item_ids,
                available_box_ids=available_box_ids,
                available_categories=available_categories,
            )
            msgs.append({"role": "assistant", "text": raw_text})
            return decision

        raw_text = post_vlm_messages(
            msgs,
            vlm_url=vlm_url,
            vlm_model=vlm_model,
            vlm_provider=vlm_provider,
            timeout=90,
        )
        print(f"[VLM SoM応答] {raw_text}")
        decision = parse_som_decision(
            raw_text,
            valid_item_ids=valid_item_ids,
            available_box_ids=available_box_ids,
            available_categories=available_categories,
        )
        msgs.append({"role": "assistant", "text": raw_text})
        return decision
    except Exception:
        if msgs and msgs[-1].get("role") == "user":
            msgs.pop()
        if added_system and msgs and msgs[-1].get("role") == "system":
            msgs.pop()
        raise


def ask_local_vlm_plan_step(
    rgb_tensor: torch.Tensor,
    *,
    instruction: str,
    available_boxes: list[tuple[str, str]],
    cam_pos: tuple[float, float, float],
    focal_length: float,
    horizontal_aperture: float,
    vlm_url: str = "http://localhost:11434/api/chat",
    vlm_model: str = "gemma4:12b",
    vlm_provider: str | None = None,
    object_z: float = 0.06,
    exclude_boxes: list[tuple[str, float, float, float, float]] | None = None,
    completed_count: int = 0,
    wrist_rgb_tensor: torch.Tensor | None = None,
    conversation: list[dict[str, object]] | None = None,
    turn_feedback: str | None = None,
    max_image_turns: int = 1,
    scene_context: str | None = None,
    goal_progress_text: str | None = None,
) -> dict[str, object]:
    """俯瞰（＋任意で指先）画像・会話履歴・ユーザー指示から次の 1 ステップを VLM に判断させる。

    ``wrist_rgb_tensor`` が与えられた場合は俯瞰画像（Image 1）と指先カメラ画像（Image 2）の 2 枚を送信し、
    ``conversation`` リストが与えられた場合は先頭に ``system`` メッセージを固定したうえで過去ターンの
    やり取りを保持する（画像は直近 ``max_image_turns`` ターン分のみ残してコンテキスト肥大化を防ぐ）。
    """
    img_b64, img_w, img_h = _encode_rgb_tensor_png_b64(rgb_tensor)
    images_b64: list[str] = [img_b64]
    has_wrist = wrist_rgb_tensor is not None
    if wrist_rgb_tensor is not None:
        wrist_b64, _, _ = _encode_rgb_tensor_png_b64(wrist_rgb_tensor)
        images_b64.append(wrist_b64)

    box_desc = ", ".join(f"{bid}({color})" for bid, color in available_boxes)
    available_ids = [bid for bid, _ in available_boxes]

    camera_note = (
        "Two camera images are attached: Image 1 is the top-down overhead camera of the worktable, "
        "and Image 2 is the wrist/gripper close-up camera. "
        "Always output bbox_2d in Image 1 (top-down overhead camera) coordinates (0-1000 normalized).\n"
        if has_wrist
        else "This is a top-down view of a robot worktable.\n"
    )

    scene_ctx_line = f"{scene_context}\n" if scene_context else ""

    system_prompt = (
        "You are a robot task planner controlling an SO-101 robot arm on a worktable.\n"
        f"Available box IDs on the table: {box_desc}.\n"
        f"{scene_ctx_line}"
        f'Original user instruction (ALWAYS obey this goal): "{instruction}"\n'
        "Rules for deciding the next single action:\n"
        "1. If the instruction is nonsensical, gibberish, unrelated to table pick-and-place, or requests a box/color/part "
        "that does NOT exist on the table (and completed_count == 0), IMMEDIATELY return action='reject' with a polite Japanese reason.\n"
        "2. Track color/type counts independently using the provided Goal Progress and conversation history. "
        "Do NOT assume the task is done just because total count matches if the colors/types do not match.\n"
        "3. If the user mentions an object under/behind the robot arm, OR if the requested object might be hidden "
        "under the robot arm, return action='look_around' with a short Japanese reason so the arm moves aside to check.\n"
        "4. If all requested color/type quotas in the user's goal are satisfied (or no matching target object remains OUTSIDE the boxes), "
        "return action='done' with a short Japanese reason.\n"
        "5. Otherwise, return action='pick_and_place', set target_box to one of "
        f"{available_ids}, set target_label to the exact color/type of the object you are picking (e.g. 'red', 'blue', 'yellow', 'bolt', 'nut', 'peg'), "
        "and set bbox_2d to [ymin, xmin, ymax, xmax] (0-1000 normalized in Image 1) "
        "of the ONE target object lying OUTSIDE all boxes that should be picked next "
        "(do NOT select objects already inside boxes or the robot arm).\n"
        "Respond ONLY with JSON: "
        '{"action": "pick_and_place" | "look_around" | "done" | "reject", "target_box": "<id or null>", '
        '"target_label": "<color or part key or null>", '
        '"bbox_2d": [ymin, xmin, ymax, xmax] or null, "reason": "<short Japanese explanation>"}'
    )

    fb_line = f"Previous step outcome: {turn_feedback}\n" if turn_feedback else ""
    progress_line = f"{goal_progress_text}\n" if goal_progress_text else ""
    user_prompt = (
        f'User instruction (goal): "{instruction}"\n'
        f"{progress_line}"
        f"{fb_line}"
        f"Already completed placements in this instruction: {completed_count}.\n"
        f"{camera_note}"
        "Based on the conversation history, goal progress, and the latest camera image(s), decide the next single action "
        "and respond ONLY with JSON."
    )

    if conversation is not None:
        added_system = False
        if len(conversation) == 0:
            conversation.append({"role": "system", "text": system_prompt})
            added_system = True
        conversation.append({"role": "user", "text": user_prompt, "images": images_b64})
        user_indices = [i for i, m in enumerate(conversation) if m.get("role") == "user"]
        for old_idx in user_indices[:-max_image_turns]:
            conversation[old_idx] = {"role": "user", "text": conversation[old_idx]["text"], "images": []}
        try:
            content = post_vlm_messages(
                conversation,
                vlm_url=vlm_url,
                vlm_model=vlm_model,
                vlm_provider=vlm_provider,
                timeout=90,
            )
        except Exception:
            conversation.pop()
            if added_system and conversation and conversation[-1].get("role") == "system":
                conversation.pop()
            raise
        conversation.append({"role": "assistant", "text": content})
    else:
        content = post_vlm_messages(
            [
                {"role": "system", "text": system_prompt},
                {"role": "user", "text": user_prompt, "images": images_b64},
            ],
            vlm_url=vlm_url,
            vlm_model=vlm_model,
            vlm_provider=vlm_provider,
            timeout=90,
        )
    print(f"[VLM計画応答] {content}")
    return parse_plan_step_response(
        content,
        available_ids,
        cam_pos=cam_pos,
        focal_length=focal_length,
        horizontal_aperture=horizontal_aperture,
        img_w=img_w,
        img_h=img_h,
        object_z=object_z,
        exclude_boxes=exclude_boxes,
    )
