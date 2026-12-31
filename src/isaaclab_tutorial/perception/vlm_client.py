"""知覚ドメイン: マルチプロバイダ VLM 通信クライアント（Ollama / Gemini API / OpenAI 互換 API）。

自然文パーサーは ``instruction_parser.py``、プロンプト構築・応答パースは ``vlm_prompts.py`` に分離しています。
既存コードの後方互換性のため、主要シンボルは本モジュール末尾で再エクスポートしています。
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import urllib.request

import torch

DEFAULT_OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_OPENAI_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_OLLAMA_NUM_CTX: int = 24576
_REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# 1. 画像エンコード・.env 読み込み・プロバイダ解決
# ---------------------------------------------------------------------------


def _pil_to_png_b64(pil_img) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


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
    return _pil_to_png_b64(pil_img), w, h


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


# ---------------------------------------------------------------------------
# 2. マルチプロバイダ HTTP 通信（通常チャット / ネイティブ Function Calling）
# ---------------------------------------------------------------------------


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
        endpoint = (
            f"{DEFAULT_GEMINI_BASE_URL}/{vlm_model}:generateContent"
            if (not vlm_url or vlm_url == DEFAULT_OLLAMA_URL)
            else vlm_url
        )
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
        payload = {"model": vlm_model, "messages": oa_msgs}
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
        endpoint = (
            f"{DEFAULT_GEMINI_BASE_URL}/{vlm_model}:generateContent"
            if (not vlm_url or vlm_url == DEFAULT_OLLAMA_URL)
            else vlm_url
        )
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


# ---------------------------------------------------------------------------
# 3. 後方互換 re-export（既存 import パスを維持）
# ---------------------------------------------------------------------------

from .instruction_parser import (  # noqa: E402, F401
    BOX_COLOR_LABELS_JA,
    GOAL_COLOR_KEYS,
    GOAL_PART_KEYS,
    KNOWN_CATEGORY_KEYS,
    TARGET_BOX_ALIASES,
    _normalize_goal_counts,
    _parse_bool,
    normalize_object_label,
    parse_color_goal_counts,
    parse_goal_counts,
    resolve_target_box_color,
)
from .vlm_prompts import (  # noqa: E402, F401
    SLOT_OFFSETS,
    SLOT_OFFSETS_BY_SHAPE,
    SOM_TOOL_SCHEMAS,
    _normalize_som_action,
    _resolve_box_id_from_text,
    ask_local_vlm_ball_position,
    ask_local_vlm_empty_slot,
    ask_local_vlm_target_box,
    ask_vlm_recheck_empty_slot,
    ask_vlm_som_step,
    parse_empty_slot_recheck_response,
    parse_empty_slot_response,
    parse_plan_step_response,
    parse_som_decision,
)
