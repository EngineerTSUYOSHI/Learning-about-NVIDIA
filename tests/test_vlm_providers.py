"""Ollama / Gemini API / OpenAI 互換 API マルチプロバイダ VLM クライアントの単体テスト（CPU・モック実行）。"""

from __future__ import annotations

import io
import json
import urllib.request

import pytest

from isaaclab_tutorial.perception.vlm_client import post_vlm_chat, resolve_vlm_provider


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


def test_resolve_vlm_provider_auto_and_explicit(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("SO101_VLM_PROVIDER", raising=False)
    assert resolve_vlm_provider(None, "http://localhost:11434/api/chat", "gemma4:12b") == "ollama"
    assert resolve_vlm_provider(None, "http://localhost:11434/api/chat", "gemini-robotics-er-2-preview") == "gemini"
    assert resolve_vlm_provider(None, "http://localhost:11434/api/chat", "gpt-6.3-astra") == "openai"
    assert resolve_vlm_provider(None, "http://localhost:8000/v1/chat/completions", "local-vlm") == "openai"
    assert resolve_vlm_provider("gemini", "http://localhost:11434/api/chat", "custom-model") == "gemini"
    with pytest.raises(ValueError):
        resolve_vlm_provider("unknown_provider")


def test_post_vlm_chat_gemini(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    captured: dict = {}

    def fake_urlopen(req, timeout=90):
        captured["url"] = req.full_url
        captured["headers"] = dict(req.header_items())
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeResponse({"candidates": [{"content": {"parts": [{"text": '{"action": "done"}'}]}}]})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    out = post_vlm_chat("hello", "QUJD", vlm_model="gemini-robotics-er-2-preview", vlm_provider="gemini")
    assert out == '{"action": "done"}'
    assert captured["url"].endswith("/models/gemini-robotics-er-2-preview:generateContent")
    assert captured["headers"].get("X-goog-api-key") == "test-gemini-key"
    parts = captured["body"]["contents"][0]["parts"]
    assert parts[0]["text"] == "hello"
    assert parts[1]["inline_data"]["data"] == "QUJD"


def test_post_vlm_chat_openai(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    captured: dict = {}

    def fake_urlopen(req, timeout=90):
        captured["url"] = req.full_url
        captured["headers"] = dict(req.header_items())
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeResponse({"choices": [{"message": {"content": '{"tool": "go_home"}'}}]})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    out = post_vlm_chat("pick ball", "QUJD", vlm_model="gpt-6.3-astra", vlm_provider="openai")
    assert out == '{"tool": "go_home"}'
    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured["headers"].get("Authorization") == "Bearer test-openai-key"
    content = captured["body"]["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "pick ball"}
    assert content[1]["image_url"]["url"] == "data:image/png;base64,QUJD"


def test_post_vlm_chat_ollama(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("SO101_VLM_PROVIDER", raising=False)
    captured: dict = {}

    def fake_urlopen(req, timeout=90):
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeResponse({"message": {"content": "ok-ollama"}})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    out = post_vlm_chat("check", "QUJD", vlm_url="http://localhost:11434/api/chat", vlm_model="gemma4:12b")
    assert out == "ok-ollama"
    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["body"]["messages"][0]["images"] == ["QUJD"]
