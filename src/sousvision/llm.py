"""Thin client for any OpenAI compatible endpoint (vLLM, Ollama, OpenAI, Gemini's
OpenAI compatible API, ...). Configured with environment variables:

    SOUSVISION_LLM_BASE_URL   e.g. http://localhost:8000/v1 for a local vLLM server
    SOUSVISION_LLM_API_KEY    "EMPTY" works for vLLM
    SOUSVISION_LLM_MODEL      text model, recipe parsing and recovery suggestions
    SOUSVISION_VLM_MODEL      vision model, escalation of uncertain frames

Every caller has a non LLM fallback, so the pipeline runs with nothing configured.
"""

from __future__ import annotations

import base64
import json
import os
import re


def _env(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name, default)
    return v if v else None


def available(kind: str = "llm") -> bool:
    model = _env("SOUSVISION_LLM_MODEL" if kind == "llm" else "SOUSVISION_VLM_MODEL")
    if not (model and _env("SOUSVISION_LLM_BASE_URL")):
        return False
    try:
        import openai  # noqa: F401
    except ImportError:
        return False
    return True


def _client(timeout: float):
    from openai import OpenAI

    return OpenAI(base_url=_env("SOUSVISION_LLM_BASE_URL"),
                  api_key=_env("SOUSVISION_LLM_API_KEY", "EMPTY"), timeout=timeout)


def extract_json(text: str) -> dict:
    """Parse the first JSON object in a model reply (tolerates code fences)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)  # reasoning models
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not m:
            raise
        return json.loads(m.group(0))


def chat_json(system: str, user: str, timeout: float = 20.0, max_tokens: int = 1200) -> dict:
    r = _client(timeout).chat.completions.create(
        model=_env("SOUSVISION_LLM_MODEL"),
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.0, max_tokens=max_tokens,
    )
    return extract_json(r.choices[0].message.content or "")


def chat_text(system: str, user: str, timeout: float = 10.0, max_tokens: int = 120) -> str:
    r = _client(timeout).chat.completions.create(
        model=_env("SOUSVISION_LLM_MODEL"),
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.2, max_tokens=max_tokens,
    )
    return (r.choices[0].message.content or "").strip()


def vision_json(system: str, user: str, jpegs: list[bytes], timeout: float = 8.0) -> dict:
    content = [{"type": "text", "text": user}] + [
        {"type": "image_url",
         "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(j).decode()}}
        for j in jpegs
    ]
    r = _client(timeout).chat.completions.create(
        model=_env("SOUSVISION_VLM_MODEL"),
        messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
        temperature=0.0, max_tokens=100,
    )
    return extract_json(r.choices[0].message.content or "")
