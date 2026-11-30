"""LLM client helpers (no network)."""

from sousvision import llm
from sousvision.graph import StepGraph


def test_extract_json_drops_reasoning_and_fences():
    reply = '<think>steps {not json}</think>\n```json\n{"name": "x", "steps": []}\n```'
    assert llm.extract_json(reply) == {"name": "x", "steps": []}


def test_ollama_backend_needs_only_a_model(monkeypatch):
    monkeypatch.delenv("SOUSVISION_LLM_BASE_URL", raising=False)
    monkeypatch.setenv("SOUSVISION_LLM_BACKEND", "ollama")
    monkeypatch.setenv("SOUSVISION_LLM_MODEL", "qwen3.5:9b")
    assert llm.available("llm") and not llm.available("vlm")
    monkeypatch.delenv("SOUSVISION_LLM_MODEL")
    assert not llm.available("llm")


def test_llm_steps_with_extra_keys_load():
    g = StepGraph.from_dict({"name": "r", "steps": [{"id": 1, "name": "Boil", "time_s": 60}],
                             "edges": []})
    assert g.step(1).name == "Boil"
