import json
import pytest

from r2a2.ollama_provider import OllamaProvider
from r2a2.reasoning import StructuredReasoner
from r2a2.execution import WorkspaceTools
from r2a2.belief_memory import BeliefState


def request_data():
    tools = WorkspaceTools(files={})
    return {"goal": "Inspect files", "context": [], "recent_observations": [],
            "tools": {name: {"required": list(req), "optional": list(opt)}
                      for name, (req, opt) in tools.schemas.items()}}


def test_provider_builds_schema_and_discards_thinking(monkeypatch):
    provider = OllamaProvider()
    captured = {}
    content = json.dumps({"actions": [{"action_type": "respond", "tool_name": "respond",
        "tool_args": {"text": "hello"}, "action_description": "Answer user", "reward_estimate": 0.5,
        "evidence_ids": []}]})
    def fake(path, payload=None):
        captured.update(payload)
        return {"done": True, "message": {"content": content, "thinking": "PRIVATE-REASONING-SENTINEL"}}
    monkeypatch.setattr(provider, "_request", fake)
    reasoner = StructuredReasoner(provider, WorkspaceTools(files={}))
    assert reasoner.propose(BeliefState(goal="Say hello"))[0].tool_name == "respond"
    assert captured["stream"] is False and captured["think"] is False
    assert captured["options"]["num_ctx"] == 4096
    assert "PRIVATE-REASONING-SENTINEL" not in str(vars(provider))
    assert captured["format"]["properties"]["actions"]["maxItems"] == 3


@pytest.mark.parametrize("response", [
    {"done": False, "message": {"content": "{}"}},
    {"done": True, "done_reason": "length", "message": {"content": "{}"}},
    {"done": True, "message": {"thinking": "internal"}},
])
def test_provider_rejects_incomplete_output(monkeypatch, response):
    provider = OllamaProvider()
    monkeypatch.setattr(provider, "_request", lambda *args: response)
    with pytest.raises((RuntimeError, ValueError)):
        provider(request_data())


def test_model_check(monkeypatch):
    provider = OllamaProvider()
    monkeypatch.setattr(provider, "_request", lambda *args: {"models": [{"name": "qwen3.5:4b"}]})
    assert provider.check()
    monkeypatch.setattr(provider, "_request", lambda *args: {"models": []})
    with pytest.raises(RuntimeError, match="not installed"):
        provider.check()


@pytest.mark.parametrize("url", ["https://example.com", "http://127.0.0.1.evil.com", "http://user:pass@localhost:11434", "http://localhost:11434/other"])
def test_remote_or_ambiguous_endpoint_rejected(url):
    with pytest.raises(ValueError):
        OllamaProvider(base_url=url)


def test_latest_observations_included_in_model_request():
    state = BeliefState(goal="Summarize notes")
    state.metadata["recent_observations"] = [{"tool": "read_file", "output": "actual file content"}]
    captured = {}
    def generate(request):
        captured.update(request)
        return {"actions": [{"action_type": "respond", "tool_name": "respond", "tool_args": {"text": "done"}}]}
    StructuredReasoner(generate, WorkspaceTools(files={})).propose(state)
    assert captured["recent_observations"][0]["output"] == "actual file content"
