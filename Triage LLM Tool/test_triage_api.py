import os
os.environ.setdefault("GEMINI_API_KEY", "test-key")  # tests never call the real API

import json
from fastapi.testclient import TestClient
import triage_api_v2

client = TestClient(triage_api_v2.app)

GOOD = json.dumps({
    "summary": "Customer charged twice",
    "priority": 4,
    "category": "Billing",
    "customer_name": "Ravi",
})
STOP = "FinishReason.STOP"


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_empty_email_rejected():
    r = client.post("/triage", json={"email_text": ""})
    assert r.status_code == 422


def test_wrong_field_rejected():
    r = client.post("/triage", json={"text": "hello there"})
    assert r.status_code == 422


def test_valid_llm_output(monkeypatch):
    monkeypatch.setattr(triage_api_v2, "call_llm", lambda prompt: (GOOD, STOP))
    r = client.post("/triage", json={"email_text": "I was charged twice"})
    assert r.status_code == 200
    assert r.json()["category"] == "Billing"
    assert r.json()["priority"] == 4


def test_retry_fixes_invalid_output(monkeypatch):
    bad = '{"summary": "short ok", "priority": 9, "category": "Billing"}'
    answers = iter([(bad, STOP), (GOOD, STOP)])
    monkeypatch.setattr(triage_api_v2, "call_llm", lambda prompt: next(answers))
    r = client.post("/triage", json={"email_text": "I was charged twice"})
    assert r.status_code == 200


def test_invalid_output_after_retries_gives_502(monkeypatch):
    calls = {"n": 0}

    def always_bad(prompt):
        calls["n"] += 1
        return '{"summary": "x"}', STOP

    monkeypatch.setattr(triage_api_v2, "call_llm", always_bad)
    r = client.post("/triage", json={"email_text": "I was charged twice"})
    assert r.status_code == 502
    assert calls["n"] == 3


def test_truncated_output_gives_500(monkeypatch):
    monkeypatch.setattr(
        triage_api_v2, "call_llm", lambda prompt: ('{"summary": "cut', "FinishReason.MAX_TOKENS")
    )
    r = client.post("/triage", json={"email_text": "I was charged twice"})
    assert r.status_code == 500


def test_llm_unavailable_gives_503(monkeypatch):
    def boom(prompt):
        raise triage_api_v2.LLMUnavailable()

    monkeypatch.setattr(triage_api_v2, "call_llm", boom)
    r = client.post("/triage", json={"email_text": "I was charged twice"})
    assert r.status_code == 503