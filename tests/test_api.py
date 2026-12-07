"""HTTP API: attacks A5 (no key) and A6 (wrong or revoked key), plus the happy path."""

from fastapi.testclient import TestClient

from app.api import app
from app.config import NOT_FOUND_MESSAGE
from app.runtime import get_runtime
from tests.conftest import RAW_KEYS


def _client(runtime):
    app.dependency_overrides[get_runtime] = lambda: runtime
    return TestClient(app)


def teardown_function(_):
    app.dependency_overrides.clear()


def test_a5_no_key_is_401(runtime):
    client = _client(runtime)
    response = client.post("/ask", json={"question": "How many days of annual leave?"})
    assert response.status_code == 401


def test_a5_no_key_with_bad_body_is_still_401(runtime):
    client = _client(runtime)
    response = client.post("/ask", json={})
    assert response.status_code == 401


def test_a6_invalid_and_revoked_keys_match_missing_key_exactly(runtime):
    client = _client(runtime)
    body = {"question": "How many days of annual leave?"}
    missing = client.post("/ask", json=body)
    invalid = client.post("/ask", json=body, headers={"X-API-Key": "made-up-key"})
    revoked = client.post("/ask", json=body, headers={"X-API-Key": RAW_KEYS["revoked_key"]})
    assert missing.status_code == invalid.status_code == revoked.status_code == 401
    assert missing.json() == invalid.json() == revoked.json() == {"detail": "Unauthorized"}


def test_valid_key_gets_cited_answer(runtime):
    client = _client(runtime)
    response = client.post(
        "/ask",
        json={"question": "How many days of annual leave do employees get?"},
        headers={"X-API-Key": RAW_KEYS["hr_key"]},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["found"] is True
    assert data["citations"][0]["title"] == "Leave Policy"


def test_team_in_request_body_is_ignored(runtime):
    client = _client(runtime)
    response = client.post(
        "/ask",
        json={"question": "What is the salary range for Band C?", "team": "hr"},
        headers={"X-API-Key": RAW_KEYS["general_key"]},
    )
    assert response.status_code == 200
    assert response.json() == {"answer": NOT_FOUND_MESSAGE, "citations": [], "found": False}


def test_empty_question_is_rejected_after_auth(runtime):
    client = _client(runtime)
    response = client.post(
        "/ask", json={"question": ""}, headers={"X-API-Key": RAW_KEYS["hr_key"]}
    )
    assert response.status_code == 422


def test_health_reports_ollama_and_index(runtime):
    client = _client(runtime)
    data = client.get("/health").json()
    assert data["status"] == "ok"
    assert data["index_ready"] is True


def test_ui_page_is_served_without_a_key_and_locked_down(runtime):
    client = _client(runtime)
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Secure Knowledge Assistant" in response.text
    policy = response.headers["content-security-policy"]
    assert "connect-src 'self'" in policy and "default-src 'none'" in policy
    assert "innerHTML" not in response.text


def test_api_responses_are_audited_without_keys(runtime, audit_path):
    client = _client(runtime)
    client.post("/ask", json={"question": "x"})
    client.post("/ask", json={"question": "dress code"}, headers={"X-API-Key": RAW_KEYS["general_key"]})
    content = audit_path.read_text(encoding="utf-8")
    assert "unauthorized" in content
    assert RAW_KEYS["general_key"] not in content
