"""End-to-end API tests, using the bundled documents and intent data."""
import os
import tempfile

# Keep test artifacts out of the repo's artifacts folder.
os.environ["AML_ARTIFACTS_DIR"] = tempfile.mkdtemp()

from fastapi.testclient import TestClient  # noqa: E402

from aml.serve.api import app  # noqa: E402


def test_health() -> None:
    with TestClient(app) as client:
        assert client.get("/api/health").json() == {"status": "ok"}


def test_ask_answers_from_documents() -> None:
    with TestClient(app) as client:
        response = client.post("/api/ask", json={"question": "What does recall at k measure?"})
        assert response.status_code == 200
        body = response.json()
        assert body["stopped_reason"] == "answered"
        assert body["trace"][0]["tool"] == "search_docs"
        assert "recall" in body["answer"].lower()


def test_ask_uses_calculator_for_arithmetic() -> None:
    with TestClient(app) as client:
        body = client.post("/api/ask", json={"question": "12 * (3 + 4)"}).json()
        assert body["trace"][0]["tool"] == "calculate"
        assert "84" in body["answer"]


def test_classify_returns_label_and_probability() -> None:
    with TestClient(app) as client:
        body = client.post("/api/classify", json={"text": "how do I start the docker container"}).json()
        assert body["label"] == "deployment"
        assert 0.0 <= body["probability"] <= 1.0


def test_ask_rejects_empty_question() -> None:
    with TestClient(app) as client:
        assert client.post("/api/ask", json={"question": ""}).status_code == 422
