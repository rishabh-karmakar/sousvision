"""Web app smoke test with the scripted scorer (no model, no camera)."""

import base64
import io
import json

import pytest

fastapi = pytest.importorskip("fastapi")


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setenv("SOUSVISION_SCORER", "scripted")
    import importlib

    import sousvision.app.server as server
    importlib.reload(server)
    from fastapi.testclient import TestClient
    return TestClient(server.app)


def tiny_jpeg() -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (32, 24), (120, 80, 40)).save(buf, format="JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def test_recipes_listed(client):
    r = client.get("/api/recipes").json()
    assert "demo/tea" in r["recipes"] and r["scorer"] == "scripted"


def test_parse_endpoint(client):
    r = client.post("/api/parse", json={"name": "pasta", "text": "1. Boil water\n2. Add pasta"})
    assert r.status_code == 200 and r.json()["key"] == "custom/pasta"


def test_websocket_session_flags_scripted_skip(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "start", "recipe": "demo/tea"}))
        assert ws.receive_json()["type"] == "state"
        errors = []
        for i in range(30):
            ws.send_text(json.dumps({"type": "frame", "t": i * 2.0, "jpeg": tiny_jpeg()}))
            msg = ws.receive_json()
            errors += [e for e in msg["events_new"] if e["is_error"]]
        assert any(e["type"] == "skipped" for e in errors)
        assert errors[0]["suggestion"]
        ws.send_text(json.dumps({"type": "end"}))
        assert ws.receive_json()["type"] == "summary"
