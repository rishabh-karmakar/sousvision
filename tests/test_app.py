"""Web app smoke test with the scripted scorer (no model, no camera)."""

import base64
import io
import json

import pytest

fastapi = pytest.importorskip("fastapi")


def make_client(monkeypatch, tmp_path, scorer="scripted"):
    monkeypatch.setenv("SOUSVISION_SCORER", scorer)
    monkeypatch.setenv("SOUSVISION_ENCODER", "fake")
    monkeypatch.setenv("SOUSVISION_PROTOTYPES", str(tmp_path / "protos"))
    monkeypatch.setenv("SOUSVISION_EGOPER_ROOT", str(tmp_path / "egoper"))
    import importlib

    import sousvision.app.server as server
    importlib.reload(server)
    from fastapi.testclient import TestClient
    return TestClient(server.app)


@pytest.fixture()
def client(monkeypatch, tmp_path):
    return make_client(monkeypatch, tmp_path)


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


def teach_run(ws, labels):
    ws.send_text(json.dumps({"type": "teach_start", "recipe": "demo/tea"}))
    assert ws.receive_json()["type"] == "teach_state"
    for lab in labels:
        ws.send_text(json.dumps({"type": "teach_frame", "label": lab, "jpeg": tiny_jpeg()}))
        msg = ws.receive_json()
    assert sum(msg["counts"].values()) == len(labels)
    ws.send_text(json.dumps({"type": "teach_finish"}))
    return ws.receive_json()


def test_teach_mode_saves_prototypes_and_hybrid_uses_them(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path, scorer="hybrid")
    steps = [s["id"] for s in client.get("/api/recipes/demo/tea").json()["steps"]]
    with client.websocket_connect("/ws") as ws:
        done = teach_run(ws, [0, 0] + [s for s in steps[:-1] for _ in range(3)])
        assert done["type"] == "teach_done"
        assert done["missing"] and len(done["missing"]) == 1  # last step never taught
        assert (tmp_path / "protos" / "taught" / "demo_tea.npz").exists()
        assert "demo/tea" in client.get("/api/recipes").json()["taught"]
        ws.send_text(json.dumps({"type": "start", "recipe": "demo/tea"}))
        assert "taught prototypes" in ws.receive_json()["scorer"]
    assert client.delete("/api/teach/demo/tea").json()["removed"]


def test_teach_mode_needs_enough_frames(client):
    with client.websocket_connect("/ws") as ws:
        assert teach_run(ws, [0, 1, 2])["type"] == "teach_error"


def test_video_endpoints_reject_bad_names_and_list_nothing_without_data(client):
    assert client.get("/api/videos").json() == {"videos": []}
    assert client.get("/videos/tea/..%2Fsecret.mp4").status_code == 404
    assert client.get("/videos/tea/missing.mp4").status_code == 404
    assert client.get("/api/truth/tea_u1_a1_error_001").status_code == 404


def test_replay_time_is_video_time(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "start", "recipe": "demo/tea"}))
        ws.receive_json()
        ws.send_text(json.dumps({"type": "frame", "t": 42.0, "jpeg": tiny_jpeg()}))
        assert ws.receive_json()["tick"]["t"] == 42.0
        ws.send_text(json.dumps({"type": "end", "t": 50.0}))
        assert ws.receive_json()["type"] == "summary"
