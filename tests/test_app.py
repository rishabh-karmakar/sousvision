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
    monkeypatch.setenv("SOUSVISION_LOG_DIR", str(tmp_path / "logs"))
    import shutil
    from pathlib import Path
    demo = Path(__file__).resolve().parents[1] / "recipes" / "demo"
    shutil.copytree(demo, tmp_path / "recipes" / "demo")  # saved recipes land in tmp
    monkeypatch.setenv("SOUSVISION_RECIPES", str(tmp_path / "recipes"))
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


def test_parse_gives_an_editable_draft(client):
    r = client.post("/api/parse", json={"name": "pasta", "text": "1. Boil water\n2. Add pasta"})
    assert r.status_code == 200
    d = r.json()
    assert [s["name"] for s in d["steps"]] == ["Boil water", "Add pasta"]
    assert [s["any_order"] for s in d["steps"]] == [False, False]


def test_saved_recipe_persists_and_keeps_any_order(client, tmp_path):
    steps = [{"name": "Boil water"}, {"name": "Chop garlic", "any_order": True},
             {"name": "Add pasta"}]
    key = client.post("/api/recipes", json={"name": "Garlic Pasta!", "steps": steps}).json()["key"]
    assert key == "custom/garlic_pasta"
    assert (tmp_path / "recipes" / "custom" / "garlic_pasta.json").exists()
    assert key in client.get("/api/recipes").json()["recipes"]
    g = client.get(f"/api/recipes/{key}").json()
    assert g["any_order"] == [False, True, False] and g["editable"]
    assert sorted(map(tuple, g["edges"])) == [(1, 3), (2, 3)]
    with client.websocket_connect("/ws") as ws:  # a saved recipe runs like any other
        ws.send_text(json.dumps({"type": "start", "recipe": key}))
        names = [s["name"] for s in ws.receive_json()["next"]]
        assert names == ["Boil water", "Chop garlic"]
    assert client.delete("/api/recipes/custom/garlic_pasta").status_code == 200
    assert key not in client.get("/api/recipes").json()["recipes"]


def test_json_recipe_upload_and_bad_input(client):
    recipe = client.get("/api/recipes/demo/tea").json()
    d = client.post("/api/parse", json={"name": "tea copy", "recipe": recipe}).json()
    assert len(d["steps"]) == len(recipe["steps"])
    assert client.post("/api/parse", json={"text": "Ingredients\n"}).status_code == 400
    bad = {"steps": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}], "edges": [[1, 2], [2, 1]]}
    assert client.post("/api/parse", json={"recipe": bad}).status_code == 400
    assert client.post("/api/recipes", json={"name": "x", "steps": []}).status_code == 400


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
        assert ws.receive_json()["scorer"] == "classifier (taught step classifier)"
    assert (tmp_path / "protos" / "taught" / "demo_tea.joblib").exists()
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


def test_demo_picks_listed_first(monkeypatch, tmp_path):
    vids = tmp_path / "egoper" / "tea" / "trim_videos"
    vids.mkdir(parents=True)
    for v in ["tea_u1_a1_error_001", "tea_u1_a1_error_020", "tea_u1_a3_normal_025"]:
        (vids / f"{v}.mp4").write_bytes(b"")
    client = make_client(monkeypatch, tmp_path)
    got = client.get("/api/videos").json()["videos"]
    # the repo's samples/demo_videos.json lists normal_025 then error_020
    assert [v["id"] for v in got] == ["tea_u1_a3_normal_025", "tea_u1_a1_error_020",
                                      "tea_u1_a1_error_001"]
    assert got[0]["demo"] and got[2]["demo"] is None
