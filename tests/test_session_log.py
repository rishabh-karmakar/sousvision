"""Session logging: what a cooking and a teach session write, and that no frames are kept."""

import json

import pytest

pytest.importorskip("fastapi")

from test_app import make_client, teach_run, tiny_jpeg  # noqa: E402

from sousvision.app.session_log import summarize  # noqa: E402


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_cooking_session_is_logged_without_frames(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path)
    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "start", "recipe": "demo/tea", "source": "video",
                                 "video": "tea_u1_a1_error_020"}))
        ws.receive_json()
        for i in range(30):
            ws.send_text(json.dumps({"type": "frame", "t": i * 2.0, "jpeg": tiny_jpeg()}))
            ws.receive_json()
        ws.send_text(json.dumps({"type": "end", "t": 60.0}))
        ws.receive_json()
    files = list((tmp_path / "logs").glob("*_cook_demo_tea.jsonl"))
    assert len(files) == 1
    text = files[0].read_text()
    assert "jpeg" not in text and "base64" not in text  # never the frames
    recs = records(files[0])
    kinds = [r["type"] for r in recs]
    assert kinds[0] == "start" and kinds.count("tick") == 30 and "end" in kinds
    start = recs[0]
    assert start["source"] == "video" and start["video"] == "tea_u1_a1_error_020"
    assert start["tracker"]["min_consecutive"] >= 1 and len(start["steps"]) > 3
    events = [r["event"] for r in recs if r["type"] == "event"]
    assert any(e["type"] == "skipped" for e in events)  # the scripted run skips a step
    assert recs[-1] == {**recs[-1], "type": "close", "reason": "end", "ticks": 30}
    row = summarize(files[0])
    assert row["finished"] and row["ticks"] == 30 and row["alerts"]["skipped"] >= 1


def test_teach_session_logged_and_logging_can_be_off(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path, scorer="hybrid")
    with client.websocket_connect("/ws") as ws:
        teach_run(ws, [0] * 6 + [1] * 6)
    teach = list((tmp_path / "logs").glob("*_teach_demo_tea.jsonl"))
    assert len(teach) == 1
    kinds = [r["type"] for r in records(teach[0])]
    assert kinds == ["start", "teach_done", "close"]

    monkeypatch.setenv("SOUSVISION_LOG", "0")
    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "start", "recipe": "demo/tea"}))
        ws.receive_json()
    assert not list((tmp_path / "logs").glob("*_cook_*.jsonl"))


def test_video_events_logged_with_known_fields_only(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path)
    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "start", "recipe": "demo/tea", "source": "video"}))
        ws.receive_json()
        ws.send_text(json.dumps({"type": "video_event", "event": "watchdog", "t": 154.31,
                                 "paused": False, "ready": 2, "action": "nudge",
                                 "jpeg": "data:image/jpeg;base64,AAAA", "extra": {"x": 1}}))
        ws.send_text(json.dumps({"type": "end", "t": 155.0}))
        ws.receive_json()
    (f,) = (tmp_path / "logs").glob("*.jsonl")
    (rec,) = [r for r in records(f) if r["type"] == "video"]
    assert rec["event"] == "watchdog" and rec["t"] == 154.31 and rec["action"] == "nudge"
    assert "jpeg" not in rec and "extra" not in rec


def test_disconnect_closes_the_log(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path)
    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "start", "recipe": "demo/tea"}))
        ws.receive_json()
        ws.send_text(json.dumps({"type": "frame", "t": 1.0, "jpeg": tiny_jpeg()}))
        ws.receive_json()
    (f,) = (tmp_path / "logs").glob("*.jsonl")
    last = records(f)[-1]
    assert last["type"] == "close" and last["reason"] == "disconnect"
    assert not summarize(f)["finished"]
