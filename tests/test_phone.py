"""Phone as camera: pairing, frame relay and state mirroring (no camera, model or GPU)."""

import json

import pytest

pytest.importorskip("fastapi")

from test_app import make_client, tiny_jpeg  # noqa: E402


def recv_type(ws, kind, limit=10):
    for _ in range(limit):
        msg = ws.receive_json()
        if msg["type"] == kind:
            return msg
    raise AssertionError(f"no {kind} message")


def test_phone_pairs_relays_frames_and_gets_state(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path)  # scripted scorer, fake encoder
    with client.websocket_connect("/ws") as dash:
        dash.send_text(json.dumps({"type": "start", "recipe": "demo/tea"}))
        assert dash.receive_json()["type"] == "state"
        dash.send_text(json.dumps({"type": "pair_phone"}))
        pair = recv_type(dash, "phone_pair")
        code = pair["code"]
        assert len(code) == 4 and all(u.endswith(f"/phone?code={code}") for u in pair["urls"])
        assert pair["phone"] is False

        with client.websocket_connect(f"/ws/phone?code={code.lower()}") as phone:
            assert phone.receive_json() == {"type": "phone_paired", "code": code}
            assert recv_type(dash, "phone_status")["connected"] is True
            # phone frame reaches the dashboard ...
            phone.send_text(json.dumps({"type": "frame", "jpeg": tiny_jpeg()}))
            frame = recv_type(dash, "phone_frame")
            # ... which sends it on as a normal frame; the resulting state is mirrored
            dash.send_text(json.dumps({"type": "frame", "t": 1.0, "jpeg": frame["jpeg"]}))
            assert "tick" in recv_type(dash, "state")
            mirrored = recv_type(phone, "state")
            assert mirrored["steps"] and "next" in mirrored
        assert recv_type(dash, "phone_status")["connected"] is False


def test_unknown_code_is_refused_and_code_is_reused(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path)
    with client.websocket_connect("/ws/phone?code=ZZZZ") as phone:
        assert phone.receive_json()["type"] == "phone_error"
    with client.websocket_connect("/ws") as dash:
        dash.send_text(json.dumps({"type": "pair_phone", "code": "AB23"}))
        assert recv_type(dash, "phone_pair")["code"] == "AB23"
    with client.websocket_connect("/ws") as dash:  # next session, same code
        dash.send_text(json.dumps({"type": "pair_phone", "code": "AB23"}))
        assert recv_type(dash, "phone_pair")["code"] == "AB23"


def test_phone_page_and_qr(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path)
    assert "SousVision camera" in client.get("/phone?code=AB23").text
    assert client.get("/static/phone.js").status_code == 200
    assert client.get("/api/qr", params={"data": "http://x"}).status_code == 400
    r = client.get("/api/qr", params={"data": "https://10.0.0.5:8443/phone?code=AB23"})
    if r.status_code != 404:  # segno installed
        assert r.headers["content-type"].startswith("image/svg") and b"<svg" in r.content
