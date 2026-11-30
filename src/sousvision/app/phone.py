"""Phone as camera: a phone streams frames, the laptop does all the work.

The laptop dashboard asks for a pairing code ({"type": "pair_phone"} on /ws).
A phone opens /phone?code=XXXX (served over HTTPS so the browser allows the
camera) and connects to /ws/phone?code=XXXX. Then:

* phone -> server -> dashboard: each JPEG arrives at the dashboard as
  {"type": "phone_frame", "jpeg": ...}; the dashboard sends it on as an ordinary
  "frame" or "teach_frame", so cooking, Teach mode and every scorer run exactly
  as with the laptop camera;
* server -> phone: every message the session sends the dashboard (state,
  alerts, summary, teach progress) is mirrored to the phone, which shows Now /
  Next and speaks alerts.

The phone never runs a model.
"""

from __future__ import annotations

import asyncio
import io
import secrets
import socket

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response

from pathlib import Path

STATIC = Path(__file__).parent / "static"
router = APIRouter()
_links: dict[str, "PhoneLink"] = {}
ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0/O, 1/I


class PhoneLink:
    """One dashboard and at most one phone. Sends are serialised per socket."""

    def __init__(self, dash: WebSocket):
        self.dash = dash
        self.phone: WebSocket | None = None
        self.code: str | None = None
        self._dash_lock = asyncio.Lock()
        self._phone_lock = asyncio.Lock()

    async def send(self, msg: dict) -> None:
        """Send to the dashboard and mirror to the phone, if one is connected."""
        async with self._dash_lock:
            await self.dash.send_json(msg)
        if self.phone is not None and msg.get("type") != "phone_frame":
            try:
                async with self._phone_lock:
                    await self.phone.send_json(msg)
            except Exception:  # phone went away mid send; the dashboard keeps working
                self.phone = None

    async def to_dash(self, msg: dict) -> None:
        async with self._dash_lock:
            await self.dash.send_json(msg)

    def pair(self, want: str | None = None) -> str:
        """A pairing code for this dashboard session. The dashboard asks for the
        code it used last time, so a phone that is already set up reconnects to
        each new session (Start cooking, Teach) without scanning again."""
        if self.code is None:
            want = (want or "").strip().upper()
            if len(want) == 4 and set(want) <= set(ALPHABET) and want not in _links:
                self.code = want
            else:
                self.code = "".join(secrets.choice(ALPHABET) for _ in range(4))
                while self.code in _links:
                    self.code = "".join(secrets.choice(ALPHABET) for _ in range(4))
            _links[self.code] = self
        return self.code

    async def aclose(self) -> None:
        """Dashboard session over: free the code and drop the phone socket, which
        then reconnects and finds the next session under the same code."""
        if self.code and _links.get(self.code) is self:
            del _links[self.code]
        if self.phone is not None:
            try:
                await self.phone.close()
            except Exception:
                pass
            self.phone = None


def lan_addresses() -> list[str]:
    """IPv4 addresses a phone on the same Wi-Fi (or the laptop hotspot) can reach."""
    ips: set[str] = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    try:  # the address of the default route, even when the hostname lookup misses it
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ips.add(s.getsockname()[0])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith(("127.", "169.254.")))


def pair_message(link: PhoneLink, base_scheme: str, port: int | None,
                 want: str | None = None) -> dict:
    code = link.pair(want)
    host_port = f":{port}" if port and port not in (80, 443) else ""
    urls = [f"https://{ip}{host_port}/phone?code={code}" for ip in lan_addresses()]
    return {"type": "phone_pair", "code": code, "urls": urls,
            "secure": base_scheme in ("https", "wss"), "phone": link.phone is not None}


@router.get("/api/qr")
def qr(data: str):
    """QR code (SVG) for the phone link, so the phone just scans the laptop screen."""
    if not data.startswith("https://") or len(data) > 200:
        raise HTTPException(400, "only short https links")
    try:
        import segno
    except ImportError:
        raise HTTPException(404, "pip install segno for QR codes")
    buf = io.BytesIO()
    segno.make(data, error="m").save(buf, kind="svg", scale=6, border=2, dark="#111", light="#fff")
    return Response(buf.getvalue(), media_type="image/svg+xml")


@router.get("/phone")
def phone_page():
    return FileResponse(STATIC / "phone.html")


@router.websocket("/ws/phone")
async def phone_socket(ws: WebSocket):
    await ws.accept()
    code = (ws.query_params.get("code") or "").strip().upper()
    link = _links.get(code)
    if link is None:
        await ws.send_json({"type": "phone_error", "detail": "unknown code; reopen the link "
                                                             "shown on the laptop"})
        await ws.close()
        return
    if link.phone is not None:  # a reconnecting phone replaces the old socket
        try:
            await link.phone.close()
        except Exception:
            pass
    link.phone = ws
    await ws.send_json({"type": "phone_paired", "code": code})
    try:
        await link.to_dash({"type": "phone_status", "connected": True})
    except Exception:
        pass
    try:
        while True:
            msg = await ws.receive_json()
            if msg.get("type") == "frame" and msg.get("jpeg"):
                await link.to_dash({"type": "phone_frame", "jpeg": msg["jpeg"]})
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        if link.phone is ws:
            link.phone = None
            try:
                await link.to_dash({"type": "phone_status", "connected": False})
            except Exception:
                pass
