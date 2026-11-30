"""Live web app.

The browser captures the camera, sends ~1 JPEG per second over a WebSocket, and
speaks alerts with the Web Speech API. The server runs the shared pipeline.

    uvicorn sousvision.app.server:app --host 0.0.0.0 --port 8000        # real model
    SOUSVISION_SCORER=scripted uvicorn sousvision.app.server:app         # no GPU, scripted demo

Environment:
    SOUSVISION_SCORER      text | proto | hybrid | scripted   (default text)
    SOUSVISION_ENCODER     siglip | fake                       (default siglip)
    SOUSVISION_PROTOTYPES  dir with <recipe>.npz, used by proto/hybrid for EgoPER recipes
    SOUSVISION_RECIPES     recipe dir (default ./recipes)
    plus the LLM/VLM variables in sousvision/llm.py (optional)
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from ..factory import build_encoder, build_scorer
from ..gate import ConfidenceGate, VLMEscalator
from ..graph import StepGraph
from ..pipeline import SousVision
from ..recipe_parser import parse_recipe

STATIC = Path(__file__).parent / "static"
RECIPES = Path(os.environ.get("SOUSVISION_RECIPES", "recipes"))
SCORER = os.environ.get("SOUSVISION_SCORER", "text")
ENCODER_KIND = os.environ.get("SOUSVISION_ENCODER", "fake" if SCORER == "scripted" else "siglip")
PROTO_DIR = os.environ.get("SOUSVISION_PROTOTYPES", "artifacts/prototypes")

app = FastAPI(title="SousVision")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
_encoder = None
_custom: dict[str, StepGraph] = {}


def encoder():
    global _encoder
    if _encoder is None:
        _encoder = build_encoder(ENCODER_KIND)
    return _encoder


def recipe_files() -> dict[str, Path]:
    return {p.stem if p.parent == RECIPES else f"{p.parent.name}/{p.stem}": p
            for p in sorted(RECIPES.rglob("*.json"))}


def load_recipe(key: str) -> StepGraph:
    if key in _custom:
        return _custom[key]
    files = recipe_files()
    if key not in files:
        raise HTTPException(404, f"unknown recipe {key}")
    return StepGraph.load(files[key])


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/recipes")
def list_recipes():
    return {"recipes": list(recipe_files()) + list(_custom), "scorer": SCORER,
            "vlm": VLMEscalator.enabled()}


@app.get("/api/recipes/{key:path}")
def get_recipe(key: str):
    return load_recipe(key).to_dict()


class ParseRequest(BaseModel):
    name: str = "my recipe"
    text: str


@app.post("/api/parse")
def parse(req: ParseRequest):
    try:
        g = parse_recipe(req.text, req.name)
    except ValueError as e:
        raise HTTPException(400, str(e))
    key = f"custom/{req.name.strip().lower().replace(' ', '_')}"
    _custom[key] = g
    return {"key": key, "recipe": g.to_dict()}


def make_pipeline(graph: StepGraph) -> SousVision:
    kind = SCORER
    proto = Path(PROTO_DIR) / f"{graph.name.removeprefix('egoper_')}.npz"
    if kind in ("proto", "hybrid") and not proto.exists():
        kind = "text"  # prototypes exist only for EgoPER recipes
    enc = None if kind == "scripted" else encoder()
    scorer = build_scorer(kind, graph, enc, proto)
    escalator = VLMEscalator(graph) if VLMEscalator.enabled() else None
    return SousVision(graph, scorer, encoder=enc, gate=ConfidenceGate(), escalator=escalator,
                      recovery_llm=None)


@app.websocket("/ws")
async def session(ws: WebSocket):
    await ws.accept()
    sv: SousVision | None = None
    t_start = time.monotonic()
    try:
        while True:
            msg = json.loads(await ws.receive_text())
            kind = msg.get("type")
            if kind == "start":
                graph = load_recipe(msg["recipe"])
                sv = await asyncio.to_thread(make_pipeline, graph)
                t_start = time.monotonic()
                await ws.send_json({"type": "state", **sv.state(), "events_new": []})
            elif kind == "frame" and sv is not None:
                jpeg = base64.b64decode(msg["jpeg"].split(",")[-1])
                img = Image.open(io.BytesIO(jpeg)).convert("RGB")
                # clients replaying a recorded video can pass their own timestamp
                t = float(msg["t"]) if "t" in msg else time.monotonic() - t_start
                r = await asyncio.to_thread(sv.process_image, img, t, jpeg)
                await ws.send_json({
                    "type": "state", **sv.state(),
                    "events_new": [e.to_dict() for e in r.events],
                    "tick": {"t": round(t, 1), "label": r.label, "escalated": r.escalated,
                             "anomaly": r.anomaly, "latency_ms": r.latency_ms},
                })
            elif kind == "end" and sv is not None:
                events = sv.finalize(time.monotonic() - t_start)
                await ws.send_json({"type": "summary", **sv.state(),
                                    "events_new": [e.to_dict() for e in events]})
    except WebSocketDisconnect:
        return
