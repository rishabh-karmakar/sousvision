"""Live web app.

The browser captures the camera (or plays a video file), sends ~1 JPEG per second
over a WebSocket, and speaks alerts with the Web Speech API. The server runs the
shared pipeline, so live, replay and offline evaluation use the same code.

    python -m sousvision.app --scorer hybrid --port 8000       # real model
    python -m sousvision.app --scorer scripted                  # no GPU, scripted demo

Environment (the CLI flags set these):
    SOUSVISION_SCORER       hybrid | proto | text | scripted   (default hybrid)
                            hybrid and proto use taught or EgoPER prototypes when they
                            exist for the recipe and fall back to text otherwise
    SOUSVISION_ENCODER      siglip | fake                       (default siglip)
    SOUSVISION_PROTOTYPES   prototype dir (default artifacts/prototypes)
                            <task>.npz from build_prototypes.py, taught/<recipe>.npz from Teach mode
    SOUSVISION_RECIPES      recipe dir (default ./recipes)
    SOUSVISION_EGOPER_ROOT  EgoPER root for the replay video list and ground truth
                            (default data/EgoPER)
    plus the LLM/VLM variables in sousvision/llm.py (optional)
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from ..factory import build_encoder, build_scorer
from ..gate import ConfidenceGate, VLMEscalator
from ..graph import Step, StepGraph
from ..pipeline import SousVision
from .. import llm
from ..recipe_parser import parse_recipe
from ..align import AlignMonitor
from ..classifier import ClassifierScorer
from .session_log import SessionLog
from .phone import PhoneLink, pair_message
from .phone import router as phone_router
from ..scorer import PrototypeScorer

# best variant of scripts/recognition_study.py on EgoPER tea (grouped CV on training videos)
CLASSIFIER_WINDOW, CLASSIFIER_C = 3, 10.0

STATIC = Path(__file__).parent / "static"
# defaults resolve against the repo checkout (src/sousvision/app/server.py -> repo),
# so the app works from any working directory
_REPO = Path(__file__).resolve().parents[3]
_BASE = _REPO if (_REPO / "recipes").is_dir() else Path.cwd()
RECIPES = Path(os.environ.get("SOUSVISION_RECIPES", _BASE / "recipes"))
SCORER = os.environ.get("SOUSVISION_SCORER", "hybrid")
ENCODER_KIND = os.environ.get("SOUSVISION_ENCODER", "fake" if SCORER == "scripted" else "siglip")
PROTO_DIR = Path(os.environ.get("SOUSVISION_PROTOTYPES", _BASE / "artifacts/prototypes"))
CLASSIFIER_DIR = Path(os.environ.get("SOUSVISION_CLASSIFIERS", _BASE / "artifacts/classifiers"))
LOG_DIR = Path(os.environ.get("SOUSVISION_LOG_DIR", _BASE / "logs/sessions"))  # session_log.py
EGOPER_ROOT = Path(os.environ.get("SOUSVISION_EGOPER_ROOT", _BASE / "data/EgoPER"))
MIN_TEACH_FRAMES = 10

_encoder = None
_encoder_lock = threading.Lock()


def encoder():
    global _encoder
    with _encoder_lock:
        if _encoder is None:
            _encoder = build_encoder(ENCODER_KIND)
    return _encoder


@asynccontextmanager
async def lifespan(_app):
    # load the model at startup so the first session does not wait ~20 s for it
    if SCORER != "scripted":
        threading.Thread(target=encoder, daemon=True).start()
    yield


app = FastAPI(title="SousVision", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.include_router(phone_router)


def recipe_files() -> dict[str, Path]:
    return {p.stem if p.parent == RECIPES else f"{p.parent.name}/{p.stem}": p
            for p in sorted(RECIPES.rglob("*.json"))}


def load_recipe(key: str) -> StepGraph:
    files = recipe_files()
    if key not in files:
        raise HTTPException(404, f"unknown recipe {key}")
    return StepGraph.load(files[key])


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_") or "recipe"


def draft(graph: StepGraph) -> dict:
    """A recipe as the editor shows it: ordered steps, each maybe 'any order'
    with the step before it."""
    # key = the step's id in this draft; fixable_until refers to keys, so the
    # editor can reorder steps and the save endpoint maps keys to the new ids
    return {"name": graph.name, "source": graph.source,
            "steps": [{"key": s.id, "name": s.name, "description": s.description,
                       "repeatable": s.repeatable, "any_order": flag,
                       "if_skipped": s.if_skipped, "fix": s.fix, "fixable_until": s.fixable_until}
                      for s, flag in zip(graph.steps, graph.any_order_flags())]}


def taught_path(key: str, suffix: str = ".npz") -> Path:
    """Teach mode output: prototypes (.npz) and the step classifier (.joblib)."""
    return PROTO_DIR / "taught" / f"{re.sub(r'[^A-Za-z0-9_-]+', '_', key)}{suffix}"


def is_taught(key: str) -> bool:
    return taught_path(key).exists() or taught_path(key, ".joblib").exists()


def prototype_file(key: str, graph: StepGraph) -> tuple[Path | None, str]:
    """Prototypes for a recipe: taught in this kitchen first, then EgoPER training."""
    taught = taught_path(key)
    if taught.exists():
        return taught, "taught"
    egoper = PROTO_DIR / f"{graph.name.removeprefix('egoper_')}.npz"
    if graph.name.startswith("egoper_") and egoper.exists():
        return egoper, "egoper"
    return None, ""


def classifier_file(key: str, graph: StepGraph) -> tuple[Path | None, str]:
    """Step classifier (classifier.py): taught first, then one trained on EgoPER
    (scripts/recognition_study.py). It recognises steps far better than
    prototypes (54% vs 36% of frames on EgoPER tea test)."""
    taught = taught_path(key, ".joblib")
    if taught.exists():
        return taught, "taught"
    egoper = CLASSIFIER_DIR / f"{graph.name.removeprefix('egoper_')}.joblib"
    if graph.name.startswith("egoper_") and egoper.exists():
        return egoper, "egoper"
    return None, ""


# ---------------------------------------------------------------- recipes
@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/recipes")
def list_recipes():
    keys = list(recipe_files())
    return {"recipes": keys, "scorer": SCORER, "vlm": VLMEscalator.enabled(),
            "llm": llm.available("llm"),
            "taught": [k for k in keys if is_taught(k)]}


@app.get("/api/recipes/{key:path}")
def get_recipe(key: str):
    g = load_recipe(key)
    return {**g.to_dict(), "any_order": g.any_order_flags(), "editable": key.startswith("custom/")}


class ParseRequest(BaseModel):
    name: str = "my recipe"
    text: str | None = None     # recipe text (pasted or from a .txt/.md file)
    recipe: dict | None = None  # or a recipe JSON file in our StepGraph format


MAX_UPLOAD = 10 * 1024 * 1024


def pdf_text(data: bytes) -> str:
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


@app.post("/api/recipe_text")
async def recipe_text(file: UploadFile = File(...)):
    """Text of an uploaded recipe file (.pdf, .txt, .md), for the paste box.
    The cook sees the text, can trim it, then it goes through /api/parse."""
    data = await file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "file is larger than 10 MB")
    name = (file.filename or "").lower()
    try:
        if name.endswith(".pdf") or data[:5] == b"%PDF-":
            text = await asyncio.to_thread(pdf_text, data)
        else:
            text = data.decode("utf-8", errors="replace")
    except Exception as e:  # corrupt or encrypted PDF
        raise HTTPException(400, f"could not read the file: {e}")
    text = re.sub(r"[ \t]+\n", "\n", text).strip()
    if not text:
        raise HTTPException(400, "no text found in the file (a scanned PDF needs OCR)")
    return {"text": text}


@app.post("/api/parse")
def parse(req: ParseRequest):
    """Turn uploaded or pasted recipe text into an editable draft (not saved yet)."""
    try:
        if req.recipe is not None:
            g = StepGraph.from_dict({"name": req.name, **req.recipe})
            g.topological_order()  # rejects cycles
        else:
            g = parse_recipe(req.text or "", req.name)
    except (ValueError, KeyError, TypeError) as e:
        raise HTTPException(400, f"could not read the recipe: {e}")
    return draft(g)


class DraftStep(BaseModel):
    name: str
    description: str = ""
    repeatable: bool = False
    any_order: bool = False
    key: int | None = None             # id in the draft, see draft()
    if_skipped: str = ""               # recovery knowledge (recovery.py)
    fix: str = ""
    fixable_until: int | None = None   # a draft key


class SaveRequest(BaseModel):
    name: str
    source: str = "manual"
    steps: list[DraftStep]


@app.post("/api/recipes")
def save_recipe(req: SaveRequest):
    """Save an edited recipe to recipes/custom/<name>.json so it survives restarts
    (and Teach mode can learn it)."""
    groups: list[list[Step]] = []
    kept: list[DraftStep] = []
    for s in req.steps:
        name = s.name.strip()
        if not name:
            continue
        step = Step(0, name, s.description.strip() or name, repeatable=s.repeatable,
                    if_skipped=s.if_skipped.strip(), fix=s.fix.strip())
        kept.append(s)
        if s.any_order and groups:
            groups[-1].append(step)
        else:
            groups.append([step])
    if not groups:
        raise HTTPException(400, "the recipe has no steps")
    key = f"custom/{slug(req.name)}"
    g = StepGraph.from_groups(req.name.strip() or "recipe", groups, source=req.source)
    # from_groups numbers steps 1..n in list order; map draft keys to the new ids
    # (a fixable_until whose step was deleted is dropped)
    new_id = {s.key: step.id for s, step in zip(kept, g.steps) if s.key is not None}
    for s, step in zip(kept, g.steps):
        if s.fixable_until is not None:
            step.fixable_until = new_id.get(s.fixable_until)
    path = RECIPES / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    g.save(path)
    return {"key": key}


@app.delete("/api/recipes/custom/{name}")
def delete_recipe(name: str):
    path = RECIPES / "custom" / f"{slug(name)}.json"
    if not path.is_file():
        raise HTTPException(404, "no such recipe")
    path.unlink()
    forget_teaching(f"custom/{slug(name)}")
    return {"removed": f"custom/{slug(name)}"}


@app.delete("/api/teach/{key:path}")
def forget_teaching(key: str):
    existed = is_taught(key)
    for suffix in (".npz", ".joblib"):
        taught_path(key, suffix).unlink(missing_ok=True)
    return {"key": key, "removed": existed}


# ---------------------------------------------------------------- replay videos
def _demo_picks() -> dict[str, str]:
    """Video id -> note, from samples/demo_videos.json (picked for demo replays)."""
    path = _BASE / "samples" / "demo_videos.json"
    try:
        return {v["id"]: v["note"] for v in json.loads(path.read_text())["videos"]}
    except (OSError, ValueError, KeyError):
        return {}


def _egoper_videos() -> list[dict]:
    picks = _demo_picks()
    out = []
    for f in sorted(EGOPER_ROOT.glob("*/trim_videos/*.mp4")):
        task = f.parent.parent.name
        out.append({"id": f.stem, "task": task, "url": f"/videos/{task}/{f.name}",
                    "recipe": f"egoper/{task}", "error": "_error_" in f.stem,
                    "demo": picks.get(f.stem)})
    order = list(picks)  # demo picks first, in the file's order
    out.sort(key=lambda v: order.index(v["id"]) if v["demo"] else len(order))
    return out


@app.get("/api/videos")
def list_videos():
    return {"videos": _egoper_videos()}


@app.get("/videos/{task}/{name}")
def get_video(task: str, name: str):
    # plain names only (trim_videos is usually a link to the download, so no resolve())
    if not re.fullmatch(r"[\w-]+", task) or not re.fullmatch(r"[\w-]+\.mp4", name):
        raise HTTPException(404, "no such video")
    p = EGOPER_ROOT / task / "trim_videos" / name
    if not p.is_file():
        raise HTTPException(404, "no such video")
    return FileResponse(p, media_type="video/mp4")


@app.get("/api/truth/{video_id}")
def ground_truth(video_id: str):
    """EgoPER annotation for a replay video: error segments and omitted steps."""
    from ..egoper.data import EgoPER
    task = video_id.split("_")[0]
    if not (EGOPER_ROOT / "annotation.json").exists():
        raise HTTPException(404, "no EgoPER annotations")
    try:
        ds = EgoPER(EGOPER_ROOT, task)
        ann = ds.annotations[video_id]
    except (ValueError, KeyError):
        raise HTTPException(404, f"no annotation for {video_id}")
    types = {v: k.removeprefix("Error_") for k, v in ds.actiontype2idx.items()}
    errors = [{"start": s.start, "end": s.end, "type": types.get(s.action_type, "error"),
               "step": ds.idx2action.get(s.action, "extra step"), "description": s.description}
              for s in ann.segments if s.is_error]
    omitted = [ds.idx2action.get(i, f"step {i}") for i in sorted(ds.gt_omitted(video_id))]
    return {"video_id": video_id, "task": task, "duration": ann.duration,
            "errors": errors, "omitted": omitted}


# ---------------------------------------------------------------- sessions
def make_pipeline(key: str, graph: StepGraph) -> tuple[SousVision, str]:
    """Pick the best recogniser available for this recipe: with the default
    "hybrid", a taught or EgoPER classifier, else prototypes mixed with text,
    else zero shot text."""
    kind = SCORER
    clf, clf_source = classifier_file(key, graph) if kind in ("hybrid", "classifier") else (None, "")
    proto, source = prototype_file(key, graph)
    enc = None if kind == "scripted" else encoder()
    if clf is not None:
        scorer = ClassifierScorer.load(clf)
        kind, source = "classifier", clf_source
    else:
        if kind in ("proto", "hybrid", "classifier") and proto is None:
            kind = "text"
        elif kind == "classifier":
            kind = "hybrid"
        scorer = build_scorer(kind, graph, enc, proto)
    if scorer.labels != [0] + graph.ids:  # recipe edited after teaching
        scorer, kind, source = build_scorer("text", graph, enc), "text", ""
    aligner = None
    bundle = aligner_file(clf) if kind == "classifier" else None
    if bundle is not None:
        try:
            aligner = AlignMonitor.load(bundle, graph)
        except (ValueError, KeyError) as exc:  # recipe edited after calibration
            print(f"[align] ignoring {bundle}: {exc}")
    escalator = VLMEscalator(graph) if VLMEscalator.enabled() else None
    # LLM recovery advice is opt in: a local model takes over a minute per alert,
    # and the alert would wait for it
    sv = SousVision(graph, scorer, encoder=enc, gate=ConfidenceGate(), escalator=escalator,
                    recovery_llm=os.environ.get("SOUSVISION_RECOVERY_LLM") == "1", aligner=aligner)
    what = "step classifier" if kind == "classifier" else "prototypes"
    return sv, (kind + (f" ({source} {what})" if source and kind != "text" else "")
                + (" + alignment error detector" if aligner is not None else ""))


def aligner_file(clf: Path | None) -> Path | None:
    """Calibrated graph alignment bundle stored next to the step classifier
    (scripts/fit_aligner.py). SOUSVISION_ALIGN=0 turns it off."""
    if clf is None or os.environ.get("SOUSVISION_ALIGN") == "0":
        return None
    path = Path(clf).with_suffix(".align.json")
    return path if path.exists() else None


def decode_jpeg(data: str) -> tuple[Image.Image, bytes]:
    jpeg = base64.b64decode(data.split(",")[-1])
    return Image.open(io.BytesIO(jpeg)).convert("RGB"), jpeg


class TeachBuffer:
    """Frames labelled by the cook while doing the recipe once (Teach mode)."""

    def __init__(self, key: str, graph: StepGraph):
        self.key, self.graph = key, graph
        self.labels_order = [0] + graph.ids
        self.embs: list[np.ndarray] = []
        self.labels: list[int] = []

    def add(self, emb: np.ndarray, label: int) -> None:
        if label not in self.labels_order:
            raise ValueError(f"unknown step {label}")
        self.embs.append(emb)
        self.labels.append(label)

    def counts(self) -> dict[int, int]:
        return {lab: self.labels.count(lab) for lab in self.labels_order}

    def fit_and_save(self) -> dict:
        if len(self.labels) < MIN_TEACH_FRAMES:
            raise ValueError(f"need at least {MIN_TEACH_FRAMES} frames, got {len(self.labels)}")
        embs, labels = np.stack(self.embs), np.array(self.labels)
        scorer = PrototypeScorer.fit(self.labels_order, embs, labels, k=2)
        path = taught_path(self.key)
        path.parent.mkdir(parents=True, exist_ok=True)
        scorer.save(path)
        # the classifier is what sessions use; the frames arrive in time order, so
        # the teach run is one "video" for the temporal pooling
        if len(set(self.labels)) >= 2:
            clf = ClassifierScorer.fit(self.labels_order, [embs], [labels],
                                       window=CLASSIFIER_WINDOW, C=CLASSIFIER_C)
            clf.save(taught_path(self.key, ".joblib"))
        missing = [self.graph.step(i).name for i in self.graph.ids if i not in scorer.protos]
        return {"path": str(path), "n_frames": len(self.labels), "missing": missing}


VIDEO_FIELDS = ("event", "t", "paused", "ready", "network", "hidden", "by_user", "error", "action")


def tick_message(sv: SousVision, r, t: float) -> dict:
    top = int(np.argmax(r.probs))
    lab = sv.scorer.labels[top]
    guess = "background" if lab == 0 else sv.graph.step(lab).name
    return {"t": round(t, 1), "label": r.label, "escalated": r.escalated, "anomaly": r.anomaly,
            "latency_ms": r.latency_ms, "guess": guess, "guess_prob": round(r.probs[top], 3)}


@app.websocket("/ws")
async def session(ws: WebSocket):
    await ws.accept()
    link = PhoneLink(ws)  # mirrors every message to a paired phone (phone.py)
    log = SessionLog(LOG_DIR)  # events and timings only, never frames
    sv: SousVision | None = None
    teach: TeachBuffer | None = None
    t_start = time.monotonic()
    try:
        while True:
            msg = json.loads(await ws.receive_text())
            kind = msg.get("type")
            if kind == "start":
                graph = load_recipe(msg["recipe"])
                sv, scorer_desc = await asyncio.to_thread(make_pipeline, msg["recipe"], graph)
                teach = None
                t_start = time.monotonic()
                log.open("cook", msg["recipe"], scorer=scorer_desc, source=msg.get("source"),
                         video=msg.get("video"), tracker=sv.tracker.cfg.to_dict(),
                         steps=[st.name for st in graph.steps])
                await link.send({"type": "state", **sv.state(), "events_new": [],
                                    "scorer": scorer_desc})
            elif kind == "frame" and sv is not None:
                img, jpeg = decode_jpeg(msg["jpeg"])
                # replayed videos pass their own timestamp (video time)
                t = float(msg["t"]) if "t" in msg else time.monotonic() - t_start
                r = await asyncio.to_thread(sv.process_image, img, t, jpeg)
                tick, new = tick_message(sv, r, t), [e.to_dict() for e in r.events]
                log.tick(tick, new)
                await link.send({"type": "state", **sv.state(), "events_new": new, "tick": tick})
            elif kind == "end" and sv is not None:
                t = float(msg["t"]) if "t" in msg else time.monotonic() - t_start
                events = [e.to_dict() for e in sv.finalize(t)]
                log.end(t, events, sv.state())
                await link.send({"type": "summary", **sv.state(), "events_new": events})
            elif kind == "video_event":
                # what the replayed video did (pause, stall, watchdog restart), for
                # diagnosing a frozen replay afterwards; plain scalars only
                log.write({"type": "video", **{k: v for k, v in msg.items() if k in VIDEO_FIELDS
                                               and isinstance(v, (str, int, float, bool, type(None)))}})
            elif kind == "teach_start":
                teach = TeachBuffer(msg["recipe"], load_recipe(msg["recipe"]))
                sv = None
                log.open("teach", msg["recipe"], source=msg.get("source"))
                await asyncio.to_thread(encoder)  # load the model before frames arrive
                await link.send({"type": "teach_state", "counts": teach.counts()})
            elif kind == "teach_frame" and teach is not None:
                img, _ = decode_jpeg(msg["jpeg"])
                emb = (await asyncio.to_thread(encoder().embed_images, [img]))[0]
                teach.add(emb, int(msg["label"]))
                await link.send({"type": "teach_state", "counts": teach.counts()})
            elif kind == "teach_finish" and teach is not None:
                try:
                    info = await asyncio.to_thread(teach.fit_and_save)
                    log.write({"type": "teach_done", **info, "counts": teach.counts()})
                    await link.send({"type": "teach_done", **info})
                except ValueError as e:
                    log.write({"type": "teach_error", "detail": str(e)})
                    await link.send({"type": "teach_error", "detail": str(e)})
                log.close("teach_finished")
                teach = None
            elif kind == "teach_cancel":
                teach = None
                log.close("teach_cancelled")
            elif kind == "pair_phone":
                await link.to_dash(pair_message(link, ws.url.scheme, ws.url.port, msg.get("code")))
    except WebSocketDisconnect:
        return
    finally:
        log.close("disconnect")
        await link.aclose()
