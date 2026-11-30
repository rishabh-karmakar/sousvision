"""Session logging: one JSON lines file per cooking or teach session.

What is logged: the recipe, recogniser and tracker settings, the source (camera,
phone or a replayed video id), every tick's step guess, confidence, confirmed
step, anomaly score and latency, every event (alerts and step starts, with
recovery advice), and the end of session summary. **No images are ever
written.** The files are for the report (live latency, alerts per session) and
the user study.

    SOUSVISION_LOG=0            turn logging off
    SOUSVISION_LOG_DIR=<dir>    where files go (default <repo>/logs/sessions)

    python scripts/summarize_sessions.py      # one line per logged session
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import Counter
from pathlib import Path


def enabled() -> bool:
    return os.environ.get("SOUSVISION_LOG", "1") not in ("0", "false", "off", "")


class SessionLog:
    def __init__(self, log_dir: Path):
        self.dir = Path(log_dir)
        self.f = None
        self.path: Path | None = None
        self.n_ticks = 0

    # ------------------------------------------------------------ lifecycle
    def open(self, kind: str, recipe: str, **fields) -> None:
        self.close("restarted")
        if not enabled():
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", recipe)
        self.path = self.dir / f"{stamp}_{kind}_{slug}.jsonl"
        n = 1
        while self.path.exists():  # two sessions in the same second
            n += 1
            self.path = self.dir / f"{stamp}_{kind}_{slug}_{n}.jsonl"
        self.f = open(self.path, "w", encoding="utf-8")
        self.n_ticks = 0
        self.write({"type": "start", "kind": kind, "recipe": recipe, **fields})

    def write(self, rec: dict) -> None:
        if self.f is None:
            return
        self.f.write(json.dumps({"wall": round(time.time(), 3), **rec}, default=str) + "\n")
        self.f.flush()  # a crash or a closed laptop still leaves the log

    def close(self, reason: str = "end") -> None:
        if self.f is None:
            return
        self.write({"type": "close", "reason": reason, "ticks": self.n_ticks})
        self.f.close()
        self.f = None

    # ------------------------------------------------------------ cooking
    def tick(self, tick: dict, events: list[dict]) -> None:
        self.n_ticks += 1
        self.write({"type": "tick", **tick})
        for e in events:
            self.write({"type": "event", "event": e})

    def end(self, t: float, events: list[dict], state: dict) -> None:
        for e in events:
            self.write({"type": "event", "event": e})
        alerts = Counter(e["type"] for e in state.get("events", []))
        status = Counter(s["status"] for s in state.get("steps", []))
        self.write({"type": "end", "t": t, "alerts": dict(alerts), "step_status": dict(status)})
        self.close("end")


def summarize(path: Path) -> dict:
    """One logged session as a row: duration, alerts, latency."""
    start, end, ticks, alerts = {}, {}, [], Counter()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec["type"] == "start":
            start = rec
        elif rec["type"] == "tick":
            ticks.append(rec)
        elif rec["type"] == "event" and rec["event"].get("is_error"):
            alerts[rec["event"]["type"]] += 1
        elif rec["type"] == "end":
            end = rec
    lat = sorted(t["latency_ms"]["encode"] + t["latency_ms"]["decide"] for t in ticks
                 if t.get("latency_ms"))
    pct = lambda q: lat[min(len(lat) - 1, int(q * len(lat)))] if lat else None  # noqa: E731
    return {"file": Path(path).name, "kind": start.get("kind"), "recipe": start.get("recipe"),
            "source": start.get("source"), "scorer": start.get("scorer"),
            "seconds": ticks[-1]["t"] if ticks else 0.0, "ticks": len(ticks),
            "alerts": dict(alerts), "finished": bool(end),
            "latency_ms_p50": pct(0.5), "latency_ms_p95": pct(0.95)}
