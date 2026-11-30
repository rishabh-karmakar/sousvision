"""One line per logged app session (see src/sousvision/app/session_log.py).

    python scripts/summarize_sessions.py                 # all sessions
    python scripts/summarize_sessions.py --since 20261204 --json results/sessions.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sousvision.app.session_log import summarize  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "logs" / "sessions"))
    ap.add_argument("--since", default="", help="YYYYMMDD: only sessions from that day on")
    ap.add_argument("--json", default=None, help="also write the rows to this file")
    args = ap.parse_args()

    files = sorted(f for f in Path(args.dir).glob("*.jsonl") if f.name[:8] >= args.since)
    rows = [summarize(f) for f in files]
    for r in rows:
        lat = (f"{r['latency_ms_p50']:.0f}/{r['latency_ms_p95']:.0f} ms"
               if r["latency_ms_p50"] is not None else "n/a")
        alerts = ", ".join(f"{k} {v}" for k, v in sorted(r["alerts"].items())) or "none"
        print(f"{r['file']:52s} {r['kind']:5s} {str(r['source']):6s} {r['seconds']:6.0f} s  "
              f"latency p50/p95 {lat:13s} alerts: {alerts}{'' if r['finished'] else '  (not finished)'}")
    if not rows:
        print(f"no sessions in {args.dir}")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
