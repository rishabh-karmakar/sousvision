"""Run the web app: python -m sousvision.app --scorer hybrid --port 8000"""

from __future__ import annotations

import argparse
import os


def main() -> None:
    ap = argparse.ArgumentParser(description="SousVision live app")
    ap.add_argument("--scorer", default=None, choices=["hybrid", "proto", "text", "scripted"])
    ap.add_argument("--encoder", default=None, choices=["siglip", "fake"])
    ap.add_argument("--egoper-root", default=None, help="EgoPER root for replay videos")
    ap.add_argument("--prototypes", default=None, help="prototype directory")
    ap.add_argument("--llm", default=None, metavar="MODEL",
                    help="local Ollama model for recipe parsing, e.g. qwen3.5:9b (optional)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--ssl-keyfile", default=None)
    ap.add_argument("--ssl-certfile", default=None)
    args = ap.parse_args()
    for flag, env in [("scorer", "SOUSVISION_SCORER"), ("encoder", "SOUSVISION_ENCODER"),
                      ("egoper_root", "SOUSVISION_EGOPER_ROOT"),
                      ("prototypes", "SOUSVISION_PROTOTYPES")]:
        if getattr(args, flag):
            os.environ[env] = getattr(args, flag)
    if args.llm:
        os.environ["SOUSVISION_LLM_BACKEND"] = "ollama"
        os.environ["SOUSVISION_LLM_MODEL"] = args.llm

    import uvicorn
    uvicorn.run("sousvision.app.server:app", host=args.host, port=args.port,
                ssl_keyfile=args.ssl_keyfile, ssl_certfile=args.ssl_certfile)


if __name__ == "__main__":
    main()
