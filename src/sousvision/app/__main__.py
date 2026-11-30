"""Run the web app: python -m sousvision.app --scorer hybrid --port 8000

    python -m sousvision.app --https     # phone as camera: HTTPS on port 8443 for the LAN
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

CERTS = Path(__file__).resolve().parents[3] / ".certs"


def https_cert() -> tuple[str, str]:
    """A certificate for localhost plus every LAN address of this laptop, signed by
    the mkcert local CA (trusted on the phone once, see docs/phone.md). It is
    remade whenever the laptop has an address the current one does not cover,
    for example after switching to its own hotspot."""
    from .phone import lan_addresses

    mkcert = shutil.which("mkcert")
    if not mkcert:
        raise SystemExit("--https needs mkcert: `winget install FiloSottile.mkcert` (or "
                         "`choco install mkcert` / `brew install mkcert`), then `mkcert -install`. "
                         "See docs/phone.md.")
    names = ["localhost", "127.0.0.1", *lan_addresses()]
    cert, key, meta = CERTS / "sousvision.pem", CERTS / "sousvision-key.pem", CERTS / "names.json"
    have = set(json.loads(meta.read_text())) if meta.exists() else set()
    if not (cert.exists() and key.exists() and set(names) <= have):
        CERTS.mkdir(exist_ok=True)
        names = sorted(have | set(names))
        subprocess.run([mkcert, "-cert-file", str(cert), "-key-file", str(key), *names], check=True)
        meta.write_text(json.dumps(names))
    return str(cert), str(key)


def main() -> None:
    ap = argparse.ArgumentParser(description="SousVision live app")
    ap.add_argument("--scorer", default=None, choices=["hybrid", "proto", "text", "scripted"])
    ap.add_argument("--encoder", default=None, choices=["siglip", "fake"])
    ap.add_argument("--egoper-root", default=None, help="EgoPER root for replay videos")
    ap.add_argument("--prototypes", default=None, help="prototype directory")
    ap.add_argument("--llm", default=None, metavar="MODEL",
                    help="local Ollama model for recipe parsing, e.g. qwen3.5:9b (optional)")
    ap.add_argument("--https", action="store_true",
                    help="serve HTTPS to the LAN (0.0.0.0:8443) so a phone can be the camera")
    ap.add_argument("--host", default=None, help="default 127.0.0.1, or 0.0.0.0 with --https")
    ap.add_argument("--port", type=int, default=None, help="default 8000, or 8443 with --https")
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

    host = args.host or ("0.0.0.0" if args.https else "127.0.0.1")
    port = args.port or (8443 if args.https else 8000)
    certfile, keyfile = args.ssl_certfile, args.ssl_keyfile
    if args.https and not certfile:
        certfile, keyfile = https_cert()
    if certfile:
        from .phone import lan_addresses
        print(f"\nSousVision dashboard: https://localhost:{port}  (open on this laptop)")
        for ip in lan_addresses():
            print(f"Phone camera reachable at https://{ip}:{port}  (pick Source: Phone camera, "
                  f"then scan the QR code)")
        print()

    import uvicorn
    uvicorn.run("sousvision.app.server:app", host=host, port=port,
                ssl_keyfile=keyfile, ssl_certfile=certfile)


if __name__ == "__main__":
    main()
