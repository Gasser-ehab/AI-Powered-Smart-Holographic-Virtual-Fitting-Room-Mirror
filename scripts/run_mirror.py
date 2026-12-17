r"""Start the whole smart mirror: one command, one link (http://localhost:8000).

    .venv\Scripts\python scripts\run_mirror.py            (then open http://localhost:8000 on the mirror screen)

The photo try-on engine (.venv-tryon, NVIDIA GPU) is started in the background and stopped together with the mirror. It
has no page of its own; the mirror page talks to it. Without .venv-tryon, or with --no-tryon, the rest still works.

The mirror itself is one process with two listeners sharing the same app and state:
  - http://127.0.0.1:8000  the mirror page and the whole API, reachable from this computer only;
  - https://<LAN address>:8443  the phone's camera page only (every other path answers 404 there).
Phones allow the camera only on https pages, so a self-signed certificate for this computer's addresses is created
in artifacts/certs/ (git-ignored); the phone shows a one-time warning for it. The phone link (QR code) is shown on
the mirror when the camera is turned on.

Windows asks once whether Python may accept connections on the network: allow it for *private* networks. Phone and
computer must be on the same Wi-Fi, and that network must let devices reach each other (guest networks often block it).
Options: --port 8000 --phone-port 8443 --no-tryon; env FASHION_LAN_IP to pick the address if the computer has several.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


TRYON_PORT = 8001
# The engine watches the mirror's process and exits with it, however the mirror is stopped, so it never keeps the GPU on
# its own. (Watching a stdin pipe instead hung the engine: on Windows a pending read there blocks loading the GPU DLLs.)
TRYON_CODE = """
import ctypes, os, threading
k = ctypes.WinDLL("kernel32", use_last_error=True)
k.OpenProcess.restype = ctypes.c_void_p
k.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
mirror = k.OpenProcess(0x00100000, False, {pid})  # SYNCHRONIZE
if not mirror:
    raise SystemExit("the mirror is not running")
threading.Thread(target=lambda: (k.WaitForSingleObject(mirror, 0xFFFFFFFF), os._exit(0)), daemon=True).start()
import uvicorn
uvicorn.run("fashion_nlu.tryon.server:app", host="127.0.0.1", port={port}, log_level="warning")
"""


def start_tryon() -> None:
    """Start the photo try-on engine, unless it is unavailable, configured elsewhere, or already running."""
    python = ROOT / ".venv-tryon" / "Scripts" / "python.exe"
    if "FASHION_TRYON_URL" in os.environ:
        return
    if not python.exists():
        print("Photo try-on: not installed (.venv-tryon is missing); everything else works.", flush=True)
        return
    with socket.socket() as s:
        s.settimeout(1)
        if s.connect_ex(("127.0.0.1", TRYON_PORT)) == 0:
            print("Photo try-on: already running.", flush=True)
            return
    env = {"HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_SYMLINKS_WARNING": "1", **os.environ, "PYTHONPATH": str(ROOT / "src")}
    print("Photo try-on: loading in the background (about a minute).", flush=True)
    code = TRYON_CODE.format(pid=os.getpid(), port=TRYON_PORT)
    subprocess.Popen([str(python), "-c", code], cwd=ROOT, env=env, stdin=subprocess.DEVNULL)


async def serve(port: int, phone_port: int) -> None:
    import uvicorn

    from fashion_nlu.api import phone
    from fashion_nlu.api.app import app

    ip, ips = phone.lan_ip(), phone.all_ipv4()
    cert, key = phone.ensure_certificate(ROOT / "artifacts" / "certs", ips)
    phone.configure(phone_port, ip)
    local = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="info"))
    lan = uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=phone_port, ssl_certfile=str(cert),
                                        ssl_keyfile=str(key), lifespan="off", log_level="warning"))
    print(f"\nOpen this link:  http://localhost:{port}\n", flush=True)
    print("(A phone camera connects through the QR code on that page.)", flush=True)
    tasks = [asyncio.create_task(local.serve()), asyncio.create_task(lan.serve())]
    done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    local.should_exit = lan.should_exit = True  # stopping one (Ctrl+C) stops both
    await asyncio.gather(*tasks, return_exceptions=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--phone-port", type=int, default=8443)
    ap.add_argument("--no-tryon", action="store_true", help="do not start the photo try-on engine")
    a = ap.parse_args(argv)
    if not a.no_tryon:
        start_tryon()
    try:
        asyncio.run(serve(a.port, a.phone_port))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
