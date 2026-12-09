r"""Start the smart mirror with a phone as its built-in camera.

    .venv\Scripts\python scripts\run_mirror.py            (then open http://localhost:8000 on the mirror screen)

One process, two listeners sharing the same app and state:
  - http://127.0.0.1:8000  the mirror page and the whole API, reachable from this computer only;
  - https://<LAN address>:8443  the phone's camera page only (every other path answers 404 there).
Phones allow the camera only on https pages, so a self-signed certificate for this computer's addresses is created
in artifacts/certs/ (git-ignored); the phone shows a one-time warning for it. The phone link (QR code) is shown on
the mirror when the camera is turned on.

Windows asks once whether Python may accept connections on the network: allow it for *private* networks. Phone and
computer must be on the same Wi-Fi, and that network must let devices reach each other (guest networks often block it).
Options: --port 8000 --phone-port 8443; env FASHION_LAN_IP to pick the address if the computer has several.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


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
    print(f"\nMirror page:  http://localhost:{port}   (open this on the mirror screen)", flush=True)
    print(f"Phone camera: https://{ip}:{phone_port}/phone   (scan the QR code on the mirror; addresses: {', '.join(ips)})\n",
          flush=True)
    tasks = [asyncio.create_task(local.serve()), asyncio.create_task(lan.serve())]
    done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    local.should_exit = lan.should_exit = True  # stopping one (Ctrl+C) stops both
    await asyncio.gather(*tasks, return_exceptions=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--phone-port", type=int, default=8443)
    a = ap.parse_args(argv)
    try:
        asyncio.run(serve(a.port, a.phone_port))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
