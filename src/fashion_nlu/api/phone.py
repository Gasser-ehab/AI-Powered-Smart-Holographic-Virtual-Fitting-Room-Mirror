"""Phone as the mirror's built-in camera (demo integration layer).

A phone mounted in the mirror opens https://<laptop LAN address>:<PHONE_PORT>/phone?t=<token> and streams JPEG frames
of the person standing in front of the mirror. The mirror page (on the laptop, http://localhost:8000) shows the
latest frame live and takes one of them as the photo when the person asks to try something on.

Privacy rules enforced here:
- Frames are accepted only while the mirror has the person's consent (`enabled`) AND the mirror page is open
  (it polled within VIEWER_TIMEOUT_S); otherwise they are dropped and the phone is told to pause.
- Only the latest frame is kept, in memory; turning the camera off clears it. Nothing is written to disk.
- The phone needs a random token that is shown only on the mirror screen (QR code), so other devices on the
  Wi-Fi cannot send pictures to the mirror.
"""

from __future__ import annotations

import ipaddress
import os
import secrets
import socket
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

MAX_FRAME_BYTES = 2 * 1024 * 1024
VIEWER_TIMEOUT_S = 10.0   # the mirror page polls frames many times a second; silence means it was closed
PHONE_SEEN_S = 3.0        # "phone connected" if it sent a frame or asked for its state this recently


@dataclass
class _Config:
    port: Optional[int] = None     # HTTPS port the phone uses; None when only the local server runs
    lan_ip: Optional[str] = None


CONFIG = _Config()


def configure(port: Optional[int], lan_ip: Optional[str]) -> None:
    CONFIG.port, CONFIG.lan_ip = port, lan_ip


class PhoneLink:
    def __init__(self) -> None:
        self.token = secrets.token_urlsafe(16)
        self._lock = threading.Lock()
        self.enabled = False
        self.frame: Optional[bytes] = None
        self.seq = 0
        self.viewer_seen = 0.0
        self.phone_seen = 0.0

    def check(self, token: Optional[str]) -> bool:
        return bool(token) and secrets.compare_digest(token, self.token)

    def live(self, now: Optional[float] = None) -> bool:
        now = time.monotonic() if now is None else now
        return self.enabled and now - self.viewer_seen < VIEWER_TIMEOUT_S

    def set_enabled(self, on: bool) -> None:
        with self._lock:
            self.enabled = on
            if on:
                self.viewer_seen = time.monotonic()
            else:
                self.frame = None  # nothing of the person is kept once the camera is off

    def put(self, data: bytes) -> bool:
        """Store a frame from the phone; False (frame dropped) unless the mirror is live."""
        with self._lock:
            self.phone_seen = time.monotonic()
            if not self.live(self.phone_seen):
                self.frame = None
                return False
            self.frame, self.seq = data, self.seq + 1
            return True

    def touch_phone(self) -> bool:
        with self._lock:
            self.phone_seen = time.monotonic()
            return self.live(self.phone_seen)

    def get(self, after: int) -> tuple[int, Optional[bytes]]:
        """Latest frame if newer than `after` (called by the mirror page; also its heartbeat)."""
        with self._lock:
            self.viewer_seen = time.monotonic()
            if self.frame is not None and self.seq > after:
                return self.seq, self.frame
            return self.seq, None

    def phone_connected(self) -> bool:
        return time.monotonic() - self.phone_seen < PHONE_SEEN_S


LINK = PhoneLink()


def phone_url() -> Optional[str]:
    if not CONFIG.port or not CONFIG.lan_ip:
        return None
    return f"https://{CONFIG.lan_ip}:{CONFIG.port}/phone?t={LINK.token}"


def qr_svg(text: str) -> Optional[str]:
    try:
        import segno
    except ImportError:
        return None
    return segno.make(text, error="m").svg_inline(scale=5, border=2, dark="#000", light="#fff")


# ---------------------------------------------------------------------- network address and certificate
def lan_ip() -> str:
    """Address of the interface with the default route (env FASHION_LAN_IP overrides). No packet is sent."""
    if os.environ.get("FASHION_LAN_IP"):
        return os.environ["FASHION_LAN_IP"]
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def all_ipv4() -> list[str]:
    ips = {lan_ip(), "127.0.0.1"}
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    return sorted(ips)


def ensure_certificate(folder: Path, ips: list[str]) -> tuple[Path, Path]:
    """Self-signed certificate for this laptop's addresses (phones allow the camera only over HTTPS).

    Regenerated when an address is missing (e.g. a different Wi-Fi). The phone shows a one-time warning because no
    authority signed it. Kept in artifacts/ (git-ignored); it protects only this local demo link."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID
    import datetime as dt

    cert_path, key_path = folder / "mirror-cert.pem", folder / "mirror-key.pem"
    if cert_path.exists() and key_path.exists():
        cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
        try:
            san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
            have = {str(a) for a in san.get_values_for_type(x509.IPAddress)}
        except x509.ExtensionNotFound:
            have = set()
        if set(ips) <= have and cert.not_valid_after_utc > dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=7):
            return cert_path, key_path
    folder.mkdir(parents=True, exist_ok=True)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Smart mirror (local demo, self-signed)")])
    now = dt.datetime.now(dt.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - dt.timedelta(minutes=5))
            .not_valid_after(now + dt.timedelta(days=365))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")] +
                                                       [x509.IPAddress(ipaddress.ip_address(i)) for i in ips]),
                           critical=False)
            .sign(key, hashes.SHA256()))
    key_path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                           serialization.NoEncryption()))
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return cert_path, key_path
