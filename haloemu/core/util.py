"""Small shared CLI/file helpers."""

from __future__ import annotations

import hashlib
import json
import os
import socket
from pathlib import Path


def parse_int_list(spec: str) -> list[int]:
    """Parse ``"1-8,12,20-22"`` into a sorted, de-duplicated int list."""
    out: set[int] = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return sorted(out)


def sha256_file(path) -> str:
    """Streaming SHA-256 of one file (1 MiB blocks)."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_json(payload, path, *, indent=2) -> None:
    """Write JSON through a same-directory temporary + ``os.replace``.

    The temporary name carries host and pid so concurrent writers on a
    shared filesystem cannot collide; the replace is atomic on POSIX.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f"{path.name}.tmp.{socket.gethostname()}.{os.getpid()}"
    )
    try:
        temporary.write_text(json.dumps(payload, indent=indent) + "\n")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
