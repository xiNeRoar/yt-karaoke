"""Windows-safe atomic JSON writer shared by separator.py, worker.py, lyrics_worker.py, and storage.py.

On Windows NTFS, os.replace(tmp, target) raises PermissionError if a concurrent reader
or antivirus scanner briefly holds target open. Using a thread-unique temp filename and
retrying os.replace guarantees zero temp-file collisions and zero torn/0-byte reads.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path


def write_json_atomic(path: Path, payload: dict, stamp_updated_at: bool = True) -> None:
    if stamp_updated_at:
        payload["updated_at"] = time.time()
    text = json.dumps(payload, ensure_ascii=False)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.{time.monotonic_ns()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    try:
        for attempt in range(25):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt < 24:
                    time.sleep(min(0.03, 0.004 * (attempt + 1)))
                else:
                    raise
    finally:
        if tmp.exists():
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass


def acquire_lock_with_heartbeat(
    lock: threading.Lock,
    status_file: Path,
    heartbeat_interval: float = 25.0,
    queued_stage_text: str | None = None,
) -> None:
    """Acquire a worker lock while refreshing status_file.updated_at so monitors never false-alarm on normal queue waits."""
    while not lock.acquire(timeout=heartbeat_interval):
        try:
            if status_file.exists():
                cur = json.loads(status_file.read_text(encoding="utf-8"))
                if cur.get("status") in ("queued", "running", "downloading", "separating", "finalizing"):
                    if queued_stage_text:
                        cur["stage_text"] = queued_stage_text
                    write_json_atomic(status_file, cur)
        except Exception:
            pass


def prewarm_file_page_cache(
    path: Path,
    min_bytes: int = 64 * 1024 * 1024,
    chunk_bytes: int = 8 * 1024 * 1024,
) -> int:
    """Sequentially warm a large model file into the OS page cache using a single bounded buffer.

    Under heavy host disk contention, frameworks like PyTorch/CTranslate2 perform small QD=1
    synchronous reads or mmap faults that get starved; large sequential readinto() triggers OS
    read-ahead with only `chunk_bytes` (default 8 MB) of process RAM.
    """
    try:
        if not path.is_file():
            return 0
        size = path.stat().st_size
        if size < min_bytes:
            return 0
        buf = bytearray(min(max(65536, chunk_bytes), size))
        mv = memoryview(buf)
        total = 0
        with path.open("rb") as fh:
            while True:
                n = fh.readinto(mv)
                if not n:
                    break
                total += n
        return total
    except OSError:
        return 0
