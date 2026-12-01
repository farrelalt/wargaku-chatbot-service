"""Pencatatan log (kebutuhan F7): pertanyaan, konteks terambil, jawaban, konfigurasi, waktu respons."""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path


class QueryLogger:
    def __init__(self, path: Path, salt: str = "wargaku-bot") -> None:
        self.path = path
        self.salt = salt
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def session_hash(self, session_id: str | None) -> str | None:
        if not session_id:
            return None
        return hashlib.sha256((self.salt + session_id).encode()).hexdigest()[:12]

    def write(self, record: dict) -> None:
        record = dict(record, ts=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        line = json.dumps(record, ensure_ascii=False)
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
