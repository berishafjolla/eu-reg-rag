"""Append-only log in which each record carries the hash of the one before it."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

START = "0" * 64


def digest(record: dict) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def append(path: Path, event: dict) -> dict:
    records = read(path)
    record = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "event": event,
        "previous": records[-1]["hash"] if records else START,
    }
    record["hash"] = digest(record)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def verify(path: Path) -> int | None:
    """Return the position of the first broken record (from 1), or None if the chain is intact."""
    previous = START
    for i, record in enumerate(read(path), 1):
        body = {k: v for k, v in record.items() if k != "hash"}
        if record.get("previous") != previous or record.get("hash") != digest(body):
            return i
        previous = record["hash"]
    return None
