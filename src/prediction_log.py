"""Append-only, idempotent prediction records for a forward-test ledger."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


_KEY_FIELDS = ("ticker", "as_of_date", "target_date", "model_version")


def _canonical(record: dict[str, Any]) -> bytes:
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _identity(record: dict[str, Any]) -> tuple[str, ...]:
    missing = [key for key in _KEY_FIELDS if key not in record]
    if missing:
        raise ValueError(f"prediction is missing idempotency fields: {missing}")
    return tuple(str(record[key]) for key in _KEY_FIELDS)


def load_records(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    records = []
    with p.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {p}:{line_number}") from exc
            supplied_hash = record.pop("row_hash", None)
            expected_hash = hashlib.sha256(_canonical(record)).hexdigest()
            if supplied_hash != expected_hash:
                raise ValueError(f"row hash mismatch at {p}:{line_number}")
            record["row_hash"] = supplied_hash
            records.append(record)
    return records


def append_predictions(path: str | Path, predictions: Iterable[dict[str, Any]]) -> int:
    """Append new predictions; identical reruns are no-ops, conflicts fail."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    existing = load_records(p)
    seen: dict[tuple[str, ...], str] = {}
    for old in existing:
        body = {k: v for k, v in old.items() if k != "row_hash"}
        seen[_identity(body)] = hashlib.sha256(_canonical(body)).hexdigest()

    pending: list[dict[str, Any]] = []
    for prediction in predictions:
        body = dict(prediction)
        body.pop("row_hash", None)
        identity = _identity(body)
        digest = hashlib.sha256(_canonical(body)).hexdigest()
        if identity in seen:
            if seen[identity] != digest:
                raise ValueError(f"conflicting prediction already logged for {identity}")
            continue
        seen[identity] = digest
        pending.append({**body, "row_hash": digest})

    if pending:
        with p.open("a", encoding="utf-8") as stream:
            for record in pending:
                stream.write(json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    return len(pending)
