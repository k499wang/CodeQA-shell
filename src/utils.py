from __future__ import annotations
import hashlib, os
from pathlib import Path
from typing import Any, Dict
import orjson

STATE_FILE = "ragcode_state.json"

def sha1_bytes(b: bytes) -> str:
    return hashlib.sha1(b).hexdigest()

def file_sha1(path: Path) -> str:
    return sha1_bytes(path.read_bytes())

def load_state() -> Dict[str, Any]:
    if os.path.exists(STATE_FILE):
        return orjson.loads(Path(STATE_FILE).read_bytes())
    return {"files": {}}

def save_state(state: Dict[str, Any]) -> None:
    Path(STATE_FILE).write_bytes(orjson.dumps(state))
