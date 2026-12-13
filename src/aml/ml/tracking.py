"""Minimal experiment tracking: every run is saved as one JSON file you can diff and compare."""
import json
import time
import uuid
from pathlib import Path
from typing import Any


def log_run(runs_dir: Path, name: str, params: dict[str, Any], metrics: dict[str, float]) -> Path:
    """Write one run record and return its path."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"{name}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    record = {
        "run_id": run_id,
        "name": name,
        "timestamp": time.time(),
        "params": params,
        "metrics": metrics,
    }
    path = runs_dir / f"{run_id}.json"
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return path
