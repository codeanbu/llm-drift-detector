"""Portable snapshots of successful test-suite responses."""

import json
from datetime import datetime, timezone
from pathlib import Path

from src.comparator import run_model

SUITE_PATH = Path(__file__).resolve().parents[1] / "prompts" / "test_suite.json"
BASELINE_TEMPERATURE = 0.0


def capture_baseline(model, suite, progress):
    outputs = []
    for index, item in enumerate(suite, start=1):
        output = run_model(item["prompt"], model, BASELINE_TEMPERATURE)
        outputs.append({**item, "output": output})
        progress(index / len(suite))
    return {
        "version": 1,
        "model": model,
        "temperature": BASELINE_TEMPERATURE,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "outputs": outputs,
    }


def load_baseline(data, suite):
    snapshot = json.loads(data)
    if not isinstance(snapshot, dict):
        raise ValueError("The baseline must be a JSON object.")
    entries = snapshot.get("outputs")
    if (snapshot.get("version") != 1 or snapshot.get("temperature") != BASELINE_TEMPERATURE
            or not isinstance(snapshot.get("model"), str) or not isinstance(entries, list)
            or len(entries) != len(suite)):
        raise ValueError("The file is not a compatible baseline snapshot.")
    for entry, item in zip(entries, suite):
        output = entry.get("output") if isinstance(entry, dict) else None
        if (not isinstance(output, dict)
                or any(entry.get(field) != item[field] for field in ("id", "prompt", "category"))
                or output.get("model") != snapshot["model"] or output.get("error") is not None
                or not isinstance(output.get("text"), str) or not output["text"].strip()
                or not isinstance(output.get("latency_seconds"), (int, float))
                or "total_tokens" not in output):
            raise ValueError("The snapshot contains incomplete responses or differs from the current test suite.")
    return snapshot
