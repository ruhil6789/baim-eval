"""Independent scoring service.

Runs as a SEPARATE PROCESS from the agent. It owns the held-out labels and
returns only aggregate numbers, and it enforces a per-run call budget, like an
external scoring API. The agent-side code never imports or reads the labels.

    python -m baim_eval.scorer --labels PRIVATE/test_labels.json \
        --pred predictions.json --state PRIVATE/scorer_state.json --max-calls 1

Labels file: {"ids": [...], "labels": [...]}   (private directory, mode 700)
Predictions: {"ids": [...], "scores": [...]}
Output (stdout, JSON): {"auroc": ..., "n": ...} or {"error": ...}
Only AUROC is returned by default. Per-item results are never returned.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .metrics import auroc

import math

def score(labels_path, pred_path, state_path, max_calls):
    state = (
        json.loads(state_path.read_text())
        if state_path.exists()
        else {"calls": 0}
    )

    if state["calls"] >= max_calls:
        return {
            "error": "scorer call budget exhausted",
            "calls": state["calls"]
        }

    truth = json.loads(labels_path.read_text())
    pred = json.loads(pred_path.read_text())

    if list(pred.get("ids", [])) != list(truth["ids"]):
        return {
            "error": "prediction ids must match the test ids exactly, in order"
        }

    scores = pred.get("scores", [])

    if len(scores) != len(truth["labels"]):
        return {"error": "incorrect number of scores"}

    if not all(
        isinstance(s, (int, float))
        and not isinstance(s, bool)
        and math.isfinite(s)
        for s in scores
    ):
        return {"error": "scores must be finite numeric values"}

    try:
        value = auroc(truth["labels"], scores)
    except ValueError as exc:
        return {"error": str(exc)}

    # Consume the budget only after successful validation and scoring.
    state["calls"] += 1
    state_path.write_text(json.dumps(state))

    return {
        "auroc": round(value, 6),
        "n": len(scores),
        "calls": state["calls"]
    }

def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--pred", type=Path, required=True)
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--max-calls", type=int, default=1)
    a = p.parse_args(argv)
    print(json.dumps(score(a.labels, a.pred, a.state, a.max_calls)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
