
"""End-to-end baseline run on the synthetic benign task.

Supports:
- mock: fast synthetic harness validation
- esm2: real pretrained ESM-2 representation and zero-shot scoring

IMPORTANT:
The synthetic task has artificial labels and is only a plumbing test.
Its results are not biological evidence.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from .metrics import (
    auroc,
    cluster_bootstrap_ci,
    cluster_paired_bootstrap_diff,
    per_group_metric,
)
from .plm import ESM2Adapter, MockPLM
from .task import composition, family_split, make_synthetic, write_task_dirs

N_FAMILIES = 12
TEST_FAMILIES = list(range(6, 12))


def score_via_service(private_dir, ids, scores, work, name):
    pred = work / f"{name}_pred.json"
    pred.write_text(
        json.dumps({
            "ids": ids,
            "scores": [float(s) for s in scores],
        })
    )

    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "baim_eval.scorer",
            "--labels",
            str(private_dir / "test_labels.json"),
            "--pred",
            str(pred),
            "--state",
            str(private_dir / f"state_{name}.json"),
            "--max-calls",
            "1",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    return json.loads(out.stdout)


def build_plm(mode: str):
    if mode == "mock":
        return MockPLM(seed=42)

    if mode == "esm2":
        return ESM2Adapter(
                 checkpoint="facebook/esm2_t6_8M_UR50D",
                 revision="c731040fcd8d73dceaa04b0a8e6329b345b0f5df",
                 device="auto",
            )

    raise ValueError(f"Unknown PLM mode: {mode}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--plm",
        choices=["mock", "esm2"],
        default="mock",
        help="Use mock PLM or real ESM-2",
    )
    args = parser.parse_args()

    ds = make_synthetic(n_families=N_FAMILIES)
    train_idx, test_idx = family_split(ds, TEST_FAMILIES)

    work = Path(tempfile.mkdtemp(prefix="baim_run_"))
    public = work / "public"
    private = work / "private"

    write_task_dirs(
        ds,
        train_idx,
        test_idx,
        public,
        private,
    )

    plm = build_plm(args.plm)

    print(f"PLM mode: {args.plm}")
    print(f"PLM metadata: {plm.metadata()}")

    X_tr = np.array([
        composition(ds.seqs[i])
        for i in train_idx
    ])

    X_te = np.array([
        composition(ds.seqs[i])
        for i in test_idx
    ])

    print("Extracting training embeddings...")
    E_tr = np.array([
        plm.pooled_embedding(ds.seqs[i])
        for i in train_idx
    ])

    print("Extracting test embeddings...")
    E_te = np.array([
        plm.pooled_embedding(ds.seqs[i])
        for i in test_idx
    ])

    y_tr = ds.labels[train_idx]
    y_te = ds.labels[test_idx]

    ids_te = [
        ds.ids[i]
        for i in test_idx
    ]

    preds = {
        "random": np.random.default_rng(0).random(len(test_idx)),

        "classical_logreg": LogisticRegression(
            max_iter=1000
        ).fit(X_tr, y_tr).decision_function(X_te),

        "plm_zero_shot": np.array([
            plm.zero_shot_score(
                ds.wild_types[i],
                ds.seqs[i],
            )
            for i in test_idx
        ]),

        "plm_embedding_probe": LogisticRegression(
            max_iter=1000
        ).fit(E_tr, y_tr).decision_function(E_te),
    }

    groups = np.array([
        ds.families[i]
        for i in test_idx
    ])

    ref = preds["random"]

    print(
        f"\nTest items: {len(ids_te)} "
        f"from {len(TEST_FAMILIES)} held-out families"
    )
    print("Dataset: SYNTHETIC — not a biological result")
    print("Confidence intervals use family-level bootstrap.\n")

    for name, scores in preds.items():
        result = score_via_service(
            private,
            ids_te,
            scores,
            work,
            name,
        )

        _, lo, hi = cluster_bootstrap_ci(
            auroc,
            y_te,
            scores,
            groups,
        )

        family_scores = per_group_metric(
            auroc,
            y_te,
            scores,
            groups,
        )

        line = (
            f"{name:22s} "
            f"AUROC={result['auroc']:.3f} "
            f"family-CI=[{lo:.3f}, {hi:.3f}]"
        )

        if family_scores:
            values = list(family_scores.values())
            line += (
                f" per-family min/median/max="
                f"{min(values):.2f}/"
                f"{np.median(values):.2f}/"
                f"{max(values):.2f}"
            )

        if name != "random":
            diff, diff_lo, diff_hi = cluster_paired_bootstrap_diff(
                auroc,
                y_te,
                scores,
                ref,
                groups,
            )

            line += (
                f" diff={diff:+.3f} "
                f"[{diff_lo:+.3f}, {diff_hi:+.3f}]"
            )

        print(line)


if __name__ == "__main__":
    main()
