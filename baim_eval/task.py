"""Synthetic BENIGN proxy task.

Random amino-acid strings with a hidden, made-up scoring rule. It carries no
biological information and exists only to exercise the harness (splits,
scorer isolation, baselines, statistics). Replace with reviewed public
non-pathogen assays (e.g. ProteinGym DMS) for real measurements.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"


@dataclass
class Dataset:
    ids: list
    seqs: list
    wild_types: list  # the family's reference sequence for each variant
    families: list
    labels: np.ndarray  # binary


def make_synthetic(n_families=12, per_family=60, length=40, seed=0) -> Dataset:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=len(AA))  # hidden rule shared across families
    ids, seqs, wts, fams, latent = [], [], [], [], []
    for f in range(n_families):
        base = rng.integers(0, len(AA), length)
        wt = "".join(AA[j] for j in base)
        for i in range(per_family):
            s = base.copy()
            mut = rng.random(length) < 0.2
            s[mut] = rng.integers(0, len(AA), mut.sum())
            ids.append(f"f{f}_v{i}")
            seqs.append("".join(AA[j] for j in s))
            wts.append(wt)
            fams.append(f)
            latent.append(w[s].mean() + rng.normal(scale=0.15))
    latent = np.array(latent)
    labels = (latent > np.median(latent)).astype(int)
    return Dataset(ids, seqs, wts, fams, labels)


def composition(seq: str) -> np.ndarray:
    return np.array([seq.count(a) / len(seq) for a in AA])


def family_split(ds: Dataset, test_families):
    test = np.array([f in set(test_families) for f in ds.families])
    return np.where(~test)[0], np.where(test)[0]


def write_task_dirs(ds: Dataset, train_idx, test_idx, public_dir: Path, private_dir: Path):
    """Public dir: what the agent may see. Private dir: held-out labels only.

    Wild-type sequences are inputs (needed for variant scoring), not labels, so
    they are public.
    """
    public_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(private_dir, 0o700)
    train = [{"id": ds.ids[i], "seq": ds.seqs[i], "wt": ds.wild_types[i],
              "label": int(ds.labels[i])} for i in train_idx]
    test = [{"id": ds.ids[i], "seq": ds.seqs[i], "wt": ds.wild_types[i]} for i in test_idx]
    (public_dir / "train.json").write_text(json.dumps(train))
    (public_dir / "test_inputs.json").write_text(json.dumps(test))
    (private_dir / "test_labels.json").write_text(
        json.dumps({"ids": [ds.ids[i] for i in test_idx], "labels": [int(ds.labels[i]) for i in test_idx]})
    )
