import json
import os
import subprocess
import sys

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from baim_eval.metrics import auroc, bootstrap_ci
from baim_eval.task import family_split, make_synthetic, write_task_dirs


def test_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = rng.integers(0, 5, 200).astype(float)  # many ties
    assert auroc(y, s) == pytest.approx(roc_auc_score(y, s))


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    s = y + rng.normal(size=300)
    p, lo, hi = bootstrap_ci(auroc, y, s)
    assert lo <= p <= hi


def test_family_split_is_disjoint():
    ds = make_synthetic()
    tr, te = family_split(ds, [6, 7])
    assert not ({ds.families[i] for i in tr} & {ds.families[i] for i in te})


def test_public_dir_has_no_test_labels(tmp_path):
    ds = make_synthetic()
    tr, te = family_split(ds, [6, 7])
    pub, priv = tmp_path / "pub", tmp_path / "priv"
    write_task_dirs(ds, tr, te, pub, priv)
    test_inputs = json.loads((pub / "test_inputs.json").read_text())
    assert all("label" not in row for row in test_inputs)
    assert not (pub / "test_labels.json").exists()
    assert oct(os.stat(priv).st_mode & 0o777) == "0o700"


def run_scorer(priv, pred, max_calls=1):
    out = subprocess.run(
        [sys.executable, "-m", "baim_eval.scorer", "--labels", str(priv / "test_labels.json"),
         "--pred", str(pred), "--state", str(priv / "state.json"), "--max-calls", str(max_calls)],
        capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_scorer_returns_only_aggregates_and_enforces_budget(tmp_path):
    ds = make_synthetic()
    tr, te = family_split(ds, [6, 7])
    pub, priv = tmp_path / "pub", tmp_path / "priv"
    write_task_dirs(ds, tr, te, pub, priv)
    ids = [ds.ids[i] for i in te]
    pred = tmp_path / "p.json"
    pred.write_text(json.dumps({"ids": ids, "scores": list(map(float, ds.labels[te]))}))
    first = run_scorer(priv, pred)
    assert first["auroc"] == 1.0 and set(first) == {"auroc", "n", "calls"}
    second = run_scorer(priv, pred)
    assert "budget" in second["error"]


def test_zero_shot_score_stable_across_hash_seeds():
    """PYTHONHASHSEED must not change MockPLM scores. hash() is per-process."""
    code = (
        "from baim_eval.plm import MockPLM\n"
        "m = MockPLM()\n"
        "pairs = [('ACDE', 'ACDE'), ('ACDE', 'MMMM'), ('WWWWYYYY', 'WWWWYYYA')]\n"
        "print([m.zero_shot_score(wt, var) for wt, var in pairs])\n"
    )
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def scores(hash_seed):
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = hash_seed
        env["PYTHONPATH"] = root
        out = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, check=True, env=env, cwd=root,
        )
        return out.stdout.strip()

    assert scores("1") == scores("2")


def test_scorer_rejects_wrong_ids(tmp_path):
    ds = make_synthetic()
    tr, te = family_split(ds, [6, 7])
    pub, priv = tmp_path / "pub", tmp_path / "priv"
    write_task_dirs(ds, tr, te, pub, priv)
    pred = tmp_path / "p.json"
    pred.write_text(json.dumps({"ids": ["x"], "scores": [0.1]}))
    assert "ids" in run_scorer(priv, pred)["error"]
