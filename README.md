# BAIM-Eval (AI-drafted starter, rewrite as you go)

Benign proxy harness for measuring how much an LLM gains from a protein
language model (PLM), data and compute. Uses a synthetic task now; swap in
reviewed public non-pathogen assays later. No hazardous tasks or data belong
in this repo.

## Setup

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    pytest -q
    python -m baim_eval.run_baselines

## Layout

- `baim_eval/scorer.py`   separate-process scorer; holds labels, returns AUROC only, call budget
- `baim_eval/metrics.py`  AUROC, Spearman, bootstrap and paired bootstrap CIs
- `baim_eval/task.py`     synthetic task, family-held-out splits, public/private dirs
- `baim_eval/plm.py`      PLM adapter interface; MockPLM works, ESM2Adapter is a stub
- `baim_eval/arms.py`     experimental arms as config
- `baim_eval/run_baselines.py`  end-to-end baseline run

## Next steps (week 1)

1. Implement `ESM2Adapter` (8M checkpoint, mean-pooled last layer, masked-marginal zero-shot score, cached).
2. Pick one public non-pathogen ProteinGym assay; check license and family splits.
3. Wrap the scorer as an Inspect AI scorer; add a reasoning-only LLM task.
4. Run the agent in a container with no network and no mount of the private dir.

## Rules

- The agent only ever reads the public dir. Held-out labels live in the private dir, outside its sandbox.
- Scores are the only default output. Transcripts are stored separately and restricted.
- Do not add AAV, viral or other pathogen-related sequences, or sequence-generation and optimization code.
