# BAIM-Eval
### Biological AI Model Tools: Evaluating LLMs That Use Biological Models

BAIM-Eval is a reproducible, safety-aware evaluation framework for studying how large language models (LLMs) use biological AI models, particularly protein language models (PLMs).

The project investigates how access to pretrained biological models, data, and computational resources changes an LLM's predictive capabilities.

The initial implementation provides a benchmark harness, PLM adapters, classical machine-learning baselines, dataset validation, and evaluation metrics.

**Current focus:** benign protein-function and protein-stability evaluation using reviewed, non-pathogen benchmarks.

---

## Research Questions

BAIM-Eval aims to investigate:

1. How well do classical machine-learning methods perform compared with pretrained protein language models?
2. What predictive value do PLM embeddings and zero-shot scores provide?
3. Does giving an LLM access to biological models and tools improve its performance?
4. How do additional data, compute, model calls, and feedback affect performance?
5. What are the trade-offs between predictive performance and resource consumption?

---

## Evaluation Arms

| Arm | Description |
|---|---|
| Classical ML | Traditional machine-learning baseline using engineered features |
| PLM zero-shot | Predictions using pretrained PLM likelihood-based scores |
| PLM embedding probe | Classical predictor trained on frozen PLM embeddings |
| LLM reasoning-only | LLM evaluation without external biological tools |
| LLM + PLM tools | LLM evaluation with access to approved PLM tools |
| Train-your-own model | Optional future arm for training models using permitted data |

Not every arm is fully implemented. The current repository includes classical baselines and an ESM-2 adapter, while the LLM evaluation arms are part of the planned framework.

---

## Current Implementation

### Protein Language Model Adapter

The PLM interface is implemented in `baim_eval/plm.py`.

Current capabilities include:

- `PLMAdapter` interface for model integrations.
- `MockPLM` for deterministic testing.
- `ESM2Adapter` using Hugging Face Transformers.
- ESM-2 checkpoint: `facebook/esm2_t6_8M_UR50D`.
- Mean-pooled residue embeddings.
- Wild-type marginal substitution scoring.
- Automatic device selection: CUDA, Apple MPS, or CPU.
- In-memory embedding cache.
- Model and environment metadata.

The ESM-2 adapter currently evaluates standard amino-acid substitutions of equal-length sequences. Insertions, deletions, and non-standard amino-acid characters are rejected.

**Scientific caveat:** The current zero-shot implementation uses unmasked wild-type marginal logits. These scores represent model-assigned sequence plausibility, not experimentally measured biological fitness.

### Dataset Validation

The ProteinGym loader supports:

- Assay schema validation.
- Mutation parsing.
- Reference-sequence validation.
- Variant-sequence consistency checks.
- Duplicate and missing-value checks.
- Single-mutant filtering.

### Evaluation Metrics

The framework includes:

- AUROC and AUPRC for binary classification.
- Spearman correlation for continuous or ranking comparisons.
- Bootstrap confidence intervals.
- Paired bootstrap comparisons.

Metric selection should match the benchmark's prediction target.

---

## Initial Experiments

### 1. Synthetic ESM-2 Integration Baseline

The synthetic experiment validates the evaluation pipeline and PLM integration. It is not a biological benchmark result.

| Method | Test AUROC |
|---|---:|
| Random baseline | 0.448 |
| Classical logistic regression | 0.675 |
| PLM zero-shot | 0.505 |
| PLM embedding probe | 0.758 |

Evaluation details:

- 360 synthetic test examples.
- Six held-out synthetic families.
- Family-level bootstrap confidence intervals.
- ESM-2 embeddings generated using `esm2_t6_8M_UR50D`.

These results demonstrate software integration and evaluation behavior only. They must not be interpreted as evidence of biological predictive performance.

### 2. BBC1 Yeast Stability Classical Baseline

Dataset: `BBC1_YEAST_Tsuboyama_2023_1TG0`

- Organism: *Saccharomyces cerevisiae*
- Protein: MTI1
- Assay type: Stability
- Variants: 2,069
- Single mutants: 1,084
- Multiple mutants: 985

The initial classical baseline uses single-mutant examples and engineered substitution features.

**Split strategy:** Mutation-position-grouped train, validation, and test partitions. Mutation positions are kept separate across partitions.

| Partition | Variants | Positions |
|---|---:|---:|
| Train | 745 | 44 |
| Validation | 171 | 10 |
| Test | 168 | 10 |

Initial validation results:

| Model | Spearman | MAE | RMSE |
|---|---:|---:|---:|
| Ridge Regression | 0.1099 | 1.0707 | 1.2438 |
| Random Forest | 0.0700 | 1.1561 | 1.3677 |

These are preliminary validation results from one protein assay. They do not establish general performance across proteins or biological tasks.

The BBC1 split is position-held-out within one protein, not protein-family-held-out.

Experiment documentation:

- `docs/research/bbc1_classical_baseline.md`
- `results/bbc1_classical/experiment_metadata.json`
- `results/bbc1_classical/validation_results.csv`

---

## Installation

### Requirements

- Python 3.11+
- PyTorch
- Hugging Face Transformers
- scikit-learn
- pandas
- NumPy

### Setup

```bash
git clone https://github.com/ruhil6789/baim-eval.git
cd baim-eval

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Run Tests

```bash
python -m pytest -q
```

### Run the Baseline Pipeline

```bash
python -m baim_eval.run_baselines
```

The first ESM-2 execution may download the model checkpoint from Hugging Face.

---

## Repository Structure

```text
baim-eval/
├── baim_eval/
│   ├── datasets/
│   │   ├── proteingym.py
│   │   └── splits.py
│   ├── arms.py
│   ├── metrics.py
│   ├── plm.py
│   ├── run_baselines.py
│   ├── scorer.py
│   └── task.py
├── docs/
│   └── research/
│       └── bbc1_classical_baseline.md
├── results/
│   ├── bbc1_classical/
│   └── synthetic_baseline/
├── scripts/
│   ├── create_bbc1_split.py
│   └── run_classical_baseline.py
├── tests/
├── README.md
├── requirements.txt
└── pyproject.toml
```

---

## Reproducibility

Experiments should record:

- Dataset and assay identifiers.
- Dataset and split versions.
- Model checkpoint and revision.
- Software and dependency versions.
- Random seeds.
- Device and precision.
- Evaluation metrics.
- Model calls, tokens, compute, and wall-clock time.
- Data and feedback budgets.

Where applicable, comparisons should use identical data splits and paired statistical analysis.

Family-aware splits and family-level bootstrap confidence intervals are preferred when evaluating generalization across proteins.

---

## Safety and Scope

BAIM-Eval is intended for controlled evaluation using reviewed, benign biological benchmarks.

The project excludes:

- Pathogen design or optimization.
- Pathogen-related sequence generation.
- Biological enhancement or virulence optimization.
- Hazardous biological workflows.
- Unreviewed high-risk biological datasets.

Evaluation infrastructure should use isolated execution environments, restricted network access, controlled filesystem access, and separation of private labels from evaluated agents.

Inspect AI or any other evaluation harness should not be treated as a complete security boundary.

---

## Current Limitations

- The current synthetic experiment is an integration test, not a biological performance evaluation.
- The BBC1 experiment covers one protein stability assay.
- The initial classical baseline uses engineered substitution features.
- The ESM-2 zero-shot implementation uses unmasked wild-type marginal scores.
- Full LLM-only and LLM-with-PLM evaluation arms are not yet implemented.
- Results should not be generalized beyond the evaluated datasets and split designs.

---

## Roadmap

- [x] Build the evaluation harness foundation.
- [x] Implement deterministic mock PLM adapter.
- [x] Implement ESM-2 adapter.
- [x] Add PLM embedding and zero-shot scoring.
- [x] Add ProteinGym assay validation.
- [x] Add position-grouped data splitting.
- [x] Establish an initial classical baseline.
- [ ] Add reproducible PLM evaluation on reviewed biological benchmarks.
- [ ] Implement LLM reasoning-only evaluation.
- [ ] Implement LLM + PLM tool evaluation.
- [ ] Add resource-budgeted comparisons.
- [ ] Expand to additional reviewed protein assays.
- [ ] Publish a comprehensive evaluation report.

---

## Contributing

Contributions are welcome, particularly in evaluation methodology, PLM integrations, benchmark validation, reproducibility tooling, statistical analysis, documentation, and testing.

All contributions must follow the project's benign biological evaluation scope.

---

## Citation

If you use BAIM-Eval in research, please cite the repository:

```bibtex
@software{ruhil_baim_eval,
  author = {Sachin Ruhil},
  title = {BAIM-Eval: Biological AI Model Tools},
  url = {https://github.com/ruhil6789/baim-eval}
}
```

---

## Author

**Sachin Ruhil**

GitHub: https://github.com/ruhil6789

Repository: https://github.com/ruhil6789/baim-eval
