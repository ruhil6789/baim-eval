# BBC1 Classical ML Baseline — Experiment 001

## Objective

Establish a classical machine-learning baseline for predicting protein stability using single amino-acid substitutions from the BBC1 ProteinGym assay.

## Dataset

- Assay: BBC1_YEAST_Tsuboyama_2023_1TG0
- Protein: Myosin tail region-interacting protein MTI1
- Organism: Saccharomyces cerevisiae
- Total validated single mutants: 1,084
- Prediction target: DMS_score

## Experimental Design

Position-grouped split, random seed 42:

| Split | Variants |
|---|---:|
| Training | 745 |
| Validation | 171 |
| Test | 168 |

The test set was not used.

Features included:
- Amino-acid substitution identity.
- Hydrophobicity change.
- Charge change.
- Molecular volume change.
- Wild-type and alternative residue properties.

Residue position was excluded.

## Models

1. Ridge Regression (alpha=10.0)
2. Random Forest (300 estimators, min_samples_leaf=3, random_state=42)

## Validation Results

| Model | Spearman | MAE | RMSE |
|---|---:|---:|---:|
| Ridge | 0.109920 | 1.070668 | 1.243779 |
| Random Forest | 0.070031 | 1.156054 | 1.367665 |

## Initial Findings

Ridge Regression performed better than Random Forest across all three validation metrics.

Both models showed weak ranking performance, suggesting that position-independent amino-acid substitution features alone do not adequately capture the sequence and structural context associated with BBC1 stability.

These results establish the initial classical baseline for subsequent comparisons with pretrained protein language models.

## Limitations

- Results are from one protein assay.
- Evaluation measures generalization to unseen mutation positions within BBC1.
- It does not establish generalization across protein families.
- Confidence intervals have not yet been calculated.
- The test set remains untouched.

## Reproducibility

- Results CSV: `results/bbc1_classical/validation_results.csv`
- Experiment metadata: `results/bbc1_classical/experiment_metadata.json`
- Split files: `data/proteingym/processed/bbc1_splits/`
- Experiment ID: BBC1-CLASSICAL-001
- Status: Initial validation baseline established.
