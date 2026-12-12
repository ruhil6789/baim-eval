# Evaluating Protein Language Models on a Benign Protein Stability Benchmark

## BAIM-Eval: BBC1 Case Study

### 1. Research Question

This case study evaluates how different modeling approaches predict experimental protein stability measurements on a benign, non-pathogen protein benchmark.

The central question is:

**Do pretrained protein language model representations provide useful predictive information beyond classical machine learning approaches?**

We compare four approaches:
- Classical Ridge regression.
- Classical Random Forest.
- ESM-2 zero-shot substitution scoring.
- ESM-2 embedding-based regression.

### 2. Dataset and Assay

We selected the ProteinGym assay:

`BBC1_YEAST_Tsuboyama_2023_1TG0`

The assay concerns the yeast protein BBC1 and measures protein stability using cDNA display proteolysis.

Dataset characteristics:
- 2,069 total variants.
- 1,084 single-mutant variants.
- 985 multiple-mutant variants.
- Reference sequence length: 64 amino acids.
- Primary prediction target: `DMS_score`.
- Secondary label: `DMS_score_bin`.

The primary task uses the continuous DMS score. The provided binary label is retained as a secondary dataset field.

Only single-mutant variants are included in the current modeling experiments.

### 3. Data Validation and Splitting

All variants were validated against the reference sequence and mutation identifiers.

The evaluation uses a position-grouped split to reduce leakage between mutations occurring at the same residue position.

| Split | Variants | Mutation positions |
|---|---:|---:|
| Train | 745 | 44 |
| Validation | 171 | 10 |
| Test | 168 | 10 |

The split is frozen and shared across the evaluated models.

This is a position-held-out evaluation within one protein, not a protein-family-held-out evaluation.

### 4. Evaluation Arms

**Classical Ridge Regression**

Uses substitution identity and physicochemical features, including hydrophobicity, charge and molecular volume changes. Mutation position is excluded.

**Classical Random Forest**

Uses the same engineered feature representation, with 300 estimators and a minimum leaf size of 3.

**ESM-2 Zero-Shot**

Uses `facebook/esm2_t6_8M_UR50D` with a pinned model revision. The score sums wild-type-context log-probability differences between mutant and wild-type residues.

This is an uncalibrated sequence-plausibility score, not a direct prediction of experimental stability.

**ESM-2 Embedding Probe**

Extracts mean-pooled last-layer residue embeddings from ESM-2 and trains a Ridge regression model on the training embeddings and experimental scores.

The embedding dimension is 320.

### 5. Test-Set Results

All four approaches were evaluated on the same 168 held-out variants.

| Model | Spearman | MAE | RMSE |
|---|---:|---:|---:|
| Random Forest | 0.5618 | 0.7486 | 0.9440 |
| ESM-2 embedding + Ridge | 0.4886 | 0.8388 | 1.0908 |
| Classical Ridge | 0.4816 | 0.8083 | 0.9975 |
| ESM-2 zero-shot | 0.2303 | 4.0078 | 4.2927 |

The zero-shot MAE and RMSE should not be compared directly with the regression models because its raw scores are not calibrated to the experimental DMS score scale. Spearman correlation is the more appropriate comparison for this arm.

### 6. Statistical Comparison

We performed a position-clustered bootstrap with 10,000 resamples and random seed 42.

The bootstrap resamples held-out mutation positions rather than treating every variant as an independent observation.

| Model | Spearman | 95% bootstrap CI |
|---|---:|---:|
| Random Forest | 0.5618 | [0.3728, 0.7069] |
| ESM-2 embedding | 0.4886 | [0.2253, 0.7098] |
| Classical Ridge | 0.4816 | [0.1592, 0.7075] |
| ESM-2 zero-shot | 0.2303 | [-0.1250, 0.4960] |

Paired bootstrap comparisons:

| Comparison | Difference in Spearman | 95% CI |
|---|---:|---:|
| Random Forest − ESM-2 embedding | +0.0732 | [-0.1248, +0.2959] |
| Random Forest − Classical Ridge | +0.0802 | [-0.0429, +0.2783] |
| ESM-2 embedding − Classical Ridge | +0.0069 | [-0.1414, +0.1586ESM-2 embedding − Zero-shot | +0.2583 | [-0.1389, +0.7112] |
| Classical Ridge − Zero-shot | +0.2513 | [-0.2127, +0.7193] |

All paired confidence intervals include zero.

These results do not establish statistically significant differences between the evaluated approaches.

The bootstrap analysis is exploratory because the test set contains only 10 held-out mutation-position clusters.

### 7. Interpretation

Three observations stand out:

1. The Random Forest achieved the highest observed test-set Spearman correlation.
2. ESM-2 embedding regression performed comparably to classical Ridge regression.
3. ESM-2 zero-shot scoring showed weaker rank correlation on this assay than the embedding-based approach.

The results suggest that pretrained protein representations may contain useful information for experimental stability prediction, but their value depends on the evaluation setup and downstream modeling approach.

The current experiment does not demonstrate that PLMs outperform classical machine learning.

### 8. Limitations

- Only one protein assay has been evaluated.
- The test set contains 10 held-out mutation-position clusters.
- The split is position-held-out, not family-held-out.
- The zero-shot score is not calibrated to experimental stability measurements.
- The current results do not establish generalization across protein families or assay types.
- No multiple-comparison correction has been applied.
- Bootstrap confidence intervals may be unstable with so few clusters.

### 9. Reproducibility

The experiment uses a shared frozen split and a pinned ESM-2 model revision.

Relevant outputs are stored under:

- `results/bbc1_classical/`
- `results/bbc1_classical_test/`
- `results/bbc1_esm2_zero_shot/`
- `results/bbc1_esm2_embedding_probe/`
- `results/bbc1_statistical_comparison/`

Relevant execution scripts are stored under `scripts/`.

The full test suite currently passes: **22 tests passed**.

### 10. Conclusion and Next Research Step

This case study establishes an initial reproducible comparison between classical machine learning and pretrained protein language model approaches on a benign protein stability task.

The next priority is to expand evaluation across multiple independently selected benign protein assays, preserve leakage-resistant splits, and assess whether the observed results generalize beyond a single protein.

BAIM-Eval will use these experiments as a foundation for evaluating how access to biological AI models changes the predictive capabilities of AI systems.
