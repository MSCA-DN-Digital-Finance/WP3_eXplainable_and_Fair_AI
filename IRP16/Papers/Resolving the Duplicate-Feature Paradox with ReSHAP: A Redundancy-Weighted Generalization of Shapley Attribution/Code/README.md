# ReSHAP — Reproducibility Package

This folder contains all notebooks and data required to reproduce the experimental results
of the paper *"ReSHAP: Proportional Co-Möbius Redistribution for Correlated-Feature Attribution"*.
Each experiment is self-contained: run the notebook and the output figures are regenerated
in the same directory.

---

## Requirements

```
pip install numpy pandas scikit-learn xgboost lightgbm matplotlib openpyxl
```

Python 3.10+ recommended. All random seeds are fixed (seed 42 throughout).

---

## Datasets

All data files are in `datasets/`. No downloads are required.

| Dataset | File | Samples | A (feature) | B (feature) | Target |
|---|---|---|---|---|---|
| UCI Energy Efficiency | `ENB2012_data.xlsx` | 768 | X1 — Relative Compactness | X5 — Overall Height | Y1 — Heating Load |
| Ames Housing | `AmesHousing.csv` | 2 930 | Gr Liv Area | Overall Qual | SalePrice |
| Fish Market | `Fish.csv` | 158* | Length2 | Height | Weight |

\* 159 raw records; one zero-weight entry removed.

All experiments use an 80/20 train/test split (seed 42) and evaluate attributions on
50 randomly selected test points (or all test points if fewer than 50 are available).

Run `datasets/dataset_validation.ipynb` to verify every numerical claim in the paper's
dataset section against the actual files (all 30 checks should pass with ✓).

---

## Experiments

### Experiment 1 — Duplicate Feature

**Notebook:** `Experiment 1 Duplicate Feature/duplicate_feature_experiments.ipynb`

Tests the four XAI methods (SHAP, PartitionSHAP/Owen, WeightedSHAP, ReSHAP) when a
feature C is added as an **exact copy** of A. The B-drift metric measures how much B's
attribution changes when an irrelevant duplicate is introduced; the A/C group conservation
metric measures whether the combined attribution of {A, C} equals the original attribution
of A. Both metrics should be 0 for a method that is robust to duplicate features.
Results are shown for all three real datasets across 7 model families.

| Output figure | Contents |
|---|---|
| `duplicate_B_drift.png` | B attribution drift — 4 methods × 3 datasets heatmap |
| `duplicate_AC_group.png` | A/C group conservation — 4 methods × 3 datasets heatmap |

---

### Experiment 2 — Full Synthetic Sweep

**Notebook:** `Experiment 2 Full Synthetic Sweep/synthetic_gaussian_correlation_sweep.ipynb`

Sweeps the A–C correlation ρ from 0 to 1 on a **synthetic Gaussian dataset**
(N = 2 000, y = 2A + 3B + 1.2η, all features N(0,1), seed 42).
C is constructed as C = ρ·A + √(1−ρ²)·ε with 9 correlation levels:
[0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999, 1.0].
Results are averaged over 7 model families and 50 test points.

| Output figure | Contents |
|---|---|
| `synthetic_sweep_lines.png` | Line plot — B drift, A/C change, SHAP–ReSHAP difference vs empirical ρ |
| `synthetic_heatmaps_averaged.png` | Heatmap — B drift and A/C change, methods × 9 ρ values |

---

### Experiment 3 — Synthetic Sweep on Real Data

**Notebook:** `Experiment 3 Synthetic Sweep on Real Data/all_datasets_correlation_sweep.ipynb`

Applies the same ρ sweep to the three **real datasets**. C is constructed by
standardising A on the training set and blending with a standardised noise vector:
C = ρ·A_std + √(1−ρ²)·ε_std (training statistics only, ddof=0).
ρ ∈ [0.0, 0.1, …, 1.0]. Results averaged over 7 model families and 50 test points.

| Output figure | Contents |
|---|---|
| `energy_sweep_lines.png` | Energy Efficiency — B drift and A/C change vs empirical ρ |
| `ames_sweep_lines.png` | Ames Housing — B drift and A/C change vs empirical ρ |
| `fish_sweep_lines.png` | Fish Market — B drift and A/C change vs empirical ρ |

---

## Reproducing all results

Run the notebooks in order from the repository root:

```bash
jupyter nbconvert --to notebook --execute --inplace \
  "Experiment 1 Duplicate Feature/duplicate_feature_experiments.ipynb" \
  --ExecutePreprocessor.timeout=3600

jupyter nbconvert --to notebook --execute --inplace \
  "Experiment 2 Full Synthetic Sweep/synthetic_gaussian_correlation_sweep.ipynb" \
  --ExecutePreprocessor.timeout=3600

jupyter nbconvert --to notebook --execute --inplace \
  "Experiment 3 Synthetic Sweep on Real Data/all_datasets_correlation_sweep.ipynb" \
  --ExecutePreprocessor.timeout=3600

jupyter nbconvert --to notebook --execute --inplace \
  "datasets/dataset_validation.ipynb" \
  --ExecutePreprocessor.timeout=120
```

Experiments 1 and 3 each take roughly 20–40 minutes depending on hardware.
Experiment 2 takes roughly 15–25 minutes.
All output figures are saved at 180 DPI in the same directory as the notebook.
