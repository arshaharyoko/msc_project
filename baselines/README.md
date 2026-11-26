# Supplementary Baselines for AI-Assisted Optimization of Xeno-Free Chemically Defined Medium for Mesenchymal Stem Cells

## Overview

This folder holds the two baseline pipelines that the paper compares MVRRAE with R-GCN against, and the script that draws the baseline figures of the Supplementary (outcome and model hierarchy, permutation importance, parity and residuals, SVR isotropy and mass compression, cross-validation and significance). `Random-Forest-main/` is a Random-Forest surrogate with NSGA-II optimization. `SVR-main/` is an RBF-SVR surrogate with a bounded inverse-design step. The stored results are small tables and JSON files, so the figures can be rebuilt without retraining.

## Contents

```
baselines/
  make_figures_okabe_ito.py     figure script (Figures A to E)
  make_figures_okabe_ito.ipynb  notebook built from the same cells
  build_notebook.py             builds the notebook from the script
  figure_captions.tex           LaTeX captions
  requirements.txt              figure dependencies
  Random-Forest-main/           RF surrogate and NSGA-II pipeline (config.yaml, run_pipeline.py, src/, tests/, results/, paper_outputs/)
  SVR-main/                     RBF-SVR surrogate and inverse design (optimize_formulation.py, src/, tests/, results/)
```

The five figures used in the paper are in `paper/baselines/`.

## Requirements

The figure dependencies are in `requirements.txt` and were tested with Python 3.13. The script itself requires Python 3.9 or later. The notebook also needs `nbformat` and `jupyter`. Each package has its own `requirements.txt`. `Random-Forest-main/requirements.txt` pins `pymoo==0.6.1.5`, which the RF optimizer and the RF tests for the optimizer and reproducibility import.

## Reproducing the figures

From the repository root:

```
python baselines/make_figures_okabe_ito.py
```

The run takes about 10 s and writes the five figures as PNG and PDF to `baselines/figures_okabe_ito/`. Three environment variables change the paths.

- `MSC_OUT_DIR` sets the output folder (default `baselines/figures_okabe_ito/`).
- `MSC_DATA_DIR` sets the folder holding the two pipelines (default `baselines/`).
- `MSC_MVRRAE_JSON` sets the MVRRAE file (default `artifacts/mvrrae_mass_reduction.json`).

## Inputs

| File | Produced by | Used in |
| --- | --- | --- |
| `Random-Forest-main/results/tables/dataset_summary.csv`, `cv_fold_results.csv`, `baseline_comparison.csv` | RF pipeline | Figure A |
| `Random-Forest-main/results/tables/permutation_importance_proliferation.csv` | RF pipeline | Figure B |
| `Random-Forest-main/results/tables/test_predictions.csv` | RF pipeline | Figure C |
| `Random-Forest-main/results/tables/model_comparison.csv` | RF pipeline | Figure D |
| `Random-Forest-main/results/tables/cv_summary.csv`, `statistical_comparison.csv` | RF pipeline | Figure E |
| `SVR-main/results/formula_optimization/optimization_summary.json` | `optimize_formulation.py` | Figures A, D |
| `SVR-main/results/formula_optimization/optimized_formulation.csv` | `optimize_formulation.py` | Figure D |
| `SVR-main/results/formula_optimization/surrogate_cv_predictions.csv` | `optimize_formulation.py` | Figure E |
| `artifacts/mvrrae_mass_reduction.json` | `scripts/mvrrae_mass_reduction.py` | Figure D |

## MVRRAE comparison value

Panel C of Figure D takes its MVRRAE bar from `artifacts/mvrrae_mass_reduction.json`. The script `scripts/mvrrae_mass_reduction.py` writes it from the cheapest feasible protein-floor recipe and the cleaned Wu base. The file gives a base total of 34619.28 mg/L and a recipe total of 34611.62 mg/L.

## Re-running the baselines

The stored results make this unnecessary for the figures. Each command runs inside its package folder, and both expect the database at `../msc-project/database_preprocessed.json` unless told otherwise.

```
cd baselines/Random-Forest-main
python run_pipeline.py --full-run
```

`run_pipeline.py` also accepts `--quick-test`, `--data`, `--mvrrae-project`, `--config`, `--seed` and one stage flag (`--inspect-only`, `--train-only`, `--optimize-only`, `--evaluate-only` or `--compare-only`).

```
cd baselines/SVR-main
python optimize_formulation.py
```

`optimize_formulation.py` accepts `--database`, `--base-record-index` or `--base-source-contains`, the weights `--outcome-weight`, `--anchor-weight` and `--sparsity-weight`, `--upper-multiplier`, `--cv-folds`, `--restarts`, `--seed`, `--n-jobs` and `--output-dir` (default `results/formula_optimization`).

## Tests

Run `python -m pytest tests` from inside `Random-Forest-main/` or `SVR-main/`. The two RF test files for the optimizer and reproducibility fail at collection unless `pymoo==0.6.1.5` is installed.

## Notebook

From the repository root:

```
python baselines/build_notebook.py baselines/make_figures_okabe_ito.py baselines/make_figures_okabe_ito.ipynb
```
