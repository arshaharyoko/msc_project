"""Build the companion notebook from the '# %%' cells of make_figures_okabe_ito.py."""
import re
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

script = Path(sys.argv[1]).read_text()
out = Path(sys.argv[2])

# Split on the cell markers; the chunk before the first marker is the docstring.
parts = re.split(r"^# %% \[(\w+)\][^\n]*\n", script, flags=re.M)
cells = {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}

MD = {
    "intro": """# Okabe-Ito figures for Section 3.3 (Baseline Comparison)

This notebook rebuilds manuscript Figures A to E from the Random-Forest and RBF-SVR pipeline outputs and the MVRRAE mass-reduction artifact. Every bar, point and annotation comes from a pipeline file. The notebook hard-codes only labels, the top-16 compound names and their pathway assignment.

**Palette.** All panels use the Okabe-Ito palette, which stays readable under protanopia, deuteranopia and tritanopia. Each model keeps one colour across all five figures: Random Forest in blue, RBF-SVR in vermilion, Ridge in orange, the dummy baselines in black, and MVRRAE + RGCN in bluish green. Yellow appears only as a background band. Black outlines on every bar keep the lighter hues visible in greyscale print.

**Inputs.** Keep this notebook next to the `Random-Forest-main/` and `SVR-main/` folders (or their zips). The MVRRAE bar reads `../artifacts/mvrrae_mass_reduction.json`. To read them from elsewhere, set `MSC_DATA_DIR`, or `MSC_MVRRAE_JSON` for the artifact alone.

**Outputs.** Each figure saves as a 300 dpi PNG and an editable-text PDF in `figures_okabe_ito/`.

**Panel text.** Panels carry only a bold letter (A, B, C). Titles, sample sizes and test statistics belong in the LaTeX captions (`figure_captions.tex`); the cells below print every value those captions quote.

The same code ships as `make_figures_okabe_ito.py`. Both files share identical cells.""",
    "setup": """## 1. Setup

The helper `locate_repo` reads an extracted repo folder when one exists and otherwise unpacks the zip into a temporary folder. Nothing in your data folder gets modified.""",
    "style": """## 2. Palette and print style

The base font sits at 20 pt with 23 pt panel titles, 3 pt lines, 12 pt markers and 6 pt tick marks, on canvases 21 inches wide. Shrink a figure to a 180 mm two-column width and the text prints at roughly 6.5 to 8 pt. The previous version printed closer to 5 pt at that width.

Okabe-Ito yellow (`#F0E442`) has a contrast ratio near 1.3:1 against white, so the code never uses it for text, lines or data marks.""",
    "data": """## 3. Load the pipeline tables

The printout below lists the headline numbers. Check them against the manuscript before trusting any figure: RF test R² 0.984, RF CV R² 0.855 ± 0.197, RBF-SVR CV R² 0.714, Ridge R² −8.285.""",
    "figA": """## 4. Figure A: class balance, fold instability and the R² hierarchy

Panel A counts proliferative and non-proliferative records in `dataset_summary.csv`. Panel B plots the five outer-fold R² values from `cv_fold_results.csv`; vermilion marks the fold-5 collapse to 0.506. Panel C ranks every model by R². Ridge reaches −8.28, which would compress the other five bars into a sliver, so the code clips its bar at −1.25, hatches it and prints the true value.""",
    "figB": """## 5. Figure B: permutation importance by pathway

The pipeline stores features as PubChem SMILES or UniProt accessions. `FEATURE_LABELS` maps the top 16 to compound names, which we matched against PubChem and LINCS records, and assigns each to the pathway of its primary documented target.

Two labels differ from the previous figure version:

* `COC1=CC=CC(=C1N)C2=CC(=O)C3=CC=CC=C3O2` is **PD98059**, a MEK1 inhibitor, and belongs to RTK–MAPK. The earlier figure called it an aminoflavone AhR agonist.
* `CC(=O)OC1CC2(...)COC)C)C` is **wortmannin**, a covalent PI3K inhibitor, and belongs to PI3K–Akt–mTOR. The earlier figure called it a limonoid.

The pipeline calls `permutation_importance` with `scoring="r2"` and 30 repeats, so the x-axis shows the mean drop in test R². The earlier figure labelled it ΔMSE.

The two label corrections move 0.145 units of importance out of the xenobiotic class. RTK–MAPK now leads at 27.3%, ahead of Wnt/β-catenin at 22.8%. Panel B shares are fractions of the top-16 total.""",
    "figC": """## 6. Figure C: parity, residuals and error distribution

All 32 points come from `test_predictions.csv`, the untouched test partition. Panel A adds horizontal jitter with a fixed seed so overlapping 0/1 labels separate. Panel B shades ±1 SD of the residuals in yellow. The residuals sit in two clusters at the label poles, which you would expect when a regressor fits a binary target.""",
    "figD": """## 7. Figure D: RBF-SVR inverse design

The optimiser drove seven of the 84 Wu components to zero. The remaining 77 interior components feed panels A and B. Panel B overlays every point on the violins, since a violin drawn from seven proteins alone would hide how few observations it summarises.

Panel C draws on three files: `total_concentration_change_fraction` in the SVR `optimization_summary.json` (13.7%), the Wu row of the RF `model_comparison.csv` (36.0%, computed on 45 shared ingredients), and `artifacts/mvrrae_mass_reduction.json` (key `reduction_fraction`) for MVRRAE + RGCN. The three paradigms used slightly different base totals, so treat panel C as a descriptive comparison.""",
    "figE": """## 8. Figure E: cross-validation and paired tests

The earlier version showed only R² for RBF-SVR. This version adds SVR Pearson r and Spearman ρ, computed per fold from `surrogate_cv_predictions.csv` and reported as mean ± SD like the RF bars. The SVR fold-mean R² (0.7141) matches the pipeline's pooled R² (0.7143) to three decimals.

Two caveats apply to panel A. The RF and SVR pipelines used different grouped-CV splits (RF: 5 × 25 validation records; SVR: nested stratified group CV on 157 records), so the bars compare two designs side by side, not paired folds. And SVR shows its own fold spread (R² SD 0.170), close to the RF spread of 0.197.

Panel B reads paired effect sizes and Benjamini–Hochberg-adjusted Wilcoxon p-values from `statistical_comparison.csv`. Only RF vs Dummy-mean clears the |d| > 0.8 large-effect line.""",
    "done": """## 9. Files written

The cell below confirms the output folder. Use the PDFs for submission, since they keep text editable and scale without pixelation.""",
}

nb = new_notebook()
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nb.cells.append(new_markdown_cell(MD["intro"]))
nb.cells.append(new_code_cell("%matplotlib inline"))
for key in ["setup", "style", "data", "figA", "figB", "figC", "figD", "figE", "done"]:
    nb.cells.append(new_markdown_cell(MD[key]))
    nb.cells.append(new_code_cell(cells[key]))
nbformat.write(nb, out)
print("wrote", out, len(nb.cells), "cells")
