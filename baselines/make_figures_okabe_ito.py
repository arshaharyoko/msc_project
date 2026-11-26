#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_figures_okabe_ito.py
=========================

Regenerates manuscript Figures A-E (Section 3.3, "Baseline Comparison") from
the real pipeline outputs, using the colour-blind-safe Okabe-Ito palette and
publication-sized type, lines and markers.

Every plotted number is read from a pipeline output file. Nothing is
hard-coded except labels, the compound-name lookup, and the pathway
assignment for the top-16 permutation-importance features.

Inputs (all looked up inside DATA_DIR)
--------------------------------------
Random-Forest-main.zip  (or an extracted Random-Forest-main/ folder)
    results/tables/dataset_summary.csv
    results/tables/cv_fold_results.csv
    results/tables/cv_summary.csv
    results/tables/baseline_comparison.csv
    results/tables/test_predictions.csv
    results/tables/permutation_importance_proliferation.csv
    results/tables/statistical_comparison.csv
    results/tables/model_comparison.csv
SVR-main.zip            (or an extracted SVR-main/ folder)
    results/formula_optimization/optimization_summary.json
    results/formula_optimization/optimized_formulation.csv
    results/formula_optimization/surrogate_cv_predictions.csv
mvrrae_mass_reduction.json   (MVRRAE + RGCN: cleaned Wu base against the cheapest feasible
    protein-floor recipe; written by scripts/mvrrae_mass_reduction.py, read from MSC_MVRRAE_JSON)

Outputs (written to OUT_DIR, PNG at 300 dpi plus vector PDF)
-----------------------------------------------------------
fig_A_outcome_and_model_hierarchy
fig_B_permutation_importance
fig_C_parity_residual_error
fig_D_svr_isotropy_and_compression
fig_E_cv_and_significance

Usage
-----
    python make_figures_okabe_ito.py
    MSC_DATA_DIR=/path/to/data MSC_OUT_DIR=/path/to/out python make_figures_okabe_ito.py
    MSC_MVRRAE_JSON=/path/to/mvrrae_mass_reduction.json python make_figures_okabe_ito.py

MSC_MVRRAE_JSON defaults to ../artifacts/mvrrae_mass_reduction.json relative to this script.

Requirements: python>=3.9, numpy, pandas, scipy, scikit-learn, matplotlib.

The file is split into "# %%" cells so editors such as VS Code or Spyder can
run it cell by cell; the companion notebook uses the same cells.
"""

# %% [setup] Imports, paths and data loading helpers
import json
import os
import tempfile
import zipfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.patheffects as pe
from matplotlib.patches import Patch
from scipy.stats import mannwhitneyu, pearsonr, spearmanr
from sklearn.metrics import r2_score

# DATA_DIR holds the two pipeline zips (or their extracted folders).
# When run as a script it defaults to the script's folder; inside a notebook it
# defaults to the current working directory.
try:
    _HERE = Path(__file__).resolve().parent
except NameError:  # running inside Jupyter
    _HERE = Path.cwd()

DATA_DIR = Path(os.environ.get("MSC_DATA_DIR", _HERE))
OUT_DIR = Path(os.environ.get("MSC_OUT_DIR", _HERE / "figures_okabe_ito"))
OUT_DIR.mkdir(parents=True, exist_ok=True)


def locate_repo(name: str) -> Path:
    """Return the root folder of a pipeline repo.

    Looks for an extracted folder DATA_DIR/<name> first. If only
    DATA_DIR/<name>.zip exists, extracts it once into a temporary folder.
    """
    folder = DATA_DIR / name
    if folder.is_dir():
        return folder
    archive = DATA_DIR / f"{name}.zip"
    if not archive.is_file():
        raise FileNotFoundError(f"Neither {folder} nor {archive} exists.")
    target = Path(tempfile.mkdtemp(prefix=f"{name}_"))
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(target)
    # Zips from GitHub contain a single top-level folder named after the repo.
    inner = target / name
    return inner if inner.is_dir() else target


RF_ROOT = locate_repo("Random-Forest-main")
SVR_ROOT = locate_repo("SVR-main")
RF_TAB = RF_ROOT / "results" / "tables"
SVR_OPT = SVR_ROOT / "results" / "formula_optimization"

print("RF tables :", RF_TAB)
print("SVR output:", SVR_OPT)
print("Figures ->:", OUT_DIR)


# %% [style] Okabe-Ito palette and publication style
# Okabe & Ito (2008), "Color Universal Design". The eight hues stay
# distinguishable under protanopia, deuteranopia and tritanopia.
OI = {
    "orange":         "#E69F00",
    "sky_blue":       "#56B4E9",
    "bluish_green":   "#009E73",
    "yellow":         "#F0E442",
    "blue":           "#0072B2",
    "vermilion":      "#D55E00",
    "reddish_purple": "#CC79A7",
    "black":          "#000000",
}

# One colour per entity, used identically in every figure.
C_RF = OI["blue"]            # Random Forest
C_SVR = OI["vermilion"]      # RBF-SVR
C_LIN = OI["orange"]         # Ridge / linear baselines
C_DUM = OI["black"]          # Dummy (mean / median) baselines
C_MV = OI["bluish_green"]    # MVRRAE + RGCN
C_POS = OI["bluish_green"]   # proliferative class / good outcome
C_NEG = OI["vermilion"]      # non-proliferative class / failure
C_BAND = OI["yellow"]        # shaded reference bands (fill only, never text)
C_REF = OI["sky_blue"]       # secondary reference marks

# Pathway colours for Figure B.
PATHWAY_COLORS = {
    "Wnt/β-catenin":         OI["reddish_purple"],
    "RTK–MAPK":              OI["bluish_green"],
    "PI3K–Akt–mTOR":         OI["blue"],
    "Metabolic":             OI["orange"],
    "NF-κB / inflammatory":  OI["vermilion"],
    "Xenobiotic / stress":   OI["sky_blue"],
}

# Large type, thick lines and big markers for print legibility.
BASE_FONT = 20
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": BASE_FONT,
    "axes.titlesize": BASE_FONT + 3,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 14,
    "axes.labelsize": BASE_FONT + 1,
    "axes.labelpad": 8,
    "axes.linewidth": 1.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": BASE_FONT - 1,
    "ytick.labelsize": BASE_FONT - 1,
    "xtick.major.width": 1.6,
    "ytick.major.width": 1.6,
    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "legend.fontsize": BASE_FONT - 2,
    "legend.frameon": False,
    "lines.linewidth": 3.0,
    "lines.markersize": 12,
    "errorbar.capsize": 6,
    "patch.linewidth": 1.2,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
    "figure.dpi": 110,
    "pdf.fonttype": 42,   # embed TrueType so text stays editable in Illustrator
})

BAR_EDGE = dict(edgecolor="black", linewidth=1.2)  # outline keeps light hues visible in greyscale
ERR_KW = dict(ecolor="black", elinewidth=2.0, capsize=7, capthick=2.0)


def panel_label(ax, letter: str) -> None:
    """Bold panel letter at the top-left of the plotting area.

    Panels carry no titles: descriptive text, sample sizes and test
    statistics live in the figure caption (see figure_captions.tex).
    """
    ax.text(0.0, 1.03, letter, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=BASE_FONT + 6, fontweight="bold")


def save(fig, stem: str) -> None:
    """Write PNG (300 dpi) and PDF versions of a figure."""
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}")
    print(f"saved {stem}.png / .pdf")


# %% [data] Load every pipeline table used by the figures
dataset_summary = pd.read_csv(RF_TAB / "dataset_summary.csv").set_index("metric")["value"]
cv_folds = pd.read_csv(RF_TAB / "cv_fold_results.csv")
cv_summary = pd.read_csv(RF_TAB / "cv_summary.csv").set_index("metric")
baselines = pd.read_csv(RF_TAB / "baseline_comparison.csv").set_index("model")
test_pred = pd.read_csv(RF_TAB / "test_predictions.csv")
perm = pd.read_csv(RF_TAB / "permutation_importance_proliferation.csv")
stat_cmp = pd.read_csv(RF_TAB / "statistical_comparison.csv")
model_cmp = pd.read_csv(RF_TAB / "model_comparison.csv").set_index("base_formulation")

svr_summary = json.loads((SVR_OPT / "optimization_summary.json").read_text())
svr_form = pd.read_csv(SVR_OPT / "optimized_formulation.csv")
svr_cv = pd.read_csv(SVR_OPT / "surrogate_cv_predictions.csv")

MVRRAE_JSON = Path(os.environ.get("MSC_MVRRAE_JSON", _HERE.parent / "artifacts" / "mvrrae_mass_reduction.json"))
mv_summary = json.loads(MVRRAE_JSON.read_text())

# Headline numbers, printed so they can be checked against the manuscript.
rf_test_r2 = baselines.loc["random_forest", "r2"]
rf_cv_r2_mean = cv_summary.loc["r2", "mean"]
rf_cv_r2_sd = cv_summary.loc["r2", "standard_deviation"]
svr_cv_r2 = svr_summary["surrogate"]["group_cross_validation_metrics"]["r2"]
print(f"RF test R2       = {rf_test_r2:.4f}")
print(f"RF CV R2         = {rf_cv_r2_mean:.4f} ± {rf_cv_r2_sd:.4f}")
print(f"RBF-SVR CV R2    = {svr_cv_r2:.4f}")
print(f"Ridge test R2    = {baselines.loc['ridge', 'r2']:.4f}")
print(f"Dummy-mean R2    = {baselines.loc['dummy_mean', 'r2']:.4f}")
print(f"Dummy-median R2  = {baselines.loc['dummy_median', 'r2']:.4f}")


# %% [figA] Figure A: outcome balance, fold-wise RF R², model R² hierarchy
def fig_outcome_and_hierarchy():
    n_pos = int(dataset_summary["positive_proliferation_records"])
    n_neg = int(dataset_summary["negative_proliferation_records"])
    n_tot = n_pos + n_neg

    fig, axes = plt.subplots(1, 3, figsize=(21, 8),
                             gridspec_kw=dict(width_ratios=[1, 1.05, 1.75], wspace=0.38))

    # (A) class balance
    ax = axes[0]
    counts = [n_pos, n_neg]
    bars = ax.bar([0, 1], counts, width=0.6, color=[C_POS, C_NEG], **BAR_EDGE)
    for b, n in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, n + 3, f"n = {n}\n({100 * n / n_tot:.1f}%)",
                ha="center", va="bottom", fontsize=BASE_FONT, fontweight="bold")
    ax.axhline(n_tot / 2, color="black", ls=":", lw=2)  # balanced-class reference (caption)
    ax.set_xticks([0, 1], ["Proliferative\n(y = 1)", "Non-\nproliferative\n(y = 0)"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0, max(counts) * 1.28)
    ax.set_ylabel("Number of formulations")
    panel_label(ax, "A")

    # (B) fold-wise R² of the RF surrogate
    ax = axes[1]
    folds = cv_folds["outer_fold"].to_numpy()
    r2 = cv_folds["r2"].to_numpy()
    worst = np.argmin(r2)
    colors = [C_NEG if i == worst else C_RF for i in range(len(r2))]
    ax.bar(folds, r2, width=0.62, color=colors, **BAR_EDGE)
    for f, v in zip(folds, r2):
        ax.text(f, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=BASE_FONT - 4)
    ax.axhline(rf_cv_r2_mean, color="black", ls="--", lw=2.4)
    ax.text(folds[-1], rf_cv_r2_mean - 0.03, f"mean\n{rf_cv_r2_mean:.3f}",
            ha="center", va="top", fontsize=BASE_FONT - 2)
    ax.set_ylim(0, 1.15)
    ax.set_xticks(folds)
    ax.set_xlabel("Outer CV fold")
    ax.set_ylabel(r"$R^2$")
    panel_label(ax, "B")

    # (C) R² hierarchy. Ridge (-8.28) would flatten the axis, so its bar is
    # clipped at the lower limit, hatched, and labelled with its true value.
    ax = axes[2]
    entries = [
        ("RF\ntest",            rf_test_r2,                          C_RF),
        ("RF\nCV",              rf_cv_r2_mean,                       C_RF),
        ("SVR\nCV",             svr_cv_r2,                           C_SVR),
        ("Ridge\ntest",         baselines.loc["ridge", "r2"],        C_LIN),
        ("Dummy\nmean",         baselines.loc["dummy_mean", "r2"],   C_DUM),
        ("Dummy\nmedian",       baselines.loc["dummy_median", "r2"], C_DUM),
    ]
    y_floor = -1.25
    x = np.arange(len(entries))
    for xi, (lab, val, col) in zip(x, entries):
        shown = max(val, y_floor)
        hatch = "//" if val < y_floor else None
        ax.bar(xi, shown, width=0.62, color=col, hatch=hatch,
               edgecolor="white" if col == C_DUM else "black", linewidth=1.2)
        if val < y_floor:
            ax.text(xi, y_floor + 0.08, f"{val:.2f}", ha="center", va="bottom",
                    fontsize=BASE_FONT - 2, color="black", fontweight="bold",
                    path_effects=[pe.withStroke(linewidth=5, foreground="white")])
        elif val >= 0:
            ax.text(xi, val + 0.04, f"{val:.3f}", ha="center", va="bottom", fontsize=BASE_FONT - 2)
        else:
            ax.text(xi, val - 0.04, f"{val:.3f}", ha="center", va="top", fontsize=BASE_FONT - 2)
    ax.axhline(0, color="black", lw=1.8)
    ax.set_xticks(x, [e[0] for e in entries], fontsize=BASE_FONT - 4)
    ax.set_ylim(y_floor, 1.18)
    ax.set_ylabel(r"$R^2$")
    panel_label(ax, "C")

    save(fig, "fig_A_outcome_and_model_hierarchy")
    return fig


fig_outcome_and_hierarchy()
plt.show()


# %% [figB] Figure B: permutation importance and pathway aggregation
# Compound identities for the top-16 features. PubChem SMILES / UniProt
# accessions come straight from the pipeline; names were matched against
# PubChem / LINCS records. Pathway assignment follows each compound's primary
# documented target.
FEATURE_LABELS = {
    "O94907": ("DKK1 (Wnt inhibitor)", "Wnt/β-catenin"),
    "COC1=CC=CC(=C1N)C2=CC(=O)C3=CC=CC=C3O2":
        ("PD98059 (MEK inhibitor)", "RTK–MAPK"),
    "C(CC(=O)N)[C@@H](C(=O)O)N": ("L-Glutamine", "Metabolic"),
    "P01375": ("TNF-α", "NF-κB / inflammatory"),
    "CC1=CC2=C(N1)C=CC(=C2F)OC3=NC=NN4C3=C(C(=C4)OCC(C)O)C":
        ("Brivanib (VEGFR/FGFR inhibitor)", "RTK–MAPK"),
    "C1=CC(=CC=C1C=CC2=CC(=CC(=C2)O)O)O": ("Resveratrol", "Xenobiotic / stress"),
    "CC1=C(C(=O)OC(C1)C(C)C2CCC3C2(CCC4C3CC5C6(C4(C(=O)C=CC6O)C)O5)C)CO":
        ("Withaferin A", "Xenobiotic / stress"),
    "COC1=C(C=CC(=C1)C2=C(C(=O)C3=C(C=C(C=C3O2)O)O)O)O":
        ("Isorhamnetin", "Xenobiotic / stress"),
    "C([C@@H]1[C@H]([C@@H]([C@H](C(O1)O)O)O)O)O": ("D-Glucose", "Metabolic"),
    "C1COCCN1C2=CC(=O)C3=C(O2)C(=CC=C3)C4=CC=CC=C4":
        ("LY294002 (PI3K inhibitor)", "PI3K–Akt–mTOR"),
    "CC(=O)OC1CC2(C(CCC2=O)C3=C1C4(C(OC(=O)C5=COC(=C54)C3=O)COC)C)C":
        ("Wortmannin (PI3K inhibitor)", "PI3K–Akt–mTOR"),
    "CN(CC(=O)C1=CC=CC=C1)N=O": ("Nitrosamine (genotoxin)", "Xenobiotic / stress"),
    "CS(=O)(=O)N1CCN(CC1)CC2=CC3=C(S2)C(=NC(=N3)C4=C5C=NNC5=CC=C4)N6CCOCC6":
        ("Pictilisib (PI3K inhibitor)", "PI3K–Akt–mTOR"),
    "Q8TAT2": ("FGFBP3", "RTK–MAPK"),
    "P02787": ("Serotransferrin", "Metabolic"),
}
RAPAMYCIN_PREFIX = "CC1CCC2CC(C(=CC=CC=CC(CC(C(=O)C(C(C(=CC(C(=O)CC(OC(=O)C3CCCCN3"


def label_feature(feature: str):
    if feature in FEATURE_LABELS:
        return FEATURE_LABELS[feature]
    if feature.startswith(RAPAMYCIN_PREFIX):
        return ("Rapamycin (mTOR inhibitor)", "PI3K–Akt–mTOR")
    raise KeyError(f"No label for feature {feature[:60]}...")


def fig_permutation_importance(top_k: int = 16):
    ranked = perm.sort_values("importance_mean", ascending=False).reset_index(drop=True)
    top = ranked.head(top_k).copy()
    top[["label", "pathway"]] = top["feature"].apply(lambda f: pd.Series(label_feature(f)))

    total_positive = ranked.loc[ranked.importance_mean > 0, "importance_mean"].sum()
    top_share = top["importance_mean"].sum() / total_positive

    fig, axes = plt.subplots(1, 2, figsize=(21, 11.5),
                             gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.55))

    # (A) top-k features with SD error bars, coloured by pathway
    ax = axes[0]
    y = np.arange(len(top))[::-1]
    ax.barh(y, top["importance_mean"], height=0.68,
            color=[PATHWAY_COLORS[p] for p in top["pathway"]],
            xerr=top["importance_std"], error_kw=ERR_KW, **BAR_EDGE)
    ax.set_yticks(y, top["label"])
    ax.set_xlim(0, (top["importance_mean"] + top["importance_std"]).max() * 1.08)
    # The pipeline calls sklearn.inspection.permutation_importance with
    # scoring="r2", so the unit is the mean drop in test R².
    ax.set_xlabel(r"Permutation importance (decrease in test $R^2$)")
    panel_label(ax, "A")
    handles = [Patch(facecolor=c, edgecolor="black", label=p) for p, c in PATHWAY_COLORS.items()]
    ax.legend(handles=handles, title="Pathway", loc="lower right", title_fontsize=BASE_FONT - 1)

    # (B) importance summed per pathway, as a share of the top-k total
    ax = axes[1]
    agg = top.groupby("pathway")["importance_mean"].sum().sort_values()
    share = agg / agg.sum()
    yb = np.arange(len(agg))
    ax.barh(yb, agg.values, height=0.62, color=[PATHWAY_COLORS[p] for p in agg.index], **BAR_EDGE)
    for yi, v, s in zip(yb, agg.values, share.values):
        ax.text(v + 0.004, yi, f"{100 * s:.1f}%", va="center", fontsize=BASE_FONT)
    ax.set_yticks(yb, agg.index)
    ax.set_xlim(0, agg.max() * 1.3)
    ax.set_xlabel("Summed permutation importance")
    panel_label(ax, "B")

    save(fig, "fig_B_permutation_importance")
    return fig, top, agg, share, top_share


_, top16, pathway_sum, pathway_share, top16_share = fig_permutation_importance()
print(f"top-16 share of total positive importance = {100 * top16_share:.1f}%")
plt.show()
print(top16[["label", "pathway", "importance_mean", "importance_std"]].to_string(index=False))
print((pathway_share * 100).round(1).sort_values(ascending=False).to_string())


# %% [figC] Figure C: parity, residuals and absolute-error distribution
def fig_parity_residual():
    y = test_pred["actual"].to_numpy()
    yhat = test_pred["rf_prediction"].to_numpy()
    resid = y - yhat
    abs_err = np.abs(resid)
    n = len(y)
    rmse = baselines.loc["random_forest", "rmse"]
    mae = baselines.loc["random_forest", "mae"]

    rng = np.random.default_rng(42)  # fixed seed so the jitter is reproducible
    jitter = rng.uniform(-0.035, 0.035, n)

    fig, axes = plt.subplots(1, 3, figsize=(21, 8), gridspec_kw=dict(wspace=0.32))
    scatter_kw = dict(s=200, edgecolor="black", linewidth=1.1, alpha=0.85, zorder=3)

    # (A) parity
    ax = axes[0]
    ax.plot([-0.08, 1.08], [-0.08, 1.08], color="black", ls="--", lw=2.2, label=r"ideal $y=\hat{y}$")
    ax.axhline(0.5, color=C_NEG, ls=":", lw=2.4, label="decision threshold 0.5")
    ax.scatter(y + jitter, yhat, color=C_RF, **scatter_kw)
    ax.set_xticks([0, 1])
    ax.set_xlim(-0.15, 1.15)
    ax.set_ylim(-0.08, 1.12)
    ax.set_xlabel("Observed proliferation label")
    ax.set_ylabel("Predicted value")
    panel_label(ax, "A")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.78))

    # (B) residuals vs fitted, ±1 SD band in yellow
    ax = axes[1]
    sd = resid.std(ddof=1)
    ax.axhspan(-sd, sd, color=C_BAND, alpha=0.45, lw=0, label="±1 SD")
    ax.axhline(0, color="black", ls="--", lw=2.2)
    ax.scatter(yhat, resid, color=C_RF, **scatter_kw)
    ax.set_xlabel("Predicted value")
    ax.set_ylabel(r"Residual $(y-\hat{y})$")
    panel_label(ax, "B")
    ax.legend(loc="upper center")

    # (C) absolute-error histogram
    ax = axes[2]
    bins = np.arange(0, abs_err.max() + 0.02, 0.02)
    ax.hist(abs_err, bins=bins, color=C_RF, edgecolor="black", linewidth=1.2)
    ax.axvline(mae, color=C_NEG, ls="--", lw=2.8)
    ax.text(mae + 0.004, ax.get_ylim()[1] * 0.93, f"MAE = {mae:.3f}", color="black",
            fontsize=BASE_FONT, va="top")
    ax.set_xlabel("Absolute error")
    ax.set_ylabel("Count")
    panel_label(ax, "C")

    save(fig, "fig_C_parity_residual_error")
    print(f"n = {n}, R2 = {rf_test_r2:.3f}, RMSE = {rmse:.3f}, MAE = {mae:.3f}, residual SD = {sd:.3f}")
    return fig


fig_parity_residual()
plt.show()


# %% [figD] Figure D: SVR update isotropy and total-mass compression
def fig_svr_isotropy():
    # Interior components: those the optimiser did not drive to the zero bound.
    interior = svr_form[svr_form["optimized_concentration_mg_L"] > 0]
    rel = interior["relative_change"]
    q1, q3 = rel.quantile([0.25, 0.75])
    iqr = q3 - q1
    within = (np.abs(rel - rel.mean()) <= 0.05).mean()

    small = interior.loc[interior["component_source"] == "pubchem", "relative_change"]
    prot = interior.loc[interior["component_source"] == "uniprot", "relative_change"]
    u_stat, p_mw = mannwhitneyu(prot, small, alternative="two-sided")

    # Total-mass reduction on the Wu base for the three paradigms.
    svr_red = -svr_summary["total_concentration_change_fraction"]
    wu = model_cmp.loc["Wu"]
    rf_red = 1 - wu["rf_total_concentration_mg_L"] / wu["original_total_concentration_mg_L"]
    mv_red = mv_summary["reduction_fraction"]

    fig, axes = plt.subplots(1, 3, figsize=(21, 8.2), gridspec_kw=dict(wspace=0.36))

    # (A) histogram of relative change, IQR shaded yellow
    ax = axes[0]
    counts, _, _ = ax.hist(rel, bins=np.arange(-0.75, 0.06, 0.025), color=C_SVR,
                           edgecolor="black", linewidth=1.1, zorder=2)
    top = counts.max() * 1.05
    # Yellow band = interquartile range; dashed line = median (values in caption).
    ax.fill_betweenx([0, top], q1, q3, color=C_BAND, alpha=0.6, lw=0, zorder=1)
    ax.vlines(rel.median(), 0, top, color="black", ls="--", lw=2.6, zorder=3)
    ax.text(q1 - 0.015, top, f"median\n{rel.median():.3f}", ha="right", va="top",
            fontsize=BASE_FONT - 3)
    ax.set_xlabel("Relative concentration change")
    ax.set_ylabel("Count")
    ax.set_ylim(0, counts.max() * 1.15)
    panel_label(ax, "A")

    # (B) violin by modality with all points overlaid (n = 7 proteins is too
    # small for a violin alone)
    ax = axes[1]
    data = [small.to_numpy(), prot.to_numpy()]
    parts = ax.violinplot(data, positions=[0, 1], widths=0.7, showmedians=True, showextrema=False)
    for body, col in zip(parts["bodies"], [C_SVR, C_MV]):
        body.set_facecolor(col)
        body.set_edgecolor("black")
        body.set_linewidth(1.4)
        body.set_alpha(0.55)
    parts["cmedians"].set_color("black")
    parts["cmedians"].set_linewidth(3)
    rng = np.random.default_rng(7)
    for pos, vals, col in zip([0, 1], data, [C_SVR, C_MV]):
        ax.scatter(pos + rng.uniform(-0.09, 0.09, len(vals)), vals, s=110, color=col,
                   edgecolor="black", linewidth=0.9, zorder=3)
    ax.axhline(0, color="0.3", ls=":", lw=2)
    ax.set_xticks([0, 1], [f"Small molecules\n(n = {len(small)})", f"Proteins\n(n = {len(prot)})"])
    ax.set_ylabel("Relative concentration change")
    panel_label(ax, "B")
    ax.set_xlim(-0.5, 1.5)

    # (C) achieved compression
    ax = axes[2]
    labels = ["RBF-SVR\ninverse\ndesign", "RF\nNSGA-II", "MVRRAE\n+ RGCN"]
    vals = np.array([svr_red, rf_red, mv_red]) * 100
    ax.bar(range(3), vals, width=0.6, color=[C_SVR, C_RF, C_MV], **BAR_EDGE)
    for i, v in enumerate(vals):
        ax.text(i, v + 1.5, f"{v:.2f}%" if i == 2 else f"{v:.1f}%", ha="center", va="bottom", fontsize=BASE_FONT, fontweight="bold")
    ax.set_xticks(range(3), labels)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Total formulation mass reduction (%)")
    panel_label(ax, "C")

    save(fig, "fig_D_svr_isotropy_and_compression")
    stats = dict(n_interior=len(interior), median=rel.median(), mean=rel.mean(), iqr=iqr,
                 within_005=within, small_mean=small.mean(), small_sd=small.std(),
                 prot_mean=prot.mean(), prot_sd=prot.std(), U=u_stat, p=p_mw,
                 svr_red=svr_red, rf_red=rf_red, mv_red=mv_red)
    return fig, stats


_, svr_stats = fig_svr_isotropy()
plt.show()
for k, v in svr_stats.items():
    print(f"{k:12s} {v:.4g}")


# %% [figE] Figure E: cross-validated performance and paired significance
def svr_fold_metrics() -> pd.DataFrame:
    """Per-fold R², Pearson r and Spearman ρ from the SVR out-of-fold predictions."""
    rows = []
    for fold, g in svr_cv.groupby("outer_fold"):
        yt, yp = g["proliferation_true"], g["proliferation_svr_prediction"]
        rows.append(dict(fold=fold, r2=r2_score(yt, yp),
                         pearson=pearsonr(yt, yp)[0], spearman=spearmanr(yt, yp)[0]))
    return pd.DataFrame(rows)


def fig_cv_and_significance():
    svr_f = svr_fold_metrics()
    metrics = ["r2", "pearson", "spearman"]
    names = [r"$R^2$", r"Pearson $r$", r"Spearman $\rho$"]
    rf_mean = [cv_summary.loc[m, "mean"] for m in metrics]
    rf_sd = [cv_summary.loc[m, "standard_deviation"] for m in metrics]
    svr_mean = [svr_f[m].mean() for m in metrics]
    svr_sd = [svr_f[m].std(ddof=1) for m in metrics]

    fig, axes = plt.subplots(1, 2, figsize=(21, 9), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.42))

    # (A) grouped CV bars, mean ± SD across the five outer folds
    ax = axes[0]
    x = np.arange(len(metrics))
    w = 0.36
    ax.bar(x - w / 2, rf_mean, w, yerr=rf_sd, color=C_RF, label="Random Forest", error_kw=ERR_KW, **BAR_EDGE)
    ax.bar(x + w / 2, svr_mean, w, yerr=svr_sd, color=C_SVR, label="RBF-SVR", error_kw=ERR_KW, **BAR_EDGE)
    for xi, m, s in zip(x - w / 2, rf_mean, rf_sd):
        ax.text(xi, 0.03, f"{m:.3f}", ha="center", va="bottom", color="white",
                fontsize=BASE_FONT - 2, fontweight="bold", rotation=90)
    for xi, m, s in zip(x + w / 2, svr_mean, svr_sd):
        ax.text(xi, 0.03, f"{m:.3f}", ha="center", va="bottom", color="white",
                fontsize=BASE_FONT - 2, fontweight="bold", rotation=90)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Grouped 5-fold CV value (mean ± SD)")
    panel_label(ax, "A")
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))

    # (B) paired effect sizes on the common test partition
    ax = axes[1]
    order = ["random_forest_vs_ridge", "random_forest_vs_dummy_median", "random_forest_vs_dummy_mean"]
    pretty = {"random_forest_vs_ridge": "RF vs Ridge",
              "random_forest_vs_dummy_median": "RF vs Dummy-median",
              "random_forest_vs_dummy_mean": "RF vs Dummy-mean"}
    sc = stat_cmp.set_index("comparison").loc[order]
    d_abs = sc["paired_effect_size_mean_over_sd"].abs().to_numpy()
    p_bh = sc["wilcoxon_p_bh"].to_numpy()
    yb = np.arange(len(order))
    colors = [C_MV if d > 0.8 else C_LIN for d in d_abs]
    ax.barh(yb, d_abs, height=0.55, color=colors, **BAR_EDGE)
    for yi, d, p in zip(yb, d_abs, p_bh):
        ax.text(max(d, 0.8) + 0.06, yi, f"{d:.2f}", va="center", fontsize=BASE_FONT)
    ax.axvline(0.8, color="black", ls="--", lw=2.2)  # large-effect boundary (caption)
    ax.set_yticks(yb, [pretty[o] for o in order])
    ax.set_ylim(-0.5, len(order) - 0.5)
    ax.set_xlim(0, d_abs.max() * 1.25)
    ax.set_xlabel("|Paired effect size| (mean / SD of paired error difference)")
    panel_label(ax, "B")
    print(sc[["paired_n", "paired_effect_size_mean_over_sd", "wilcoxon_p_bh"]].to_string())
    handles = [Patch(facecolor=C_MV, edgecolor="black", label="|d| > 0.8"),
               Patch(facecolor=C_LIN, edgecolor="black", label="|d| ≤ 0.8")]
    ax.legend(handles=handles, loc="lower right")

    save(fig, "fig_E_cv_and_significance")
    return fig, svr_f


_, svr_folds = fig_cv_and_significance()
plt.show()
print(svr_folds.round(4).to_string(index=False))
print("SVR fold mean:", svr_folds[["r2", "pearson", "spearman"]].mean().round(4).to_dict())
print("SVR fold SD  :", svr_folds[["r2", "pearson", "spearman"]].std(ddof=1).round(4).to_dict())

# %% [done]
print("All five figures written to", OUT_DIR)
