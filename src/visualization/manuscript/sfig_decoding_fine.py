"""Supplementary figure: fine-grained (13-group) drug decoding.

The 13-group decoder; the main text (Fig. 3c, d) shows the eight-class
decoder:

    a  cross-validated macro-F1 by feature set (best estimator per set)
       against stratified chance
    b  row-normalised confusion matrix of the selected decoder on the
       held-out test set, ordered by pharmacological family, the two
       multi-member families outlined

Inputs are the mainline decoding outputs (src/analysis/intero_decoding.py,
results/decoding/metrics/); every displayed number is asserted against the
`decoding` section of registry/numbers.json before drawing.

Usage:
    .venv/Scripts/python.exe src/visualization/manuscript/sfig_decoding_fine.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.core.style import (  # noqa: E402
    INK,
    INK_LIGHT,
    SEQUENTIAL_CMAP,
    apply_manuscript_style,
    mm,
    panel_label,
    save_manuscript_figure,
)
from src.visualization.manuscript.fig3_fingerprints import (  # noqa: E402
    FEATURE_SET_NAMES,
    _leaf,
    _numbers,
    _same,
    _strip,
    _text_on,
    best_per_feature_set,
    panel_c as feature_set_panel,
)

DEFAULT_OUT_DIR = _ROOT / "figures"
STEM = "sfig_decoding_fine"
METRICS = _ROOT / "results" / "decoding" / "metrics"
CV_PATH = METRICS / "cv_results.csv"
CONFUSION_PATH = METRICS / "confusion_matrix.csv"
REPORT_PATH = METRICS / "classification_report_best.csv"

#: Confusion cells at or above this recall are annotated.
CM_ANNOT_MIN = 0.10

#: Pharmacological families for the fine-grained decoding taxonomy.
DECODING_FAMILIES = [
    ("serotonergic psychedelics", ["Psilocybin", "LSD", "Lysergamide",
                                   "Tryptamine", "DMT", "Phenethylamine"]),
    # No Salvia row: salvia_divinorum is Dissociative.
    ("", ["Dissociative"]),
    ("", ["Empathogen"]),
    ("", ["Stimulant"]),
    ("", ["Cannabinoid"]),
    ("", ["Deliriant"]),
    ("depressants and opioids", ["Depressant", "Opioid"]),
]


def load(nums: dict) -> dict:
    reg = nums["decoding"]
    cv = pd.read_csv(CV_PATH)
    best = best_per_feature_set(cv)
    chance = float(cv.loc[cv["model"] == "Chance (stratified)",
                          "cv_f1_macro_mean"].iloc[0])
    top = best.iloc[int(best["cv_f1_macro_mean"].idxmax())]
    _same(top["cv_f1_macro_mean"], _leaf(reg["macro_f1_cv_mean"]), "best CV macro-F1")
    _same(top["cv_f1_macro_std"], _leaf(reg["macro_f1_cv_sd"]), "best CV macro-F1 SD")
    _same(chance, _leaf(reg["chance_macro_f1"]), "stratified chance")
    if (top["feature_set"] != _leaf(reg["best_feature_set"])
            or top["model"] != _leaf(reg["best_model"])):
        raise AssertionError("selected feature set / estimator differ from numbers.json")

    counts = pd.read_csv(CONFUSION_PATH, index_col=0)
    order = [c for _, members in DECODING_FAMILIES for c in members]
    if set(order) != set(counts.index):
        raise AssertionError(f"confusion labels differ: {sorted(set(order) ^ set(counts.index))}")
    counts = counts.loc[order, order]
    if len(order) != int(_leaf(reg["n_classes"])):
        raise AssertionError("number of decoding groups differs from numbers.json")
    n_test = int(counts.values.sum())
    _same(n_test, _leaf(reg["n_test"]), "n_test", 0)
    recall = counts.div(counts.sum(axis=1), axis=0)
    rep = pd.read_csv(REPORT_PATH, index_col=0)
    for c in order:
        _same(recall.loc[c, c], rep.loc[c, "recall"], f"recall {c}", 1e-9)
        _same(rep.loc[c, "f1-score"], _leaf(reg["f1_per_class"])[c], f"F1 {c}")
    _same(rep.loc["macro avg", "f1-score"], _leaf(reg["macro_f1_test"]), "test macro-F1")
    print(f"  OK: 13-group decoding best CV macro-F1 {top['cv_f1_macro_mean']:.4f}, "
          f"chance {chance:.4f}, test n {n_test:,}, per-class recall and F1")
    return {"best": best, "chance": chance, "top": top, "recall": recall,
            "order": order, "n_test": n_test,
            "n_reports": int(_leaf(reg["n_reports"])),
            "test_f1": float(rep.loc["macro avg", "f1-score"])}


def confusion_panel(fig, gs, cax, recall: pd.DataFrame, order):
    ax = fig.add_subplot(gs)
    mat = recall.loc[order, order].values
    n = len(order)
    cmap = SEQUENTIAL_CMAP
    vmax = float(np.ceil(np.nanmax(mat) * 10) / 10)
    norm = mcolors.Normalize(vmin=0.0, vmax=vmax)
    qm = ax.pcolormesh(np.arange(n + 1), np.arange(n + 1), mat[::-1],
                       cmap=cmap, norm=norm, edgecolors="white",
                       linewidth=0.3, antialiased=True)
    for i in range(n):
        for j in range(n):
            v = mat[i, j]
            if v < CM_ANNOT_MIN:
                continue
            ax.text(j + 0.5, n - 1 - i + 0.5, f"{v:.2f}", ha="center",
                    va="center", fontsize=5, color=_text_on(cmap(norm(v))))
    pos = 0
    for fam, members in DECODING_FAMILIES:
        k = len(members)
        if k > 1:
            ax.add_patch(Rectangle((pos, n - pos - k), k, k, fill=False,
                                   edgecolor=INK, linewidth=0.8, zorder=5,
                                   clip_on=False))
            ax.text(pos + k / 2, n + 0.35, fam, fontsize=5.5, color=INK_LIGHT,
                    ha="center", va="bottom")
        pos += k
    ax.set_xticks(np.arange(n) + 0.5)
    ax.set_xticklabels(order, rotation=90, fontsize=6, color=INK)
    ax.set_yticks(np.arange(n) + 0.5)
    ax.set_yticklabels(order[::-1], fontsize=6, color=INK)
    ax.set_xlim(0, n)
    ax.set_ylim(0, n)
    ax.set_aspect("equal")
    ax.set_xlabel("Predicted group", fontsize=7, color=INK, labelpad=2)
    ax.set_ylabel("True group", fontsize=7, color=INK, labelpad=2)
    _strip(ax)
    ax.tick_params(axis="both", pad=1.5)
    cb = fig.colorbar(qm, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=5.5, length=1.5, width=0.4, color=INK,
                      labelcolor=INK, pad=1.0)
    cb.set_label("Share of true group", fontsize=5.5, color=INK, labelpad=2.0)
    cb.set_ticks([0.0, vmax])
    cb.set_ticklabels(["0.0", f"{vmax:.1f}"])
    return ax


def build_figure(d: dict):
    fig = plt.figure(figsize=(mm(180), mm(95)))
    gs_a = fig.add_gridspec(1, 1, left=0.150, right=0.400, top=0.880, bottom=0.300)
    ax_a = feature_set_panel(fig, gs_a[0], d["best"], d["chance"], xmax=0.3)
    gs_b = fig.add_gridspec(1, 1, left=0.575, right=0.925, top=0.900, bottom=0.200)
    cax = fig.add_axes([0.945, 0.200, 0.008, 0.180])
    ax_b = confusion_panel(fig, gs_b[0], cax, d["recall"], d["order"])
    for ax, letter, x in ((ax_a, "a", 0.010), (ax_b, "b", 0.470)):
        box = ax.get_position()
        dx = (x - box.x0) * 180.0
        dy = (0.975 - box.y1) * 95.0
        panel_label(ax, letter, dx_mm=dx, dy_mm=dy)
    return fig


def write_legend(d: dict, out_dir: Path) -> Path:
    top, chance, best = d["top"], d["chance"], d["best"]
    recall = d["recall"]
    rec = {c: float(recall.loc[c, c]) for c in d["order"]}
    lo, hi = min(rec, key=rec.get), max(rec, key=rec.get)
    others = best[best["feature_set"] != top["feature_set"]].sort_values(
        "cv_f1_macro_mean", ascending=False)
    others_txt = "; ".join(f"{FEATURE_SET_NAMES[r.feature_set]} {r.cv_f1_macro_mean:.3f}"
                           for r in others.itertuples())
    fams = "; ".join(f"{fam}: {', '.join(m)}" for fam, m in DECODING_FAMILIES if fam)
    text = f"""<!-- Generated by the supplementary decoding script; every number is
formatted from the data and asserted against the numbers registry. Do not edit
by hand. -->

# Supplementary Figure (fine-grained decoding) — draft legend

**Interoceptive content also separates single psychedelic substances.**

Decoding with a {len(d['order'])}-group target in which the psychedelic class is
split into psilocybin, LSD and DMT and into lysergamide, tryptamine and
phenethylamine chemotype groups, the other seven drug classes kept whole
(*n* = {d['n_reports']:,} reports; groups with fewer than 300 reports are
dropped). **a**, Mean macro-F1 over five-fold stratified cross-validation on
the training set (80% of reports) for the best estimator of each feature set;
bars are the cross-validation standard deviation and the dashed line is the
stratified-chance baseline ({chance:.3f}). The score summary and topic shares
with logistic regression reach {top['cv_f1_macro_mean']:.3f} ±
{top['cv_f1_macro_std']:.3f}, {top['cv_f1_macro_mean'] / chance:.1f} times
chance (other sets: {others_txt}). **b**, Confusion matrix of the selected
decoder on the held-out test set (*n* = {d['n_test']:,} reports), normalised by
row so each cell is the share of a true group assigned to each predicted group.
Groups are ordered by pharmacological family, and the two multi-member families
are outlined ({fams}). Cells of {CM_ANNOT_MIN:.2f} or more are annotated.
Recall ranges from {rec[lo]:.2f} ({lo}) to {rec[hi]:.2f} ({hi}); test
macro-F1 is {d['test_f1']:.3f}. The main-text decoder (Fig. 3c, d) uses the
eight drug classes; this finer target mixes single substances with classes and
is reported for comparison.
"""
    path = out_dir / f"{STEM}_legend.md"
    path.write_text(text, encoding="utf-8")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_manuscript_style()
    d = load(_numbers())
    fig = build_figure(d)
    for p in save_manuscript_figure(fig, out_dir / STEM):
        print(f"  wrote {p}")
    plt.close(fig)
    print(f"  wrote {write_legend(d, out_dir)}")


if __name__ == "__main__":
    main()
