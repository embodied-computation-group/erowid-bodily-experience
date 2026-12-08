"""Supplementary figure: domain shares by social setting.

This is the social-setting slope chart: domains with a significant one-way ANOVA across the three
social settings (BH-FDR over the ten domains), mean share with 95% CI at each
setting, the three domains with the largest movement in full ink.

Analysis rules are inherited from the results scripts, which are not modified:

  * report population and domain proportions
      src/visualization/difficulty_domain_deepdive.py::load_data
  * social-setting assignment (first match in SOCIAL_CATS declaration order)
      src/visualization/intero_comparison_figures.py::_assign_social
  * BH-FDR
      src/visualization/difficulty_domain_deepdive.py::_fdr_correct

Group Ns are asserted against registry/numbers.json (social.n_per_group)
before anything is drawn.

The data sidecar keeps its Fig. 4-era name, fig4_social_domain_means.csv,
because src/analysis/revision/covariates.py reads it under that name.

Usage:
    .venv/Scripts/python.exe src/visualization/manuscript/sfig_social_setting.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats as sp_stats  # noqa: E402

_root = Path(__file__).resolve().parents[3]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.core.style import (  # noqa: E402
    DOMAIN_LABELS,
    DOMAIN_LABELS_SHORT,
    DOMAIN_ORDER,
    FONT_SIZE_LABEL,
    FONT_SIZE_TICK,
    INK,
    INK_FAINT,
    INK_LIGHT,
    SOCIAL_CATS,
    SOCIAL_COLORS,
    apply_manuscript_style,
    mm,
    save_manuscript_figure,
)

# Results-script helpers (importing them applies the old figure style;
# apply_manuscript_style() below undoes that) and Fig. 4's generic helpers.
from src.visualization.difficulty_domain_deepdive import (  # noqa: E402
    _fdr_correct,
    load_data as load_difficulty_data,
)
from src.visualization.intero_comparison_figures import (  # noqa: E402
    _assign_social,
    _extract_categories,
)
from src.visualization.manuscript.fig4_distress import (  # noqa: E402
    DOMAIN_COLS,
    INPUT_DIR,
    _declutter,
    _leaf,
    _mean_ci,
    _numbers_json,
)

DEFAULT_OUT_DIR = _root / "figures"
STEM = "sfig_social_setting"
CSV_NAME = "fig4_social_domain_means.csv"

SOCIAL_GROUPS = list(SOCIAL_CATS)          # Alone, Small Group, Large/Public
SOCIAL_XLABELS = {"Alone": "Alone", "Small Group": "Small\ngroup",
                  "Large/Public": "Large/\npublic"}

# Single-column canvas, millimetres from the bottom-left.
FIG_W_MM = 88.0
FIG_H_MM = 72.0
AX_BOX = (18.0, 10.0, 36.0, 58.0)


def _key(g: str) -> str:
    return g.lower().replace("/", "_").replace(" ", "_")


# ---------------------------------------------------------------------------
# Computation
# ---------------------------------------------------------------------------

def compute_social():
    print("Loading report-level domain proportions ...")
    df, domain_cols = load_difficulty_data(INPUT_DIR)
    assert domain_cols == DOMAIN_COLS, "domain column order changed"

    cat_map = _extract_categories(df)
    df["social"] = _assign_social(df, cat_map)
    df_s = df[df["social"].notna()].copy()
    n_social_group = {g: int((df_s["social"] == g).sum()) for g in SOCIAL_GROUPS}

    want = _leaf(_numbers_json()["social"]["n_per_group"])
    print("Assertions against registry/numbers.json:")
    for g in SOCIAL_GROUPS:
        print(f"  social     {g:<12} computed {n_social_group[g]:>6,}  "
              f"numbers.json {int(want[g]):>6,}  "
              f"{'OK' if n_social_group[g] == int(want[g]) else 'MISMATCH'}")
    for g in SOCIAL_GROUPS:
        assert n_social_group[g] == int(want[g]), (
            f"social group {g}: {n_social_group[g]} != {want[g]}")

    rows = []
    for dom, col in zip(DOMAIN_ORDER, DOMAIN_COLS):
        rec = {"domain": dom, "domain_label": DOMAIN_LABELS_SHORT[dom]}
        arrays = []
        for g in SOCIAL_GROUPS:
            vals = df_s.loc[df_s["social"] == g, col]
            m, lo, hi, n = _mean_ci(vals)
            k = _key(g)
            rec[f"mean_{k}"] = m
            rec[f"ci_lo_{k}"] = lo
            rec[f"ci_hi_{k}"] = hi
            rec[f"n_{k}"] = n
            arrays.append(np.asarray(vals, dtype=float))
        f, p = sp_stats.f_oneway(*arrays)
        rec["F"] = float(f)
        rec["p"] = float(p)
        means = [rec[f"mean_{_key(g)}"] for g in SOCIAL_GROUPS]
        rec["range"] = float(max(means) - min(means))
        rows.append(rec)
    social_means = pd.DataFrame(rows)
    social_means["q"] = _fdr_correct(social_means["p"].values)
    social_means["significant"] = social_means["q"] < 0.05
    return social_means, n_social_group


# ---------------------------------------------------------------------------
# Panel (unchanged from the former Fig. 4c)
# ---------------------------------------------------------------------------

def _panel(ax, social_means, n_emphasis=3):
    sig = social_means[social_means["significant"]].copy()
    n_hidden = int((~social_means["significant"]).sum())
    sig = sig.sort_values("range", ascending=False)
    emphasised = list(sig["domain"].head(n_emphasis))

    keys = [_key(g) for g in SOCIAL_GROUPS]
    x = np.arange(len(SOCIAL_GROUPS), dtype=float)

    for _, r in sig.iterrows():
        ys = np.array([r[f"mean_{k}"] * 100 for k in keys])
        los = np.array([r[f"ci_lo_{k}"] * 100 for k in keys])
        his = np.array([r[f"ci_hi_{k}"] * 100 for k in keys])
        hot = r["domain"] in emphasised
        ax.plot(x, ys, color=INK if hot else INK_LIGHT,
                lw=1.0 if hot else 0.5, zorder=3 if hot else 2,
                solid_capstyle="round")
        for xi, lo, hi in zip(x, los, his):
            ax.plot([xi, xi], [lo, hi], color=INK_FAINT, lw=0.5,
                    solid_capstyle="butt", zorder=1)
        for xi, yi, g in zip(x, ys, SOCIAL_GROUPS):
            ax.plot([xi], [yi], marker="o", ms=2.8, color=SOCIAL_COLORS[g],
                    mew=0.0, linestyle="none", zorder=4)

    # Tick labels stay ink: the lightest step of the ordinal ramp does not
    # clear Nature's 4.5:1 text-contrast floor.  Colour rides on the markers.
    ax.set_xticks(x)
    ax.set_xticklabels([SOCIAL_XLABELS[g] for g in SOCIAL_GROUPS],
                       fontsize=FONT_SIZE_TICK, linespacing=1.15, color=INK)
    ax.set_xlim(-0.35, len(SOCIAL_GROUPS) - 1 + 0.35)
    ax.set_ylabel("Share of topic-assigned\nsentences (%)",
                  fontsize=FONT_SIZE_LABEL, labelpad=2, linespacing=1.2)
    ax.tick_params(axis="x", length=0, pad=1.5)
    ax.tick_params(axis="y", pad=1.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    lo_all = min(sig[f"ci_lo_{k}"].min() for k in keys) * 100
    hi_all = max(sig[f"ci_hi_{k}"].max() for k in keys) * 100
    pad = (hi_all - lo_all) * 0.08
    ax.set_ylim(lo_all - pad, hi_all + pad)

    # direct labels at the right end, de-cluttered
    ax.figure.canvas.draw()
    h_pt = ax.get_window_extent().height / ax.figure.dpi * 72.0
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    min_sep = (FONT_SIZE_TICK + 1.1) / h_pt * span

    ends = np.array([r[f"mean_{keys[-1]}"] * 100 for _, r in sig.iterrows()])
    placed = _declutter(ends, min_sep)
    for (_, r), y_lab in zip(sig.iterrows(), placed):
        hot = r["domain"] in emphasised
        ax.annotate(
            r["domain_label"],
            xy=(x[-1] + 0.12, y_lab),
            xycoords=("data", "data"),
            fontsize=FONT_SIZE_TICK, va="center", ha="left",
            color=INK if hot else INK_LIGHT,
            fontweight="bold" if hot else "normal",
            annotation_clip=False,
        )
    return list(sig["domain"]), emphasised, n_hidden


def build_figure(social_means):
    apply_manuscript_style()
    fig = plt.figure(figsize=(mm(FIG_W_MM), mm(FIG_H_MM)))
    x, y, w, h = AX_BOX
    ax = fig.add_axes([x / FIG_W_MM, y / FIG_H_MM, w / FIG_W_MM, h / FIG_H_MM])
    shown, emphasised, n_hidden = _panel(ax, social_means)
    return fig, shown, emphasised, n_hidden


# ---------------------------------------------------------------------------
# Legend
# ---------------------------------------------------------------------------

def write_legend(social_means, n_social_group, shown, emphasised, n_hidden,
                 out_dir: Path) -> Path:
    hidden = list(social_means.loc[~social_means["significant"], "domain"])

    def and_list(domains):
        names = [DOMAIN_LABELS[d].lower() for d in domains]
        if len(names) == 1:
            return names[0]
        # serial comma when a name itself contains "and" ("fatigue and energy")
        last = ", and " if any(" and " in n for n in names) else " and "
        return f"{', '.join(names[:-1])}{last}{names[-1]}"

    def tags(g):
        xs = [f'"{x}"' for x in SOCIAL_CATS[g]]
        return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " or " + xs[-1]

    text = f"""<!-- Generated by the social-setting supplementary script; every number is
formatted from the data and asserted against the numbers registry. Do not edit
by hand. -->

# Supplementary Figure (social setting) — draft legend

**Bodily domain shares differ modestly by social setting.**

Mean share of all topic-assigned sentences (including non-interoceptive \
topics) falling in each bodily domain, by social setting (alone, \
*n* = {n_social_group['Alone']:,} reports; small group, \
*n* = {n_social_group['Small Group']:,}; large or public, \
*n* = {n_social_group['Large/Public']:,}). Points are setting means and \
whiskers 95% confidence intervals from the normal approximation to the \
standard error of the per-report proportions. Only the {len(shown)} domains \
whose one-way ANOVA across the three settings survives Benjamini–Hochberg \
correction over the ten domains are drawn; the {n_hidden} without a \
significant gradient ({and_list(hidden)}) are not shown. The \
{len(emphasised)} domains with the largest movement ({and_list(emphasised)}) \
are drawn in full ink. Settings are assigned from Erowid tags, the first \
match deciding in the order alone (tag {tags('Alone')}), small group \
({tags('Small Group')}) and large or public ({tags('Large/Public')}); \
comparisons are not adjusted for drug class or route. Report population: \
reports with at least one topic assignment, including assignments to \
non-interoceptive topics.
"""
    path = out_dir / f"{STEM}_legend.md"
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 66)
    print("SUPPLEMENTARY FIGURE — social setting")
    print("=" * 66)

    social_means, n_social_group = compute_social()

    p = out_dir / CSV_NAME
    social_means.to_csv(p, index=False)
    print(f"  wrote {p}")

    fig, shown, emphasised, n_hidden = build_figure(social_means)
    for w in save_manuscript_figure(fig, out_dir / STEM):
        print(f"  wrote {w}")
    plt.close(fig)
    print(f"    domains shown ({len(shown)}): "
          f"{', '.join(DOMAIN_LABELS_SHORT[d] for d in shown)}")
    print(f"    emphasised: "
          f"{', '.join(DOMAIN_LABELS_SHORT[d] for d in emphasised)}")
    print(f"    domains hidden: {n_hidden}")

    leg = write_legend(social_means, n_social_group, shown, emphasised,
                       n_hidden, out_dir)
    print(f"  wrote {leg}")
    print("\nDone.")


if __name__ == "__main__":
    main()
