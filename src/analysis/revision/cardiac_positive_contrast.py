"""Cardiac appraisal: Cannabinoid versus other classes within Positive and within Difficult reports.

Supports the Fig. 5 text. Fig. 5d compares Positive with Difficult reports
inside each class; this script compares classes inside one difficulty group:
is the Cannabinoid threatening share already higher than the Stimulant share
(and than the other analysed classes pooled) in reports tagged Positive, and
in reports tagged Difficult?

Data: the Fig. 5 sentence-level frame, built with fig5_cardiac.py's own loaders
(load_codes, attach_difficulty): coded cardiac sentences from reports inside
the taxonomy, with the mainline difficult-dominant group of their report.
"Other analysed classes" = the seven analysed classes other than Cannabinoid
(Other is not an analysed class and is left out).

Per contrast (group x comparison):
    Fisher's exact test (2x2, two-sided), sentences as independent units,
        odds ratio = Cannabinoid odds of threatening / comparison odds;
    logistic regression threat ~ cannabinoid indicator on the same sentences,
        standard errors clustered by report (statsmodels cov_type='cluster'),
        odds ratio with Wald 95% CI and p.

Output (text-free):
    results/revision/cardiac_subcoding/positive_contrast.csv

Counts are asserted against figures/fig5_cardiac_difficulty.csv.

Usage:
    .venv/Scripts/python.exe src/analysis/revision/cardiac_positive_contrast.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats as sp_stats

_root = Path(__file__).resolve().parents[3]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.visualization.manuscript import fig5_cardiac as f5  # noqa: E402

OUT = _root / "results" / "revision" / "cardiac_subcoding" / "positive_contrast.csv"
SIDECAR = _root / "figures" / "fig5_cardiac_difficulty.csv"
FOCUS = "Cannabinoid"
GROUPS = ["Positive", "Difficult"]
COMPARISONS = {
    "Stimulant": ["Stimulant"],
    "other_analysed_classes": [c for c in f5.CLASSES if c != FOCUS],
}


def contrast(card: pd.DataFrame, group: str, comp_name: str, comp_classes: list) -> dict:
    sub = card[(card["difficulty"] == group)
               & card["drug_class"].isin([FOCUS] + comp_classes)].copy()
    sub["threat"] = (sub["appraisal"] == "threatening").astype(int)
    sub["cannabinoid"] = (sub["drug_class"] == FOCUS).astype(int)
    a = sub[sub["cannabinoid"] == 1]
    b = sub[sub["cannabinoid"] == 0]
    k1, n1, k2, n2 = int(a["threat"].sum()), len(a), int(b["threat"].sum()), len(b)

    odds, p = sp_stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]],
                                    alternative="two-sided")

    groups = pd.factorize(sub["exp_id"])[0]
    res = smf.logit("threat ~ cannabinoid", data=sub).fit(
        disp=False, maxiter=200, cov_type="cluster", cov_kwds={"groups": groups})
    assert res.mle_retvals["converged"], (group, comp_name)
    assert int(res.nobs) == n1 + n2
    ci = res.conf_int().loc["cannabinoid"]
    return {
        "group": group,
        "comparison": comp_name,
        "comparison_classes": ";".join(comp_classes),
        "n_threatening_cannabinoid": k1,
        "n_cannabinoid": n1,
        "n_reports_cannabinoid": int(a["exp_id"].nunique()),
        "share_cannabinoid": k1 / n1,
        "n_threatening_comparison": k2,
        "n_comparison": n2,
        "n_reports_comparison": int(b["exp_id"].nunique()),
        "share_comparison": k2 / n2,
        "fisher_odds_ratio": float(odds),
        "fisher_p": float(p),
        "logit_odds_ratio": float(np.exp(res.params["cannabinoid"])),
        "logit_ci_lo": float(np.exp(ci[0])),
        "logit_ci_hi": float(np.exp(ci[1])),
        "logit_p_cluster": float(res.pvalues["cannabinoid"]),
        "n_report_clusters": int(sub["exp_id"].nunique()),
    }


def main() -> int:
    card, _excl = f5.load_codes()
    card = f5.attach_difficulty(card)

    rows = [contrast(card, g, name, cls)
            for g in GROUPS for name, cls in COMPARISONS.items()]
    out = pd.DataFrame(rows)

    # Counts must equal the Fig. 5d sidecar.
    side = pd.read_csv(SIDECAR).set_index("drug_class")
    print("Assertions against fig5_cardiac_difficulty.csv:")
    for _, row in out.iterrows():
        g = row["group"].lower()
        cls = row["comparison_classes"].split(";")
        want = (int(side.loc[FOCUS, f"n_threatening_{g}"]), int(side.loc[FOCUS, f"n_{g}"]),
                int(side.loc[cls, f"n_threatening_{g}"].sum()), int(side.loc[cls, f"n_{g}"].sum()))
        got = (row["n_threatening_cannabinoid"], row["n_cannabinoid"],
               row["n_threatening_comparison"], row["n_comparison"])
        print(f"  {row['group']:<9} vs {row['comparison']:<22} {got}  "
              f"{'OK' if tuple(map(int, got)) == want else 'MISMATCH ' + str(want)}")
        assert tuple(map(int, got)) == want, (row["group"], row["comparison"], got, want)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(out[["group", "comparison", "n_threatening_cannabinoid", "n_cannabinoid",
                   "n_threatening_comparison", "n_comparison", "fisher_odds_ratio",
                   "fisher_p", "logit_odds_ratio", "logit_ci_lo", "logit_ci_hi",
                   "logit_p_cluster", "n_report_clusters"]].to_string(index=False))
    print(f"Wrote {OUT.relative_to(_root)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
