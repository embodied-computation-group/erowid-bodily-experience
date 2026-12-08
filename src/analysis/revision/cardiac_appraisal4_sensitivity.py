"""Four-level cardiac appraisal: sensitivity check on the Fig. 5 appraisal result.

The primary cardiac sentence coding run uses a
three-level appraisal (threatening / neutral / positive); a four-level rerun
adds "unpleasant" (negative without fear) on the same 8,068 sentences with the
same context, model and settings.  This script compares the two on one common
sentence set and asks whether the Fig. 5 conclusions hold on threat alone.

Common set: sentences with parse_status "ok" in BOTH runs and coded cardiac
(not_cardiac false) in BOTH runs, from reports whose current report-level class
is not "Excluded" (pipeline_config.apply_report_classes).  Direction is taken
from the primary run.  Difficulty is the mainline difficult-dominant rule.

Three threat definitions on the common set:
    three_level         primary run appraisal == threatening
    four_level_strict   four-level appraisal == threatening
    four_level_negative four-level appraisal in {threatening, unpleasant}

Outputs (text-free) in results/revision/cardiac_appraisal4/:
    appraisal_crosstab.csv     three-level x four-level appraisal counts
    threat_shares.csv          per class and pooled share, Wilson 95% CI, per definition
    difficulty_contrast.csv    Positive vs Difficult per class, Fisher exact, BH-FDR
                               over the eight classes (as Fig. 5d), per definition
    adjusted_model.csv         logit threat ~ class + direction, cluster-robust by
                               report (as the Fig. 5 sidecar), per definition
    summary.json               set sizes and headline values

Inputs: data/processed/paid_run_staging/cardiac_appraisal4/{parsed,manifest}.parquet
(gitignored) and results/revision/cardiac_subcoding/cardiac_codes.parquet.

Usage:
    .venv/Scripts/python.exe src/analysis/revision/cardiac_appraisal4_sensitivity.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_root = Path(__file__).resolve().parents[3]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.pipeline.pipeline_config import apply_report_classes  # noqa: E402
from src.visualization.manuscript import fig5_cardiac as f5  # noqa: E402

STAGE4 = _root / "data" / "processed" / "paid_run_staging" / "cardiac_appraisal4"
CODES = _root / "results" / "revision" / "cardiac_subcoding" / "cardiac_codes.parquet"
OUT = _root / "results" / "revision" / "cardiac_appraisal4"
N_REQUESTS = 8068

DEFINITIONS = {
    "three_level": lambda d: d["appraisal3"] == "threatening",
    "four_level_strict": lambda d: d["appraisal4"] == "threatening",
    "four_level_negative": lambda d: d["appraisal4"].isin(["threatening", "unpleasant"]),
}


def load_common() -> tuple[pd.DataFrame, dict]:
    codes = pd.read_parquet(CODES)
    codes["exp_id"] = codes["exp_id"].astype(str)
    p4 = pd.read_parquet(STAGE4 / "parsed.parquet")
    m4 = pd.read_parquet(STAGE4 / "manifest.parquet")
    assert len(p4) == N_REQUESTS and len(m4) == N_REQUESTS and len(codes) == N_REQUESTS
    p4["exp_id"] = p4["exp_id"].astype(str)
    four = p4[["exp_id", "sentence_id", "appraisal", "not_cardiac", "parse_status"]].rename(
        columns={"appraisal": "appraisal4", "not_cardiac": "not_cardiac4",
                 "parse_status": "parse_status4"})
    df = codes.rename(columns={"appraisal": "appraisal3"}).merge(
        four, on=["exp_id", "sentence_id"], how="inner", validate="one_to_one")
    assert len(df) == N_REQUESTS

    sizes = {"n_requests": N_REQUESTS,
             "n_ok_three_level": int((df["parse_status"] == "ok").sum()),
             "n_ok_four_level": int((df["parse_status4"] == "ok").sum())}
    ok = (df["parse_status"] == "ok") & (df["parse_status4"] == "ok")
    sizes["n_ok_both"] = int(ok.sum())
    df = df[ok].copy()
    n0 = len(df)
    df = apply_report_classes(df)  # current class; drops "Excluded"
    sizes["n_excluded_class"] = n0 - len(df)
    card = (~df["not_cardiac"].astype(bool)) & (~df["not_cardiac4"].astype(bool))
    sizes["n_not_cardiac_either"] = int((~card).sum())
    df = df[card].copy()
    for c in ("direction", "appraisal3", "appraisal4"):
        df[c] = df[c].astype(str)
    df = f5.attach_difficulty(df)
    sizes["n_common"] = len(df)
    sizes["n_reports"] = int(df["exp_id"].nunique())
    return df, sizes


def shares_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, rule in DEFINITIONS.items():
        thr = rule(df)
        for cls in f5.CLASSES_ALL + ["All classes"]:
            m = np.ones(len(df), bool) if cls == "All classes" else (df["drug_class"] == cls).values
            k, n = int(thr[m].sum()), int(m.sum())
            s, lo, hi = f5._wilson(k, n)
            rows.append({"definition": name, "drug_class": cls, "n_cardiac": n,
                         "n_threat": k, "share": s, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def difficulty_table(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for name, rule in DEFINITIONS.items():
        thr = rule(df)
        rows = []
        for cls in f5.CLASSES_ALL + ["All classes"]:
            sub = df if cls == "All classes" else df[df["drug_class"] == cls]
            t = thr.loc[sub.index]
            rec = {"definition": name, "drug_class": cls}
            k, n = {}, {}
            for g in ("Positive", "Difficult"):
                gm = sub["difficulty"] == g
                n[g], k[g] = int(gm.sum()), int(t[gm].sum())
                s, lo, hi = f5._wilson(k[g], n[g])
                rec.update({f"n_{g.lower()}": n[g], f"share_{g.lower()}": s,
                            f"ci_lo_{g.lower()}": lo, f"ci_hi_{g.lower()}": hi})
            rec["diff_minus_pos"] = rec["share_difficult"] - rec["share_positive"]
            enough = n["Positive"] >= f5.MIN_N and n["Difficult"] >= f5.MIN_N
            if enough:
                rec["odds_ratio"], rec["p"] = f5._fisher(k["Difficult"], n["Difficult"],
                                                         k["Positive"], n["Positive"])
            else:
                rec["odds_ratio"], rec["p"] = np.nan, np.nan
            rows.append(rec)
        d = pd.DataFrame(rows)
        fam = d["drug_class"].isin(f5.CLASSES) & d["p"].notna()
        d["q"] = np.nan
        d.loc[fam, "q"] = f5._fdr_correct(d.loc[fam, "p"].values)
        d["in_fdr_family"] = fam
        out.append(d)
    return pd.concat(out, ignore_index=True)


def model_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, rule in DEFINITIONS.items():
        d = df[["exp_id", "drug_class", "direction"]].copy()
        d["threat"] = rule(df).astype(int).values
        res = f5._fit(d, f5.FORMULA_MAIN)
        assert res.mle_retvals["converged"], name
        ci = res.conf_int()
        for term in res.params.index:
            t, lev = f5._term_parts(term)
            if t != "drug_class":
                continue
            rows.append({"definition": name, "level": lev, "reference": f5.REF_CLASS,
                         "odds_ratio": float(np.exp(res.params[term])),
                         "ci_low": float(np.exp(ci.loc[term, 0])),
                         "ci_high": float(np.exp(ci.loc[term, 1])),
                         "p": float(res.pvalues[term]),
                         "n": int(res.nobs), "n_clusters": int(d["exp_id"].nunique())})
    return pd.DataFrame(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    df, sizes = load_common()
    print(json.dumps(sizes, indent=1))

    xt = pd.crosstab(df["appraisal3"], df["appraisal4"], margins=True, margins_name="Total")
    xt.to_csv(OUT / "appraisal_crosstab.csv")
    sh = shares_table(df)
    sh.to_csv(OUT / "threat_shares.csv", index=False)
    dt = difficulty_table(df)
    dt.to_csv(OUT / "difficulty_contrast.csv", index=False)
    mt = model_table(df)
    mt.to_csv(OUT / "adjusted_model.csv", index=False)

    pooled = sh[sh["drug_class"] == "All classes"].set_index("definition")
    pos_diff = dt[dt["drug_class"] == "All classes"].set_index("definition")
    summary = {
        "sizes": sizes,
        "pooled_threat_share": {k: round(float(v), 4) for k, v in pooled["share"].items()},
        "pooled_positive_to_difficult": {
            k: [round(float(r["share_positive"]), 4), round(float(r["share_difficult"]), 4)]
            for k, r in pos_diff.iterrows()},
        "n_classes_fdr_below_005": {
            k: int(((g["q"] < 0.05) & g["in_fdr_family"]).sum())
            for k, g in dt.groupby("definition")},
        "classes_fdr_below_005": {
            k: sorted(g.loc[(g["q"] < 0.05) & g["in_fdr_family"], "drug_class"])
            for k, g in dt.groupby("definition")},
        "cannabinoid_or_vs_psychedelic": {
            k: round(float(g.loc[g["level"] == "Cannabinoid", "odds_ratio"].iloc[0]), 3)
            for k, g in mt.groupby("definition")},
        "class_order_by_share": {
            k: g[g["drug_class"].isin(f5.CLASSES)].sort_values("share", ascending=False)
                ["drug_class"].tolist()
            for k, g in sh.groupby("definition")},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(xt.to_string())
    print(json.dumps({k: v for k, v in summary.items() if k != "sizes"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
