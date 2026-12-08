"""Full-run analysis of the report-level experiential dimension ratings (experiential ratings run).

Seven
dimensions rated by gpt-4.1-mini (temperature 0, single call, Batch API) on the 29,727
topic-population reports, twice: masked (interoceptive sentences at score >= 0.75
replaced by "[...]") and unmasked. The ratings are LLM-only and exploratory; the only
validity evidence is internal (known groups, masked/unmasked shift, inter-dimension
structure, pilot rerun agreement).

Steps (outputs in results/revision/dimension_ratings/, listed in its README):
  1. Parse the six Batch output shards with the repo parser, per-shard QC, coverage.
  2. Rating distributions, masked vs unmasked.
  3. Known groups: Cohen's d (bootstrap 95% CI) for the Bad Trips, Mystical
     Experiences and Entities / Beings tags vs the rest.
  4. Masked vs unmasked paired shift, pooled and per drug class.
  5. Inter-dimension correlations (Spearman; Pearson for anxiety x paranoia), PCA.
  6. Drug-class profiles (mean, 95% CI), masked primary.
  7. Domain share x masked rating Spearman matrix, BH-FDR over 70 cells; raw and
     adjusted for class + log length (rank residuals).
  8. Cardiac-beyond-anxiety logistic regression (Difficult vs Positive).
  Plus: rerun agreement with the 2,000-report pilot (same prompt, same reports) and
  the pilot's own known-groups / correlation values recomputed from its parsed file.

Inputs (no report text is read or written):
  data/processed/paid_run_staging/dimensions/full_single_tok/*_tok0[123]_output.jsonl
  data/processed/paid_run_staging/dimensions/manifest.parquet
  data/processed/paid_run_staging/dimensions/parsed.parquet          (pilot, single-call)
  results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet (non-text cols)

Usage:
    .venv/Scripts/python.exe src/analysis/revision/dimension_ratings_full.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats as sps  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

_root = Path(__file__).resolve().parents[3]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.analysis.revision.paid_runs.parse_results import parse_files  # noqa: E402
from src.analysis.revision.paid_runs.prompts import DIMENSIONS_SCHEMA  # noqa: E402
from src.pipeline.pipeline_config import EXCLUDED_CLASS, apply_report_classes  # noqa: E402
from src.core.style import (  # noqa: E402
    DIVERGING_CMAP,
    DOMAIN_LABELS,
    DOMAIN_ORDER,
    DRUG_CLASS_COLORS,
    DRUG_CLASS_DISPLAY_ORDER,
    apply_figure_style,
)

SEED = 42
N_BOOT = 2000
STAGE = _root / "data/processed/paid_run_staging/dimensions"
SHARD_DIR = STAGE / "full_single_tok"
TOPICS = _root / "results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet"
OUT = _root / "results/revision/dimension_ratings"

DIMS = ["euphoria", "ego_dissolution_pleasant", "perceptual_alteration", "sedation",
        "anxiety", "paranoia_loss_of_control", "valence"]
DIM_LABELS = {"euphoria": "Euphoria", "ego_dissolution_pleasant": "Ego dissolution (pleasant)",
              "perceptual_alteration": "Perceptual alteration", "sedation": "Sedation",
              "anxiety": "Anxiety", "paranoia_loss_of_control": "Paranoia / loss of control",
              "valence": "Valence"}
TAGS = ["Bad Trips", "Mystical Experiences", "Entities / Beings"]
CLASSES = DRUG_CLASS_DISPLAY_ORDER + ["Other"]
SHARDS = [f"{v}_tok0{i}" for v in ("masked", "unmasked") for i in (1, 2, 3)]
assert set(DIMS) == set(DIMENSIONS_SCHEMA)


def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp


def boot_d(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n_boot=N_BOOT, chunk=250):
    """Stratified bootstrap of pooled-SD Cohen's d for every column of a, b (2-D)."""
    out = []
    for start in range(0, n_boot, chunk):
        k = min(chunk, n_boot - start)
        ia = rng.integers(0, len(a), size=(k, len(a)))
        ib = rng.integers(0, len(b), size=(k, len(b)))
        A, B = a[ia], b[ib]                       # k x n x dims
        ma, mb = A.mean(1), B.mean(1)
        va, vb = A.var(1, ddof=1), B.var(1, ddof=1)
        sp = np.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2))
        out.append((ma - mb) / sp)
    D = np.vstack(out)
    return np.percentile(D, 2.5, axis=0), np.percentile(D, 97.5, axis=0)


def qwk(x: np.ndarray, y: np.ndarray, levels) -> float:
    k = len(levels)
    idx = {v: i for i, v in enumerate(levels)}
    O = np.zeros((k, k))
    for a, b in zip(x, y):
        O[idx[a], idx[b]] += 1
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()


def rank_resid(v: np.ndarray, X: np.ndarray) -> np.ndarray:
    r = sps.rankdata(v)
    beta, *_ = np.linalg.lstsq(X, r, rcond=None)
    return r - X @ beta


# --------------------------------------------------------------------------- 1. parse
def step_parse():
    long_parts, qc_rows = [], []
    for s in SHARDS:
        f = SHARD_DIR / f"{s}_output.jsonl"
        n_lines = sum(1 for ln in open(f, encoding="utf-8") if ln.strip())
        df = parse_files("dimensions", [f])
        df["shard"] = s
        req = df.drop_duplicates("custom_id")
        vc = req["parse_status"].value_counts()
        ok = df[df.parse_status == "ok"]
        out_of_range = sum(int((~ok.loc[ok.dimension == d, "rating"].isin(DIMENSIONS_SCHEMA[d])).sum())
                           for d in DIMS)
        qc_rows.append({
            "shard": s, "version": req["version"].iloc[0], "output_lines": n_lines,
            "requests_parsed": len(req), "unique_exp_ids": req["exp_id"].nunique(),
            "ok": int(vc.get("ok", 0)), "api_error": int(vc.get("api_error", 0)),
            "invalid_json": int(vc.get("invalid_json", 0)),
            "missing_key": int(vc.get("missing_key", 0)), "extra_key": int(vc.get("extra_key", 0)),
            "bad_value_out_of_range": int(vc.get("bad_value", 0)),
            "out_of_range_among_ok": int(out_of_range),
            "finish_reason_not_stop": int((req["finish_reason"] != "stop").sum()),
            "prompt_tokens": int(req["prompt_tokens"].sum()),
            "completion_tokens": int(req["completion_tokens"].sum()),
            "cached_tokens": int(req["cached_tokens"].fillna(0).sum()),
        })
        long_parts.append(df)
    long = pd.concat(long_parts, ignore_index=True)
    qc = pd.DataFrame(qc_rows)
    long.to_parquet(SHARD_DIR / "parsed_full_long.parquet", index=False)

    wide = (long.pivot_table(index=["exp_id", "version"], columns="dimension", values="rating",
                             aggfunc="first").reset_index())
    status = long.drop_duplicates("custom_id")[["exp_id", "version", "parse_status", "shard"]]
    dup = status.duplicated(["exp_id", "version"]).sum()
    wide = status.merge(wide, on=["exp_id", "version"], how="left")
    wide["version"] = wide["version"].map({"masked": "M", "unmasked": "U"})
    for d in DIMS:
        wide[d] = wide[d].astype("Int64")
    wide = wide[["exp_id", "version", *DIMS, "parse_status", "shard"]]
    return long, wide, qc, int(dup)


def main() -> None:
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    apply_figure_style()
    summary: dict = {}

    print("1. parse")
    long, wide, qc, dup = step_parse()
    man = pd.read_parquet(STAGE / "manifest.parquet")
    man["exp_id"] = man["exp_id"].astype(str)
    # The manifest stores drug_class from staging time (the taxonomy then in force);
    # the current report-level class replaces it.  Ratings do not depend on class.
    man = man.rename(columns={"drug_class": "staged_drug_class"})
    man = apply_report_classes(man, drop_excluded=False)
    wide["exp_id"] = wide["exp_id"].astype(str)
    wide.to_parquet(OUT / "ratings_full_wide.parquet", index=False)
    qc.to_csv(OUT / "parse_qc_by_shard.csv", index=False)
    cov = []
    for v in ("M", "U"):
        w = wide[wide.version == v]
        ids = set(w.exp_id)
        cov.append({"version": v, "manifest_reports": len(man), "returned": len(ids),
                    "ok": int((w.parse_status == "ok").sum()),
                    "missing_from_output": len(set(man.exp_id) - ids),
                    "not_in_manifest": len(ids - set(man.exp_id))})
    cov = pd.DataFrame(cov)
    cov.to_csv(OUT / "coverage.csv", index=False)
    summary["duplicate_exp_version_rows"] = dup
    summary["coverage"] = cov.to_dict("records")
    print(qc.to_string()); print(cov.to_string())

    # Every analysis below runs on the class-taxonomy population: reports whose
    # current class is "Excluded" are dropped (coverage above counts all).
    excluded_ids = set(man.loc[man["drug_class"] == EXCLUDED_CLASS, "exp_id"])
    summary["n_reports_excluded_class"] = len(excluded_ids)
    print(f"  dropping {len(excluded_ids):,} reports whose class is Excluded")
    man = man[man["drug_class"] != EXCLUDED_CLASS].copy()
    wide = wide[~wide["exp_id"].isin(excluded_ids)]

    ok = wide[wide.parse_status == "ok"].copy()
    for d in DIMS:
        ok[d] = ok[d].astype(float)
    M = ok[ok.version == "M"].set_index("exp_id")[DIMS]
    U = ok[ok.version == "U"].set_index("exp_id")[DIMS]
    meta = man.set_index("exp_id")
    Mm = M.join(meta, how="inner")
    Um = U.join(meta, how="inner")

    # ----------------------------------------------------------------------- 2. distributions
    print("2. distributions")
    rows = []
    for ver, X in (("masked", M), ("unmasked", U)):
        for d in DIMS:
            for lvl in DIMENSIONS_SCHEMA[d]:
                n = int((X[d] == lvl).sum())
                rows.append({"version": ver, "dimension": d, "level": lvl, "n": n,
                             "share": n / len(X)})
    dist = pd.DataFrame(rows)
    dist.to_csv(OUT / "distributions.csv", index=False)
    desc = []
    for ver, X in (("masked", M), ("unmasked", U)):
        for d in DIMS:
            desc.append({"version": ver, "dimension": d, "n": len(X), "mean": X[d].mean(),
                         "sd": X[d].std(), "median": X[d].median(),
                         "share_floor": (X[d] == min(DIMENSIONS_SCHEMA[d])).mean(),
                         "share_ceiling": (X[d] == max(DIMENSIONS_SCHEMA[d])).mean()})
    desc = pd.DataFrame(desc)
    desc.to_csv(OUT / "descriptives.csv", index=False)

    # ----------------------------------------------------------------------- 3. known groups
    print("3. known groups")
    rows = []
    for ver, X in (("masked", Mm), ("unmasked", Um)):
        for t in TAGS:
            flag = X[f"tag_{t}"].values
            a, b = X.loc[flag, DIMS].values, X.loc[~flag, DIMS].values
            lo, hi = boot_d(a, b, rng)
            for j, d in enumerate(DIMS):
                rows.append({"version": ver, "tag": t, "dimension": d, "n_tag": len(a),
                             "n_rest": len(b), "mean_tag": a[:, j].mean(), "mean_rest": b[:, j].mean(),
                             "d": cohen_d(a[:, j], b[:, j]), "ci_lo": lo[j], "ci_hi": hi[j]})
    kg = pd.DataFrame(rows)
    kg.to_csv(OUT / "known_groups_d.csv", index=False)

    # ----------------------------------------------------------------------- 4. masked vs unmasked
    print("4. masked vs unmasked")
    common = M.index.intersection(U.index)
    Dm = (M.loc[common] - U.loc[common])      # masked minus unmasked
    cls = meta.loc[common, "drug_class"]
    rows = []
    for grp, idx in [("All", common)] + [(c, cls.index[cls == c]) for c in CLASSES]:
        for d in DIMS:
            x = Dm.loc[idx, d].values
            se = x.std(ddof=1) / np.sqrt(len(x))
            t, p = sps.ttest_1samp(x, 0.0)
            rows.append({"group": grp, "dimension": d, "n": len(x),
                         "mean_masked": M.loc[idx, d].mean(), "mean_unmasked": U.loc[idx, d].mean(),
                         "mean_diff": x.mean(), "ci_lo": x.mean() - 1.96 * se, "ci_hi": x.mean() + 1.96 * se,
                         "d_z": x.mean() / x.std(ddof=1) if x.std(ddof=1) > 0 else np.nan,
                         "share_identical": float((x == 0).mean()), "p": p,
                         "spearman_M_U": sps.spearmanr(M.loc[idx, d], U.loc[idx, d])[0],
                         "qwk_M_U": qwk(M.loc[idx, d].astype(int).values, U.loc[idx, d].astype(int).values,
                                        DIMENSIONS_SCHEMA[d])})
    shift = pd.DataFrame(rows)
    shift["q_bh"] = multipletests(shift["p"], method="fdr_bh")[1]
    shift.to_csv(OUT / "masked_vs_unmasked_shift.csv", index=False)
    summary["paired_reports"] = int(len(common))
    summary["share_all_seven_identical_M_U"] = float((Dm == 0).all(axis=1).mean())

    # ----------------------------------------------------------------------- 5. correlations, PCA
    print("5. correlations")
    for ver, X in (("masked", M), ("unmasked", U)):
        X[DIMS].corr(method="spearman").to_csv(OUT / f"corr_spearman_{ver}.csv")
        X[DIMS].corr(method="pearson").to_csv(OUT / f"corr_pearson_{ver}.csv")
    ap = {}
    for ver, X in (("masked", M), ("unmasked", U)):
        ap[ver] = {"pearson": float(X["anxiety"].corr(X["paranoia_loss_of_control"])),
                   "spearman": float(sps.spearmanr(X["anxiety"], X["paranoia_loss_of_control"])[0]),
                   "n": int(len(X))}
    summary["anxiety_paranoia"] = ap
    # PCA on the Spearman matrix (masked), as on the pilot page; varimax-free loadings
    C = M[DIMS].corr(method="spearman").values
    ev, evec = np.linalg.eigh(C)
    o = np.argsort(ev)[::-1]
    ev, evec = ev[o], evec[:, o]
    load = evec * np.sqrt(ev)
    # Sign is arbitrary: orient PC1 as distress (anxiety +), PC2 as depth (perception +),
    # PC3 as sedation (+); remaining components by largest |loading| positive.
    anchors = {0: "anxiety", 1: "perceptual_alteration", 2: "sedation"}
    for k in range(load.shape[1]):
        r = DIMS.index(anchors[k]) if k in anchors else int(np.argmax(np.abs(load[:, k])))
        if load[r, k] < 0:
            load[:, k] *= -1
            evec[:, k] *= -1
    # Report-level component scores: z-scored masked ratings projected on the
    # eigenvectors, scaled to unit variance by 1/sqrt(eigenvalue).
    Zm = ((M[DIMS] - M[DIMS].mean()) / M[DIMS].std()).values
    scores = pd.DataFrame(Zm @ evec[:, :3] / np.sqrt(ev[:3]), index=M.index, columns=["PC1", "PC2", "PC3"])
    sc = scores.join(meta["drug_class"])
    pc_cls = (sc.groupby("drug_class")[["PC1", "PC2", "PC3"]].agg(["mean", "sem", "count"]))
    pc_cls.columns = [f"{a}_{b}" for a, b in pc_cls.columns]
    pc_cls.reindex(CLASSES).to_csv(OUT / "pca_class_scores_masked.csv")
    pca = pd.DataFrame(load[:, :3], index=DIMS, columns=["PC1", "PC2", "PC3"])
    pca.to_csv(OUT / "pca_loadings_masked.csv")
    pd.DataFrame({"component": [f"PC{i+1}" for i in range(7)], "eigenvalue": ev,
                  "share": ev / ev.sum()}).to_csv(OUT / "pca_eigen_masked.csv", index=False)

    # ----------------------------------------------------------------------- 6. class profiles
    print("6. class profiles")
    rows = []
    for ver, X in (("masked", Mm), ("unmasked", Um)):
        grand = X[DIMS].mean()
        for c in CLASSES:
            g = X[X.drug_class == c]
            for d in DIMS:
                se = g[d].std(ddof=1) / np.sqrt(len(g))
                tcrit = sps.t.ppf(0.975, len(g) - 1)
                rows.append({"version": ver, "drug_class": c, "dimension": d, "n": len(g),
                             "mean": g[d].mean(), "ci_lo": g[d].mean() - tcrit * se,
                             "ci_hi": g[d].mean() + tcrit * se, "dev_from_grand": g[d].mean() - grand[d]})
    prof = pd.DataFrame(rows)
    prof.to_csv(OUT / "class_profiles.csv", index=False)

    # ----------------------------------------------------------------------- 7. domains x ratings
    print("7. domain x dimension")
    st = pd.read_parquet(TOPICS, columns=["exp_id", "topic", "intero_domain"])
    st["exp_id"] = st["exp_id"].astype(str)
    st = st[(st.topic != -1) & ~st["exp_id"].isin(excluded_ids)]
    tot_topic = st.groupby("exp_id").size()
    dom = st[st.intero_domain.isin(DOMAIN_ORDER)]
    cnt = dom.groupby(["exp_id", "intero_domain"]).size().unstack(fill_value=0)
    cnt = cnt.reindex(columns=DOMAIN_ORDER, fill_value=0).reindex(tot_topic.index, fill_value=0)
    n_int = cnt.sum(1)
    share_int = cnt.div(n_int.replace(0, np.nan), axis=0)          # brief: share of intero sentences
    share_all = cnt.div(tot_topic, axis=0)                          # mainline Fig. 4 denominator
    summary["reports_with_topics"] = int(len(tot_topic))
    summary["reports_zero_intero_domain_sentences"] = int((n_int == 0).sum())
    n_sent = meta["n_sentences"]

    def dom_matrix(shares: pd.DataFrame, R: pd.DataFrame, tag: str):
        idx = shares.dropna().index.intersection(R.index)
        S, Rr = shares.loc[idx], R.loc[idx]
        cdum = pd.get_dummies(meta.loc[idx, "drug_class"], drop_first=True).astype(float).values
        X = np.column_stack([np.ones(len(idx)), cdum, np.log(n_sent.loc[idx].values)])
        rows = []
        for dm in DOMAIN_ORDER:
            rs = rank_resid(S[dm].values, X)
            for d in DIMS:
                rho, p = sps.spearmanr(S[dm], Rr[d])
                rr = rank_resid(Rr[d].values, X)
                rho_a, p_a = sps.pearsonr(rs, rr)
                rows.append({"denominator": tag, "domain": dm, "dimension": d, "n": len(idx),
                             "rho": rho, "p": p, "rho_adj": rho_a, "p_adj": p_a})
        t = pd.DataFrame(rows)
        t["q_bh"] = multipletests(t["p"], method="fdr_bh")[1]
        t["q_bh_adj"] = multipletests(t["p_adj"], method="fdr_bh")[1]
        return t

    dmx = pd.concat([dom_matrix(share_int, M, "intero_sentences"),
                     dom_matrix(share_all, M, "all_topic_sentences")], ignore_index=True)
    dmx["version"] = "masked"
    dmx_u = dom_matrix(share_int, U, "intero_sentences")
    dmx_u["version"] = "unmasked"
    pd.concat([dmx, dmx_u], ignore_index=True).to_csv(OUT / "domain_x_dimension_spearman.csv", index=False)

    # ----------------------------------------------------------------------- 8. cardiac beyond anxiety
    print("8. cardiac beyond anxiety")
    base = Mm[Mm.difficulty.isin(["Difficult", "Positive"])].copy()
    base["y"] = (base.difficulty == "Difficult").astype(int)
    lrows, mfit = [], []
    for den, shares in (("all_topic_sentences", share_all), ("intero_sentences", share_int)):
        df = base.join(shares["cardiac"].rename("cardiac_share"), how="inner").dropna(subset=["cardiac_share"])
        z = lambda s: (s - s.mean()) / s.std()  # noqa: E731
        df["cardiac_z"] = z(df["cardiac_share"])
        df["anxiety_z"] = z(df["anxiety"])
        df["paranoia_z"] = z(df["paranoia_loss_of_control"])
        cd = pd.get_dummies(df["drug_class"], prefix="cls").astype(float)
        cd = cd.drop(columns="cls_Psychedelic")
        specs = {"m1_cardiac": ["cardiac_z"],
                 "m2_cardiac_anxiety": ["cardiac_z", "anxiety_z"],
                 "m3_cardiac_anxiety_class": ["cardiac_z", "anxiety_z", "CLASS"],
                 "m4_cardiac_anxiety_paranoia": ["cardiac_z", "anxiety_z", "paranoia_z"],
                 "m5_cardiac_anxiety_paranoia_class": ["cardiac_z", "anxiety_z", "paranoia_z", "CLASS"]}
        for name, cols in specs.items():
            parts = [df[[c for c in cols if c != "CLASS"]]]
            if "CLASS" in cols:
                parts.append(cd)
            X = sm.add_constant(pd.concat(parts, axis=1))
            res = sm.Logit(df["y"], X).fit(disp=0, cov_type="HC1")
            ci = res.conf_int()
            for term in [c for c in X.columns if c in ("cardiac_z", "anxiety_z", "paranoia_z")]:
                lrows.append({"denominator": den, "model": name, "term": term,
                              "OR_per_SD": np.exp(res.params[term]),
                              "ci_lo": np.exp(ci.loc[term, 0]), "ci_hi": np.exp(ci.loc[term, 1]),
                              "p": res.pvalues[term]})
            mfit.append({"denominator": den, "model": name, "n": int(res.nobs),
                         "n_difficult": int(df.y.sum()), "n_positive": int((1 - df.y).sum()),
                         "pseudo_r2": res.prsquared, "aic": res.aic,
                         "sd_cardiac_share": df["cardiac_share"].std(),
                         "sd_anxiety": df["anxiety"].std(), "sd_paranoia": df["paranoia_loss_of_control"].std()})
    logit = pd.DataFrame(lrows)
    logit.to_csv(OUT / "cardiac_beyond_anxiety_logit.csv", index=False)
    pd.DataFrame(mfit).to_csv(OUT / "cardiac_beyond_anxiety_fit.csv", index=False)

    # ----------------------------------------------------------------------- pilot comparison
    print("pilot comparison")
    pl = pd.read_parquet(STAGE / "parsed.parquet")
    pl = pl[(pl.design == "single") & (pl.parse_status == "ok")]
    pl["exp_id"] = pl["exp_id"].astype(str)
    P = pl.pivot_table(index="exp_id", columns="dimension", values="rating", aggfunc="first")[DIMS].astype(float)
    pids = P.index.intersection(M.index)
    rer = []
    for d in DIMS:
        a, b = P.loc[pids, d].values, M.loc[pids, d].values
        rer.append({"dimension": d, "n": len(pids), "qwk": qwk(a.astype(int), b.astype(int), DIMENSIONS_SCHEMA[d]),
                    "exact_agreement": float((a == b).mean()), "spearman": sps.spearmanr(a, b)[0]})
    rer = pd.DataFrame(rer)

    # Confirm the pilot and full-run requests are identical (hashes only; no text kept).
    import hashlib

    def req_hashes(files):
        h = {}
        for f in files:
            with open(f, encoding="utf-8") as fh:
                for ln in fh:
                    r = json.loads(ln)
                    b = r["body"]
                    h[r["custom_id"]] = hashlib.md5(json.dumps(
                        [b["messages"], b.get("model"), b.get("temperature"), b.get("max_tokens"),
                         b.get("response_format")], sort_keys=True).encode()).hexdigest()
        return h
    hp = req_hashes([STAGE / "pilot_single_masked_part01.jsonl"])
    hf = req_hashes([SHARD_DIR / f"masked_tok0{i}.jsonl" for i in (1, 2, 3)])
    summary["pilot_requests"] = len(hp)
    summary["pilot_requests_identical_in_full_run"] = int(sum(hp[k] == hf.get(k) for k in hp))
    rer.to_csv(OUT / "pilot_rerun_agreement.csv", index=False)
    summary["pilot_rerun_all_seven_identical"] = float((P.loc[pids] == M.loc[pids]).all(axis=1).mean())
    Pm = P.join(meta, how="inner")
    prow = []
    for t in TAGS:
        f = Pm[f"tag_{t}"].values
        for d in DIMS:
            prow.append({"tag": t, "dimension": d, "n_tag": int(f.sum()),
                         "d_pilot": cohen_d(Pm.loc[f, d].values, Pm.loc[~f, d].values)})
    pkg = pd.DataFrame(prow).merge(kg[kg.version == "masked"][["tag", "dimension", "d", "ci_lo", "ci_hi"]]
                                   .rename(columns={"d": "d_full"}), on=["tag", "dimension"])
    pkg.to_csv(OUT / "pilot_vs_full_known_groups.csv", index=False)
    summary["pilot_anxiety_paranoia"] = {
        "pearson": float(P["anxiety"].corr(P["paranoia_loss_of_control"])),
        "spearman": float(sps.spearmanr(P["anxiety"], P["paranoia_loss_of_control"])[0]), "n": int(len(P))}

    # ----------------------------------------------------------------------- figures
    print("figures")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, t in zip(axes, TAGS):
        for k, (ver, mk, off) in enumerate((("masked", "o", -0.15), ("unmasked", "s", 0.15))):
            s = kg[(kg.tag == t) & (kg.version == ver)].set_index("dimension").loc[DIMS]
            y = np.arange(len(DIMS)) + off
            ax.errorbar(s["d"], y, xerr=[s["d"] - s["ci_lo"], s["ci_hi"] - s["d"]], fmt=mk, ms=4,
                        color="#1f6f78" if ver == "masked" else "#999999", label=ver, lw=1)
        ax.axvline(0, color="#333", lw=0.8)
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("Cohen's d (tag vs rest), 95% bootstrap CI")
    axes[0].set_yticks(range(len(DIMS)), [DIM_LABELS[d] for d in DIMS])
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_known_groups.png", dpi=200); fig.savefig(OUT / "fig_known_groups.pdf")
    plt.close(fig)

    t = dmx[dmx.denominator == "intero_sentences"]
    mat = t.pivot(index="domain", columns="dimension", values="rho").loc[DOMAIN_ORDER, DIMS]
    q = t.pivot(index="domain", columns="dimension", values="q_bh").loc[DOMAIN_ORDER, DIMS]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    lim = float(np.abs(mat.values).max())
    im = ax.imshow(mat.values, cmap=DIVERGING_CMAP, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat.values[i, j]:.2f}" + ("" if q.values[i, j] < 0.05 else " ns"),
                    ha="center", va="center", fontsize=7,
                    color="white" if abs(mat.values[i, j]) > 0.6 * lim else "#222222")
    ax.set_xticks(range(len(DIMS)), [DIM_LABELS[d] for d in DIMS], rotation=35, ha="right")
    ax.set_yticks(range(len(DOMAIN_ORDER)), [DOMAIN_LABELS[d] for d in DOMAIN_ORDER])
    ax.grid(False)
    ax.set_title("Domain share of interoceptive sentences x masked rating (ns: q >= 0.05)", fontsize=9)
    fig.colorbar(im, ax=ax, label="Spearman rho (masked rating)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_domain_x_dimension.png", dpi=200); fig.savefig(OUT / "fig_domain_x_dimension.pdf")
    plt.close(fig)

    pm = prof[prof.version == "masked"].pivot(index="drug_class", columns="dimension", values="dev_from_grand").loc[CLASSES, DIMS]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    lim = float(np.abs(pm.values).max())
    im = ax.imshow(pm.values, cmap=DIVERGING_CMAP, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(pm.shape[0]):
        for j in range(pm.shape[1]):
            ax.text(j, i, f"{pm.values[i, j]:+.2f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(DIMS)), [DIM_LABELS[d] for d in DIMS], rotation=35, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    for lbl in ax.get_yticklabels():
        lbl.set_color(DRUG_CLASS_COLORS[lbl.get_text()])
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Class mean minus grand mean (masked, rating points)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_class_profiles.png", dpi=200); fig.savefig(OUT / "fig_class_profiles.pdf")
    plt.close(fig)

    s = shift[shift.group == "All"].set_index("dimension").loc[DIMS]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    y = np.arange(len(DIMS))
    ax.errorbar(s["mean_diff"], y, xerr=[s["mean_diff"] - s["ci_lo"], s["ci_hi"] - s["mean_diff"]],
                fmt="o", color="#1f6f78", ms=4)
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_yticks(y, [DIM_LABELS[d] for d in DIMS]); ax.invert_yaxis()
    ax.set_xlabel("Masked minus unmasked rating (mean, 95% CI)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_masked_unmasked_shift.png", dpi=200); fig.savefig(OUT / "fig_masked_unmasked_shift.pdf")
    plt.close(fig)

    # ----------------------------------------------------------------------- page data
    page = {
        "n_masked": int(len(M)), "n_unmasked": int(len(U)), "n_paired": int(len(common)),
        "dims": DIMS,
        "qc": qc.to_dict("records"), "coverage": cov.to_dict("records"),
        "corr_M": M[DIMS].corr(method="spearman").round(3).values.tolist(),
        "corr_U": U[DIMS].corr(method="spearman").round(3).values.tolist(),
        "eig": [round(float(e), 3) for e in ev], "loadings": np.round(load[:, :3], 3).tolist(),
        "anx_par": ap, "pilot_anx_par": summary["pilot_anxiety_paranoia"],
        "dist": {ver: {d: [int((X[d] == l).sum()) for l in DIMENSIONS_SCHEMA[d]] for d in DIMS}
                 for ver, X in (("M", M), ("U", U))},
        "means": {ver: {d: round(float(X[d].mean()), 3) for d in DIMS} for ver, X in (("M", M), ("U", U))},
        "kg": [{"tag": t, "ver": v, "n_yes": int(g.n_tag.iloc[0]), "n_no": int(g.n_rest.iloc[0]),
                "d": g.set_index("dimension").loc[DIMS, "d"].round(3).tolist(),
                "lo": g.set_index("dimension").loc[DIMS, "ci_lo"].round(3).tolist(),
                "hi": g.set_index("dimension").loc[DIMS, "ci_hi"].round(3).tolist()}
               for (t, v), g in kg.groupby(["tag", "version"], sort=False)],
        "kg_pilot": [{"tag": t, "n_yes": int(g.n_tag.iloc[0]),
                      "d": g.set_index("dimension").loc[DIMS, "d_pilot"].round(3).tolist()}
                     for t, g in pkg.groupby("tag", sort=False)],
        "shift": shift[shift.group == "All"].set_index("dimension").loc[DIMS][
            ["mean_masked", "mean_unmasked", "mean_diff", "ci_lo", "ci_hi", "d_z", "share_identical", "qwk_M_U"]]
            .round(3).reset_index().to_dict("records"),
        "shift_class": {c: shift[shift.group == c].set_index("dimension").loc[DIMS, "mean_diff"].round(3).tolist()
                        for c in CLASSES},
        "classes": [{"name": c, "color": DRUG_CLASS_COLORS[c],
                     "pc1": round(float(pc_cls.loc[c, "PC1_mean"]), 3), "pc2": round(float(pc_cls.loc[c, "PC2_mean"]), 3),
                     "pc1_se": round(float(pc_cls.loc[c, "PC1_sem"]), 3), "pc2_se": round(float(pc_cls.loc[c, "PC2_sem"]), 3),
                     "n": int(prof[(prof.version == "masked") & (prof.drug_class == c)].n.iloc[0]),
                     "means": prof[(prof.version == "masked") & (prof.drug_class == c)].set_index("dimension").loc[DIMS, "mean"].round(3).tolist(),
                     "lo": prof[(prof.version == "masked") & (prof.drug_class == c)].set_index("dimension").loc[DIMS, "ci_lo"].round(3).tolist(),
                     "hi": prof[(prof.version == "masked") & (prof.drug_class == c)].set_index("dimension").loc[DIMS, "ci_hi"].round(3).tolist()}
                    for c in CLASSES],
        "domains": DOMAIN_ORDER,
    }
    ti = dmx[dmx.denominator == "intero_sentences"]
    for key, col in (("dom_raw", "rho"), ("dom_adj", "rho_adj"), ("dom_q", "q_bh"), ("dom_q_adj", "q_bh_adj")):
        page[key] = ti.pivot(index="domain", columns="dimension", values=col).loc[DOMAIN_ORDER, DIMS].round(4).values.tolist()
    page["dom_n"] = int(ti.n.iloc[0])
    ta = dmx[dmx.denominator == "all_topic_sentences"]
    page["dom_raw_alldenom"] = ta.pivot(index="domain", columns="dimension", values="rho").loc[DOMAIN_ORDER, DIMS].round(3).values.tolist()
    page["logit"] = logit.round(4).to_dict("records")
    page["logit_fit"] = pd.DataFrame(mfit).round(4).to_dict("records")
    page["rerun"] = rer.round(3).to_dict("records")
    page["rerun_all_identical"] = round(summary["pilot_rerun_all_seven_identical"], 4)
    (OUT / "page_data.json").write_text(json.dumps(page, indent=1, default=float))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))
    print("done ->", OUT)


if __name__ == "__main__":
    main()
