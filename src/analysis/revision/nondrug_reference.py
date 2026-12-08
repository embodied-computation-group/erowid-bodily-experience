"""Non-drug reference condition: feasibility of topic transform + interoceptive rates.

Sensitivity analysis. Asks whether the 627 non-drug reports
(dreams, meditation, ...) excluded before topic modelling can be placed into the
fitted topic space without refitting, so that their domain profile can serve as a
no-drug reference for the eight drug-class profiles.

Stages
------
1. Feasibility. Load both saved BERTopic models (raw 224-topic and reduced
   169-topic) and record which sub-models were serialised. HDBSCAN approximate
   prediction requires the fitted HDBSCAN object (with prediction_data) and the
   fitted UMAP reducer; the mainline saved with serialization="safetensors",
   which stores only topic embeddings, c-TF-IDF and topic metadata.
2. Diagnostic of the only transform the saved artefacts support: BERTopic's
   BaseCluster path (cosine nearest topic embedding, argmax including the -1
   centroid). Applied to the 202,031 mainline sentences and compared with their
   actual HDBSCAN topics. This fits nothing; it only measures how far that rule
   departs from the mainline assignment.
3. Interoceptive sentence rate (needs no topics): non-drug reports vs the eight
   classes, analysis-ready rows (reports with >= 5 sentences).
4. Counts of non-drug reports and interoceptive sentences by key.

No raw text is read into any output. Nothing is refitted.

Usage:
    .venv/Scripts/python.exe src/analysis/revision/nondrug_reference.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.core.style import DOMAIN_ORDER, DRUG_CLASS_DISPLAY_ORDER  # noqa: E402
from src.pipeline.pipeline_config import (  # noqa: E402
    CLASSIFIED_PATH,
    EMBEDDINGS_PATH,
    NONDRUG_KEYS,
    apply_report_classes,
)

TOPIC_DIR = ROOT / "results" / "topic_analysis" / "pos-repr"
RAW_MODEL_DIR = TOPIC_DIR / "topic_model"
RED_DIR = TOPIC_DIR / "llm_reduced"
RED_MODEL_DIR = RED_DIR / "topic_model"
OUT = ROOT / "results" / "revision" / "nondrug_reference"

KEY = ["exp_id", "sentence_id"]


# ---------------------------------------------------------------------------
# 1. Feasibility
# ---------------------------------------------------------------------------

def inspect_models() -> dict:
    from bertopic import BERTopic

    info = {}
    for name, path in [("raw_224", RAW_MODEL_DIR), ("reduced_169", RED_MODEL_DIR)]:
        m = BERTopic.load(str(path))
        umap_t = type(m.umap_model).__module__ + "." + type(m.umap_model).__name__
        hdb_t = type(m.hdbscan_model).__module__ + "." + type(m.hdbscan_model).__name__
        has_umap = type(m.umap_model).__name__ == "UMAP"
        has_hdb = type(m.hdbscan_model).__name__ == "HDBSCAN"
        has_pred = bool(getattr(m.hdbscan_model, "prediction_data_", None) is not None)
        info[name] = {
            "path": path.relative_to(ROOT).as_posix(),
            "files": sorted(p.name for p in path.iterdir()),
            "umap_model_type": umap_t,
            "hdbscan_model_type": hdb_t,
            "has_fitted_umap": has_umap,
            "has_fitted_hdbscan": has_hdb,
            "has_hdbscan_prediction_data": has_pred,
            "n_topic_embeddings": int(np.asarray(m.topic_embeddings_).shape[0]),
            "topic_embedding_dim": int(np.asarray(m.topic_embeddings_).shape[1]),
        }
    pickles = sorted(
        p.relative_to(ROOT).as_posix()
        for d in (ROOT / "results", ROOT / "data")
        for pat in ("*.pkl", "*.pickle", "*.joblib")
        for p in d.rglob(pat)
    )
    info["pickled_objects_on_disk"] = pickles
    info["hdbscan_umap_transform_possible"] = any(
        info[k]["has_fitted_umap"] and info[k]["has_fitted_hdbscan"]
        and info[k]["has_hdbscan_prediction_data"]
        for k in ("raw_224", "reduced_169")
    )
    return info


# ---------------------------------------------------------------------------
# 2. Diagnostic of the cosine-centroid rule on mainline sentences
# ---------------------------------------------------------------------------

def topic_domain_map() -> tuple[pd.Series, pd.Series]:
    """raw topic -> reduced topic -> domain (topic_summary carries the manual
    nitrous reassignment: raw 80 -> reduced 75 -> non_interoceptive)."""
    raw = pd.read_parquet(TOPIC_DIR / "sentences_with_topics.parquet", columns=KEY + ["topic"])
    red = pd.read_parquet(RED_DIR / "sentences_with_topics.parquet", columns=KEY + ["topic"])
    assert (raw[KEY].values == red[KEY].values).all()
    pair = pd.DataFrame({"raw": raw["topic"].values, "red": red["topic"].values})
    assert pair.groupby("raw")["red"].nunique().max() == 1
    raw2red = pair.groupby("raw")["red"].first()
    summ = pd.read_csv(RED_DIR / "topic_summary.csv").set_index("topic_id")
    red2dom = summ["domain"].fillna("")
    return raw2red, red2dom


def centroid_assign(emb_rows: np.ndarray, centroids: np.ndarray, outliers: int,
                    chunk: int = 20000) -> np.ndarray:
    c = centroids / np.linalg.norm(centroids, axis=1, keepdims=True)
    out = np.empty(len(emb_rows), dtype=np.int64)
    all_emb = np.load(EMBEDDINGS_PATH, mmap_mode="r")
    for s in range(0, len(emb_rows), chunk):
        idx = emb_rows[s:s + chunk]
        e = np.asarray(all_emb[idx], dtype=np.float32)
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        out[s:s + chunk] = np.argmax(e @ c.T, axis=1) - outliers
        print(f"    {min(s + chunk, len(emb_rows)):,}/{len(emb_rows):,}", end="\r")
    print()
    return out


def domain_profiles(df: pd.DataFrame, topic_col: str, red2dom: pd.Series,
                    raw2red: pd.Series) -> pd.DataFrame:
    """Per-report mainline domain shares: sentences in domain / sentences with topic != -1."""
    v = df[df[topic_col] != -1].copy()
    v["domain"] = v[topic_col].map(raw2red).map(red2dom)
    tot = v.groupby("exp_id").size()
    cnt = (v[v["domain"].isin(DOMAIN_ORDER)]
           .groupby(["exp_id", "domain"]).size().unstack(fill_value=0)
           .reindex(columns=DOMAIN_ORDER, fill_value=0))
    prop = cnt.reindex(tot.index, fill_value=0).div(tot, axis=0)
    cls = df.drop_duplicates("exp_id").set_index("exp_id")["drug_class"]
    prop["drug_class"] = cls.reindex(prop.index)
    return prop


def centroid_diagnostic(cdf: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    from bertopic import BERTopic

    raw2red, red2dom = topic_domain_map()
    m = BERTopic.load(str(RAW_MODEL_DIR))
    cents = np.asarray(m.topic_embeddings_, dtype=np.float32)

    mask = cdf["is_interoceptive"] & ~cdf["exclude_nondrug"] & ~cdf["exclude_few_sentences"]
    rows = np.where(mask.values)[0]
    main = cdf.loc[mask, KEY + ["drug_class"]].reset_index(drop=True)
    tw = pd.read_parquet(TOPIC_DIR / "sentences_with_topics.parquet", columns=KEY + ["topic"])
    assert (tw[KEY].values == main[KEY].values).all(), "row order mismatch"
    main["topic_hdbscan"] = tw["topic"].values
    print(f"  Centroid rule on {len(rows):,} mainline sentences ...")
    main["topic_centroid"] = centroid_assign(rows, cents, m._outliers)

    h, c = main["topic_hdbscan"], main["topic_centroid"]
    hin = h != -1
    dom = lambda s: s.map(raw2red).map(red2dom).where(s != -1, "outlier")  # noqa: E731
    dh, dc = dom(h), dom(c)
    both = hin & (c != -1)
    diag = {
        "n_sentences": int(len(main)),
        "outlier_rate_hdbscan": float((~hin).mean()),
        "outlier_rate_centroid": float((c == -1).mean()),
        "hdbscan_outliers_kept_outlier_by_centroid": float((c[~hin] == -1).mean()),
        "raw_topic_agreement_on_hdbscan_assigned": float((h[hin] == c[hin]).mean()),
        "domain_agreement_on_hdbscan_assigned": float((dh[hin] == dc[hin]).mean()),
        "domain_agreement_where_both_assign": float((dh[both] == dc[both]).mean()),
    }

    # class-mean domain profiles under both rules (eight classes)
    ph = domain_profiles(main, "topic_hdbscan", red2dom, raw2red)
    pc = domain_profiles(main, "topic_centroid", red2dom, raw2red)
    rows_out = []
    for cls in DRUG_CLASS_DISPLAY_ORDER:
        mh = ph[ph["drug_class"] == cls][DOMAIN_ORDER].mean() * 100
        mc = pc[pc["drug_class"] == cls][DOMAIN_ORDER].mean() * 100
        for d in DOMAIN_ORDER:
            rows_out.append({"drug_class": cls, "domain": d,
                             "mean_pct_hdbscan": mh[d], "mean_pct_centroid": mc[d],
                             "diff_pp": mc[d] - mh[d]})
    prof = pd.DataFrame(rows_out)
    # deviation-from-pooled sign agreement (what the mainline heatmap shows)
    pooled_h = ph[ph["drug_class"].isin(DRUG_CLASS_DISPLAY_ORDER)][DOMAIN_ORDER].mean() * 100
    pooled_c = pc[pc["drug_class"].isin(DRUG_CLASS_DISPLAY_ORDER)][DOMAIN_ORDER].mean() * 100
    prof["dev_pooled_hdbscan"] = prof.apply(lambda r: r.mean_pct_hdbscan - pooled_h[r.domain], axis=1)
    prof["dev_pooled_centroid"] = prof.apply(lambda r: r.mean_pct_centroid - pooled_c[r.domain], axis=1)
    big = prof["dev_pooled_hdbscan"].abs() >= 1.0
    diag.update({
        "class_profile_max_abs_diff_pp": float(prof["diff_pp"].abs().max()),
        "class_profile_mean_abs_diff_pp": float(prof["diff_pp"].abs().mean()),
        "class_profile_corr": float(np.corrcoef(prof.mean_pct_hdbscan, prof.mean_pct_centroid)[0, 1]),
        "dev_pooled_corr": float(np.corrcoef(prof.dev_pooled_hdbscan, prof.dev_pooled_centroid)[0, 1]),
        "dev_pooled_sign_agreement_all80": float(
            (np.sign(prof.dev_pooled_hdbscan) == np.sign(prof.dev_pooled_centroid)).mean()),
        "dev_pooled_sign_agreement_absdev_ge_1pp": float(
            (np.sign(prof.dev_pooled_hdbscan[big]) == np.sign(prof.dev_pooled_centroid[big])).mean()),
        "n_cells_absdev_ge_1pp": int(big.sum()),
    })
    return diag, prof


# ---------------------------------------------------------------------------
# 3-4. Interoceptive rate and counts (no topics needed)
# ---------------------------------------------------------------------------

def rate_tables(cdf: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ready = cdf[~cdf["exclude_few_sentences"]].copy()
    ready["group"] = np.where(ready["exclude_nondrug"], "Non-drug", ready["drug_class"])
    per_rep = ready.groupby(["group", "exp_id"])["is_interoceptive"].agg(["size", "sum"])
    per_rep["rate"] = per_rep["sum"] / per_rep["size"]

    out = []
    for g in DRUG_CLASS_DISPLAY_ORDER + ["Non-drug"]:
        pr = per_rep.loc[g]
        n = len(pr)
        mean = pr["rate"].mean()
        se = pr["rate"].std(ddof=1) / np.sqrt(n)
        out.append({
            "group": g, "n_reports": n, "n_sentences": int(pr["size"].sum()),
            "n_interoceptive": int(pr["sum"].sum()),
            "pooled_rate_pct": 100 * pr["sum"].sum() / pr["size"].sum(),
            "mean_report_rate_pct": 100 * mean,
            "ci95_lo_pct": 100 * (mean - 1.96 * se), "ci95_hi_pct": 100 * (mean + 1.96 * se),
        })
    rates = pd.DataFrame(out)

    nd = cdf[cdf["exclude_nondrug"]].copy()
    nd["key"] = nd["drug_key"].str.lower()
    g = nd.groupby("key")
    counts = pd.DataFrame({
        "n_reports_all": g["exp_id"].nunique(),
        "n_reports_ge5_sentences": nd[~nd["exclude_few_sentences"]].groupby("key")["exp_id"].nunique(),
        "n_sentences_ge5": nd[~nd["exclude_few_sentences"]].groupby("key").size(),
        "n_interoceptive_sentences_ge5": nd[~nd["exclude_few_sentences"]].groupby("key")["is_interoceptive"].sum(),
        "n_reports_with_any_interoceptive_ge5": nd[~nd["exclude_few_sentences"] & nd["is_interoceptive"]]
        .groupby("key")["exp_id"].nunique(),
    }).fillna(0).astype(int).sort_values("n_reports_all", ascending=False)
    counts.loc["TOTAL"] = counts.sum()
    counts.index.name = "nondrug_key"
    missing = sorted(set(NONDRUG_KEYS) - set(nd["key"].unique()))
    if missing:
        print(f"  NONDRUG_KEYS absent from corpus: {missing}")
    return rates, counts


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    print("1. Inspecting saved BERTopic models ...")
    feas = inspect_models()
    print(json.dumps({k: v for k, v in feas.items() if k != "pickled_objects_on_disk"}, indent=1))

    print("Loading classified sentences (no text columns) ...")
    cdf = pd.read_parquet(CLASSIFIED_PATH, columns=KEY + [
        "drug_key", "is_interoceptive", "exclude_nondrug", "exclude_few_sentences"])
    # Report-level class.  "Excluded" rows are KEPT: the centroid diagnostic is
    # row-aligned with the embeddings and the topic parquet.  Every class-level
    # table here iterates the eight classes (plus Non-drug), so Excluded reports
    # enter no class profile, no pooled class reference and no rate table.
    cdf = apply_report_classes(cdf, drop_excluded=False)

    print("2. Cosine-centroid diagnostic on mainline sentences ...")
    diag, prof = centroid_diagnostic(cdf)
    feas["centroid_rule_diagnostic_mainline"] = diag
    prof.round(4).to_csv(OUT / "centroid_rule_vs_hdbscan_class_profiles.csv", index=False)
    print(json.dumps(diag, indent=1))

    print("3-4. Interoceptive rates and non-drug counts ...")
    rates, counts = rate_tables(cdf)
    rates.round(4).to_csv(OUT / "interoceptive_rate_nondrug_vs_classes.csv", index=False)
    counts.to_csv(OUT / "nondrug_counts_by_key.csv")
    print(rates.round(2).to_string(index=False))
    print(counts.to_string())

    feas["verdict"] = (
        "HDBSCAN/UMAP transform NOT possible: neither saved model contains the fitted "
        "UMAP reducer or HDBSCAN clusterer (safetensors serialization). Topic assignment "
        "for non-drug sentences was not attempted."
        if not feas["hdbscan_umap_transform_possible"] else "possible"
    )
    with open(OUT / "feasibility.json", "w") as f:
        json.dump(feas, f, indent=2)
    print(feas["verdict"])


if __name__ == "__main__":
    main()
