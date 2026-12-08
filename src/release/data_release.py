"""Assemble the text-free data tables in data/release/ from the pipeline outputs.

Usage (repo root, project venv):
    .venv/Scripts/python.exe src/release/data_release.py [--out data/release]

Inputs, produced by running the pipeline on your own copy of the corpus:
    data/reports.parquet                          the corpus (exp_id, drug_key, published, categories)
    data/processed/report_classes.parquet         src/pipeline/build_report_classes.py
    data/processed/classified_sentences.parquet   src/pipeline/classify.py
    results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet
                                                  src/analysis/topic_analysis.py, topic_reduce_llm.py
    results/revision/dimension_ratings/ratings_full_wide.parquet
                                                  src/analysis/revision/dimension_ratings_full.py
    results/revision/cardiac_subcoding/cardiac_codes.parquet
                                                  src/analysis/revision/cardiac_subcoding_export.py
    data/processed/human_validation/               sample.parquet (make_sample.py), the raters'
                                                  ratings_<rater>.csv, adjudicated.csv (merge_ratings.py)
    registry/numbers.json                       numbers registry, for the consistency checks
    data/processed/mediation/model_data.csv       optional; src/analysis/mediation/prep_data.py

The tables are checked against the registry (class, difficulty and social group sizes,
corpus counts) and against the figure code (domain shares) before they are written.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.style import DIFFICULTY_CATS, DOMAIN_ORDER, SOCIAL_CATS  # noqa: E402
from src.pipeline.pipeline_config import (  # noqa: E402
    CLASSIFICATION_THRESHOLD as THRESHOLD,
    EXCLUDED_CLASS,
)

P_REPORTS = ROOT / "data/reports.parquet"
P_REPORT_CLASSES = ROOT / "data/processed/report_classes.parquet"
P_CLASSIFIED = ROOT / "data/processed/classified_sentences.parquet"
P_TOPICS = ROOT / "results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet"
P_RATINGS = ROOT / "results/revision/dimension_ratings/ratings_full_wide.parquet"
P_CARDIAC = ROOT / "results/revision/cardiac_subcoding/cardiac_codes.parquet"
P_HV_DIR = ROOT / "data/processed/human_validation"
P_NUMBERS = ROOT / "registry" / "numbers.json"
P_MEDIATION = ROOT / "data/processed/mediation/model_data.csv"
DEFAULT_OUT = ROOT / "data" / "release"


def _rater_initials() -> list[str]:
    """Rater identifiers, read from the ratings_<rater>.csv file names (sorted)."""
    files = sorted(P_HV_DIR.glob("ratings_*.csv"))
    return [p.stem.split("_", 1)[1] for p in files]


def _year4(v):
    if v is None:
        return pd.NA
    s = str(v).strip()
    return int(s[:4]) if len(s) >= 4 and s[:4].isdigit() else pd.NA


def _cats(v) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        return [c.strip() for c in v.split(",") if c.strip()]
    return [str(c) for c in v]


def difficulty_group(cats: list[str]):
    """Mainline difficult-dominant rule (ties toward Difficult)."""
    c = set(cats)
    if c & set(DIFFICULTY_CATS["Difficult"]):
        return "Difficult"
    if c & set(DIFFICULTY_CATS["Positive"]):
        return "Positive"
    return None


def social_group(cats: list[str]):
    """First match in SOCIAL_CATS declaration order (mainline rule)."""
    c = set(cats)
    for label, match in SOCIAL_CATS.items():
        if c & set(match):
            return label
    return None


#: Descriptions that depend on the data written (filled by build_data_release).
SAMPLE_NOTE: dict[str, str] = {}


def build_data_release(rel: Path) -> dict:
    """Write the data tables into the folder rel. Returns {file: (rows, columns)}."""
    rel = Path(rel)
    rel.mkdir(parents=True, exist_ok=True)
    numbers = json.loads(P_NUMBERS.read_text(encoding="utf-8"))
    summary = {}

    # --- report-level inputs ------------------------------------------------
    rep = pd.read_parquet(P_REPORTS, columns=["exp_id", "drug_key", "published", "categories"])
    rep["exp_id"] = rep["exp_id"].astype(str)
    assert rep["exp_id"].is_unique
    rc = pd.read_parquet(P_REPORT_CLASSES)
    rc["exp_id"] = rc["exp_id"].astype(str)
    assert len(rc) == len(rep) and set(rc.exp_id) == set(rep.exp_id)

    # --- sentence-level inputs ------------------------------------------------
    cs = pd.read_parquet(P_CLASSIFIED, columns=[
        "exp_id", "sentence_id", "interoceptive_prob", "is_interoceptive",
        "exclude_nondrug", "exclude_few_sentences"])
    cs["exp_id"] = cs["exp_id"].astype(str)
    assert not cs.duplicated(["exp_id", "sentence_id"]).any()
    assert ((cs["interoceptive_prob"] >= THRESHOLD) == cs["is_interoceptive"]).all(), \
        "is_interoceptive is not interoceptive_prob >= threshold"

    tp = pd.read_parquet(P_TOPICS, columns=["exp_id", "sentence_id", "topic", "intero_domain",
                                            "interoceptive_prob"])
    tp["exp_id"] = tp["exp_id"].astype(str)
    assert not tp.duplicated(["exp_id", "sentence_id"]).any()
    tp["domain"] = np.where(tp["topic"] == -1, "outlier", tp["intero_domain"].astype(str))
    bad = set(tp["domain"]) - set(DOMAIN_ORDER) - {"non_interoceptive", "outlier"}
    assert not bad, f"unexpected domain labels {bad}"

    sent = cs.merge(tp[["exp_id", "sentence_id", "topic", "domain", "interoceptive_prob"]]
                    .rename(columns={"interoceptive_prob": "_p_topic"}),
                    on=["exp_id", "sentence_id"], how="left", validate="one_to_one")
    in_tm = sent["topic"].notna()
    assert int(in_tm.sum()) == len(tp), "topic rows did not all join to classified sentences"
    assert np.allclose(sent.loc[in_tm, "interoceptive_prob"], sent.loc[in_tm, "_p_topic"]), \
        "classifier scores differ between the classified and topic files"
    assert sent.loc[in_tm, "is_interoceptive"].all()
    sent = sent.drop(columns="_p_topic")
    sent["in_topic_model"] = in_tm
    sent["topic"] = sent["topic"].astype("Int16")
    sent["domain"] = sent["domain"].astype("string")

    # --- report-level measures ---------------------------------------------------
    rep = rep.merge(rc[["exp_id", "drug_class", "class_rule"]], on="exp_id", how="left",
                    validate="one_to_one")
    rep["categories"] = rep["categories"].map(_cats)
    rep["pub_year"] = rep["published"].map(_year4).astype("Int16")
    rep = rep.drop(columns="published")

    g = cs.groupby("exp_id")
    counts = pd.DataFrame({
        "n_sentences": g.size(),
        "n_interoceptive": g["is_interoceptive"].sum(),
        "exclude_nondrug": g["exclude_nondrug"].max(),
        "exclude_few_sentences": g["exclude_few_sentences"].max(),
    })
    assert (g["exclude_nondrug"].nunique() == 1).all() and (g["exclude_few_sentences"].nunique() == 1).all()
    rep = rep.merge(counts, left_on="exp_id", right_index=True, how="left", validate="one_to_one")
    rep["n_sentences"] = rep["n_sentences"].fillna(0).astype("int32")
    rep["n_interoceptive"] = rep["n_interoceptive"].fillna(0).astype("int32")
    for c in ("exclude_nondrug", "exclude_few_sentences"):
        rep[c] = rep[c].astype("boolean")
    rep["class_excluded"] = rep["drug_class"] == EXCLUDED_CLASS

    # topic model counts and domain shares (mainline denominator: all
    # topic-assigned sentences, i.e. topic != -1, including non-interoceptive topics)
    tps = tp.copy()
    tg = tps.groupby("exp_id")
    n_tm = tg.size().rename("n_topic_model_sentences")
    assigned = tps[tps["topic"] != -1]
    n_as = assigned.groupby("exp_id").size().rename("n_topic_assigned")
    dom = (assigned[assigned["domain"].isin(DOMAIN_ORDER)]
           .groupby(["exp_id", "domain"]).size().unstack(fill_value=0)
           .reindex(columns=DOMAIN_ORDER, fill_value=0))
    shares = dom.reindex(n_as.index, fill_value=0).div(n_as, axis=0)
    shares.columns = [f"share_{d}" for d in DOMAIN_ORDER]
    rep = (rep.merge(n_tm, left_on="exp_id", right_index=True, how="left")
              .merge(n_as, left_on="exp_id", right_index=True, how="left")
              .merge(shares, left_on="exp_id", right_index=True, how="left"))
    rep["n_topic_model_sentences"] = rep["n_topic_model_sentences"].fillna(0).astype("int32")
    rep["n_topic_assigned"] = rep["n_topic_assigned"].fillna(0).astype("int32")
    rep["in_topic_population"] = (rep["n_topic_assigned"] > 0) & ~rep["class_excluded"]
    # shares are defined for reports with topic-assigned sentences (NaN otherwise)
    rep["share_interoceptive_domains"] = rep[[f"share_{d}" for d in DOMAIN_ORDER]].sum(axis=1, min_count=1)

    rep["difficulty_group"] = rep["categories"].map(difficulty_group).astype("string")
    rep["social_group"] = rep["categories"].map(social_group).astype("string")

    # dimension ratings, masked (M) and unmasked (U)
    rt = pd.read_parquet(P_RATINGS)
    rt["exp_id"] = rt["exp_id"].astype(str)
    assert (rt["parse_status"] == "ok").all()
    dims = ["euphoria", "ego_dissolution_pleasant", "perceptual_alteration", "sedation",
            "anxiety", "paranoia_loss_of_control", "valence"]
    for ver, pref in (("M", "masked"), ("U", "unmasked")):
        part = rt[rt["version"] == ver].set_index("exp_id")[dims]
        assert part.index.is_unique
        part.columns = [f"{pref}_{d}" for d in dims]
        rep = rep.merge(part, left_on="exp_id", right_index=True, how="left")
        for c in part.columns:
            rep[c] = rep[c].astype("Int8")

    # --- assertions against the mainline -----------------------------------------
    pop = rep[rep["in_topic_population"]]
    want = numbers["drug_class"]["reports_per_class_topic_population"]["value"]
    got = pop["drug_class"].value_counts().to_dict()
    assert got == want, f"topic population class Ns {got} != numbers.json {want}"
    exc = numbers["drug_class"]["reports_excluded_from_class_analyses"]["value"]
    assert int(rep["class_excluded"].sum()) == exc["all_corpus"]
    assert int(((rep["n_topic_assigned"] > 0) & rep["class_excluded"]).sum()) == exc["topic_population"]
    want = numbers["difficulty"]["n_per_group_mainline"]["value"]
    got = pop["difficulty_group"].value_counts().to_dict()
    assert got == want, f"difficulty Ns {got} != {want}"
    want = numbers["social"]["n_per_group"]["value"]
    got = pop["social_group"].value_counts().to_dict()
    assert got == want, f"social Ns {got} != {want}"
    assert int(rep["n_sentences"].sum()) == numbers["corpus"]["n_sentences"]["value"]
    assert len(rep) == numbers["corpus"]["n_reports"]["value"]
    # domain shares equal the mainline figure loader's report-level proportions
    from src.visualization.difficulty_domain_deepdive import load_data as _load_mainline
    ml, ml_cols = _load_mainline(P_TOPICS.parent)
    ml = ml.set_index(ml["exp_id"].astype(str))
    mine = pop.set_index("exp_id").loc[ml.index, [f"share_{d}" for d in DOMAIN_ORDER]]
    assert len(ml) == len(pop)
    assert np.allclose(mine.values, ml[ml_cols].values), "domain shares differ from the mainline loader"
    assert (ml["difficulty"].fillna("none").values
            == pop.set_index("exp_id").loc[ml.index, "difficulty_group"].fillna("none").values).all()
    # cardiac share equals the mediation exposure
    medi = P_MEDIATION
    if medi.exists():
        md = pd.read_csv(medi, dtype={"exp_id": str}).set_index("exp_id")
        assert np.allclose(md["cardiac"], pop.set_index("exp_id").loc[md.index, "share_cardiac"])
        assert np.allclose(md["anxiety"], pop.set_index("exp_id").loc[md.index, "masked_anxiety"].astype(float))

    cols = (["exp_id", "drug_key", "drug_class", "class_rule", "class_excluded", "categories",
             "pub_year", "n_sentences", "n_interoceptive", "exclude_nondrug",
             "exclude_few_sentences", "n_topic_model_sentences", "n_topic_assigned",
             "in_topic_population", "difficulty_group", "social_group"]
            + [f"share_{d}" for d in DOMAIN_ORDER] + ["share_interoceptive_domains"]
            + [c for c in rep.columns if c.startswith(("masked_", "unmasked_"))])
    rep = rep[cols].sort_values("exp_id", key=lambda s: pd.to_numeric(s, errors="coerce")).reset_index(drop=True)
    rep.to_parquet(rel / "reports.parquet", index=False, compression="zstd")
    summary["reports.parquet"] = (len(rep), cols)

    scols = ["exp_id", "sentence_id", "interoceptive_prob", "is_interoceptive",
             "exclude_nondrug", "exclude_few_sentences", "in_topic_model", "topic", "domain"]
    sent = sent[scols]
    sent.to_parquet(rel / "sentences.parquet", index=False, compression="zstd")
    summary["sentences.parquet"] = (len(sent), scols)

    # --- small CSV samples ----------------------------------------------------
    # reports: first 1,000 rows by exp_id; sentences: the sentences of the first 20
    # reports (at most 1,000 rows)
    rs = rep.head(1000).copy()
    rs["categories"] = rs["categories"].map(lambda v: "; ".join(v))
    rs.to_csv(rel / "reports_sample.csv", index=False)
    first_ids = set(rep["exp_id"].head(20))
    ss_all = sent[sent["exp_id"].isin(first_ids)].sort_values(["exp_id", "sentence_id"])
    ss = ss_all.head(1000)
    ss.to_csv(rel / "sentences_sample.csv", index=False)
    if len(ss) == len(ss_all):
        SAMPLE_NOTE["sentences_sample.csv"] = (
            f"holds every sentence row of the first {len(first_ids)} reports of `reports.parquet` "
            f"({len(ss):,} rows, sorted by `exp_id` and `sentence_id`)")
    else:
        SAMPLE_NOTE["sentences_sample.csv"] = (
            f"holds the first {len(ss):,} sentence rows of the first {len(first_ids)} reports of "
            f"`reports.parquet` (sorted by `exp_id` and `sentence_id`)")
    summary["reports_sample.csv"] = (len(rs), list(rs.columns))
    summary["sentences_sample.csv"] = (len(ss), list(ss.columns))

    # --- cardiac subcoding codes (already text-free) ---------------------------
    cc = pd.read_parquet(P_CARDIAC)
    assert set(cc.columns) == {"exp_id", "sentence_id", "drug_class", "staged_drug_class", "topic",
                               "direction", "appraisal", "not_cardiac", "parse_status"}, cc.columns
    cc.to_parquet(rel / "cardiac_codes.parquet", index=False, compression="zstd")
    summary["cardiac_codes.parquet"] = (len(cc), list(cc.columns))

    # --- human validation (raters anonymised as A and B) ------------------------
    hv = pd.read_parquet(P_HV_DIR / "sample.parquet")
    hv = hv.drop(columns=["sentence"])   # keyed by (exp_id, sentence_id)
    hv["exp_id"] = hv["exp_id"].astype(str)
    for ini, anon in zip(_rater_initials(), ["a", "b"]):
        r = pd.read_csv(P_HV_DIR / f"ratings_{ini}.csv", dtype={"decision": str})
        r = r[["item_id", "decision", "body_boundary_flag"]].rename(columns={
            "decision": f"rater_{anon}_decision", "body_boundary_flag": f"rater_{anon}_body_boundary"})
        hv = hv.merge(r, on="item_id", how="left", validate="one_to_one")
    adj = pd.read_csv(P_HV_DIR / "adjudicated.csv")
    adj = adj[["item_id", "human_label", "body_boundary_final", "source"]].rename(
        columns={"source": "adjudication_source"})
    hv = hv.merge(adj, on="item_id", how="left", validate="one_to_one")
    hcols = ["item_id", "exp_id", "sentence_id", "drug_class", "score_stratum", "split", "weight",
             "llm_label", "interoceptive_prob", "rater_a_decision", "rater_a_body_boundary",
             "rater_b_decision", "rater_b_body_boundary", "human_label", "body_boundary_final",
             "adjudication_source"]
    assert set(hv.columns) == set(hcols), set(hv.columns) ^ set(hcols)
    hv = hv[hcols].sort_values("item_id").reset_index(drop=True)
    hv.to_parquet(rel / "human_validation.parquet", index=False, compression="zstd")
    hv.to_csv(rel / "human_validation.csv", index=False)
    summary["human_validation.parquet"] = (len(hv), hcols)
    summary["human_validation.csv"] = (len(hv), hcols)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Assemble the text-free data tables in data/release/.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder (default data/release)")
    args = ap.parse_args(argv)
    summary = build_data_release(args.out)
    for name, (n, cols) in summary.items():
        print(f"{name}: {n:,} rows; {len(cols)} columns")
    return 0


if __name__ == "__main__":
    sys.exit(main())
