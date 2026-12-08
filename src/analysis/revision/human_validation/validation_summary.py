"""Summaries of the adjudicated human validation that merge_ratings.py does not make.

Reads the stage-2 merged file written by merge_ratings.py and writes text-free
tables to results/revision/human_validation/tables/:

  validation_design.csv          sample, exclusion, disagreement and adjudication counts
  precision_by_topic_status.csv  precision of classifier-positive items by topic status
  precision_topic_status_test.csv  Fisher exact test, interoceptive topic vs the rest
  precision_by_domain.csv        precision per interoceptive domain (interoceptive-topic items)
  error_typology_summary.csv     classifier-positive, human-negative items by error category
  human_prevalence.csv           design-weighted human, classifier and LLM positive shares

Run from the repo root, after merge_ratings.py (stage 2):
    .venv/Scripts/python.exe src/analysis/revision/human_validation/validation_summary.py

Population.  As in merge_ratings.py: items of reports whose current class is
"Excluded" (20) and items without a 0/1 human label (U, 10) are dropped; the
analysed set is n = 1,320.  "Classifier-positive" means interoceptive_prob >=
0.75 (all such items are in high-score sampling cells).

Topic status.  Each classifier-positive item is joined to
results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet on
(exp_id, sentence_id), as in src/visualization/manuscript/fig1_measure.py.
Status: interoceptive_topic (intero_domain is one of the ten domains in
style.DOMAIN_ORDER), non_interoceptive_topic (intero_domain ==
"non_interoceptive"), outlier (topic == -1), not_topic_eligible (no row: the
sentence's report failed an exclusion filter and never entered BERTopic).

Weights and CIs.  Design weights are rebuilt exactly as in merge_ratings.py
(cell = staged class x score stratum; weight = corpus sentences in the cell /
items with a 0/1 human label in the cell, Excluded-report items included in the
denominator), and checked against its human_vs_classifier.csv.  95% CIs reuse
merge_ratings.boot_ci: percentile bootstrap, items resampled within their
sampling cell, applied to the reporting subset (as merge_ratings does for each
class group), 2,000 replicates, one generator seeded 42 used in a fixed order.
The Fisher exact test uses unweighted counts.

The error typology (results/revision/human_validation/error_typology_codes.csv)
is a first-pass coding by an AI assistant.

Reads text (merged_ratings.csv carries the sentences) but writes no text: the
output tables hold counts and rates only, no item ids.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact

_root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(_root))

from src.analysis.revision.human_validation.merge_ratings import (  # noqa: E402
    HV_DIR,
    N_BOOT,
    SEED,
    boot_ci,
    prf,
)
from src.core.style import DOMAIN_ORDER  # noqa: E402
from src.pipeline.pipeline_config import CLASSIFICATION_THRESHOLD, EXCLUDED_CLASS  # noqa: E402

MERGED = HV_DIR / "analysis" / "merged_ratings.csv"
ADJUDICATED = HV_DIR / "adjudicated.csv"
TOPIC_SENTENCES = (_root / "results" / "topic_analysis" / "pos-repr" / "llm_reduced"
                   / "sentences_with_topics.parquet")
RESULTS = _root / "results" / "revision" / "human_validation"
TYPOLOGY = RESULTS / "error_typology_codes.csv"

STATUSES = ["interoceptive_topic", "non_interoceptive_topic", "outlier", "not_topic_eligible"]
TYPOLOGY_ORDER = ["general_drug_effect", "other_person_measurement_knowledge",
                  "other_sense_motor_body_image", "behaviour_event", "emotion_metaphor",
                  "borderline"]
SMALL_N = 20  # domains with fewer classifier-positive items are flagged


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def load_merged() -> pd.DataFrame:
    keep = lambda c: c != "sentence" and not c.startswith("note_")  # noqa: E731
    m = pd.read_csv(MERGED, usecols=keep, dtype={"dec_MC": str, "dec_MR": str},
                    keep_default_na=False, na_values={"human_label": [""], "bb_final": [""]})
    m["exp_id"] = m["exp_id"].astype(str)
    m["cell"] = m["staged_drug_class"] + "|" + m["score_stratum"]
    m["clf_pred"] = m["interoceptive_prob"] >= CLASSIFICATION_THRESHOLD
    return m


def design_weights(m: pd.DataFrame) -> pd.Series:
    """merge_ratings' w_use: corpus_n(cell) / items with a 0/1 label in the cell."""
    corpus_n = m.groupby("cell")["weight"].first() * m.groupby("cell").size()
    lab = m[m["human_label"].notna()]
    return lab["cell"].map(corpus_n / lab.groupby("cell").size())


def topic_status(d: pd.DataFrame) -> pd.DataFrame:
    t = pd.read_parquet(TOPIC_SENTENCES, columns=["exp_id", "sentence_id", "topic", "intero_domain"])
    t["exp_id"] = t["exp_id"].astype(str)
    assert not t.duplicated(["exp_id", "sentence_id"]).any()
    out = d.merge(t, on=["exp_id", "sentence_id"], how="left", validate="one_to_one")
    status = np.select(
        [out["topic"].isna(), out["topic"] == -1,
         out["intero_domain"].isin(DOMAIN_ORDER), out["intero_domain"] == "non_interoceptive"],
        ["not_topic_eligible", "outlier", "interoceptive_topic", "non_interoceptive_topic"],
        default="unknown")
    if (status == "unknown").any():
        raise SystemExit(f"Unrecognised intero_domain values: "
                         f"{sorted(out.loc[status == 'unknown', 'intero_domain'].unique())}")
    out["topic_status"] = status
    out.index = d.index
    return out


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def precision_rows(sub: pd.DataFrame, rng) -> dict:
    """Precision = share human-positive among classifier-positive items; raw and weighted."""
    row = {"n": len(sub), "n_human_pos": int(sub["human_label"].sum())}
    for weighted in (False, True):
        tag = "_weighted" if weighted else ""
        if len(sub) == 0:
            row.update({f"precision{tag}": np.nan, f"precision{tag}_lo": np.nan,
                        f"precision{tag}_hi": np.nan})
            continue

        def fn(x, weighted=weighted):
            return [prf(x["human_label"] == 1, x["clf_pred"], x["w_use"] if weighted else None)[0]]
        est = fn(sub)[0]
        lo, hi = boot_ci(sub, fn, N_BOOT, rng)[0]
        row.update({f"precision{tag}": est, f"precision{tag}_lo": lo, f"precision{tag}_hi": hi})
    # The within-cell bootstrap gets no variance from a cell whose items all carry
    # the same human label (a single-item cell included), so for small subsets it
    # understates uncertainty: flag a zero-width bootstrap and add an exact
    # (Clopper-Pearson) interval on the unweighted precision.
    sizes = sub.groupby("cell").size()
    varying = sub.groupby("cell")["human_label"].nunique() > 1
    row["n_cells"] = int(len(sizes))
    row["n_single_item_cells"] = int((sizes == 1).sum())
    row["n_cells_with_label_variation"] = int(varying.sum())
    row["boot_ci_degenerate"] = bool(len(sub) > 0 and not varying.any())
    if len(sub):
        ci = binomtest(row["n_human_pos"], len(sub)).proportion_ci(method="exact")
        row["precision_exact_lo"], row["precision_exact_hi"] = ci.low, ci.high
    else:
        row["precision_exact_lo"] = row["precision_exact_hi"] = np.nan
    return row


def design_table(m: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    adj = pd.read_csv(ADJUDICATED, dtype=str, keep_default_na=False, usecols=["item_id", "human_label", "source"])
    adj["human_label"] = adj["human_label"].str.strip().str.upper()
    decs = m[["dec_MC", "dec_MR"]]
    consensus = decs.isin(["0", "1"]).all(axis=1) & (decs.nunique(axis=1) == 1)
    bb_same = m["bb_MC"] == m["bb_MR"]
    n_dec = int((~consensus).sum())
    n_flag = int((consensus & ~bb_same).sum())
    is_adj = adj["source"] == "adjudicated"
    assert int(is_adj.sum()) == n_dec + n_flag, (int(is_adj.sum()), n_dec, n_flag)
    excl = m["drug_class"] == EXCLUDED_CLASS
    cells = m.groupby("cell").size()
    rows = [
        ("n_sampled", len(m)),
        ("n_cells", m["cell"].nunique()),
        ("n_per_cell_min", int(cells.min())),
        ("n_per_cell_max", int(cells.max())),
        ("n_excluded_items", int(excl.sum())),
        ("n_undecidable", int((~excl & m["human_label"].isna()).sum())),
        ("n_undecidable_in_excluded", int((excl & m["human_label"].isna()).sum())),
        ("n_analysed", len(d)),
        ("n_disagreements", n_dec + n_flag),
        ("n_disagreements_decision", n_dec),
        ("n_disagreements_flag_only", n_flag),
        ("n_adjudicated", int(is_adj.sum())),
        ("n_adjudicated_to_0_or_1", int((is_adj & adj["human_label"].isin(["0", "1"])).sum())),
        ("n_adjudicated_to_U", int((is_adj & (adj["human_label"] == "U")).sum())),
        ("n_consensus", int((adj["source"] == "consensus").sum())),
        ("n_classifier_positive", int(d["clf_pred"].sum())),
        ("n_classifier_positive_human_negative", int((d["clf_pred"] & (d["human_label"] == 0)).sum())),
    ]
    return pd.DataFrame(rows, columns=["quantity", "value"])


def prevalence_table(d: pd.DataFrame, rng) -> pd.DataFrame:
    rows = []
    for name, col in (("human", "human_label"), ("classifier_0.75", "clf_pred"), ("llm", "llm_label")):
        def fn(x, col=col):
            v = x[col].astype(float).values
            return [float((x["w_use"].values * v).sum() / x["w_use"].sum())]
        (lo, hi), = boot_ci(d, fn, N_BOOT, rng)
        rows.append({"measure": name, "n": len(d), "n_pos": int(d[col].astype(int).sum()),
                     "share_unweighted": float(d[col].astype(float).mean()),
                     "share_weighted": fn(d)[0], "share_weighted_lo": lo, "share_weighted_hi": hi})
    return pd.DataFrame(rows)


def typology_table(fp: pd.DataFrame) -> pd.DataFrame:
    codes = pd.read_csv(TYPOLOGY)
    assert not codes["item_id"].duplicated().any()
    assert set(codes["item_id"]) == set(fp["item_id"]), "typology codes do not match the FP items"
    unknown = set(codes["category"]) - set(TYPOLOGY_ORDER)
    assert not unknown, unknown
    x = fp.merge(codes, on="item_id", validate="one_to_one")
    ct = pd.crosstab(x["category"], x["topic_status"]).reindex(
        index=TYPOLOGY_ORDER, columns=STATUSES, fill_value=0)
    out = pd.DataFrame({"category": TYPOLOGY_ORDER,
                        "n": ct.sum(axis=1).values})
    out["share"] = out["n"] / out["n"].sum()
    for s in STATUSES:
        out[f"n_{s}"] = ct[s].values
    out["share_interoceptive_topic"] = out["n_interoceptive_topic"] / out["n_interoceptive_topic"].sum()
    total = {"category": "Total", "n": int(out["n"].sum()), "share": 1.0,
             **{f"n_{s}": int(out[f"n_{s}"].sum()) for s in STATUSES},
             "share_interoceptive_topic": 1.0 if out["n_interoceptive_topic"].sum() else np.nan}
    return pd.concat([out, pd.DataFrame([total])], ignore_index=True)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-out", type=Path, default=RESULTS / "tables")
    args = ap.parse_args()

    m = load_merged()
    w = design_weights(m)
    d = m[m["human_label"].notna() & (m["drug_class"] != EXCLUDED_CLASS)].copy()
    d["human_label"] = d["human_label"].astype(int)
    d["w_use"] = w.loc[d.index]
    print(f"Analysed items: {len(d):,} (of {len(m):,} sampled)")

    # Consistency with merge_ratings' stage-2 tables.
    hc = pd.read_csv(args.results_out / "human_vs_classifier.csv")
    for weighted in (False, True):
        ref = hc[(hc["subset"] == "all") & (hc["group"] == "Overall") & (hc["weighted"] == weighted)].iloc[0]
        p, rc, f1, acc = prf(d["human_label"] == 1, d["clf_pred"], d["w_use"] if weighted else None)
        assert int(ref["n"]) == len(d)
        for a, b in ((p, ref["precision"]), (rc, ref["recall"]), (f1, ref["f1"]), (acc, ref["accuracy"])):
            assert np.isclose(a, b, rtol=1e-12, atol=0), (weighted, a, b)
    print("Design weights and metrics reproduce human_vs_classifier.csv.")

    rng = np.random.default_rng(SEED)
    tables: dict[str, pd.DataFrame] = {}
    tables["validation_design"] = design_table(m, d)

    pos = topic_status(d[d["clf_pred"]])
    # (a) precision by topic status
    rows = []
    groups = [(s, pos[pos["topic_status"] == s]) for s in STATUSES]
    groups.append(("non_interoceptive_or_outlier",
                   pos[pos["topic_status"].isin(["non_interoceptive_topic", "outlier"])]))
    groups.append(("all_classifier_positive", pos))
    for name, sub in groups:
        rows.append({"topic_status": name, **precision_rows(sub, rng)})
    tables["precision_by_topic_status"] = pd.DataFrame(rows)

    a = pos[pos["topic_status"] == "interoceptive_topic"]["human_label"]
    b = pos[pos["topic_status"].isin(["non_interoceptive_topic", "outlier"])]["human_label"]
    table = [[int(a.sum()), int((a == 0).sum())], [int(b.sum()), int((b == 0).sum())]]
    odds, p = fisher_exact(table, alternative="two-sided")
    tables["precision_topic_status_test"] = pd.DataFrame([{
        "comparison": "interoceptive_topic vs non_interoceptive_or_outlier",
        "a_human_pos": table[0][0], "a_human_neg": table[0][1],
        "b_human_pos": table[1][0], "b_human_neg": table[1][1],
        "precision_a": a.mean(), "precision_b": b.mean(),
        "odds_ratio": odds, "p_fisher_two_sided": p, "weights": "unweighted counts"}])

    # per domain, interoceptive-topic items
    rows = []
    for dom in DOMAIN_ORDER:
        sub = pos[(pos["topic_status"] == "interoceptive_topic") & (pos["intero_domain"] == dom)]
        rows.append({"intero_domain": dom, **precision_rows(sub, rng), "small_n": len(sub) < SMALL_N})
    tables["precision_by_domain"] = pd.DataFrame(rows)

    # (b) error typology
    fp = pos[pos["human_label"] == 0]
    tables["error_typology_summary"] = typology_table(fp)

    # (c) prevalence
    tables["human_prevalence"] = prevalence_table(d, rng)

    args.results_out.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        assert not {"sentence", "item_id", "exp_id", "sentence_id"} & set(t.columns)
        assert not any(c.startswith("note") for c in t.columns)
        t.to_csv(args.results_out / f"{name}.csv", index=False)

    pd.set_option("display.width", 220)
    for name, t in tables.items():
        print(f"\n== {name}")
        print(t.round(4).to_string(index=False))
    print(f"\nTables -> {args.results_out}")


if __name__ == "__main__":
    main()
