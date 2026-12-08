"""
Substance-to-class table for the supplement.

Reads only metadata columns (exp_id, drug_key, exclusion flags, topic); no
report or sentence text is loaded or written.

Class per report from the report-level table (pipeline_config.apply_report_classes,
data/processed/report_classes.parquet).  A key can
carry two classes (harmala_alkaloids / banisteriopsis_caapi: Psychedelic when a
psychedelic co-substance is named, otherwise Excluded), so the map table has one
row per (key, class).  "Excluded" reports are listed in their own block.

Populations:
    corpus          all 40,409 reports in data/reports.parquet
    analysis_ready  reports with exclude_nondrug == exclude_few_sentences == False
                    (flags are constant within a report in classified_sentences)
    topic           reports with >= 1 sentence where topic != -1 in
                    results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet

Outputs (results/revision/substance_table/):
    substance_class_map.csv   every DRUG_CLASS_MAP key (140) plus the excluded vaults,
                              one row per (key, class), with class subtotals
    other_composition.csv     top 60 drug_keys in Other, flagged
    other_flag_summary.csv    Other report counts by flag (all keys, not only top 60)
    class_composition.csv     every drug_key per analysed class with its share
    fig1b_top3.csv            three commonest keys per class with the Fig. 1b label
    generic_key_single_drugs.csv
                              Arylcyclohexylamines and Cannabinoid_Receptor_Agonists
                              relabelled by single drug where the dose chart names
                              exactly one substance (display only)

Usage:
    .venv/Scripts/python.exe src/analysis/revision/substance_table.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.core.style import DRUG_CLASS_DISPLAY_ORDER  # noqa: E402
from src.pipeline.pipeline_config import (  # noqa: E402
    CLASSIFIED_PATH,
    DRUG_CLASS_MAP,
    EXCLUDED_CLASS,
    EXCLUDED_KEYS,
    NONDRUG_KEYS,
    apply_report_classes,
    load_report_classes,
)
from src.visualization.manuscript.fig1_measure import substance_name  # noqa: E402

REPORTS_PATH = _ROOT / "data" / "reports.parquet"
TOPICS_PATH = (_ROOT / "results" / "topic_analysis" / "pos-repr" / "llm_reduced"
               / "sentences_with_topics.parquet")
OUT_DIR = _ROOT / "results" / "revision" / "substance_table"

#: Entries flagged for review during taxonomy work (lowercase drug_key -> note).
QUESTIONED = {
    "2_3_or_4methylmethcathinone": "mephedrone: cathinone stimulant, not an empathogen?",
    "am2201": "AM-2201: synthetic cannabinoid, kept separate from cannabis?",
    "salvia_divinorum": "salvinorin A is a kappa-opioid agonist, not a 5-HT2A psychedelic",
    "pharmaceuticals": "generic 'Pharmaceuticals' vault, currently in Other",
    "inhalants": "generic 'Inhalants' vault, currently in Other",
}

#: Display names by convention (pharmacological agent,
#: not vernacular product).  Keys are lowercase drug_key.  Keys not listed fall
#: back to the current Fig. 1b label.
SUGGESTED_DISPLAY = {
    "mushrooms": "Psilocybin",
    "lsd": "LSD",
    "dmt": "DMT",
    "salvia_divinorum": "Salvinorin A (Salvia)",
    "morning_glory": "LSA (morning glory)",
    "dxm": "DXM",
    "ketamine": "Ketamine",
    "arylcyclohexylamines": "PCP and analogues",
    "pcp": "PCP",
    "nitrous_oxide": "Nitrous oxide",
    "mdma": "MDMA",
    "mda": "MDA",
    "2_3_or_4methylmethcathinone": "Mephedrone",
    "methylone": "Methylone",
    "cocaine": "Cocaine",
    "amphetamines": "Amphetamines",
    "methamphetamine": "Methamphetamine",
    "pharms_methylphenidate": "Methylphenidate",
    "cannabis": "Cannabis",
    "cannabinoid_receptor_agonists": "Synthetic cannabinoids",
    "am2201": "AM-2201",
    "kratom": "Kratom (mitragynine)",
    "opioids": "Opioids (mixed)",
    "heroin": "Heroin",
    "benzodiazepines": "Benzodiazepines",
    "alcohol": "Alcohol",
    "pharms_zolpidem": "Z-drugs (zolpidem)",
    "amanitas": "Amanita muscaria (muscimol)",
    "nutmeg": "Nutmeg (myristicin)",
    "datura": "Datura (scopolamine)",
    "diphenhydramine": "Diphenhydramine",
    "dimenhydrinate": "Dimenhydrinate",
}


def _report_counts(series_key: pd.Series) -> pd.Series:
    """Report counts per lowercase drug_key."""
    return series_key.str.lower().value_counts()


def load_populations() -> tuple[pd.DataFrame, dict[str, set]]:
    reports = pd.read_parquet(REPORTS_PATH, columns=["exp_id", "drug_key",
                                                      "dose_substances_unique"])
    assert len(reports) == 40409, len(reports)
    reports["key"] = reports["drug_key"].str.lower()
    reports = apply_report_classes(reports, drop_excluded=False)
    rule = load_report_classes().set_index("exp_id")["class_rule"]
    reports["class_rule"] = reports["exp_id"].astype(str).map(rule)

    flags = pd.read_parquet(CLASSIFIED_PATH, columns=["exp_id", "exclude_nondrug",
                                                       "exclude_few_sentences"])
    per_rep = flags.groupby("exp_id")[["exclude_nondrug", "exclude_few_sentences"]].max()
    ready = set(per_rep.index[~(per_rep["exclude_nondrug"] | per_rep["exclude_few_sentences"])])

    topics = pd.read_parquet(TOPICS_PATH, columns=["exp_id", "topic"])
    topic_pop = set(topics.loc[topics["topic"] != -1, "exp_id"].unique())

    reports["in_ready"] = reports["exp_id"].isin(ready)
    reports["in_topic"] = reports["exp_id"].isin(topic_pop)
    return reports, {"ready": ready, "topic": topic_pop}


def counts_by_key(reports: pd.DataFrame) -> pd.DataFrame:
    g = reports.groupby("key")
    out = pd.DataFrame({
        "drug_key": g["drug_key"].first(),
        "n_corpus": g.size(),
        "n_analysis_ready": g["in_ready"].sum(),
        "n_topic_population": g["in_topic"].sum(),
    })
    return out.astype({"n_analysis_ready": int, "n_topic_population": int})


def class_rank(cls: str) -> int:
    order = list(DRUG_CLASS_DISPLAY_ORDER) + [EXCLUDED_CLASS]
    return order.index(cls) if cls in order else len(order)


def display_name(drug_key: str) -> str:
    return SUGGESTED_DISPLAY.get(drug_key.lower(), substance_name(drug_key))


def build_substance_map(reports: pd.DataFrame) -> pd.DataFrame:
    """One row per (key, report-level class) for every DRUG_CLASS_MAP key and
    every excluded vault, plus class subtotals (eight classes, then Excluded)."""
    rows = []
    for key in list(DRUG_CLASS_MAP) + sorted(EXCLUDED_KEYS):
        sub = reports[reports["key"] == key]
        if sub.empty:
            rows.append({"drug_key": key, "drug_key_lower": key,
                         "drug_class": DRUG_CLASS_MAP.get(key, EXCLUDED_CLASS),
                         "class_rule": "map", "n_corpus": 0, "n_analysis_ready": 0,
                         "n_topic_population": 0})
            continue
        for (cls, rl), g in sub.groupby(["drug_class", "class_rule"]):
            rows.append({"drug_key": g["drug_key"].iloc[0], "drug_key_lower": key,
                         "drug_class": cls, "class_rule": rl, "n_corpus": len(g),
                         "n_analysis_ready": int(g["in_ready"].sum()),
                         "n_topic_population": int(g["in_topic"].sum())})
    df = pd.DataFrame(rows)
    df["display_name"] = df["drug_key"].map(display_name)
    df["questioned"] = df["drug_key_lower"].map(QUESTIONED).fillna("")
    df["_rank"] = df["drug_class"].map(class_rank)
    df = df.sort_values(["_rank", "n_corpus", "drug_key_lower"],
                        ascending=[True, False, True]).drop(columns="_rank")
    df.insert(0, "row_type", "key")

    subt = (df.groupby("drug_class")[["n_corpus", "n_analysis_ready", "n_topic_population"]]
            .sum())
    subt["n_keys"] = df.groupby("drug_class")["drug_key_lower"].nunique()
    subt = subt.reset_index()
    pieces = []
    for cls in list(DRUG_CLASS_DISPLAY_ORDER) + [EXCLUDED_CLASS]:
        pieces.append(df[df["drug_class"] == cls])
        s = subt[subt["drug_class"] == cls].iloc[0]
        pieces.append(pd.DataFrame([{
            "row_type": "class_subtotal", "drug_key": f"[{cls} subtotal, {int(s['n_keys'])} keys]",
            "drug_key_lower": "", "drug_class": cls, "class_rule": "",
            "n_corpus": int(s["n_corpus"]),
            "n_analysis_ready": int(s["n_analysis_ready"]),
            "n_topic_population": int(s["n_topic_population"]), "display_name": "",
            "questioned": ""}]))
    return pd.concat(pieces, ignore_index=True)


def generic_key_single_drugs(reports: pd.DataFrame) -> pd.DataFrame:
    """Relabel the generic vault keys by single drug:
    the one substance the dose chart names when it names exactly one, otherwise
    "multiple or unspecified".  Display only; class membership is unchanged."""
    rows = []
    for key in ("arylcyclohexylamines", "cannabinoid_receptor_agonists"):
        sub = reports[(reports["key"] == key) & (reports["drug_class"] != EXCLUDED_CLASS)]
        one = sub["dose_substances_unique"].map(
            lambda v: str(v[0]) if v is not None and len(v) == 1 else "multiple or unspecified")
        for name, g in sub.groupby(one):
            rows.append({"drug_key": sub["drug_key"].iloc[0], "drug_class": g["drug_class"].iloc[0],
                         "single_drug_label": name, "n_corpus": len(g),
                         "n_analysis_ready": int(g["in_ready"].sum()),
                         "n_topic_population": int(g["in_topic"].sum())})
    out = pd.DataFrame(rows)
    return out.sort_values(["drug_key", "n_corpus"], ascending=[True, False]).reset_index(drop=True)


def flag_other(key: str) -> str:
    if key in NONDRUG_KEYS:
        return "non_drug_key"
    if key.startswith("pharms_"):
        return "pharms_key"
    return "unmapped_substance"


def build_other(reports: pd.DataFrame, kc: pd.DataFrame):
    other_keys = sorted(set(reports.loc[reports["drug_class"] == "Other", "key"]))
    o = kc.loc[other_keys].copy()
    o["drug_key_lower"] = o.index
    o["flag"] = [flag_other(k) for k in o.index]
    o["generic_group_key"] = [
        k in {"pharmaceuticals", "inhalants", "inhalants_nitrites", "unknown"}
        or k.startswith("products_") for k in o.index]
    o["questioned"] = o["drug_key_lower"].map(QUESTIONED).fillna("")
    o = o.sort_values(["n_corpus", "drug_key_lower"], ascending=[False, True])
    cols = ["drug_key", "drug_key_lower", "flag", "generic_group_key", "n_corpus",
            "n_analysis_ready", "n_topic_population", "questioned"]
    o = o[cols].reset_index(drop=True)

    summary = (o.groupby("flag")[["n_corpus", "n_analysis_ready", "n_topic_population"]]
               .sum())
    summary["n_keys"] = o.groupby("flag").size()
    summary.loc["total"] = summary.sum()
    summary = summary.reset_index()
    gg = o[o["generic_group_key"]]
    summary_generic = pd.DataFrame([{
        "flag": "of_which_generic_group_keys", "n_corpus": int(gg["n_corpus"].sum()),
        "n_analysis_ready": int(gg["n_analysis_ready"].sum()),
        "n_topic_population": int(gg["n_topic_population"].sum()), "n_keys": len(gg)}])
    summary = pd.concat([summary, summary_generic], ignore_index=True)
    return o, summary


def build_class_composition(reports: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cls in DRUG_CLASS_DISPLAY_ORDER:
        sub = reports[reports["drug_class"] == cls]
        vc = sub["key"].value_counts()
        vc_ready = sub.loc[sub["in_ready"], "key"].value_counts()
        vc_topic = sub.loc[sub["in_topic"], "key"].value_counts()
        first = sub.groupby("key")["drug_key"].first()
        for rank, (k, n) in enumerate(vc.items(), start=1):
            nt = int(vc_topic.get(k, 0))
            rows.append({
                "drug_class": cls, "rank_in_class": rank, "drug_key": first[k],
                "n_corpus": int(n), "share_of_class_corpus_pct": round(100 * n / len(sub), 2),
                "n_analysis_ready": int(vc_ready.get(k, 0)),
                "n_topic_population": nt,
                "share_of_class_topic_pct": round(100 * nt / max(int(sub["in_topic"].sum()), 1), 2),
                "questioned": QUESTIONED.get(k, ""),
            })
    return pd.DataFrame(rows)


def build_top3(comp: pd.DataFrame) -> pd.DataFrame:
    top = comp[comp["rank_in_class"] <= 3].copy()
    top["current_fig1b_label"] = top["drug_key"].map(substance_name)
    top["suggested_display_name"] = [
        SUGGESTED_DISPLAY.get(k.lower(), cur)
        for k, cur in zip(top["drug_key"], top["current_fig1b_label"])]
    top["label_changes"] = top["current_fig1b_label"] != top["suggested_display_name"]
    top["shown_in_fig1b_now"] = True  # fig1_measure shows the top 3 keys per class
    return top[["drug_class", "rank_in_class", "drug_key", "n_corpus",
                "share_of_class_corpus_pct", "current_fig1b_label",
                "suggested_display_name", "label_changes", "shown_in_fig1b_now"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reports, _ = load_populations()
    kc = counts_by_key(reports)

    smap = build_substance_map(reports)
    keys_only = smap[smap["row_type"] == "key"]
    map_keys = set(keys_only["drug_key_lower"]) - EXCLUDED_KEYS
    assert map_keys == set(DRUG_CLASS_MAP) and len(DRUG_CLASS_MAP) == 140, len(map_keys)
    is_ex = keys_only["drug_class"] == EXCLUDED_CLASS
    n_mapped = int(keys_only.loc[~is_ex, "n_corpus"].sum())
    n_excluded = int((reports["drug_class"] == EXCLUDED_CLASS).sum())
    n_ex_listed = int(keys_only.loc[is_ex, "n_corpus"].sum())
    assert n_ex_listed == n_excluded, "every Excluded report must sit under a listed key"
    n_other = int((reports["drug_class"] == "Other").sum())
    assert n_mapped + n_other + n_excluded == 40409, (n_mapped, n_other, n_excluded)
    smap.to_csv(OUT_DIR / "substance_class_map.csv", index=False)

    other, summary = build_other(reports, kc)
    assert int(other["n_corpus"].sum()) == n_other
    other.head(60).to_csv(OUT_DIR / "other_composition.csv", index=False)
    summary.to_csv(OUT_DIR / "other_flag_summary.csv", index=False)

    comp = build_class_composition(reports)
    assert int(comp["n_corpus"].sum()) == n_mapped
    comp.to_csv(OUT_DIR / "class_composition.csv", index=False)

    top3 = build_top3(comp)
    top3.to_csv(OUT_DIR / "fig1b_top3.csv", index=False)

    single = generic_key_single_drugs(reports)
    single.to_csv(OUT_DIR / "generic_key_single_drugs.csv", index=False)

    print(f"{len(DRUG_CLASS_MAP)} keys -> {n_mapped:,} reports; Other {n_other:,}; "
          f"Excluded {n_excluded:,}; total {n_mapped + n_other + n_excluded:,}")
    print(single.to_string(index=False))
    print(summary.to_string(index=False))
    print(smap[smap["row_type"] == "class_subtotal"].to_string(index=False))
    print(top3.to_string(index=False))
    zero = keys_only.loc[keys_only["n_corpus"] == 0, "drug_key"].tolist()
    print("mapped keys with zero reports:", zero)


if __name__ == "__main__":
    main()
