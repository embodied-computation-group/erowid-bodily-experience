"""
Summarize the results of domain-guided LLM topic reduction.

Reads the outputs from topic_reduce_llm.py and prints a detailed report
covering domain assignments, merge details, quality checks, and
drug-class x domain breakdowns.

Usage:
    .venv/Scripts/python.exe src/analysis/summarize_reduction.py \
        --input results/topic_analysis/pos-repr/llm_reduced/
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.pipeline.pipeline_config import apply_report_classes  # noqa: E402


def load_data(input_dir: Path):
    """Load all reduction outputs."""
    config_path = input_dir / "reduction_config.json"
    summary_path = input_dir / "topic_summary.csv"
    sentences_path = input_dir / "sentences_with_topics.parquet"
    props_path = input_dir / "drug_class_topic_proportions.csv"

    for p in [config_path, summary_path, sentences_path]:
        if not p.exists():
            print(f"Error: {p} not found", file=sys.stderr)
            sys.exit(1)

    with open(config_path) as f:
        config = json.load(f)

    topic_summary = pd.read_csv(summary_path)
    df = apply_report_classes(pd.read_parquet(sentences_path))  # drops "Excluded"
    props = pd.read_csv(props_path, index_col=0) if props_path.exists() else None

    return config, topic_summary, df, props


def print_header(title: str):
    print()
    print("=" * 70)
    print(f"  {title}")
    print("=" * 70)


def print_section(title: str):
    print()
    print(f"--- {title} ---")


def report_overview(config: dict):
    """Print overall reduction stats."""
    print_header("DOMAIN-GUIDED REDUCTION SUMMARY")
    print(f"  Input:            {config['input_dir']}")
    print(f"  Model:            {config['args']['model']}")
    print(f"  Sentences:        {config['n_sentences']:,}")
    print(f"  Topics before:    {config['topics_before']}")
    print(f"  Topics after:     {config['topics_after']}")
    print(f"  Reduction:        {config['topics_before'] - config['topics_after']} "
          f"topics merged ({config['total_merge_groups']} merge groups)")
    print(f"  Elapsed:          {config['elapsed_seconds']}s")


def report_domain_breakdown(config: dict, topic_summary: pd.DataFrame, df: pd.DataFrame):
    """Print domain breakdown: topics and sentences per domain."""
    print_section("Domain Breakdown")

    ts = topic_summary[topic_summary["topic_id"] != -1]
    sent = df[df["topic"] != -1]

    # Build table
    rows = []
    for domain in sorted(config["domain_counts"].keys(),
                         key=lambda d: config["domain_counts"].get(d, 0),
                         reverse=True):
        n_pre = config["domain_counts"].get(domain, 0)
        n_post = len(ts[ts["domain"] == domain])
        n_merged = n_pre - n_post
        n_sent = len(sent[sent["intero_domain"] == domain])
        pct_sent = 100 * n_sent / len(sent) if len(sent) > 0 else 0
        rows.append({
            "domain": domain,
            "pre": n_pre,
            "post": n_post,
            "merged": n_merged,
            "sentences": n_sent,
            "pct": pct_sent,
        })

    # Print
    print(f"  {'Domain':<24s} {'Pre':>4s} {'Post':>5s} {'Mrgd':>5s}   "
          f"{'Sentences':>10s} {'%':>6s}")
    print(f"  {'-'*22:<24s} {'-'*4:>4s} {'-'*5:>5s} {'-'*5:>5s}   "
          f"{'-'*10:>10s} {'-'*6:>6s}")
    for r in rows:
        print(f"  {r['domain']:<24s} {r['pre']:4d} {r['post']:5d} {r['merged']:5d}   "
              f"{r['sentences']:10,d} {r['pct']:5.1f}%")

    # Totals
    total_pre = sum(r["pre"] for r in rows)
    total_post = sum(r["post"] for r in rows)
    total_merged = sum(r["merged"] for r in rows)
    total_sent = sum(r["sentences"] for r in rows)
    print(f"  {'-'*22:<24s} {'-'*4:>4s} {'-'*5:>5s} {'-'*5:>5s}   "
          f"{'-'*10:>10s} {'-'*6:>6s}")
    print(f"  {'TOTAL':<24s} {total_pre:4d} {total_post:5d} {total_merged:5d}   "
          f"{total_sent:10,d} {'100.0':>6s}%")

    # Outlier stats
    n_outlier = len(df[df["topic"] == -1])
    pct_outlier = 100 * n_outlier / len(df) if len(df) > 0 else 0
    print(f"\n  Outliers (topic -1): {n_outlier:,} sentences ({pct_outlier:.1f}% of all)")


def report_merge_details(config: dict, topic_summary: pd.DataFrame):
    """Print per-domain merge details with top words."""
    print_section("Merge Details by Domain")

    merge_groups = config.get("domain_merge_groups", {})
    if not merge_groups:
        print("  No merges were performed.")
        return

    # Load pre-merge topic info from domain_assignments to get original topic IDs
    assignments = config.get("domain_assignments", {})

    # For showing top words, use the post-merge topic summary
    # (merged topics inherit representative words of the surviving topic)
    tid_to_words = {}
    for _, row in topic_summary.iterrows():
        tid = row["topic_id"]
        if tid != -1 and pd.notna(row["top_words"]):
            words = row["top_words"].split(", ")[:3]
            tid_to_words[tid] = ", ".join(words)

    for domain in sorted(merge_groups.keys()):
        groups = merge_groups[domain]
        n_pre = config["domain_counts"].get(domain, 0)
        n_merged_away = sum(len(g) - 1 for g in groups)
        n_post = n_pre - n_merged_away
        print(f"\n  {domain} ({n_pre} -> {n_post} topics, {len(groups)} merge groups):")
        for i, group in enumerate(groups, 1):
            ids_str = ", ".join(str(tid) for tid in group)
            print(f"    Group {i}: [{ids_str}]  ({len(group)} topics)")


def report_largest_topics(topic_summary: pd.DataFrame, n: int = 15):
    """Print the largest topics post-merge."""
    print_section(f"Top {n} Largest Topics (post-merge)")

    ts = topic_summary[topic_summary["topic_id"] != -1].copy()
    ts = ts.sort_values("count", ascending=False).head(n)

    print(f"  {'ID':>4s}  {'Count':>7s}  {'Domain':<22s}  Top Words")
    print(f"  {'-'*4:>4s}  {'-'*7:>7s}  {'-'*22:<22s}  {'-'*40}")
    for _, row in ts.iterrows():
        words = row["top_words"].split(", ")[:5] if pd.notna(row["top_words"]) else []
        print(f"  {row['topic_id']:4d}  {row['count']:7,d}  {row['domain']:<22s}  "
              f"{', '.join(words)}")


def report_quality_checks(config: dict, topic_summary: pd.DataFrame, df: pd.DataFrame):
    """Flag potential quality issues."""
    print_section("Quality Checks")

    ts = topic_summary[topic_summary["topic_id"] != -1]
    issues = []

    # 1. Mega-topics (>10K sentences)
    mega = ts[ts["count"] > 10_000]
    if len(mega) > 0:
        issues.append(f"WARN: {len(mega)} mega-topic(s) with >10K sentences: "
                      f"{mega['topic_id'].tolist()}")

    # 2. Tiny topics (<50 sentences)
    tiny = ts[ts["count"] < 50]
    if len(tiny) > 0:
        issues.append(f"INFO: {len(tiny)} tiny topic(s) with <50 sentences")

    # 3. Empty domains
    domain_counts = ts["domain"].value_counts()
    all_domains = ["cardiac", "respiratory", "gastrointestinal", "thermoregulatory",
                   "vestibular", "pain", "fatigue", "hunger_thirst", "urogenital",
                   "somatosensory"]
    empty = [d for d in all_domains if d not in domain_counts.index]
    if empty:
        issues.append(f"WARN: Empty domains (0 topics): {empty}")

    # 4. Single-topic domains
    single = [d for d in all_domains
              if d in domain_counts.index and domain_counts[d] == 1]
    if single:
        issues.append(f"INFO: Single-topic domains: {single}")

    # 5. Largest merge group size
    merge_groups = config.get("domain_merge_groups", {})
    all_groups = [g for groups in merge_groups.values() for g in groups]
    if all_groups:
        largest = max(len(g) for g in all_groups)
        if largest >= 8:
            # Find which group
            for domain, groups in merge_groups.items():
                for g in groups:
                    if len(g) == largest:
                        issues.append(
                            f"WARN: Largest merge group has {largest} topics "
                            f"(domain: {domain}, IDs: {g})"
                        )

    # 6. Domain assignment sanity: check non_interoceptive topics
    ni_topics = ts[ts["domain"] == "non_interoceptive"]
    if len(ni_topics) > 0:
        # Check if any have obviously body-related top words
        body_words = {"pain", "nausea", "heart", "breathing", "dizzy", "vomit",
                      "headache", "chest", "stomach", "throat"}
        suspicious = []
        for _, row in ni_topics.iterrows():
            if pd.notna(row["top_words"]):
                top3 = set(row["top_words"].split(", ")[:3])
                overlap = top3 & body_words
                if overlap:
                    suspicious.append(
                        f"topic {row['topic_id']} ({row['top_words'].split(', ')[0]})"
                    )
        if suspicious:
            issues.append(
                f"REVIEW: {len(suspicious)} non_interoceptive topic(s) may have "
                f"body words: {', '.join(suspicious[:5])}"
            )

    if issues:
        for issue in issues:
            print(f"  {issue}")
    else:
        print("  All checks passed.")


def report_drug_domain_crosstab(df: pd.DataFrame):
    """Print drug class x interoceptive domain proportions."""
    print_section("Drug Class x Domain (% of class sentences)")

    sent = df[(df["topic"] != -1) & (df["intero_domain"] != "")].copy()
    if len(sent) == 0:
        print("  No data.")
        return

    ct = pd.crosstab(sent["drug_class"], sent["intero_domain"])
    props = ct.div(ct.sum(axis=1), axis=0) * 100

    # Order domains by total sentence count
    domain_order = props.sum().sort_values(ascending=False).index.tolist()
    # Remove non_interoceptive for cleaner display
    if "non_interoceptive" in domain_order:
        domain_order.remove("non_interoceptive")

    # Abbreviate domain names for display
    abbrev = {
        "cardiac": "card",
        "respiratory": "resp",
        "gastrointestinal": "gi",
        "thermoregulatory": "therm",
        "vestibular": "vest",
        "pain": "pain",
        "fatigue": "fatig",
        "hunger_thirst": "hungr",
        "urogenital": "urogen",
        "somatosensory": "somat",
    }

    # Exclude "Other" drug class for clarity
    drug_classes = [c for c in props.index if c != "Other"]
    drug_classes = sorted(drug_classes)

    # Header
    header = f"  {'Drug Class':<14s}"
    for d in domain_order:
        header += f" {abbrev.get(d, d[:5]):>6s}"
    print(header)
    print(f"  {'-'*14:<14s}" + "".join(f" {'-'*6:>6s}" for _ in domain_order))

    for dc in drug_classes:
        row_str = f"  {dc:<14s}"
        for d in domain_order:
            val = props.loc[dc, d] if d in props.columns else 0
            row_str += f" {val:5.1f}%"
        print(row_str)


def main():
    parser = argparse.ArgumentParser(
        description="Summarize domain-guided LLM topic reduction results",
    )
    parser.add_argument(
        "--input", type=str,
        default="results/topic_analysis/pos-repr/llm_reduced/",
        help="Path to the reduction output directory",
    )
    args = parser.parse_args()

    input_dir = Path(args.input)
    config, topic_summary, df, props = load_data(input_dir)

    report_overview(config)
    report_domain_breakdown(config, topic_summary, df)
    report_merge_details(config, topic_summary)
    report_largest_topics(topic_summary)
    report_quality_checks(config, topic_summary, df)
    report_drug_domain_crosstab(df)

    print()


if __name__ == "__main__":
    main()
