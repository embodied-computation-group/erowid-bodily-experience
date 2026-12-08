"""
Domain-guided LLM topic reduction for BERTopic models.

Two-step approach grounded in the project's 10 interoceptive domains:

1. **Domain Assignment** — Single LLM call classifies each topic into one of
   10 interoceptive domains (from the predefined domain definitions) or `non_interoceptive`.
2. **Within-Domain Merge** — One LLM call per domain (3+ topics) identifies
   truly redundant topics within the same body system.  Topics in different
   domains can never be merged.

Output is compatible with topic_figures.py for immediate visualization.

Usage:
    .venv/Scripts/python.exe src/analysis/topic_reduce_llm.py \
        --input results/topic_analysis/pos-repr/

    .venv/Scripts/python.exe src/analysis/topic_reduce_llm.py \
        --input results/topic_analysis/pos-repr/ --output results/topic_analysis/llm-v2/
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.analysis.topic_analysis import build_drug_class_crosstabs  # noqa: E402
from src.pipeline.pipeline_config import apply_report_classes  # noqa: E402

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DOMAIN_DEFS_PATH = Path("results/domain_definitions/interoceptive_domains.json")

# ---------------------------------------------------------------------------
# Domain definitions (loaded at runtime from the domain-definition file)
# ---------------------------------------------------------------------------

VALID_DOMAINS = [
    "cardiac",
    "respiratory",
    "gastrointestinal",
    "thermoregulatory",
    "vestibular",
    "pain",
    "fatigue",
    "hunger_thirst",
    "urogenital",
    "somatosensory",
    "non_interoceptive",
]


def load_domain_definitions() -> dict:
    """Load the predefined domain definitions and example terms.

    Returns:
        dict mapping domain name -> {"definition": str, "examples": list[str]}
    """
    with open(DOMAIN_DEFS_PATH) as f:
        data = json.load(f)

    definitions = data["domain_definitions"]
    domains_data = data["domains"]

    result = {}
    for domain, defn in definitions.items():
        # Grab up to 5 example terms from the domain's terms list
        examples = []
        if domain in domains_data and "terms" in domains_data[domain]:
            for entry in domains_data[domain]["terms"][:5]:
                examples.append(entry["entry"])
        result[domain] = {"definition": defn, "examples": examples}

    return result


# ---------------------------------------------------------------------------
# Prompt templates — Step 1: Domain Assignment
# ---------------------------------------------------------------------------

DOMAIN_ASSIGN_SYSTEM_PROMPT = """\
You are an interoception researcher classifying topics from a BERTopic model \
of drug experience reports by body system.

Each topic must be assigned to exactly one of the following interoceptive \
domains, or to `non_interoceptive`:

{domain_list}

- **non_interoceptive**: Topics primarily about a specific drug/substance, \
route of administration, dosage/timing, treatment/remediation, preparation \
method, or general drug comparison — not a specific body sensation.

Rules:
- Look at the top 2-3 words first.  If they are drug names, substance names, \
or preparation terms (e.g., "mushrooms", "2cb", "cannabis", "ginger", \
"cactus", "alcohol", "kratom", "codeine", "benadryl", "xanax"), classify as \
`non_interoceptive` even if body-sensation words appear later in the list.
- A topic must be PRIMARILY about a body sensation to get an interoceptive \
domain.  Mentioning nausea or stomach as the 3rd-6th word does not make a \
drug-identity topic gastrointestinal.
- If a topic's top words are a mix of a specific substance AND a specific \
body sensation (e.g., "opiates, opiate, itching, itch"), classify as \
`non_interoceptive` — the topic is about that drug's side effect profile, \
not the sensation in isolation.
- Assign each topic to its PRIMARY body system based on the top representative \
words.
- If a topic spans two body systems, choose the more specific one.

Respond with JSON only:
{{"assignments": {{"0": "cardiac", "1": "gastrointestinal", "42": "non_interoceptive", ...}}}}
"""

DOMAIN_ASSIGN_USER_TEMPLATE = """\
Below are {n_topics} topics from a BERTopic model of interoceptive experience \
reports.  Each line shows the topic ID, sentence count, and top-10 \
representative words.

Classify each topic into one of the interoceptive domains or \
`non_interoceptive`.

{topic_list}
"""


def _format_domain_list(domain_defs: dict) -> str:
    """Format domain definitions for the system prompt."""
    lines = []
    for domain, info in domain_defs.items():
        examples_str = ", ".join(info["examples"]) if info["examples"] else ""
        line = f"- **{domain}**: {info['definition']}"
        if examples_str:
            line += f" (e.g., {examples_str})"
        lines.append(line)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Prompt templates — Step 2: Within-Domain Merge
# ---------------------------------------------------------------------------

DOMAIN_MERGE_SYSTEM_PROMPT = """\
You are merging redundant topics within a single interoceptive domain.  Only \
merge topics that describe the SAME body sensation, not merely related ones.

Rules:
- Only merge topics whose top words describe the same underlying experience.
- Do NOT merge topics that are merely in the same body system but describe \
distinct sensations.
- Example: "nausea" and "vomiting" are both gastrointestinal but distinct \
experiences — do NOT merge.
- Example: "headache" and "migraine" describe the same sensation at different \
intensities — merge.
- Each merge group must contain 2 or more topic IDs.
- A topic ID may appear in at most one merge group.
- Consider sentence counts: merging a tiny topic into a large one is fine, \
but merging two large distinct topics is usually wrong.

Respond with JSON only:
{{"merge_groups": [[id1, id2], [id3, id4, id5], ...]}}
or if no merges are warranted:
{{"merge_groups": []}}
"""

DOMAIN_MERGE_USER_TEMPLATE = """\
Domain: {domain_name}
Definition: {domain_definition}

Below are the {n_topics} topics assigned to this domain.  Identify groups of \
topics that are truly redundant (same body sensation) and should be merged.

{topic_list}
"""


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def format_topic_list(model) -> str:
    """Format current topics as one line per topic for LLM prompts.

    Excludes topic -1 (outliers).  Each line:
        Topic {id} ({count} sentences): word1, word2, ..., word10
    """
    topic_info = model.get_topic_info()
    lines = []
    for _, row in topic_info.iterrows():
        tid = row["Topic"]
        if tid == -1:
            continue
        words_scores = model.get_topic(tid)
        if words_scores:
            words = ", ".join(w for w, _ in words_scores[:10])
        else:
            words = ""
        lines.append(f"Topic {tid} ({row['Count']} sentences): {words}")
    return "\n".join(lines)


def _format_domain_topic_list(model, topic_ids: list[int]) -> str:
    """Format a subset of topics for a within-domain merge prompt."""
    topic_info = model.get_topic_info()
    tid_to_count = dict(zip(topic_info["Topic"], topic_info["Count"]))
    lines = []
    for tid in sorted(topic_ids):
        words_scores = model.get_topic(tid)
        if words_scores:
            words = ", ".join(w for w, _ in words_scores[:10])
        else:
            words = ""
        count = tid_to_count.get(tid, 0)
        lines.append(f"Topic {tid} ({count} sentences): {words}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# LLM interaction
# ---------------------------------------------------------------------------

def call_llm(client, system: str, user: str, llm_model: str) -> str:
    """Shared LLM call with retry logic.

    Returns the raw response content string.
    Raises on persistent failure.
    """
    from openai import APIError, RateLimitError
    from tenacity import (
        retry,
        retry_if_exception_type,
        stop_after_attempt,
        wait_exponential,
    )

    @retry(
        retry=retry_if_exception_type((RateLimitError, APIError)),
        wait=wait_exponential(multiplier=1, min=1, max=60),
        stop=stop_after_attempt(6),
    )
    def _call():
        response = client.chat.completions.create(
            model=llm_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format={"type": "json_object"},
            temperature=0,
            max_tokens=4096,
        )
        return response.choices[0].message.content

    return _call()


# ---------------------------------------------------------------------------
# Step 1: Domain Assignment
# ---------------------------------------------------------------------------

def assign_domains(client, model, domain_defs: dict, llm_model: str) -> dict:
    """Classify each topic into an interoceptive domain via a single LLM call.

    Returns:
        dict mapping topic_id (int) -> domain (str)
    """
    # Build system prompt with domain definitions
    domain_list_str = _format_domain_list(domain_defs)
    system_prompt = DOMAIN_ASSIGN_SYSTEM_PROMPT.format(domain_list=domain_list_str)

    # Build user prompt with all topics
    topic_list_str = format_topic_list(model)
    topic_info = model.get_topic_info()
    n_topics = len(topic_info[topic_info["Topic"] != -1])
    user_prompt = DOMAIN_ASSIGN_USER_TEMPLATE.format(
        n_topics=n_topics, topic_list=topic_list_str,
    )

    # Call LLM
    raw = call_llm(client, system_prompt, user_prompt, llm_model)

    # Parse response
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        logger.error("Domain assignment LLM returned invalid JSON")
        raise

    raw_assignments = data.get("assignments", {})

    # Get all valid topic IDs
    valid_topic_ids = set(
        topic_info[topic_info["Topic"] != -1]["Topic"].tolist()
    )

    # Validate and convert
    assignments = {}
    for tid_str, domain in raw_assignments.items():
        try:
            tid = int(tid_str)
        except (ValueError, TypeError):
            logger.warning("Skipping non-integer topic ID: %s", tid_str)
            continue

        if tid not in valid_topic_ids:
            logger.warning("Skipping unknown topic ID: %d", tid)
            continue

        if domain not in VALID_DOMAINS:
            logger.warning(
                "Topic %d assigned to unknown domain '%s', defaulting to non_interoceptive",
                tid, domain,
            )
            domain = "non_interoceptive"

        assignments[tid] = domain

    # Fill missing topic IDs with non_interoceptive
    missing = valid_topic_ids - set(assignments.keys())
    if missing:
        logger.warning(
            "%d topic(s) not assigned by LLM, defaulting to non_interoceptive: %s",
            len(missing), sorted(missing),
        )
        for tid in missing:
            assignments[tid] = "non_interoceptive"

    return assignments


# ---------------------------------------------------------------------------
# Step 2: Within-Domain Merge
# ---------------------------------------------------------------------------

def merge_within_domains(
    client, model, assignments: dict, domain_defs: dict, llm_model: str,
) -> list[list[int]]:
    """For each domain with 3+ topics, ask the LLM for within-domain merges.

    Returns:
        list of merge groups (each a list of 2+ topic IDs)
    """
    # Group topics by domain
    domain_topics: dict[str, list[int]] = {}
    for tid, domain in assignments.items():
        domain_topics.setdefault(domain, []).append(tid)

    all_merge_groups = []

    for domain in VALID_DOMAINS:
        topics = domain_topics.get(domain, [])

        if domain == "non_interoceptive":
            print(f"  {domain:24s} {len(topics):3d} topics  (no merging)")
            continue

        if len(topics) <= 2:
            if topics:
                print(f"  {domain:24s} {len(topics):3d} topics  (skipped, <= 2)")
            continue

        print(f"  {domain:24s} {len(topics):3d} topics  -> merging ...")

        # Build prompts for this domain
        domain_info = domain_defs.get(domain, {})
        domain_definition = domain_info.get("definition", domain)
        topic_list_str = _format_domain_topic_list(model, topics)

        user_prompt = DOMAIN_MERGE_USER_TEMPLATE.format(
            domain_name=domain,
            domain_definition=domain_definition,
            n_topics=len(topics),
            topic_list=topic_list_str,
        )

        # Call LLM
        try:
            raw = call_llm(client, DOMAIN_MERGE_SYSTEM_PROMPT, user_prompt, llm_model)
        except Exception:
            logger.exception("LLM call failed for domain %s — skipping", domain)
            continue

        # Parse response
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning(
                "Domain %s: LLM returned invalid JSON — skipping", domain,
            )
            continue

        merge_groups = data.get("merge_groups", [])
        if not isinstance(merge_groups, list):
            logger.warning(
                "Domain %s: merge_groups is not a list — skipping", domain,
            )
            continue

        # Validate groups: each must be a list of 2+ ints within this domain
        valid_topics_set = set(topics)
        for group in merge_groups:
            if not isinstance(group, list):
                continue
            int_group = []
            for x in group:
                if isinstance(x, int):
                    int_group.append(x)
            # Deduplicate and check minimum size
            unique_ids = list(dict.fromkeys(int_group))  # preserves order
            if len(unique_ids) < 2:
                continue
            # Check all IDs belong to this domain
            invalid = [tid for tid in unique_ids if tid not in valid_topics_set]
            if invalid:
                logger.warning(
                    "Domain %s: dropping IDs not in domain: %s", domain, invalid,
                )
                unique_ids = [tid for tid in unique_ids if tid in valid_topics_set]
                if len(unique_ids) < 2:
                    continue
            all_merge_groups.append(unique_ids)

    return all_merge_groups


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_merge_groups(
    merge_groups: list[list[int]], model,
) -> list[list[int]]:
    """Validate merge groups against the current model state.

    - Drops groups containing topic IDs not in the model.
    - Drops groups where an ID appears in multiple groups.
    - Drops groups with fewer than 2 distinct IDs (self-merge).
    """
    current_topics = set(model.get_topic_info()["Topic"].tolist())
    current_topics.discard(-1)

    seen_ids: set[int] = set()
    valid = []
    for group in merge_groups:
        # Deduplicate within group (catches [221, 221])
        unique = list(dict.fromkeys(group))
        if len(unique) < 2:
            logger.warning("Dropping self-merge group: %s", group)
            continue

        # Check all IDs exist
        missing = [tid for tid in unique if tid not in current_topics]
        if missing:
            logger.warning(
                "Dropping merge group %s — unknown topic IDs: %s", unique, missing,
            )
            continue

        # Check no ID already claimed
        overlap = [tid for tid in unique if tid in seen_ids]
        if overlap:
            logger.warning(
                "Dropping merge group %s — IDs already in another group: %s",
                unique, overlap,
            )
            continue

        seen_ids.update(unique)
        valid.append(unique)
    return valid


# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------

def build_topic_summary(model, assignments: dict) -> pd.DataFrame:
    """Build a summary table of topics with top words, counts, and domain."""
    topic_info = model.get_topic_info()
    rows = []
    for _, row in topic_info.iterrows():
        tid = row["Topic"]
        if tid == -1:
            rows.append({
                "topic_id": -1,
                "name": "Outlier",
                "count": row["Count"],
                "top_words": "",
                "word_scores": "",
                "domain": "",
            })
            continue

        words_scores = model.get_topic(tid)
        if words_scores:
            words = [w for w, _ in words_scores[:10]]
            scores = [round(s, 4) for _, s in words_scores[:10]]
        else:
            words, scores = [], []

        rows.append({
            "topic_id": tid,
            "name": row.get("Name", f"Topic_{tid}"),
            "count": row["Count"],
            "top_words": ", ".join(words),
            "word_scores": ", ".join(str(s) for s in scores),
            "domain": assignments.get(tid, ""),
        })

    return pd.DataFrame(rows).sort_values("topic_id").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Save outputs
# ---------------------------------------------------------------------------

def _build_domain_map(
    assignments: dict, old_topics: list[int], new_topics: list[int],
) -> dict[int, str]:
    """Build a mapping from post-merge topic IDs to domains.

    Uses the per-sentence old/new topic lists to determine which original
    topics contributed to each new topic, then assigns the domain of the
    plurality original topic (by sentence count).

    Args:
        assignments: Pre-merge topic_id -> domain mapping.
        old_topics: Per-sentence topic IDs before merge.
        new_topics: Per-sentence topic IDs after merge.
    """
    # For each new topic, count which old topics (and thus domains) fed into it
    from collections import Counter

    new_to_old_counts: dict[int, Counter] = {}
    for old_tid, new_tid in zip(old_topics, new_topics):
        if new_tid == -1:
            continue
        if new_tid not in new_to_old_counts:
            new_to_old_counts[new_tid] = Counter()
        new_to_old_counts[new_tid][old_tid] += 1

    # Assign domain from the old topic with the most sentences
    new_assignments: dict[int, str] = {}
    for new_tid, old_counts in new_to_old_counts.items():
        dominant_old = old_counts.most_common(1)[0][0]
        new_assignments[new_tid] = assignments.get(dominant_old, "")

    return new_assignments


def save_outputs(
    output_dir: Path,
    model,
    df: pd.DataFrame,
    topic_summary: pd.DataFrame,
    config: dict,
):
    """Save all outputs to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Serialized model
    model_dir = output_dir / "topic_model"
    model_dir.mkdir(exist_ok=True)
    model.save(str(model_dir), serialization="safetensors", save_ctfidf=True)
    print(f"  Saved model to {model_dir}")

    # 2. Sentences with updated topics
    out_path = output_dir / "sentences_with_topics.parquet"
    df.to_parquet(out_path, index=False)
    print(f"  Saved {len(df):,} rows to {out_path}")

    # 3. Topic summary
    summary_path = output_dir / "topic_summary.csv"
    topic_summary.to_csv(summary_path, index=False)
    print(f"  Saved topic summary to {summary_path}")

    # 4. Drug-class cross-tabs
    drug_counts, drug_proportions = build_drug_class_crosstabs(df)
    counts_path = output_dir / "drug_class_topic_counts.csv"
    drug_counts.to_csv(counts_path)
    print(f"  Saved drug-class counts to {counts_path}")

    props_path = output_dir / "drug_class_topic_proportions.csv"
    drug_proportions.to_csv(props_path)
    print(f"  Saved drug-class proportions to {props_path}")

    # 5. Reduction config (metadata + LLM history)
    config_path = output_dir / "reduction_config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2, default=str)
    print(f"  Saved reduction config to {config_path}")


# ---------------------------------------------------------------------------
# Console output helpers
# ---------------------------------------------------------------------------

def _log_merge_groups(merge_groups: list[list[int]], model):
    """Print merge groups with top words for each topic."""
    for i, group in enumerate(merge_groups, 1):
        labels = []
        for tid in group:
            ws = model.get_topic(tid)
            top2 = ", ".join(w for w, _ in ws[:2]) if ws else "?"
            labels.append(f"{tid}({top2})")
        print(f"    Merge {i}: {' + '.join(labels)}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Domain-guided LLM topic reduction for BERTopic models",
    )
    parser.add_argument(
        "--input", type=str, required=True,
        help="Path to a topic_analysis.py run directory "
             "(must contain topic_model/ and sentences_with_topics.parquet)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output directory (default: <input>/llm_reduced/)",
    )
    parser.add_argument(
        "--model", type=str, default="gpt-4.1-mini",
        help="OpenAI model for LLM calls (default: gpt-4.1-mini)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)",
    )

    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output) if args.output else input_dir / "llm_reduced"

    # Validate input directory
    model_path = input_dir / "topic_model"
    sentences_path = input_dir / "sentences_with_topics.parquet"
    if not model_path.exists():
        print(f"Error: topic_model/ not found in {input_dir}", file=sys.stderr)
        sys.exit(1)
    if not sentences_path.exists():
        print(
            f"Error: sentences_with_topics.parquet not found in {input_dir}",
            file=sys.stderr,
        )
        sys.exit(1)
    if not DOMAIN_DEFS_PATH.exists():
        print(
            f"Error: domain definitions not found at {DOMAIN_DEFS_PATH}",
            file=sys.stderr,
        )
        sys.exit(1)

    print("=" * 60)
    print("LLM TOPIC REDUCTION (domain-guided)")
    print("=" * 60)
    print(f"  Input:       {input_dir}")
    print(f"  Output:      {output_dir}")
    print(f"  Model:       {args.model}")
    print()

    t_start = time.time()

    # Load the predefined domain definitions
    domain_defs = load_domain_definitions()
    print(f"Loaded {len(domain_defs)} interoceptive domain definitions")

    # Load BERTopic model
    from bertopic import BERTopic

    print(f"Loading BERTopic model from {model_path} ...")
    bt_model = BERTopic.load(str(model_path))
    topic_info = bt_model.get_topic_info()
    n_topics = len(topic_info[topic_info["Topic"] != -1])
    print(f"  Loaded: {n_topics} topics")

    # Load sentences
    print(f"Loading sentences from {sentences_path} ...")
    df = pd.read_parquet(sentences_path)
    sentences = df["sentence"].tolist()
    print(f"  Loaded: {len(df):,} sentences")

    # drug_class always comes from the report-level table (Excluded kept here;
    # the cross-tabs and every class analysis drop it).
    df = apply_report_classes(df, drop_excluded=False)

    print(f"\n  Topics:      {n_topics}")

    # ------------------------------------------------------------------
    # Step 1: Domain Assignment
    # ------------------------------------------------------------------
    from openai import OpenAI

    client = OpenAI()

    print("\n--- Step 1: Domain Assignment ---")
    assignments = assign_domains(client, bt_model, domain_defs, args.model)

    # Print domain counts
    domain_counts: dict[str, int] = {}
    for domain in VALID_DOMAINS:
        count = sum(1 for d in assignments.values() if d == domain)
        if count > 0:
            domain_counts[domain] = count

    for domain in VALID_DOMAINS:
        count = domain_counts.get(domain, 0)
        if count == 0:
            continue
        suffix = "  (no merging)" if domain == "non_interoceptive" else ""
        print(f"  {domain:24s} {count:3d} topics{suffix}")

    # ------------------------------------------------------------------
    # Step 2: Within-Domain Merge
    # ------------------------------------------------------------------
    print("\n--- Step 2: Within-Domain Merges ---")
    merge_groups = merge_within_domains(
        client, bt_model, assignments, domain_defs, args.model,
    )

    # Validate
    merge_groups = validate_merge_groups(merge_groups, bt_model)

    if merge_groups:
        # Log merge groups by domain
        print(f"\n  Total merge groups: {len(merge_groups)}")
        _log_merge_groups(merge_groups, bt_model)

        # Count merges per domain
        domain_merge_detail = {}
        for group in merge_groups:
            # All IDs in a group share the same domain (by construction)
            domain = assignments.get(group[0], "unknown")
            domain_merge_detail.setdefault(domain, []).append(group)

        # Capture pre-merge topic IDs for domain mapping
        old_topics = list(bt_model.topics_)

        # Execute all merges in a single call
        print("\n  Executing merges ...")
        bt_model.merge_topics(sentences, merge_groups)
    else:
        print("\n  No merges needed.")
        domain_merge_detail = {}
        old_topics = list(bt_model.topics_)

    # Update topic assignments in the dataframe
    df["topic"] = bt_model.topics_

    # Build post-merge domain map using old/new topic pairs
    new_topics = list(bt_model.topics_)
    post_merge_assignments = _build_domain_map(assignments, old_topics, new_topics)

    # Add intero_domain column to dataframe
    df["intero_domain"] = df["topic"].map(post_merge_assignments).fillna("")
    # topic -1 (outliers) gets empty string
    df.loc[df["topic"] == -1, "intero_domain"] = ""

    # Final topic count
    topic_info_after = bt_model.get_topic_info()
    n_after = len(topic_info_after[topic_info_after["Topic"] != -1])
    n_non_intero = domain_counts.get("non_interoceptive", 0)

    print(f"\n  Summary: {n_topics} -> {n_after} topics"
          f" ({n_non_intero} non-interoceptive preserved as-is)")

    # Build summary with domain column
    print("\nBuilding topic summary ...")
    topic_summary = build_topic_summary(bt_model, post_merge_assignments)

    # Assemble config
    elapsed = time.time() - t_start
    config = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "method": "domain-guided",
        "args": {
            "model": args.model,
            "seed": args.seed,
        },
        "n_sentences": len(df),
        "topics_before": n_topics,
        "topics_after": n_after,
        "domain_assignments": {str(k): v for k, v in sorted(assignments.items())},
        "domain_counts": domain_counts,
        "domain_merge_groups": {
            domain: groups
            for domain, groups in domain_merge_detail.items()
        },
        "total_merge_groups": len(merge_groups),
        "elapsed_seconds": round(elapsed, 1),
    }

    # Save
    print(f"\nSaving outputs to {output_dir} ...")
    save_outputs(output_dir, bt_model, df, topic_summary, config)

    # Final summary
    print()
    print("=" * 60)
    print(
        f"Domain-guided reduction complete: {n_topics} -> "
        f"{n_after} topics"
    )
    print("=" * 60)
    print(f"  Elapsed:     {elapsed:.0f}s")
    print(f"  Saved to:    {output_dir}")


if __name__ == "__main__":
    main()
