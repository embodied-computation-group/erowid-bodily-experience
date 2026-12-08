"""Stage the cardiac sentence coding run (gpt-4.1-mini, Batch API format).

Builds one chat request per cardiac-domain sentence with the previous and next
sentence of the same report as context. Writes ONLY to the gitignored staging
folder (including the text-free review note, review_note.md).

No network: sockets are blocked at start and the OpenAI client is never imported.

Run from the repo root:
    .venv/Scripts/python.exe -m src.analysis.revision.paid_runs.stage_cardiac
    .venv/Scripts/python.exe -m src.analysis.revision.paid_runs.stage_cardiac --variant appraisal4

--variant appraisal4 stages the four-level appraisal sensitivity run:
same sentences, order, context, model and settings,
only the appraisal paragraph of the system prompt differs; custom_id prefix "card4-",
output in paid_run_staging/cardiac_appraisal4/. The default (three-level) output is
unchanged and remains the primary analysis.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[4]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.analysis.revision.paid_runs import _common as C  # noqa: E402
from src.analysis.revision.paid_runs.prompts import (  # noqa: E402
    CARDIAC_EXAMPLE_OUTPUT,
    CARDIAC_MAX_TOKENS,
    CARDIAC_NONE,
    CARDIAC_SCHEMA,
    CARDIAC_SCHEMA_APPRAISAL4,
    CARDIAC_SYSTEM_PROMPT,
    CARDIAC_SYSTEM_PROMPT_APPRAISAL4,
    CARDIAC_USER_TEMPLATE,
)

VARIANTS = {
    "default": {"run": "cardiac", "prefix": "card", "system": CARDIAC_SYSTEM_PROMPT,
                "schema": CARDIAC_SCHEMA,
                "note": C.STAGING_ROOT / "cardiac" / "review_note.md",
                "title": "Cardiac sentence coding run (staged, not run)",
                "sample_title": "Cardiac sentence coding run review sample"},
    "appraisal4": {"run": "cardiac_appraisal4", "prefix": "card4",
                   "system": CARDIAC_SYSTEM_PROMPT_APPRAISAL4,
                   "schema": CARDIAC_SCHEMA_APPRAISAL4,
                   "note": C.STAGING_ROOT / "cardiac_appraisal4" / "review_note.md",
                   "title": ("Cardiac sentence coding run, sensitivity variant with "
                             "four-level appraisal (staged, not run)"),
                   "sample_title": "Cardiac sentence coding run (four-level appraisal sensitivity variant) review sample"},
}


def _set_variant(name: str) -> None:
    global VARIANT, RUN, PREFIX, SYSTEM_PROMPT, SCHEMA, OUT_DIR, JSONL, MANIFEST, STATS
    global SAMPLE_MD, NOTE, TITLE, SAMPLE_TITLE
    v = VARIANTS[name]
    VARIANT, RUN, PREFIX = name, v["run"], v["prefix"]
    SYSTEM_PROMPT, SCHEMA, NOTE = v["system"], v["schema"], v["note"]
    TITLE, SAMPLE_TITLE = v["title"], v["sample_title"]
    OUT_DIR = C.STAGING_ROOT / RUN
    JSONL = OUT_DIR / "requests.jsonl"
    MANIFEST = OUT_DIR / "manifest.parquet"
    STATS = OUT_DIR / "stats.json"
    SAMPLE_MD = OUT_DIR / "review_sample.md"


_set_variant("default")
N_SAMPLE = 25
SEED = 42


def custom_id(exp_id, sentence_id) -> str:
    return f"{PREFIX}-{exp_id}-{int(sentence_id)}"


def main() -> None:
    C.block_network()
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS), default="default")
    _set_variant(ap.parse_args().variant)
    import numpy as np
    import pandas as pd

    print("Loading cardiac-domain sentences ...")
    cols = ["exp_id", "sentence_id", "drug_class", "topic", "intero_domain", "categories"]
    t = pd.read_parquet(C.TOPICS_PATH, columns=cols)
    card = t[t["intero_domain"] == "cardiac"].copy()
    assert (card["topic"] != -1).all()
    card = card.sort_values(["exp_id", "sentence_id"]).reset_index(drop=True)
    print(f"  cardiac sentences: {len(card):,} in {card['exp_id'].nunique():,} reports")

    print("Loading report sentences for context ...")
    s = pd.read_parquet(C.CLASSIFIED, columns=["exp_id", "sentence_id", "sentence"])
    s = s[s["exp_id"].isin(set(card["exp_id"]))]
    s = s.sort_values(["exp_id", "sentence_id"]).reset_index(drop=True)
    g = s.groupby("exp_id", sort=False)["sentence"]
    s["prev"] = g.shift(1)
    s["next"] = g.shift(-1)
    card = card.merge(s, on=["exp_id", "sentence_id"], how="left", validate="1:1")
    assert card["sentence"].notna().all(), "cardiac sentence missing from classified_sentences"

    enc = C.get_encoder()
    n_sys = len(enc.encode_ordinary(SYSTEM_PROMPT))
    users = [CARDIAC_USER_TEMPLATE.format(
                prev=p if isinstance(p, str) else CARDIAC_NONE,
                target=x,
                next=n if isinstance(n, str) else CARDIAC_NONE)
             for p, x, n in zip(card["prev"], card["sentence"], card["next"])]
    n_user = np.array([len(v) for v in enc.encode_ordinary_batch(users, num_threads=8)])
    card["custom_id"] = [custom_id(e, i) for e, i in zip(card["exp_id"], card["sentence_id"])]
    card["input_tokens"] = [C.chat_input_tokens(n_sys, u) for u in n_user]
    assert card["custom_id"].is_unique

    n_req = C.write_jsonl(JSONL, (C.build_request(cid, SYSTEM_PROMPT, u, CARDIAC_MAX_TOKENS)
                                  for cid, u in zip(card["custom_id"], users)))
    card[["custom_id", "exp_id", "sentence_id", "drug_class", "topic", "input_tokens"]].to_parquet(
        MANIFEST, index=False)

    n_in = int(card["input_tokens"].sum())
    out_per = len(enc.encode_ordinary(CARDIAC_EXAMPLE_OUTPUT))
    n_out_exp, n_out_max = n_req * out_per, n_req * CARDIAC_MAX_TOKENS
    costs = C.print_costs(RUN, n_req, n_in, n_out_exp, n_out_max)

    stats = {
        "run": RUN, "model": C.MODEL, "encoding": C.ENCODING,
        "n_requests": n_req, "n_reports": int(card["exp_id"].nunique()),
        "n_first_sentence_no_prev": int(card["prev"].isna().sum()),
        "n_last_sentence_no_next": int(card["next"].isna().sum()),
        "system_prompt_tokens": n_sys,
        "input_tokens_total": n_in,
        "input_tokens_per_request": {"mean": float(card["input_tokens"].mean()),
                                     "median": float(card["input_tokens"].median()),
                                     "max": int(card["input_tokens"].max())},
        "output_tokens_per_request_expected": out_per,
        "output_tokens_expected_total": n_out_exp,
        "max_tokens": CARDIAC_MAX_TOKENS,
        "output_tokens_ceiling_total": n_out_max,
        "illustrative_costs_usd": costs,
        "by_class": card["drug_class"].value_counts().to_dict(),
        "jsonl_bytes": JSONL.stat().st_size,
    }
    STATS.write_text(json.dumps(stats, indent=2))

    # Review sample: round-robin over drug classes, random within class.
    rng = np.random.default_rng(SEED)
    classes = sorted(card["drug_class"].unique())
    pools = {c: list(rng.permutation(card.index[card["drug_class"] == c])) for c in classes}
    picked: list[int] = []
    while len(picked) < N_SAMPLE and any(pools.values()):
        for c in classes:
            if pools[c] and len(picked) < N_SAMPLE:
                picked.append(pools[c].pop())
    samp = card.loc[picked]
    lines = [f"# {SAMPLE_TITLE} ({len(samp)} requests) - CONTAINS RAW EROWID TEXT, do not copy out",
             "", f"System prompt: see src/analysis/revision/paid_runs/prompts.py. "
             f"Request JSONL: {JSONL.as_posix()}", ""]
    for k, (i, r) in enumerate(samp.iterrows(), 1):
        u = users[i]
        lines += [f"## {k}. {r['custom_id']}  |  class {r['drug_class']}  |  topic {r['topic']}  |  "
                  f"{r['input_tokens']} input tokens", "", "```", u, "```", ""]
    SAMPLE_MD.write_text("\n".join(lines), encoding="utf-8")
    stats["review_sample_by_class"] = samp["drug_class"].value_counts().to_dict()
    STATS.write_text(json.dumps(stats, indent=2))

    write_note(stats)
    C.assert_no_client_imported()
    print(f"  wrote {JSONL}, {MANIFEST}, {SAMPLE_MD}, {STATS}, {NOTE}")


def write_note(st: dict) -> None:
    c = st["illustrative_costs_usd"]
    by_class = "\n".join(f"| {k} | {v:,} |" for k, v in
                         sorted(st["by_class"].items(), key=lambda kv: -kv[1]))
    samp_class = ", ".join(f"{k} {v}" for k, v in sorted(st["review_sample_by_class"].items()))
    schema = "\n".join(f"| `{k}` | {', '.join(json.dumps(x) for x in v)} |"
                       for k, v in SCHEMA.items())
    NOTE.write_text(f"""# {TITLE}

Text-free review note, generated by `src/analysis/revision/paid_runs/stage_cardiac.py`.
Nothing has been sent to the API. Raw text lives only in `data/processed/paid_run_staging/{RUN}/` (gitignored).

## Population and requests

- Sentences with `intero_domain == "cardiac"` in `results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet`: **{st['n_requests']:,} requests** from {st['n_reports']:,} reports.
- Context: previous and next sentence of the same report from `data/processed/classified_sentences.parquet` (ordered by `sentence_id`). {st['n_first_sentence_no_prev']} targets have no previous sentence and {st['n_last_sentence_no_next']} have no next sentence; these get `[none]`.
- Model `{st['model']}`, temperature 0, `max_tokens` {st['max_tokens']}, `response_format` JSON object. One request per line, `custom_id` = `{PREFIX}-<exp_id>-<sentence_id>`; same Batch API line format as `src/pipeline/label_sample.py`.
- Files (staging, gitignored): `requests.jsonl` ({st['jsonl_bytes']/1e6:.1f} MB), `manifest.parquet` (custom_id, exp_id, sentence_id, drug_class, topic, input_tokens; no text), `review_sample.md` (25 requests, text-bearing), `stats.json`.

| Drug class | Requests |
|---|---|
{by_class}

Review sample (25, round-robin over classes, seed 42): {samp_class}.

## Tokens ({st['encoding']})

- System prompt: {st['system_prompt_tokens']} tokens per request. Chat overhead counted as 3 per message + 3 reply priming.
- **Input total: {st['input_tokens_total']:,} tokens** (per request mean {st['input_tokens_per_request']['mean']:.1f}, median {st['input_tokens_per_request']['median']:.0f}, max {st['input_tokens_per_request']['max']}).
- **Output expected: {st['output_tokens_expected_total']:,} tokens** ({st['output_tokens_per_request_expected']} per response, from a representative JSON answer). Ceiling at `max_tokens`: {st['output_tokens_ceiling_total']:,}.

## Cost

`cost_USD = input_tokens / 1e6 * P_in + output_tokens / 1e6 * P_out`; Batch API = half of that. `P_in` and `P_out` are the per-million-token prices for {st['model']} that the PI fills in from the current price list.

ILLUSTRATIVE ONLY, at P_in = 0.40 and P_out = 1.60 USD per million tokens (not a verified price):

| | List (synchronous) | Batch API (x0.5) |
|---|---|---|
| Expected output | {c['expected_list']:.2f} USD | {c['expected_batch']:.2f} USD |
| Output at max_tokens ceiling | {c['ceiling_list']:.2f} USD | {c['ceiling_batch']:.2f} USD |

## System prompt (verbatim)

```
{SYSTEM_PROMPT}
```

User message format:

```
Previous: <sentence or [none]>
TARGET: <sentence>
Next: <sentence or [none]>
```

## Output schema

Each response must be one JSON object with exactly these keys:

| Key | Allowed values |
|---|---|
{schema}

`parse_results.py cardiac` writes a parquet with columns `custom_id, exp_id, sentence_id, direction, appraisal, not_cardiac, parse_status, http_status, finish_reason, prompt_tokens, completion_tokens, cached_tokens, raw_content`. `parse_status` is `ok`, `api_error`, `invalid_json`, `missing_key`, `extra_key` or `bad_value`; non-`ok` rows have null codes. `raw_content` holds only the model's JSON answer (no report text). The parsed file is written to the staging folder by default.

## How to run (after PI review)

```bash
.venv/Scripts/python.exe -m src.analysis.revision.paid_runs.send_batch data/processed/paid_run_staging/{RUN}/requests.jsonl --dry-run
ALLOW_PAID_RUN=1 .venv/Scripts/python.exe -m src.analysis.revision.paid_runs.send_batch data/processed/paid_run_staging/{RUN}/requests.jsonl --execute
```
""", encoding="utf-8")


if __name__ == "__main__":
    main()
