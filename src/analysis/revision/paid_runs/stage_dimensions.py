"""Stage the experiential ratings run: report-level dimension ratings (gpt-4.1-mini, Batch API format).

Two designs, both staged:
  single  : one request per report and text version, all seven dimensions in one JSON.
  perdim  : seven requests per report and text version, one dimension each; the
            shared prefix (system + report text) comes first so prompt caching can apply.
Two text versions per report: UNMASKED (all analysis-ready sentences in order) and
MASKED (sentences with interoceptive_prob >= 0.75 replaced by "[...]").
Plus a PILOT (2,000 reports stratified by drug class x difficulty tag, seed 42),
masked only, both designs.

Writes ONLY to data/processed/paid_run_staging/dimensions/ (gitignored), including
the text-free review note (review_note.md). No network: sockets are blocked and
the OpenAI client is never imported.

Run from the repo root:
    .venv/Scripts/python.exe -m src.analysis.revision.paid_runs.stage_dimensions [--truncation head|headtail]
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
    DIMENSIONS_EXAMPLE_OUTPUT,
    DIMENSIONS_MAX_TOKENS,
    DIMENSIONS_SCHEMA,
    DIMENSIONS_SYSTEM_PROMPT,
    DIMENSIONS_SYSTEM_PROMPT_UNMASKED,
    MASK_TOKEN,
    PERDIM_EXAMPLE_OUTPUT,
    PERDIM_MAX_TOKENS,
    PERDIM_QUESTIONS,
    PERDIM_SYSTEM_PROMPT,
    PERDIM_SYSTEM_PROMPT_UNMASKED,
    TRUNCATION_MARKER_HEAD,
    TRUNCATION_MARKER_HEADTAIL,
)
from src.core.style import DIFFICULTY_CATS  # noqa: E402

RUN = "dimensions"
OUT_DIR = C.STAGING_ROOT / RUN
NOTE = OUT_DIR / "review_note.md"
MAX_TOK = 6000
HALF = 3000
N_PILOT = 2000
PILOT_FLOOR = 10
N_SAMPLE = 10
SEED = 42
VERSIONS = {"U": "unmasked", "M": "masked"}
# System prompt per text version; masked and unmasked differ only in the removed-sentences clause.
SYS_SINGLE = {"U": DIMENSIONS_SYSTEM_PROMPT_UNMASKED, "M": DIMENSIONS_SYSTEM_PROMPT}
SYS_PERDIM = {"U": PERDIM_SYSTEM_PROMPT_UNMASKED, "M": PERDIM_SYSTEM_PROMPT}
DIMS = list(PERDIM_QUESTIONS)
CACHE_MIN = 1024     # OpenAI prompt caching: prompts >= 1024 tokens,
CACHE_STEP = 128     # cached in 128-token increments (verify against current docs)
VALIDITY_TAGS = {"Mystical Experiences": "ego_dissolution_pleasant",
                 "Bad Trips": "anxiety",
                 "Entities / Beings": "perceptual_alteration"}


def cid_single(v: str, exp_id: str) -> str:
    return f"dim1-{v}-{exp_id}"


def cid_perdim(v: str, dim: str, exp_id: str) -> str:
    return f"dimP-{v}-{dim}-{exp_id}"


def difficulty_tag(cats) -> str:
    c = set() if cats is None else set(cats)
    if c & set(DIFFICULTY_CATS["Difficult"]):
        return "Difficult"
    if c & set(DIFFICULTY_CATS["Positive"]):
        return "Positive"
    return "Untagged"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truncation", choices=["head", "headtail"], default="head",
                    help="head: first 6,000 tokens (default); headtail: first 3,000 + last 3,000")
    args = ap.parse_args()

    C.block_network()
    import numpy as np
    import pandas as pd

    # ── population ─────────────────────────────────────────────────────────
    print("Loading population ...")
    t = pd.read_parquet(C.TOPICS_PATH, columns=["exp_id", "topic", "drug_class", "categories"])
    t = t[t["topic"] != -1]
    meta = t.drop_duplicates("exp_id").set_index("exp_id")[["drug_class", "categories"]]
    meta["difficulty"] = meta["categories"].map(difficulty_tag)
    for tag in VALIDITY_TAGS:
        meta[f"tag_{tag}"] = meta["categories"].map(lambda c, tag=tag: c is not None and tag in set(c))
    meta = meta.drop(columns="categories").sort_index()
    print(f"  reports with >=1 topic assignment: {len(meta):,}")

    print("Loading sentences ...")
    s = pd.read_parquet(C.CLASSIFIED, columns=["exp_id", "sentence_id", "sentence", "interoceptive_prob",
                                               "exclude_nondrug", "exclude_few_sentences"])
    s = s[s["exp_id"].isin(set(meta.index))]
    assert not (s["exclude_nondrug"] | s["exclude_few_sentences"]).any(), "excluded sentence in population"
    s = s.sort_values(["exp_id", "sentence_id"])
    s["is_masked"] = s["interoceptive_prob"] >= C.THRESHOLD
    s["masked_text"] = np.where(s["is_masked"], MASK_TOKEN, s["sentence"])
    g = s.groupby("exp_id", sort=True)
    texts = pd.DataFrame({
        "U": g["sentence"].agg(" ".join),
        "M": g["masked_text"].agg(" ".join),
        "n_sent": g.size(),
        "n_masked": g["is_masked"].sum(),
    }).loc[meta.index]
    del s

    # ── tokenise and truncate ──────────────────────────────────────────────
    enc = C.get_encoder()
    trunc_stats: dict = {}
    user_text: dict[str, list[str]] = {}
    for v, vname in VERSIONS.items():
        toks = enc.encode_ordinary_batch(texts[v].tolist(), num_threads=8)
        n = np.array([len(x) for x in toks])
        texts[f"tok_{v}"] = n
        over = n > MAX_TOK
        excess = n[over] - MAX_TOK
        trunc_stats[vname] = {
            "tokens_total_untruncated": int(n.sum()),
            "tokens_per_report": {"mean": float(n.mean()), "median": float(np.median(n)),
                                  "p90": float(np.percentile(n, 90)), "p99": float(np.percentile(n, 99)),
                                  "max": int(n.max())},
            "n_truncated": int(over.sum()),
            "pct_truncated": float(100 * over.mean()),
            "tokens_dropped_total": int(excess.sum()),
            "pct_of_all_tokens_dropped": float(100 * excess.sum() / n.sum()),
            "tokens_dropped_per_truncated_report": (
                {"mean": float(excess.mean()), "median": float(np.median(excess)),
                 "max": int(excess.max())} if over.any() else None),
            "truncated_report_pct_text_kept": (
                {"mean": float(100 * (MAX_TOK / n[over]).mean()),
                 "min": float(100 * (MAX_TOK / n[over]).min())} if over.any() else None),
            # head+tail truncates exactly the same reports (same 6,000-token budget);
            # only which tokens are dropped differs (the middle rather than the end).
            "headtail_n_truncated": int(over.sum()),
            "truncated_by_class": meta.loc[over, "drug_class"].value_counts().to_dict(),
        }
        out = []
        for x, tk in zip(texts[v].tolist(), toks):
            if len(tk) <= MAX_TOK:
                out.append(x)
            elif args.truncation == "head":
                out.append(enc.decode(tk[:MAX_TOK]) + TRUNCATION_MARKER_HEAD)
            else:
                out.append(enc.decode(tk[:HALF]) + TRUNCATION_MARKER_HEADTAIL + enc.decode(tk[-HALF:]))
        user_text[v] = out
        texts[f"utok_{v}"] = [len(x) for x in enc.encode_ordinary_batch(out, num_threads=8)]
    masked_share = texts["n_masked"] / texts["n_sent"]

    # ── fixed token counts ─────────────────────────────────────────────────
    n_sys1 = {v: len(enc.encode_ordinary(SYS_SINGLE[v])) for v in VERSIONS}
    n_sysP = {v: len(enc.encode_ordinary(SYS_PERDIM[v])) for v in VERSIONS}
    n_q = {d: len(enc.encode_ordinary(q)) for d, q in PERDIM_QUESTIONS.items()}
    out1 = len(enc.encode_ordinary(DIMENSIONS_EXAMPLE_OUTPUT))
    outP = len(enc.encode_ordinary(PERDIM_EXAMPLE_OUTPUT))

    # ── pilot sample: drug class x difficulty, proportional with a floor ───
    rng = np.random.default_rng(SEED)
    strata = meta.groupby(["drug_class", "difficulty"]).groups
    sizes = {k: len(v) for k, v in strata.items()}
    tot = sum(sizes.values())
    alloc = {k: min(sizes[k], max(PILOT_FLOOR, int(round(N_PILOT * n / tot)))) for k, n in sizes.items()}
    while sum(alloc.values()) > N_PILOT:
        k = max(alloc, key=lambda k: alloc[k])
        alloc[k] -= 1
    while sum(alloc.values()) < N_PILOT:
        k = max((k for k in alloc if alloc[k] < sizes[k]), key=lambda k: sizes[k] - alloc[k])
        alloc[k] += 1
    pilot = sorted(x for k, idx in strata.items()
                   for x in rng.choice(np.array(idx), size=alloc[k], replace=False))
    pilot_set = set(pilot)
    meta["in_pilot"] = meta.index.isin(pilot_set)

    # ── request generators ─────────────────────────────────────────────────
    ids = meta.index.tolist()
    pos = {e: i for i, e in enumerate(ids)}

    def gen_single(v, subset):
        for e in subset:
            yield C.build_request(cid_single(v, e), SYS_SINGLE[v],
                                  user_text[v][pos[e]], DIMENSIONS_MAX_TOKENS)

    def gen_perdim(v, subset):
        for e in subset:
            body = user_text[v][pos[e]]
            for d in DIMS:
                yield C.build_request_messages(cid_perdim(v, d, e), [
                    {"role": "system", "content": SYS_PERDIM[v]},
                    {"role": "user", "content": body},
                    {"role": "user", "content": PERDIM_QUESTIONS[d]},
                ], PERDIM_MAX_TOKENS)

    def tokens_single(v, subset):
        u = texts.loc[subset, f"utok_{v}"].to_numpy()
        n_req = len(u)
        n_in = int(sum(C.messages_tokens([n_sys1[v], x]) for x in u))
        return {"n_requests": n_req, "input_tokens": n_in,
                "output_tokens_expected": n_req * out1,
                "output_tokens_ceiling": n_req * DIMENSIONS_MAX_TOKENS}

    def tokens_perdim(v, subset):
        u = texts.loc[subset, f"utok_{v}"].to_numpy()
        prefix = n_sysP[v] + u + 2 * C.TOKENS_PER_MESSAGE          # system + report text
        tail = sum(n_q[d] + C.TOKENS_PER_MESSAGE for d in DIMS) + len(DIMS) * C.TOKENS_REPLY_PRIMING
        eligible = np.where(prefix >= CACHE_MIN, (prefix // CACHE_STEP) * CACHE_STEP, 0)
        n_req = len(u) * len(DIMS)
        return {"n_requests": n_req,
                "input_tokens": int(len(DIMS) * prefix.sum() + len(u) * tail),
                "prefix_tokens_total": int(len(DIMS) * prefix.sum()),
                "varying_tail_tokens_total": int(len(u) * tail),
                "n_reports_prefix_ge_1024": int((prefix >= CACHE_MIN).sum()),
                # best case: request 1 of 7 writes the cache, requests 2-7 hit it
                "cached_tokens_best_case": int((len(DIMS) - 1) * eligible.sum()),
                "output_tokens_expected": n_req * outP,
                "output_tokens_ceiling": n_req * PERDIM_MAX_TOKENS}

    def add_costs(d):
        d["illustrative_costs_usd"] = C.illustrative_costs(
            d["input_tokens"], d["output_tokens_expected"], d["output_tokens_ceiling"])
        if "cached_tokens_best_case" in d:
            ca = d["cached_tokens_best_case"]
            lst = ((d["input_tokens"] - ca) / 1e6 * C.ILLUSTRATIVE_PRICE_IN
                   + ca / 1e6 * C.ILLUSTRATIVE_PRICE_IN * 0.5
                   + d["output_tokens_expected"] / 1e6 * C.ILLUSTRATIVE_PRICE_OUT)
            d["illustrative_costs_usd"]["cached_half_price_assumption_list"] = lst
            d["illustrative_costs_usd"]["cached_half_price_assumption_batch"] = lst * C.BATCH_DISCOUNT
        return d

    # ── write files ────────────────────────────────────────────────────────
    files: dict = {}
    plan = [
        ("full_single", "single", ids), ("full_perdim", "perdim", ids),
        ("pilot_single", "single", pilot), ("pilot_perdim", "perdim", pilot),
    ]
    for name, design, subset in plan:
        versions = ["M"] if name.startswith("pilot") else ["U", "M"]
        for v in versions:
            key = f"{name}_{VERSIONS[v]}"
            gen = gen_single if design == "single" else gen_perdim
            shards = C.write_jsonl_sharded(OUT_DIR / key, gen(v, subset))
            tk = (tokens_single if design == "single" else tokens_perdim)(v, subset)
            assert sum(sh["n"] for sh in shards) == tk["n_requests"]
            files[key] = add_costs({**tk, "design": design, "version": VERSIONS[v],
                                    "n_reports": len(subset), "shards": shards})
            print(f"  {key}: {tk['n_requests']:,} requests, {tk['input_tokens']:,} input tokens, "
                  f"{len(shards)} shard(s)")

    # combined option totals
    def combine(keys):
        out = {k: sum(files[x][k] for x in keys) for k in
               ["n_requests", "input_tokens", "output_tokens_expected", "output_tokens_ceiling"]}
        if all("cached_tokens_best_case" in files[x] for x in keys):
            for k in ["prefix_tokens_total", "varying_tail_tokens_total", "cached_tokens_best_case"]:
                out[k] = sum(files[x][k] for x in keys)
        return add_costs(out)

    options = {
        "A_single_call_full": combine(["full_single_unmasked", "full_single_masked"]),
        "B_per_dimension_full": combine(["full_perdim_unmasked", "full_perdim_masked"]),
        "C_pilot_both_designs_masked": combine(["pilot_single_masked", "pilot_perdim_masked"]),
    }
    for k, d in options.items():
        C.print_costs(k, d["n_requests"], d["input_tokens"], d["output_tokens_expected"],
                      d["output_tokens_ceiling"])

    # manifest (no text)
    man = meta.copy()
    for v in VERSIONS:
        man[f"tokens_{VERSIONS[v]}_untruncated"] = texts[f"tok_{v}"]
        man[f"tokens_{VERSIONS[v]}_sent"] = texts[f"utok_{v}"]
    man["n_sentences"] = texts["n_sent"]
    man["n_masked"] = texts["n_masked"]
    man.reset_index().to_parquet(OUT_DIR / "manifest.parquet", index=False)

    # ── review sample: 10 reports across class x difficulty ────────────────
    keys = sorted(strata)
    order = rng.permutation(len(keys))
    picked, used_cls, used_dif = [], set(), {}
    for i in order:  # first pass: new class each time, balance difficulty
        cls, dif = keys[i]
        if cls in used_cls or used_dif.get(dif, 0) >= 4 or len(picked) >= N_SAMPLE:
            continue
        cand = [e for e in strata[keys[i]] if texts.loc[e, "n_masked"] > 0]
        if cand:
            picked.append(rng.choice(cand))
            used_cls.add(cls)
            used_dif[dif] = used_dif.get(dif, 0) + 1
    for i in order:
        if len(picked) >= N_SAMPLE:
            break
        cand = [e for e in strata[keys[i]] if texts.loc[e, "n_masked"] > 0 and e not in picked]
        if cand:
            picked.append(rng.choice(cand))
    lines = ["# Experiential ratings run review sample (10 reports, masked then unmasked) - CONTAINS RAW EROWID TEXT, "
             "do not copy out", "",
             f"Truncation strategy in these files: {args.truncation}. Prompts: "
             "src/analysis/revision/paid_runs/prompts.py.", ""]
    for k, e in enumerate(picked, 1):
        r = meta.loc[e]
        tags = [t for t in VALIDITY_TAGS if r[f"tag_{t}"]]
        lines += [f"## {k}. exp_id {e} | class {r['drug_class']} | difficulty {r['difficulty']} | "
                  f"validity tags: {', '.join(tags) or 'none'} | {texts.loc[e, 'n_masked']} of "
                  f"{texts.loc[e, 'n_sent']} sentences masked | tokens sent masked "
                  f"{texts.loc[e, 'utok_M']}, unmasked {texts.loc[e, 'utok_U']}", "",
                  "### MASKED", "", "```", user_text["M"][pos[e]], "```", "",
                  "### UNMASKED", "", "```", user_text["U"][pos[e]], "```", ""]
    (OUT_DIR / "review_sample.md").write_text("\n".join(lines), encoding="utf-8")

    stats = {
        "run": RUN, "model": C.MODEL, "encoding": C.ENCODING, "truncation": args.truncation,
        "n_reports": len(meta), "max_tokens_per_text": MAX_TOK,
        "system_prompt_tokens_single": {VERSIONS[v]: n for v, n in n_sys1.items()},
        "system_prompt_tokens_perdim": {VERSIONS[v]: n for v, n in n_sysP.items()},
        "question_tokens_perdim": n_q,
        "output_tokens_per_response_expected": {"single": out1, "perdim": outP},
        "max_tokens": {"single": DIMENSIONS_MAX_TOKENS, "perdim": PERDIM_MAX_TOKENS},
        "masked_sentence_share": {"mean": float(masked_share.mean()),
                                  "median": float(masked_share.median()),
                                  "n_reports_no_masked": int((texts["n_masked"] == 0).sum())},
        "truncation_stats": trunc_stats,
        "population_by_class": meta["drug_class"].value_counts().to_dict(),
        "population_by_difficulty": meta["difficulty"].value_counts().to_dict(),
        "validity_tag_counts": {t: int(meta[f"tag_{t}"].sum()) for t in VALIDITY_TAGS},
        "pilot": {"n": len(pilot), "seed": SEED, "floor_per_stratum": PILOT_FLOOR,
                  "n_strata": len(alloc),
                  "by_class": meta.loc[meta.in_pilot, "drug_class"].value_counts().to_dict(),
                  "by_difficulty": meta.loc[meta.in_pilot, "difficulty"].value_counts().to_dict(),
                  "validity_tag_counts": {t: int(meta.loc[meta.in_pilot, f"tag_{t}"].sum())
                                          for t in VALIDITY_TAGS}},
        "review_sample": {"by_class": meta.loc[picked, "drug_class"].value_counts().to_dict(),
                          "by_difficulty": meta.loc[picked, "difficulty"].value_counts().to_dict()},
        "files": files,
        "options": options,
    }
    (OUT_DIR / "stats.json").write_text(json.dumps(stats, indent=2, default=int))
    write_note(stats)
    C.assert_no_client_imported()
    print(f"  wrote staging files in {OUT_DIR} and note {NOTE}")


def _d(d: dict) -> str:
    return ", ".join(f"{k} {v:,}" for k, v in sorted(d.items(), key=lambda kv: -kv[1]))


def _fmt_files(files: dict) -> str:
    rows = ["| File set | Design | Version | Reports | Requests | Shards | Input tokens | "
            "Output tokens (expected / ceiling) |", "|---|---|---|---|---|---|---|---|"]
    for k, d in files.items():
        rows.append(f"| `{k}_partNN.jsonl` | {d['design']} | {d['version']} | {d['n_reports']:,} | "
                    f"{d['n_requests']:,} | {len(d['shards'])} | {d['input_tokens']:,} | "
                    f"{d['output_tokens_expected']:,} / {d['output_tokens_ceiling']:,} |")
    return "\n".join(rows)


def write_note(st: dict) -> None:
    ts = st["truncation_stats"]
    o = st["options"]

    def trow(vname):
        d = ts[vname]
        dp = d["tokens_dropped_per_truncated_report"] or {}
        kept = d["truncated_report_pct_text_kept"] or {}
        return (f"| {vname} | {d['tokens_per_report']['mean']:.0f} / {d['tokens_per_report']['median']:.0f} / "
                f"{d['tokens_per_report']['p99']:.0f} / {d['tokens_per_report']['max']:,} | "
                f"{d['n_truncated']:,} ({d['pct_truncated']:.2f}%) | {d['headtail_n_truncated']:,} | "
                f"{d['tokens_dropped_total']:,} ({d['pct_of_all_tokens_dropped']:.2f}% of all tokens) | "
                f"{dp.get('mean', 0):.0f} / {dp.get('median', 0):.0f} / {dp.get('max', 0):,} | "
                f"{kept.get('mean', 0):.0f}% / {kept.get('min', 0):.0f}% |")

    def crow(name, d, with_cache=False):
        c = d["illustrative_costs_usd"]
        s = (f"| {name} | {d['n_requests']:,} | {d['input_tokens']:,} | {d['output_tokens_expected']:,} | "
             f"{c['expected_list']:.2f} | {c['expected_batch']:.2f} |")
        if with_cache and "cached_half_price_assumption_list" in c:
            s += f" {c['cached_half_price_assumption_list']:.2f} | {c['cached_half_price_assumption_batch']:.2f} |"
        else:
            s += " n/a | n/a |"
        return s

    def cache_row(name, d):
        return (f"| {name} | {d['prefix_tokens_total']:,} | {d['varying_tail_tokens_total']:,} | "
                f"{100 * d['prefix_tokens_total'] / d['input_tokens']:.1f}% | {d['cached_tokens_best_case']:,} |")

    fp = st["files"]
    pil = st["pilot"]
    schema_rows = "\n".join(f"| `{k}` | integer {v[0]} to {v[-1]} |" for k, v in DIMENSIONS_SCHEMA.items())
    perdim_q = "\n".join(f"- `{d}`: `{q}`" for d, q in PERDIM_QUESTIONS.items())
    trc_cls = ", ".join(f"{k} {v}" for k, v in sorted(ts["unmasked"]["truncated_by_class"].items(),
                                                      key=lambda kv: -kv[1]))
    NOTE.write_text(f"""# Experiential ratings run: report-level dimension ratings (staged, not run)

Text-free review note, generated by `src/analysis/revision/paid_runs/stage_dimensions.py` (truncation strategy used in the staged files: `{st['truncation']}`).
Nothing has been sent to the API. Raw text lives only in `data/processed/paid_run_staging/dimensions/` (gitignored).

## Decision for the PI: three options

| Option | Requests | Input tokens | Output tokens (expected) | List USD | Batch USD | With cached-prefix assumption (unsupported for Batch), list USD | ... Batch USD |
|---|---|---|---|---|---|---|---|
{crow("1. Single-call, full run (masked + unmasked)", o["A_single_call_full"])}
{crow("2. Per-dimension, full run (masked + unmasked)", o["B_per_dimension_full"], True)}
{crow("3. Pilot first: both designs, masked only, 2,000 reports", o["C_pilot_both_designs_masked"])}

Pilot components: single-call {fp['pilot_single_masked']['n_requests']:,} requests ({fp['pilot_single_masked']['input_tokens']:,} input tokens); per-dimension {fp['pilot_perdim_masked']['n_requests']:,} requests ({fp['pilot_perdim_masked']['input_tokens']:,} input tokens; with the cached-prefix assumption {fp['pilot_perdim_masked']['illustrative_costs_usd']['cached_half_price_assumption_list']:.2f} USD list, {fp['pilot_perdim_masked']['illustrative_costs_usd']['cached_half_price_assumption_batch']:.2f} USD Batch). If the pilot is chosen, the full run of the winning design follows at the cost of option 1 or 2 (the pilot's masked requests for that design can be reused, saving about 2,000 / {st['n_reports']:,} of its masked half).

**Pilot purpose.** Rate the same 2,000 masked reports both ways. Measure per-dimension agreement between the designs (quadratic-weighted Cohen's kappa and Spearman correlation per dimension) and run the known-groups check below on each design. Pick the design that passes the known-groups check more clearly; if they agree closely (kappa high on all seven dimensions), the cheaper single-call design runs on the full population. Then run the chosen design on all {st['n_reports']:,} reports, masked and unmasked.

## Cost formula

`cost_USD = input_tokens / 1e6 * P_in + output_tokens / 1e6 * P_out`; Batch API = half. `P_in`, `P_out` are the per-million-token prices for {st['model']} (verified values below). With prompt caching: `(input_tokens - cached_tokens) / 1e6 * P_in + cached_tokens / 1e6 * P_cached + output_tokens / 1e6 * P_out`.

USD figures in this note use P_in = 0.40 and P_out = 1.60 USD per million tokens, with Batch = half. Prices verified 2026-10-09 on https://developers.openai.com/api/docs/pricing: gpt-4.1-mini 0.40 USD/M input, 0.10 USD/M cached input, 1.60 USD/M output; Batch table 0.20 input, 0.80 output. The Batch table lists NO cached-input price, so the "cached-prefix assumption" columns are not supported by the price page and the per-dimension design should be budgeted at the uncached Batch figure. Those columns are kept only as an illustration: they ASSUME P_cached = 0.5 x P_in, that caching applies to the per-dimension requests as staged, and that the discount stacks with the Batch API discount. Output costs use the expected output length; the `max_tokens` ceiling is in the per-file table.

## Population

- Reports with at least one topic assignment (distinct `exp_id` with `topic != -1` in `sentences_with_topics.parquet`): **{st['n_reports']:,}**.
- Text: all sentences of each report from `data/processed/classified_sentences.parquet` in `sentence_id` order, joined with single spaces (all are analysis-ready: no sentence in the population carries an exclusion flag). MASKED replaces every sentence with `interoceptive_prob >= 0.75` by `[...]` (one token per removed sentence). Mean masked share of sentences per report {100 * st['masked_sentence_share']['mean']:.1f}% (median {100 * st['masked_sentence_share']['median']:.1f}%); {st['masked_sentence_share']['n_reports_no_masked']:,} reports have nothing masked.
- By class: {", ".join(f"{k} {v:,}" for k, v in st['population_by_class'].items())}.
- By difficulty tag: {", ".join(f"{k} {v:,}" for k, v in st['population_by_difficulty'].items())}.
- Validity-tag reports: {", ".join(f"{k} {v:,}" for k, v in st['validity_tag_counts'].items())}.

## Truncation (o200k_base, limit {st['max_tokens_per_text']:,} tokens per report text)

| Version | Tokens per report mean / median / p99 / max | Reports truncated (head 6,000) | Reports truncated (head 3,000 + tail 3,000) | Tokens dropped | Dropped per truncated report mean / median / max | Text kept in truncated reports mean / min |
|---|---|---|---|---|---|---|
{trow("unmasked")}
{trow("masked")}

The head-plus-tail alternative has the same 6,000-token budget, so it truncates exactly the same reports and drops the same number of tokens; what changes is that it keeps the end of the report (comedown, after-effects, retrospective evaluation, which bear on valence) and drops the middle instead. Truncated unmasked reports by class: {trc_cls}. Truncated texts end with `[report truncated]` (head) or carry `[middle of report omitted]` at the cut (head+tail). Restage with `--truncation headtail` to switch.

## Files and tokens per file set

Model `{st['model']}`, temperature 0, `response_format` JSON object, Batch API line format as in `src/pipeline/label_sample.py`. Files are sharded at 50,000 requests or 190 MB per file (Batch API input limits; verify current limits and the account's enqueued-token limit before sending). `max_tokens`: single-call {st['max_tokens']['single']}, per-dimension {st['max_tokens']['perdim']}. Expected output per response: {st['output_tokens_per_response_expected']['single']} tokens (single-call), {st['output_tokens_per_response_expected']['perdim']} (per-dimension).

{_fmt_files(fp)}

Also in the staging folder: `manifest.parquet` (exp_id, drug_class, difficulty, validity-tag flags, in_pilot, token counts, sentence and masked counts; no text), `review_sample.md` (10 reports, masked then unmasked; text-bearing), `stats.json`.

`custom_id` formats: single-call `dim1-<U|M>-<exp_id>`; per-dimension `dimP-<U|M>-<dimension>-<exp_id>`.

Review sample: by class {_d(st['review_sample']['by_class'])}; by difficulty {_d(st['review_sample']['by_difficulty'])}.

## Per-dimension variant: cacheable prefix vs varying tail

Messages are ordered system (short generic instruction), user (report text), user (one dimension question), so the system + report prefix is identical across a report's seven requests. OpenAI caches prompts of at least 1,024 tokens in 128-token increments (verify); the best case assumes the first of the seven requests writes the cache and the other six hit it. Batch requests are not guaranteed to be processed close together, so the realised cache rate in a batch may be much lower than this best case.

| File set | Prefix tokens (system + report) | Varying tail tokens (question) | Prefix share of input | Cached tokens, best case |
|---|---|---|---|---|
{cache_row("Full run, both versions", o["B_per_dimension_full"])}
{cache_row("Pilot, masked", fp["pilot_perdim_masked"])}

Reports whose prefix reaches 1,024 tokens (cache-eligible), masked full run: {fp['full_perdim_masked']['n_reports_prefix_ge_1024']:,} of {st['n_reports']:,}.

## Pilot sample

{pil['n']:,} reports, stratified by drug class x difficulty tag ({pil['n_strata']} strata; proportional allocation with a floor of {pil['floor_per_stratum']} per stratum where available), seed {pil['seed']}. By class: {_d(pil['by_class'])}. By difficulty: {_d(pil['by_difficulty'])}. Validity-tag reports in the pilot: {_d(pil['validity_tag_counts'])}.

## Prompts (verbatim)

Masked and unmasked requests use different system prompts that differ only in the removed-sentences clause (the unmasked text has nothing removed), so the masked-vs-unmasked contrast isolates the text, not the instruction.

Single-call system prompt, masked (user message = the masked report text):

```
{DIMENSIONS_SYSTEM_PROMPT}
```

Single-call system prompt, unmasked (user message = the unmasked report text):

```
{DIMENSIONS_SYSTEM_PROMPT_UNMASKED}
```

Per-dimension system prompt, masked:

```
{PERDIM_SYSTEM_PROMPT}
```

Per-dimension system prompt, unmasked:

```
{PERDIM_SYSTEM_PROMPT_UNMASKED}
```

Per-dimension final user message, one per request:

{perdim_q}

## Output schema

Single-call: one JSON object with exactly these seven keys. Per-dimension: one JSON object with exactly the one requested key.

| Key | Allowed values |
|---|---|
{schema_rows}

`parse_results.py dimensions` handles both designs (the design is read from the `custom_id` prefix) and writes a long-format parquet: `custom_id, exp_id, version, design, dimension, rating, parse_status, http_status, finish_reason, prompt_tokens, completion_tokens, cached_tokens`; `parse_status` is `ok`, `api_error`, `invalid_json`, `missing_key`, `extra_key` or `bad_value` (non-integer or out of range). Single-call responses with any invalid key are marked invalid for all seven rows. A wide per-report table is a pivot of the `ok` rows.

## Planned validity check (known groups)

Using the Erowid category tags in the manifest:

- Reports tagged **Mystical Experiences** should score higher on `ego_dissolution_pleasant` than untagged reports.
- Reports tagged **Bad Trips** should score higher on `anxiety`.
- Reports tagged **Entities / Beings** should score higher on `perceptual_alteration`.

Test each with an ordinal or linear model of the rating on the tag plus drug class and log report length, on masked and unmasked ratings separately; report effect sizes (rank-biserial or standardised difference) and also check the off-target dimensions do not show the same contrast.

## Planned analyses

1. **Domain by dimension.** For each experiential dimension (masked ratings, so the ratings do not see the bodily sentences), regress the rating on the report's share of interoceptive sentences in each of the ten domains, with drug class and log report length as covariates (HC3 errors, FDR across the domain x dimension grid).
2. **Difficulty.** Difficulty tag (Difficult vs Positive) ~ cardiac share + anxiety rating + drug class + log length (logistic), to test whether cardiac interoception still marks difficult experiences once rated anxiety from the non-bodily text is held constant.
3. Masked vs unmasked comparison per dimension (agreement and mean shift) to show how much the bodily sentences carry each dimension.

## How to run (after PI review)

```bash
.venv/Scripts/python.exe -m src.analysis.revision.paid_runs.send_batch data/processed/paid_run_staging/dimensions/pilot_single_masked_part01.jsonl --dry-run
ALLOW_PAID_RUN=1 .venv/Scripts/python.exe -m src.analysis.revision.paid_runs.send_batch <files or glob> --execute
```
""", encoding="utf-8")


if __name__ == "__main__":
    main()
