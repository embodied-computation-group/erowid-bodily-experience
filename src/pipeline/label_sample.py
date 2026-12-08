"""
Label a stratified sample of sentences with gpt-4.1-mini for classifier training.

Two execution modes:
    run   -- OpenAI Batch API (50% cheaper, hands-off, 1-3 hr turnaround)
    sync  -- Synchronous calls (real-time progress bar, ~100 min for 20K)

Batch API subcommands (for step-by-step control):
    sample    Draw stratified sample and save to work dir
    submit    Write JSONL, upload, create batch job
    status    Poll batch job status
    retrieve  Download results and build output parquet

Usage:
    .venv/Scripts/python.exe src/pipeline/label_sample.py run
    .venv/Scripts/python.exe src/pipeline/label_sample.py sync
    .venv/Scripts/python.exe src/pipeline/label_sample.py sample --dry-run
    .venv/Scripts/python.exe src/pipeline/label_sample.py submit
    .venv/Scripts/python.exe src/pipeline/label_sample.py status
    .venv/Scripts/python.exe src/pipeline/label_sample.py retrieve
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError, APIError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)
from tqdm import tqdm

_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.pipeline.pipeline_config import (  # noqa: E402
    DATA_DIR,
    LABELS_PATH,
    LABELING_MODEL,
    MIN_SENTENCES_PER_REPORT,
    SENTENCES_PATH,
    is_nondrug,
    apply_report_classes,
)
from src.core.labeling_prompts import INTEROCEPTION_PROMPT  # noqa: E402

load_dotenv()

# ---------------------------------------------------------------------------
# Labeling prompt  (imported from src/core/labeling_prompts.py)
# ---------------------------------------------------------------------------
LABELING_PROMPT = INTEROCEPTION_PROMPT

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
WORK_DIR = DATA_DIR / "label_batch"
SAMPLE_PATH = WORK_DIR / "sample.parquet"
JSONL_PATH = WORK_DIR / "label_input.jsonl"
STATE_PATH = WORK_DIR / "state.json"
RESULT_PATH = WORK_DIR / "label_result.jsonl"
CHECKPOINT_PATH = WORK_DIR / "sync_checkpoint.pkl"

POLL_INTERVAL = 60  # seconds between batch status checks
CHECKPOINT_INTERVAL = 100  # rows between sync checkpoints

# Retry settings for synchronous mode
MAX_RETRIES = 6
MIN_WAIT = 1
MAX_WAIT = 60


# ── state helpers ─────────────────────────────────────────────────────────

def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {}


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(STATE_PATH)


# ── sampling ──────────────────────────────────────────────────────────────

def filter_sampling_pool(df: pd.DataFrame) -> pd.DataFrame:
    """Exclude non-drug reports and reports with too few sentences."""
    n_before = len(df)

    mask_drug = ~is_nondrug(df["drug_key"])
    df = df[mask_drug]
    print(f"  after excluding non-drug keys: {len(df):,}  (removed {n_before - len(df):,})")

    counts = df.groupby("exp_id")["sentence"].transform("count")
    mask_len = counts >= MIN_SENTENCES_PER_REPORT
    n_before2 = len(df)
    df = df[mask_len]
    print(f"  after min-sentences filter:    {len(df):,}  (removed {n_before2 - len(df):,})")

    return df


def stratified_sample(
    df: pd.DataFrame, n: int, seed: int = 42
) -> pd.DataFrame:
    """Draw a stratified sample proportional to drug-class population."""
    # Strata come from the report-level class table (Excluded is a stratum
    # here: sampling precedes class analysis).  The frozen 20K sample on disk
    # was drawn under an earlier DRUG_CLASS_MAP; see data/README.md.
    df = apply_report_classes(df, drop_excluded=False)

    class_counts = df["drug_class"].value_counts()
    total = class_counts.sum()

    alloc = {}
    for cls, cnt in class_counts.items():
        alloc[cls] = max(50, int(round(n * cnt / total)))

    while sum(alloc.values()) > n:
        largest = max(alloc, key=alloc.get)
        alloc[largest] -= 1

    print(f"\n  Sampling allocation ({n:,} total):")
    for cls in sorted(alloc, key=lambda c: -alloc[c]):
        pop = class_counts[cls]
        print(f"    {cls:<14} {alloc[cls]:>6,}  (pop {pop:,})")

    parts = []
    for cls, k in alloc.items():
        pool = df[df["drug_class"] == cls]
        k = min(k, len(pool))
        parts.append(pool.sample(n=k, random_state=seed))

    sample = pd.concat(parts, ignore_index=False)
    sample["idx"] = sample.index
    return sample.reset_index(drop=True)


def draw_sample(args) -> pd.DataFrame:
    """Load data, filter, draw sample, save to WORK_DIR."""
    print(f"Loading sentences from {args.input} ...")
    df = pd.read_parquet(args.input)
    print(f"  {len(df):,} sentences loaded")

    print("\nFiltering sampling pool:")
    pool = filter_sampling_pool(df)

    print(f"\nDrawing stratified sample (n={args.sample_size:,}) ...")
    sample = stratified_sample(pool, args.sample_size)
    print(f"  sample size: {len(sample):,}")

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(SAMPLE_PATH, index=False)
    print(f"  saved to {SAMPLE_PATH}")
    return sample


def save_output(sample: pd.DataFrame, output: str) -> None:
    """Write final labelled parquet and print stats."""
    out_cols = ["idx", "sentence", "label", "drug_key", "drug_class"]
    out_df = sample[out_cols]

    Path(output).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(output, index=False)
    print(f"\nSaved {len(out_df):,} rows to {output}")

    valid = out_df[out_df["label"] >= 0]
    n_failed = (out_df["label"] == -1).sum()
    pos_rate = valid["label"].mean() * 100 if len(valid) else 0
    print(f"  valid labels:  {len(valid):,}  ({len(valid)/len(out_df)*100:.1f}%)")
    print(f"  failed:        {n_failed:,}")
    print(f"  positive rate: {pos_rate:.1f}%")


# ═══════════════════════════════════════════════════════════════════════════
#  SYNCHRONOUS MODE
# ═══════════════════════════════════════════════════════════════════════════

@retry(
    retry=retry_if_exception_type((RateLimitError, APIError)),
    wait=wait_random_exponential(min=MIN_WAIT, max=MAX_WAIT),
    stop=stop_after_attempt(MAX_RETRIES),
)
def _chat(client: OpenAI, sentence: str) -> str:
    resp = client.chat.completions.create(
        model=LABELING_MODEL,
        messages=[
            {"role": "system", "content": LABELING_PROMPT},
            {"role": "user", "content": sentence},
        ],
        temperature=0,
        max_tokens=5,
    )
    return resp.choices[0].message.content


def cmd_sync(args):
    """Sample + label synchronously with progress bar and checkpointing."""
    # draw or load sample
    if SAMPLE_PATH.exists() and not getattr(args, "resample", False):
        sample = pd.read_parquet(SAMPLE_PATH)
        print(f"Loaded existing sample ({len(sample):,} rows) from {SAMPLE_PATH}")
    else:
        sample = draw_sample(args)

    client = OpenAI()
    sentences = sample["sentence"].tolist()
    n = len(sentences)

    labels: list[int] = []
    start_idx = 0

    # resume from checkpoint
    if args.resume and CHECKPOINT_PATH.exists():
        with open(CHECKPOINT_PATH, "rb") as f:
            ckpt = pickle.load(f)
        labels = ckpt["labels"]
        start_idx = len(labels)
        print(f"  Resuming from checkpoint at index {start_idx:,}")

    print(f"\nLabeling {n:,} sentences synchronously with {LABELING_MODEL} ...")

    for i in tqdm(range(start_idx, n), initial=start_idx, total=n, desc="Labeling"):
        try:
            text = _chat(client, sentences[i]).strip()
            if text in ("0", "1"):
                labels.append(int(text))
            else:
                labels.append(-1)
        except Exception as e:
            print(f"\n  Error at row {i}: {e}")
            labels.append(-1)

        if (i + 1) % CHECKPOINT_INTERVAL == 0:
            with open(CHECKPOINT_PATH, "wb") as f:
                pickle.dump({"labels": labels}, f)

    sample = sample.copy()
    sample["label"] = labels

    save_output(sample, args.output)

    # clean up checkpoint
    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()
        print("  checkpoint removed")


# ═══════════════════════════════════════════════════════════════════════════
#  BATCH API MODE
# ═══════════════════════════════════════════════════════════════════════════

def cmd_sample(args):
    """Draw sample and optionally dry-run."""
    print(f"Loading sentences from {args.input} ...")
    df = pd.read_parquet(args.input)
    print(f"  {len(df):,} sentences loaded")

    print("\nFiltering sampling pool:")
    pool = filter_sampling_pool(df)

    print(f"\nDrawing stratified sample (n={args.sample_size:,}) ...")
    sample = stratified_sample(pool, args.sample_size)
    print(f"  sample size: {len(sample):,}")

    if args.dry_run:
        print("\n[dry-run] No files written.")
        print(sample["drug_class"].value_counts().to_string())
        return

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(SAMPLE_PATH, index=False)
    print(f"\nSaved sample to {SAMPLE_PATH}")


def cmd_submit(args):
    if not SAMPLE_PATH.exists():
        sys.exit(f"No sample file at {SAMPLE_PATH}. Run `sample` first.")

    client = OpenAI()
    sample = pd.read_parquet(SAMPLE_PATH)
    print(f"Loaded {len(sample):,} sentences from sample")

    # write JSONL
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    with open(JSONL_PATH, "w", encoding="utf-8") as f:
        for row_i, row in sample.iterrows():
            line = json.dumps({
                "custom_id": f"lbl-{row_i:06d}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": LABELING_MODEL,
                    "messages": [
                        {"role": "system", "content": LABELING_PROMPT},
                        {"role": "user", "content": row["sentence"]},
                    ],
                    "temperature": 0,
                    "max_tokens": 5,
                },
            })
            f.write(line + "\n")
    print(f"  wrote {JSONL_PATH.name}  ({len(sample):,} lines)")

    # upload
    with open(JSONL_PATH, "rb") as f:
        file_obj = client.files.create(file=f, purpose="batch")
    print(f"  uploaded -> {file_obj.id}")

    # create batch
    batch_obj = client.batches.create(
        input_file_id=file_obj.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )
    print(f"  batch {batch_obj.id} created")

    save_state({
        "openai_file_id": file_obj.id,
        "openai_batch_id": batch_obj.id,
        "status": "submitted",
        "n_samples": len(sample),
    })


def cmd_status(args):
    state = load_state()
    if not state:
        sys.exit("No state file. Run `submit` first.")

    client = OpenAI()
    info = client.batches.retrieve(state["openai_batch_id"])

    print(f"Batch:   {state['openai_batch_id']}")
    print(f"Status:  {info.status}")
    if info.request_counts:
        print(f"  completed: {info.request_counts.completed}")
        print(f"  failed:    {info.request_counts.failed}")
        print(f"  total:     {info.request_counts.total}")

    if info.status == "completed":
        state["status"] = "completed"
        state["result_file_id"] = info.output_file_id
        save_state(state)
        print("\nBatch completed. Run `retrieve` to download results.")
    elif info.status in ("failed", "cancelled", "expired"):
        state["status"] = "failed"
        save_state(state)
        print(f"\nBatch {info.status}.")
        if info.errors and info.errors.data:
            for err in info.errors.data[:5]:
                print(f"  {err.code}: {err.message}")


def cmd_retrieve(args):
    state = load_state()
    if not state:
        sys.exit("No state file. Run `submit` first.")

    if state.get("status") != "completed":
        client = OpenAI()
        info = client.batches.retrieve(state["openai_batch_id"])
        if info.status != "completed":
            sys.exit(f"Batch not ready (status: {info.status}). Run `status` to check.")
        state["status"] = "completed"
        state["result_file_id"] = info.output_file_id
        save_state(state)
    else:
        client = OpenAI()

    # download result JSONL
    if not RESULT_PATH.exists():
        content = client.files.content(state["result_file_id"])
        RESULT_PATH.write_bytes(content.read())
        print(f"  downloaded {RESULT_PATH.name}")
    else:
        print(f"  {RESULT_PATH.name} already exists, skipping download")

    # parse results
    sample = pd.read_parquet(SAMPLE_PATH)
    labels = np.full(len(sample), -1, dtype=int)

    with open(RESULT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            row_i = int(rec["custom_id"].split("-")[1])
            try:
                text = rec["response"]["body"]["choices"][0]["message"]["content"].strip()
                if text in ("0", "1"):
                    labels[row_i] = int(text)
            except (KeyError, IndexError):
                pass

    sample = sample.copy()
    sample["label"] = labels
    save_output(sample, args.output)


def cmd_run(args):
    """Batch flow: sample -> submit -> poll -> retrieve."""
    print("── sample ──────────────────────────────────────")
    cmd_sample(args)

    print("\n── submit ──────────────────────────────────────")
    cmd_submit(args)

    print("\n── polling ─────────────────────────────────────")
    client = OpenAI()
    state = load_state()
    while True:
        info = client.batches.retrieve(state["openai_batch_id"])
        print(f"  status: {info.status}", end="")
        if info.request_counts:
            print(f"  ({info.request_counts.completed}/{info.request_counts.total} done)", end="")
        print()

        if info.status == "completed":
            state["status"] = "completed"
            state["result_file_id"] = info.output_file_id
            save_state(state)
            break
        elif info.status in ("failed", "cancelled", "expired"):
            state["status"] = "failed"
            save_state(state)
            print(f"\nBatch {info.status}.")
            return

        print(f"  waiting {POLL_INTERVAL}s ...")
        time.sleep(POLL_INTERVAL)

    print("\n── retrieve ────────────────────────────────────")
    cmd_retrieve(args)
    print("\nDone.")


# ═══════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Label sentence sample with gpt-4.1-mini (batch or sync)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
examples:
  %(prog)s run                  Batch API (cheapest, hands-off)
  %(prog)s sync                 Synchronous (progress bar, resumable)
  %(prog)s sample --dry-run     Preview sampling without API calls
""",
    )
    parser.add_argument("--input", type=str, default=str(SENTENCES_PATH))
    parser.add_argument("--output", type=str, default=str(LABELS_PATH))
    parser.add_argument("--sample-size", type=int, default=20_000)
    sub = parser.add_subparsers(dest="command", required=True)

    # batch subcommands
    p_run = sub.add_parser("run", help="Batch API: sample -> submit -> poll -> retrieve")
    p_run.add_argument("--dry-run", action="store_true")

    p_sample = sub.add_parser("sample", help="Draw stratified sample")
    p_sample.add_argument("--dry-run", action="store_true",
                          help="Show sampling stats without writing files")

    sub.add_parser("submit", help="Write JSONL, upload, create batch job")
    sub.add_parser("status", help="Poll batch status")
    sub.add_parser("retrieve", help="Download results and build output parquet")

    # sync subcommand
    p_sync = sub.add_parser("sync", help="Synchronous: label with progress bar")
    p_sync.add_argument("--resume", action="store_true", help="Resume from checkpoint")

    args = parser.parse_args()

    dispatch = {
        "run": lambda: cmd_run(args) if not getattr(args, "dry_run", False) else cmd_sample(args),
        "sample": lambda: cmd_sample(args),
        "submit": lambda: cmd_submit(args),
        "status": lambda: cmd_status(args),
        "retrieve": lambda: cmd_retrieve(args),
        "sync": lambda: cmd_sync(args),
    }
    dispatch[args.command]()


if __name__ == "__main__":
    main()
