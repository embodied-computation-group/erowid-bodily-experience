"""Guarded Batch API runner for the paid revision runs.

Default mode is --dry-run: reads the JSONL request files, validates every line,
counts requests and input tokens (o200k_base) and prints the cost formula. In
dry-run the OpenAI client is never imported and outbound sockets are blocked.

Sending requires ALL of:
  1. --execute on the command line;
  2. environment variable ALLOW_PAID_RUN=1;
  3. typing the confirmation phrase "SEND <n_requests>" at the prompt after the
     request count and token totals are printed.
Only then is the openai module imported (inside _client()). Each JSONL file
becomes one batch; batch ids are written to <file>.batch_state.json next to it.

--status and --retrieve query or download existing batches; they contact the
API (free of charge) and therefore also require ALLOW_PAID_RUN=1.

Usage (repo root):
    .venv/Scripts/python.exe -m src.analysis.revision.paid_runs.send_batch FILE_OR_GLOB [...] --dry-run
    ALLOW_PAID_RUN=1 .venv/Scripts/python.exe -m src.analysis.revision.paid_runs.send_batch FILE ... --execute
    ALLOW_PAID_RUN=1 .venv/Scripts/python.exe -m src.analysis.revision.paid_runs.send_batch FILE ... --status
    ALLOW_PAID_RUN=1 .venv/Scripts/python.exe -m src.analysis.revision.paid_runs.send_batch FILE ... --retrieve
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[4]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.analysis.revision.paid_runs import _common as C  # noqa: E402


def expand(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        hits = sorted(glob.glob(p))
        if not hits:
            sys.exit(f"No file matches {p}")
        out += [Path(h) for h in hits]
    for p in out:
        if p.suffix != ".jsonl":
            sys.exit(f"Not a .jsonl request file: {p}")
        if C.STAGING_ROOT.resolve() not in p.resolve().parents:
            sys.exit(f"Refusing a request file outside {C.STAGING_ROOT}: {p}")
    return out


def scan(files: list[Path]) -> dict:
    enc = C.get_encoder()
    tot = {"n_requests": 0, "input_tokens": 0, "max_tokens_ceiling": 0, "per_file": []}
    seen: set[str] = set()
    for f in files:
        n = n_in = n_out = overlap = 0
        model = set()
        local: set[str] = set()
        with open(f, encoding="utf-8") as fh:
            batch, batch_ids = [], []
            for line in fh:
                r = json.loads(line)
                cid = r["custom_id"]
                if cid in local:
                    sys.exit(f"Duplicate custom_id {cid} within {f}")
                local.add(cid)
                if cid in seen:
                    overlap += 1
                b = r["body"]
                assert r["url"] == "/v1/chat/completions" and b["temperature"] == 0
                model.add(b["model"])
                n += 1
                n_out += int(b["max_tokens"])
                batch.append([m["content"] for m in b["messages"]])
                if len(batch) >= 5000:
                    n_in += _count(enc, batch)
                    batch = []
            if batch:
                n_in += _count(enc, batch)
        seen |= local
        if overlap:
            print(f"  WARNING: {overlap:,} custom_ids in {f.name} also occur in an earlier file "
                  "(e.g. pilot and full run); do not submit both unless intended.")
        tot["per_file"].append({"file": f.as_posix(), "n": n, "input_tokens": n_in,
                                "model": sorted(model), "bytes": f.stat().st_size})
        tot["n_requests"] += n
        tot["input_tokens"] += n_in
        tot["max_tokens_ceiling"] += n_out
    return tot


def _count(enc, batch: list[list[str]]) -> int:
    flat = [c for msgs in batch for c in msgs]
    lens = [len(x) for x in enc.encode_ordinary_batch(flat, num_threads=8)]
    total, i = 0, 0
    for msgs in batch:
        total += C.messages_tokens(lens[i:i + len(msgs)])
        i += len(msgs)
    return total


def report(t: dict) -> None:
    for pf in t["per_file"]:
        print(f"  {pf['file']}: {pf['n']:,} requests, {pf['input_tokens']:,} input tokens, "
              f"{pf['bytes']/1e6:.1f} MB, model {','.join(pf['model'])}")
    print(f"  TOTAL: {t['n_requests']:,} requests; {t['input_tokens']:,} input tokens; "
          f"output ceiling (sum of max_tokens) {t['max_tokens_ceiling']:,}")
    c = C.cost(t["input_tokens"], t["max_tokens_ceiling"], C.ILLUSTRATIVE_PRICE_IN, C.ILLUSTRATIVE_PRICE_OUT)
    print("  cost = input/1e6*P_in + output/1e6*P_out; Batch API x0.5 (fill in current prices)")
    print(f"  ILLUSTRATIVE at {C.ILLUSTRATIVE_PRICE_IN}/{C.ILLUSTRATIVE_PRICE_OUT} USD per M, output at "
          f"ceiling: list {c['list']:.2f} USD, batch {c['batch']:.2f} USD")


def _require_env() -> None:
    if os.environ.get("ALLOW_PAID_RUN") != "1":
        sys.exit("Refusing: environment variable ALLOW_PAID_RUN=1 is not set.")


def _client():
    from dotenv import load_dotenv
    from openai import OpenAI  # imported only here, after all guards have passed
    load_dotenv()
    return OpenAI()


def state_path(f: Path) -> Path:
    return f.with_suffix(".batch_state.json")


def execute(files: list[Path]) -> None:
    _require_env()
    for f in files:
        if state_path(f).exists():
            sys.exit(f"Refusing: {state_path(f)} exists (already submitted). Delete it to resubmit.")
    t = scan(files)
    report(t)
    phrase = f"SEND {t['n_requests']}"
    try:
        typed = input(f"\nThis will create {len(files)} paid batch job(s). Type exactly '{phrase}' to send: ")
    except EOFError:
        typed = ""
    if typed.strip() != phrase:
        sys.exit("Confirmation not given. Nothing sent.")
    client = _client()
    for f in files:
        with open(f, "rb") as fh:
            fo = client.files.create(file=fh, purpose="batch")
        b = client.batches.create(input_file_id=fo.id, endpoint="/v1/chat/completions",
                                  completion_window="24h")
        state_path(f).write_text(json.dumps({"file": f.as_posix(), "input_file_id": fo.id,
                                             "batch_id": b.id}, indent=2))
        print(f"  {f.name}: batch {b.id} created")


def status(files: list[Path]) -> None:
    _require_env()
    client = _client()
    for f in files:
        st = json.loads(state_path(f).read_text())
        b = client.batches.retrieve(st["batch_id"])
        print(f"  {f.name}: {b.status} {b.request_counts}")


def retrieve(files: list[Path]) -> None:
    _require_env()
    client = _client()
    for f in files:
        st = json.loads(state_path(f).read_text())
        b = client.batches.retrieve(st["batch_id"])
        if b.status != "completed":
            print(f"  {f.name}: {b.status}, skipping")
            continue
        out = f.with_name(f.stem + "_output.jsonl")
        out.write_bytes(client.files.content(b.output_file_id).content)
        print(f"  {f.name}: output -> {out}")
        if b.error_file_id:
            err = f.with_name(f.stem + "_errors.jsonl")
            err.write_bytes(client.files.content(b.error_file_id).content)
            print(f"  {f.name}: errors -> {err}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="JSONL request files or globs under the staging folder")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="default: count and validate, send nothing")
    mode.add_argument("--execute", action="store_true", help="submit (needs ALLOW_PAID_RUN=1 and confirmation)")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--retrieve", action="store_true")
    args = ap.parse_args()
    files = expand(args.files)

    if args.execute:
        execute(files)
    elif args.status:
        status(files)
    elif args.retrieve:
        retrieve(files)
    else:
        C.block_network()
        print("DRY RUN: nothing will be sent.")
        report(scan(files))
        C.assert_no_client_imported()


if __name__ == "__main__":
    main()
