"""Shared helpers for paid-run staging. Never imports the OpenAI client."""
from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[4]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.pipeline.pipeline_config import (  # noqa: E402
    CLASSIFICATION_THRESHOLD,
    CLASSIFIED_PATH,
    LABELING_MODEL,
)

MODEL = LABELING_MODEL  # gpt-4.1-mini
THRESHOLD = CLASSIFICATION_THRESHOLD  # 0.75
TOPICS_PATH = Path("results/topic_analysis/pos-repr/llm_reduced/sentences_with_topics.parquet")
CLASSIFIED = Path(CLASSIFIED_PATH)
STAGING_ROOT = Path("data/processed/paid_run_staging")
ENCODING = "o200k_base"

# Chat-format overhead per request (OpenAI cookbook convention for 4o-family
# tokenisers): 3 tokens per message plus 3 to prime the reply.
TOKENS_PER_MESSAGE = 3
TOKENS_REPLY_PRIMING = 3

# gpt-4.1-mini prices (USD per million tokens), verified 2026-10-09 on
# https://developers.openai.com/api/docs/pricing: 0.40 input, 1.60 output (standard);
# Batch table 0.20 input, 0.80 output, i.e. BATCH_DISCOUNT 0.5. Names kept for compatibility.
ILLUSTRATIVE_PRICE_IN = 0.40
ILLUSTRATIVE_PRICE_OUT = 1.60
BATCH_DISCOUNT = 0.5


def block_network() -> None:
    """Make any outbound socket connection raise. Called first by every
    staging script, so a stray network call fails loudly instead of sending."""
    def _refuse(*args, **kwargs):
        raise RuntimeError("Network access is blocked in paid-run staging code.")
    socket.socket.connect = _refuse  # type: ignore[assignment]
    socket.socket.connect_ex = _refuse  # type: ignore[assignment]
    socket.create_connection = _refuse  # type: ignore[assignment]


def assert_no_client_imported() -> None:
    bad = [m for m in sys.modules if m == "openai" or m.startswith("openai.")]
    if bad:
        raise RuntimeError(f"OpenAI client module was imported during staging: {bad[:3]}")
    print("  check: openai module not imported; outbound sockets were blocked throughout")


def get_encoder():
    import tiktoken  # encoding file must already be cached locally (sockets are blocked)
    return tiktoken.get_encoding(ENCODING)


def chat_input_tokens(n_system: int, n_user: int) -> int:
    return n_system + n_user + 2 * TOKENS_PER_MESSAGE + TOKENS_REPLY_PRIMING


def build_request(custom_id: str, system: str, user: str, max_tokens: int) -> dict:
    """Same shape as the batch lines in src/pipeline/label_sample.py, plus JSON mode."""
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        },
    }


def build_request_messages(custom_id: str, messages: list[dict], max_tokens: int) -> dict:
    r = build_request(custom_id, "", "", max_tokens)
    r["body"]["messages"] = messages
    return r


def messages_tokens(content_tokens: list[int]) -> int:
    return sum(content_tokens) + TOKENS_PER_MESSAGE * len(content_tokens) + TOKENS_REPLY_PRIMING


# OpenAI Batch API input-file limits at time of writing (50,000 requests,
# 200 MB per file); shard below both. Verify against current docs before sending.
SHARD_MAX_LINES = 50_000
SHARD_MAX_BYTES = 190_000_000


def write_jsonl_sharded(stem: Path, requests) -> list[dict]:
    """Write requests to <stem>_partNN.jsonl shards; return [{path, n, bytes}]."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    for old in stem.parent.glob(f"{stem.name}_part*.jsonl"):
        old.unlink()
    shards: list[dict] = []
    f = None
    n = size = 0

    def _open(k):
        p = stem.parent / f"{stem.name}_part{k:02d}.jsonl"
        return p, open(p, "w", encoding="utf-8", newline="\n")

    for r in requests:
        line = (json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8")
        if f is None or n >= SHARD_MAX_LINES or size + len(line) > SHARD_MAX_BYTES:
            if f is not None:
                f.close()
                shards.append({"path": p.as_posix(), "n": n, "bytes": size})
            p, f = _open(len(shards) + 1)
            n = size = 0
        f.write(line.decode("utf-8"))
        n += 1
        size += len(line)
    if f is not None:
        f.close()
        shards.append({"path": p.as_posix(), "n": n, "bytes": size})
    return shards


def write_jsonl(path: Path, requests) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in requests:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def cost(n_in: int, n_out: int, price_in: float, price_out: float) -> dict:
    lst = n_in / 1e6 * price_in + n_out / 1e6 * price_out
    return {"list": lst, "batch": lst * BATCH_DISCOUNT}


def illustrative_costs(n_in: int, n_out_expected: int, n_out_max: int) -> dict:
    e = cost(n_in, n_out_expected, ILLUSTRATIVE_PRICE_IN, ILLUSTRATIVE_PRICE_OUT)
    m = cost(n_in, n_out_max, ILLUSTRATIVE_PRICE_IN, ILLUSTRATIVE_PRICE_OUT)
    return {"expected_list": e["list"], "expected_batch": e["batch"],
            "ceiling_list": m["list"], "ceiling_batch": m["batch"]}


def print_costs(label: str, n_req: int, n_in: int, n_out_expected: int, n_out_max: int) -> dict:
    c = illustrative_costs(n_in, n_out_expected, n_out_max)
    print(f"  [{label}] requests {n_req:,}; input tokens {n_in:,}; "
          f"output tokens expected {n_out_expected:,} (ceiling {n_out_max:,})")
    print(f"  [{label}] cost = in/1e6*P_in + out/1e6*P_out; Batch API x{BATCH_DISCOUNT}")
    print(f"  [{label}] ILLUSTRATIVE at P_in={ILLUSTRATIVE_PRICE_IN}, P_out={ILLUSTRATIVE_PRICE_OUT} USD/M: "
          f"list {c['expected_list']:.2f} USD, batch {c['expected_batch']:.2f} USD "
          f"(ceiling: list {c['ceiling_list']:.2f}, batch {c['ceiling_batch']:.2f})")
    return c
