"""Parse Batch API output JSONL for the paid revision runs into parquet.

    .venv/Scripts/python.exe -m src.analysis.revision.paid_runs.parse_results cardiac OUT.jsonl [...] [--out PATH]
    .venv/Scripts/python.exe -m src.analysis.revision.paid_runs.parse_results dimensions OUT.jsonl [...] [--out PATH]

cardiac    -> one row per request: custom_id, exp_id, sentence_id, direction, appraisal,
              not_cardiac, parse_status, http_status, finish_reason, prompt_tokens,
              completion_tokens, cached_tokens, raw_content
              The appraisal schema follows the custom_id prefix: card- rows are checked
              against the three-level schema (primary), card4- rows against the
              four-level sensitivity schema (adds "unpleasant"). A file must not mix
              the two; card4- output defaults to paid_run_staging/cardiac_appraisal4/.
dimensions -> long format, one row per (request, dimension): custom_id, exp_id, version,
              design, dimension, rating, parse_status, http_status, finish_reason,
              prompt_tokens, completion_tokens, cached_tokens
              Handles both designs: single-call (dim1-*, seven keys) and per-dimension
              (dimP-*, the one requested key).

parse_status: ok | api_error | invalid_json | missing_key | extra_key | bad_value.
The model output contains only codes, so the parquet is text-free; it is written to
the staging folder by default all the same. No network access.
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
    CARDIAC_SCHEMA,
    CARDIAC_SCHEMA_APPRAISAL4,
    DIMENSIONS_SCHEMA,
)

VERSION = {"U": "unmasked", "M": "masked"}
# custom_id prefix -> (schema, staging subfolder)
CARDIAC_VARIANTS = {"card": (CARDIAC_SCHEMA, "cardiac"),
                    "card4": (CARDIAC_SCHEMA_APPRAISAL4, "cardiac_appraisal4")}


def _envelope(rec: dict) -> dict:
    out = {"custom_id": rec.get("custom_id"), "http_status": None, "finish_reason": None,
           "prompt_tokens": None, "completion_tokens": None, "cached_tokens": None,
           "content": None, "api_ok": False}
    resp = rec.get("response") or {}
    out["http_status"] = resp.get("status_code")
    if rec.get("error") or out["http_status"] != 200:
        return out
    body = resp.get("body") or {}
    try:
        ch = body["choices"][0]
        out["content"] = ch["message"]["content"]
        out["finish_reason"] = ch.get("finish_reason")
    except (KeyError, IndexError, TypeError):
        return out
    u = body.get("usage") or {}
    out["prompt_tokens"] = u.get("prompt_tokens")
    out["completion_tokens"] = u.get("completion_tokens")
    out["cached_tokens"] = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    out["api_ok"] = True
    return out


def _load_json(content):
    try:
        obj = json.loads(content)
    except (TypeError, json.JSONDecodeError):
        return None
    return obj if isinstance(obj, dict) else None


def _valid_int(v, allowed) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v in allowed


def parse_cardiac_record(rec: dict) -> dict:
    env = _envelope(rec)
    prefix, rest = env["custom_id"].split("-", 1)
    if prefix not in CARDIAC_VARIANTS:
        raise ValueError(f"unexpected custom_id {env['custom_id']}")
    schema = CARDIAC_VARIANTS[prefix][0]
    exp_id, sid = rest.rsplit("-", 1)
    row = {"custom_id": env["custom_id"], "exp_id": exp_id, "sentence_id": int(sid),
           "direction": None, "appraisal": None, "not_cardiac": None,
           "parse_status": "ok", **{k: env[k] for k in
                                    ["http_status", "finish_reason", "prompt_tokens",
                                     "completion_tokens", "cached_tokens"]},
           "raw_content": env["content"]}
    if not env["api_ok"]:
        row["parse_status"] = "api_error"
        return row
    obj = _load_json(env["content"])
    if obj is None:
        row["parse_status"] = "invalid_json"
        return row
    keys = set(schema)
    if keys - set(obj):
        row["parse_status"] = "missing_key"
    elif set(obj) - keys:
        row["parse_status"] = "extra_key"
    elif not (obj["direction"] in schema["direction"]
              and obj["appraisal"] in schema["appraisal"]
              and isinstance(obj["not_cardiac"], bool)):
        row["parse_status"] = "bad_value"
    else:
        row.update(direction=obj["direction"], appraisal=obj["appraisal"],
                   not_cardiac=obj["not_cardiac"])
    return row


def parse_dimensions_record(rec: dict) -> list[dict]:
    env = _envelope(rec)
    cid = env["custom_id"]
    prefix, rest = cid.split("-", 1)
    if prefix == "dim1":
        v, exp_id = rest.split("-", 1)
        design, dims = "single", list(DIMENSIONS_SCHEMA)
    elif prefix == "dimP":
        v, dim, exp_id = rest.split("-", 2)
        design, dims = "perdim", [dim]
        assert dim in DIMENSIONS_SCHEMA, f"unknown dimension in {cid}"
    else:
        raise ValueError(f"unexpected custom_id {cid}")
    base = {"custom_id": cid, "exp_id": exp_id, "version": VERSION[v], "design": design,
            **{k: env[k] for k in ["http_status", "finish_reason", "prompt_tokens",
                                   "completion_tokens", "cached_tokens"]}}

    def rows(status, values=None):
        return [{**base, "dimension": d, "rating": (values or {}).get(d),
                 "parse_status": status} for d in dims]

    if not env["api_ok"]:
        return rows("api_error")
    obj = _load_json(env["content"])
    if obj is None:
        return rows("invalid_json")
    if set(dims) - set(obj):
        return rows("missing_key")
    if set(obj) - set(dims):
        return rows("extra_key")
    if not all(_valid_int(obj[d], DIMENSIONS_SCHEMA[d]) for d in dims):
        return rows("bad_value")
    return rows("ok", obj)


def parse_files(run: str, files: list[Path]):
    import pandas as pd
    out = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if run == "cardiac":
                    out.append(parse_cardiac_record(rec))
                else:
                    out.extend(parse_dimensions_record(rec))
    df = pd.DataFrame(out)
    if run == "cardiac":
        prefixes = set(df["custom_id"].str.split("-", n=1).str[0])
        if len(prefixes) != 1:
            raise ValueError(f"cardiac output mixes custom_id prefixes {sorted(prefixes)}")
        schema = CARDIAC_VARIANTS[prefixes.pop()][0]
        for c, cats in [("direction", schema["direction"]), ("appraisal", schema["appraisal"])]:
            df[c] = pd.Categorical(df[c], categories=cats)
        df["not_cardiac"] = df["not_cardiac"].astype("boolean")
    else:
        df["rating"] = df["rating"].astype("Int64")
    for c in ["http_status", "prompt_tokens", "completion_tokens", "cached_tokens"]:
        df[c] = df[c].astype("Int64")
    return df


def main() -> None:
    C.block_network()
    ap = argparse.ArgumentParser()
    ap.add_argument("run", choices=["cardiac", "dimensions"])
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    df = parse_files(args.run, args.files)
    sub = args.run
    if args.run == "cardiac":
        sub = CARDIAC_VARIANTS[df["custom_id"].iloc[0].split("-", 1)[0]][1]
    out = args.out or (C.STAGING_ROOT / sub / "parsed.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"  {len(df):,} rows -> {out}")
    print(df["parse_status"].value_counts().to_string())
    C.assert_no_client_imported()


if __name__ == "__main__":
    main()
