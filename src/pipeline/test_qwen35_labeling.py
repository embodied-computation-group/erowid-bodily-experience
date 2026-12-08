"""
Quick test: load Qwen3.5-27B (GGUF 4-bit) and label a small batch of sentences.

Measures VRAM usage, inference time, and label quality against the labeling
prompt currently used with gpt-4.1-mini.

Uses llama-cpp-python (JamePeng fork v0.3.30+) with GPU offload.

Usage:
    .venv/Scripts/python.exe src/pipeline/test_qwen35_labeling.py
    .venv/Scripts/python.exe src/pipeline/test_qwen35_labeling.py --n 50
    .venv/Scripts/python.exe src/pipeline/test_qwen35_labeling.py --model unsloth/Qwen3.5-35B-A3B-GGUF --quant UD-Q4_K_XL
"""

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd

_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.pipeline.pipeline_config import SENTENCES_PATH, LABELS_PATH  # noqa: E402
from src.core.labeling_prompts import INTEROCEPTION_PROMPT  # noqa: E402

# Ensure CUDA libs are on PATH for llama-cpp-python
_cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin"
if os.path.isdir(_cuda_bin) and _cuda_bin not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _cuda_bin + os.pathsep + os.environ["PATH"]

DEFAULT_REPO = "unsloth/Qwen3.5-27B-GGUF"
DEFAULT_QUANT = "UD-Q4_K_XL"


def load_model(repo_id: str, quant: str, n_gpu_layers: int):
    """Download GGUF and load with llama-cpp-python."""
    from llama_cpp import Llama

    filename = f"*{quant}*"

    print(f"Loading {repo_id} ({quant}) ...")
    print(f"  n_gpu_layers: {n_gpu_layers}")
    t0 = time.time()

    model = Llama.from_pretrained(
        repo_id=repo_id,
        filename=filename,
        n_gpu_layers=n_gpu_layers,
        n_ctx=2048,
        chat_template_kwargs={"enable_thinking": False},
        verbose=True,
    )

    load_time = time.time() - t0
    print(f"  loaded in {load_time:.1f}s")
    return model


def label_one(model, sentence: str) -> dict:
    """Label a single sentence using raw completion (bypasses thinking mode)."""
    # Manually format prompt in Qwen chat format without thinking tokens
    prompt = (
        f"<|im_start|>system\n{INTEROCEPTION_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{sentence}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n</think>\n"
    )

    t0 = time.time()

    resp = model.create_completion(
        prompt=prompt,
        max_tokens=5,
        temperature=0.0,
        stop=["<|im_end|>", "<|endoftext|>"],
    )

    elapsed = time.time() - t0

    text = resp["choices"][0]["text"].strip()
    usage = resp.get("usage", {})

    # Parse label
    label = -1
    for ch in text:
        if ch in ("0", "1"):
            label = int(ch)
            break

    return {
        "sentence": sentence,
        "raw_output": text,
        "label": label,
        "time_s": round(elapsed, 3),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
    }


def get_test_sentences(n: int) -> tuple[list[str], pd.DataFrame | None]:
    """Get test sentences, preferring labeled ones for comparison."""
    labels_df = None
    if Path(LABELS_PATH).exists():
        labels_df = pd.read_parquet(LABELS_PATH)
        labels_df = labels_df[labels_df["label"].isin([0, 1])]
        pos = labels_df[labels_df["label"] == 1].head(n // 2)
        neg = labels_df[labels_df["label"] == 0].head(n - len(pos))
        sample = pd.concat([pos, neg]).sample(frac=1, random_state=42)
        sample = sample.head(n)
        return sample["sentence"].tolist(), sample
    else:
        df = pd.read_parquet(SENTENCES_PATH)
        return df["sentence"].head(n).tolist(), None


def main():
    parser = argparse.ArgumentParser(description="Test Qwen3.5 GGUF for labeling")
    parser.add_argument("--model", default=DEFAULT_REPO, help="HuggingFace GGUF repo")
    parser.add_argument("--quant", default=DEFAULT_QUANT, help="Quantization variant")
    parser.add_argument("--n", type=int, default=20, help="Number of sentences")
    parser.add_argument("--n-gpu-layers", type=int, default=-1, help="GPU layers (-1=all)")
    args = parser.parse_args()

    print("=" * 64)
    print("  QWEN3.5 LABELING TEST (GGUF)")
    print("=" * 64)
    print(f"  repo:   {args.model}")
    print(f"  quant:  {args.quant}")
    print(f"  n:      {args.n}")
    print("=" * 64)

    # Load test sentences
    print(f"\nLoading {args.n} test sentences ...")
    sentences, labels_df = get_test_sentences(args.n)
    print(f"  loaded {len(sentences)} sentences")
    if labels_df is not None:
        print("  (have gpt-4.1-mini labels for comparison)")

    # Load model
    print()
    model = load_model(args.model, args.quant, args.n_gpu_layers)

    # Label
    print(f"\nLabeling {len(sentences)} sentences ...\n")
    results = []
    t0 = time.time()
    for i, sent in enumerate(sentences):
        r = label_one(model, sent)
        results.append(r)
        print(f"  [{i+1:3d}] {r['time_s']:.2f}s  label={r['label']}  "
              f"raw='{r['raw_output']}'  "
              f"| {sent[:70]}{'...' if len(sent) > 70 else ''}")
    total_time = time.time() - t0

    # Summary
    labels_out = [r["label"] for r in results]
    valid = [l for l in labels_out if l >= 0]
    n_valid = len(valid)
    n_failed = len(labels_out) - n_valid
    n_pos = sum(1 for l in valid if l == 1)
    avg_time = sum(r["time_s"] for r in results) / len(results)

    print()
    print("=" * 64)
    print("  RESULTS")
    print("=" * 64)
    print(f"  total sentences: {len(results)}")
    print(f"  valid labels:    {n_valid}  ({n_valid/len(results)*100:.0f}%)")
    print(f"  failed parses:   {n_failed}")
    if n_valid:
        print(f"  positive rate:   {n_pos}/{n_valid} ({n_pos/n_valid*100:.1f}%)")
    print(f"  avg time/sent:   {avg_time:.2f}s")
    print(f"  total time:      {total_time:.1f}s")
    print(f"  throughput:      {len(results)/total_time:.1f} sent/s")

    # Compare with gpt-4.1-mini labels
    if labels_df is not None:
        gpt_labels = labels_df["label"].values
        qwen_labels = [r["label"] for r in results]
        agree = sum(1 for g, q in zip(gpt_labels, qwen_labels)
                    if q >= 0 and g == q)
        comparable = sum(1 for q in qwen_labels if q >= 0)
        if comparable:
            print(f"\n  Agreement with gpt-4.1-mini: {agree}/{comparable} "
                  f"({agree/comparable*100:.1f}%)")

        disagreements = []
        for i, (r, gpt_l) in enumerate(zip(results, gpt_labels)):
            if r["label"] >= 0 and r["label"] != gpt_l:
                disagreements.append((i, r["sentence"][:80], gpt_l, r["label"]))

        if disagreements:
            print(f"\n  Disagreements ({len(disagreements)}):")
            for idx, sent, gpt_l, qwen_l in disagreements[:10]:
                print(f"    [{idx}] gpt={gpt_l} qwen={qwen_l} | {sent}")

    print("=" * 64)


if __name__ == "__main__":
    main()
