"""
Label a stratified sample of sentences using a local GGUF model (Qwen3.5-27B).

Drop-in local replacement for label_sample.py's sync mode.
Reuses the same sample if one exists, or draws a new stratified sample.

Usage:
    # Label 20K sample (reuses existing sample if available)
    .venv/Scripts/python.exe src/pipeline/label_local.py

    # Resume after crash
    .venv/Scripts/python.exe src/pipeline/label_local.py --resume

    # Concurrent server mode (3x faster, uses llama-server)
    .venv/Scripts/python.exe src/pipeline/label_local.py --workers 4
    .venv/Scripts/python.exe src/pipeline/label_local.py --workers 4 --resume

    # Custom model/quant
    .venv/Scripts/python.exe src/pipeline/label_local.py --model unsloth/Qwen3.5-35B-A3B-GGUF --quant UD-Q4_K_XL

    # Smaller test run
    .venv/Scripts/python.exe src/pipeline/label_local.py --sample-size 100
"""

import argparse
import os
import pickle
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import gc

import pandas as pd
import requests as http_requests
from tqdm import tqdm

_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.pipeline.pipeline_config import (  # noqa: E402
    DATA_DIR,
    LABELS_PATH,
    MIN_SENTENCES_PER_REPORT,
    SENTENCES_PATH,
    is_nondrug,
    apply_report_classes,
)
from src.core.labeling_prompts import INTEROCEPTION_PROMPT  # noqa: E402

# Ensure CUDA libs are on PATH for llama-cpp-python
_cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin"
if os.path.isdir(_cuda_bin) and _cuda_bin not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _cuda_bin + os.pathsep + os.environ["PATH"]

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_REPO = "unsloth/Qwen3.5-27B-GGUF"
DEFAULT_QUANT = "UD-Q4_K_XL"
DEFAULT_SAMPLE_SIZE = 20_000

WORK_DIR = DATA_DIR / "label_local"
SAMPLE_PATH = WORK_DIR / "sample.parquet"
CHECKPOINT_PATH = WORK_DIR / "checkpoint.pkl"
CHECKPOINT_INTERVAL = 100  # save every N sentences
VRAM_CLEANUP_INTERVAL = 1000  # force VRAM cleanup every N sentences

# Output goes to a separate file so gpt-4.1-mini labels are preserved
OUTPUT_PATH = DATA_DIR / "llm_labels_qwen35.parquet"


# ---------------------------------------------------------------------------
# Sampling (mirrors label_sample.py)
# ---------------------------------------------------------------------------

def filter_sampling_pool(df: pd.DataFrame) -> pd.DataFrame:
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


def stratified_sample(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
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


def get_or_draw_sample(input_path: str, sample_size: int) -> pd.DataFrame:
    """Load existing sample or draw a new one."""
    # Try the shared sample from label_sample.py first
    shared_sample = DATA_DIR / "label_batch" / "sample.parquet"
    if SAMPLE_PATH.exists():
        sample = pd.read_parquet(SAMPLE_PATH)
        print(f"Loaded existing local sample ({len(sample):,} rows)")
        return sample
    elif shared_sample.exists():
        sample = pd.read_parquet(shared_sample)
        print(f"Reusing shared sample from label_sample.py ({len(sample):,} rows)")
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        sample.to_parquet(SAMPLE_PATH, index=False)
        return sample

    print(f"Loading sentences from {input_path} ...")
    df = pd.read_parquet(input_path)
    print(f"  {len(df):,} sentences loaded")

    print("\nFiltering sampling pool:")
    pool = filter_sampling_pool(df)

    print(f"\nDrawing stratified sample (n={sample_size:,}) ...")
    sample = stratified_sample(pool, sample_size)
    print(f"  sample size: {len(sample):,}")

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(SAMPLE_PATH, index=False)
    print(f"  saved to {SAMPLE_PATH}")
    return sample


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(repo_id: str, quant: str, n_gpu_layers: int):
    from llama_cpp import Llama

    filename = f"*{quant}*"
    print(f"Loading {repo_id} ({quant}) ...")
    print(f"  n_gpu_layers: {n_gpu_layers}")
    print(f"  thinking: disabled (empty think block prefix)")
    t0 = time.time()

    model = Llama.from_pretrained(
        repo_id=repo_id,
        filename=filename,
        n_gpu_layers=n_gpu_layers,
        n_ctx=2048,
        verbose=False,
    )

    print(f"  loaded in {time.time() - t0:.1f}s")
    return model


# ---------------------------------------------------------------------------
# Labeling
# ---------------------------------------------------------------------------

def label_one(model, sentence: str) -> tuple[int, str, float]:
    """Label a single sentence. Returns (label, raw_output, elapsed_seconds).

    Uses raw completion with pre-filled empty <think> block to bypass
    thinking mode. This is equivalent to what Qwen35ChatHandler does
    internally (see JamePeng/llama-cpp-python#79), but works without
    requiring a CLIP model path.
    """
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

    label = -1
    for ch in text:
        if ch in ("0", "1"):
            label = int(ch)
            break

    return label, text, elapsed


def cleanup_vram():
    """Force garbage collection and clear CUDA cache to prevent VRAM fragmentation."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except ImportError:
        pass  # torch not available, gc.collect() is still useful


# ---------------------------------------------------------------------------
# Server mode (concurrent HTTP requests)
# ---------------------------------------------------------------------------

SERVER_PORT = 8100


def find_gguf_path(repo_id: str, quant: str) -> str:
    """Locate the cached GGUF file for the given repo and quantization."""
    from huggingface_hub import list_repo_files, hf_hub_download

    files = list_repo_files(repo_id)
    matches = [f for f in files if quant in f and f.endswith(".gguf")]
    if not matches:
        raise FileNotFoundError(f"No GGUF matching '{quant}' in {repo_id}")
    # hf_hub_download returns local path (uses cache if already downloaded)
    return hf_hub_download(repo_id=repo_id, filename=matches[0])


def start_server(gguf_path: str, n_gpu_layers: int, port: int = SERVER_PORT):
    """Start llama-cpp-python server as a subprocess. Returns the process."""
    env = os.environ.copy()
    # Ensure CUDA libs are available to the subprocess
    cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin"
    if os.path.isdir(cuda_bin):
        env["PATH"] = cuda_bin + os.pathsep + env.get("PATH", "")

    cmd = [
        sys.executable, "-m", "llama_cpp.server",
        "--model", gguf_path,
        "--n_gpu_layers", str(n_gpu_layers),
        "--n_ctx", "2048",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    print(f"  cmd: {' '.join(cmd[:6])} ...")

    # Write stderr to a temp file instead of PIPE to avoid deadlock.
    # llama.cpp dumps huge verbose output that can fill the 64KB pipe buffer.
    stderr_file = tempfile.NamedTemporaryFile(
        mode="w", suffix="_llama_server.log", delete=False, prefix="label_local_",
    )
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=stderr_file,
        env=env,
    )
    print(f"  subprocess started (pid {proc.pid})")
    print(f"  server log: {stderr_file.name}")

    # Wait for server to be ready
    url = f"http://127.0.0.1:{port}/v1/models"
    t0 = time.time()
    for attempt in range(120):  # 2 min timeout
        try:
            r = http_requests.get(url, timeout=1)
            if r.status_code == 200:
                elapsed = time.time() - t0
                print(f"  server ready ({elapsed:.0f}s)")
                stderr_file.close()
                return proc
        except http_requests.ConnectionError:
            pass
        if proc.poll() is not None:
            stderr_file.close()
            stderr_out = Path(stderr_file.name).read_text(errors="replace")
            msg = f"Server exited with code {proc.returncode}"
            if stderr_out.strip():
                lines = stderr_out.strip().splitlines()
                tail = "\n".join(lines[-30:])
                msg += f"\n--- server stderr (last {min(30, len(lines))} lines) ---\n{tail}"
            raise RuntimeError(msg)
        # Print progress every 10 seconds
        elapsed = time.time() - t0
        if attempt > 0 and attempt % 10 == 0:
            try:
                import subprocess as _sp
                nv = _sp.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                ).strip()
                print(f"  waiting... {elapsed:.0f}s  (VRAM: {nv} MB)")
            except Exception:
                print(f"  waiting... {elapsed:.0f}s")
        time.sleep(1)

    stderr_file.close()
    proc.kill()
    raise RuntimeError("Server failed to start within 2 minutes")


def label_one_http(sentence: str, server_url: str) -> tuple[int, str, float]:
    """Label a single sentence via HTTP request to llama-server."""
    prompt = (
        f"<|im_start|>system\n{INTEROCEPTION_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{sentence}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n</think>\n"
    )

    t0 = time.time()
    resp = http_requests.post(
        f"{server_url}/v1/completions",
        json={
            "prompt": prompt,
            "max_tokens": 5,
            "temperature": 0.0,
            "stop": ["<|im_end|>", "<|endoftext|>"],
        },
        timeout=120,
    )
    elapsed = time.time() - t0

    text = resp.json()["choices"][0]["text"].strip()

    label = -1
    for ch in text:
        if ch in ("0", "1"):
            label = int(ch)
            break

    return label, text, elapsed


def _fmt_duration(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    parts = []
    if h:
        parts.append(f"{h}h")
    if h or m:
        parts.append(f"{m:02d}m" if h else f"{m}m")
    parts.append(f"{s:02d}s")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Label sentence sample with local GGUF model"
    )
    parser.add_argument("--model", default=DEFAULT_REPO, help="HuggingFace GGUF repo")
    parser.add_argument("--quant", default=DEFAULT_QUANT, help="Quantization variant")
    parser.add_argument("--input", default=str(SENTENCES_PATH))
    parser.add_argument("--output", default=str(OUTPUT_PATH))
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument("--workers", type=int, default=1,
                        help="Concurrent workers (>1 starts llama-server)")
    args = parser.parse_args()

    wall_start = time.time()
    server_mode = args.workers > 1

    print("=" * 64)
    print("  LOCAL LABELING (GGUF)")
    print("=" * 64)
    print(f"  model:    {args.model}")
    print(f"  quant:    {args.quant}")
    print(f"  output:   {args.output}")
    print(f"  resume:   {args.resume}")
    print(f"  workers:  {args.workers}" + (" (server mode)" if server_mode else ""))
    print(f"  started:  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 64)

    # ── Sample ──
    print()
    sample = get_or_draw_sample(args.input, args.sample_size)
    sentences = sample["sentence"].tolist()
    n = len(sentences)

    # ── Resume ──
    labels: list[int] = []
    start_idx = 0

    if args.resume and CHECKPOINT_PATH.exists():
        with open(CHECKPOINT_PATH, "rb") as f:
            ckpt = pickle.load(f)
        labels = ckpt["labels"]
        start_idx = len(labels)
        pct = start_idx / n * 100
        print(f"\nResuming from checkpoint: {start_idx:,}/{n:,} ({pct:.1f}%)")

    # ── Load model or start server ──
    server_proc = None
    server_url = None

    if server_mode:
        print(f"\nLocating GGUF file ...")
        gguf_path = find_gguf_path(args.model, args.quant)
        print(f"  {gguf_path}")
        print(f"Starting server on port {SERVER_PORT} ...")
        server_proc = start_server(gguf_path, args.n_gpu_layers, SERVER_PORT)
        server_url = f"http://127.0.0.1:{SERVER_PORT}"
        print(f"  server ready (pid {server_proc.pid})")
    else:
        print()
        model = load_model(args.model, args.quant, args.n_gpu_layers)

    # ── Label ──
    print(f"\nLabeling {n:,} sentences with {args.model} ...")
    print(f"  checkpoint every {CHECKPOINT_INTERVAL} sentences -> {CHECKPOINT_PATH}")
    if server_mode:
        print(f"  concurrent workers: {args.workers}")
    print()

    times = []

    try:
        if server_mode:
            # ── Concurrent server mode ──
            bar = tqdm(total=n, initial=start_idx, desc="Labeling")
            i = start_idx
            while i < n:
                chunk_end = min(i + args.workers, n)
                chunk_sents = sentences[i:chunk_end]

                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    futures = [
                        pool.submit(label_one_http, s, server_url)
                        for s in chunk_sents
                    ]
                    for fut in futures:
                        try:
                            label, raw, elapsed = fut.result(timeout=120)
                            labels.append(label)
                            times.append(elapsed)
                        except Exception as e:
                            tqdm.write(f"  [error] {e}")
                            labels.append(-1)
                            times.append(0)

                bar.update(chunk_end - i)
                i = chunk_end

                # Progress
                if times:
                    recent = times[-100:]
                    avg = sum(recent) / len(recent)
                    # Effective throughput accounts for parallelism
                    wall_per_chunk = max(recent[-args.workers:]) if len(recent) >= args.workers else avg
                    eff_rate = args.workers / wall_per_chunk if wall_per_chunk > 0 else 0
                    remaining = (n - i) / eff_rate if eff_rate > 0 else 0
                    bar.set_postfix_str(
                        f"{eff_rate:.1f}sent/s  ETA {_fmt_duration(remaining)}"
                    )

                # Checkpoint
                if len(labels) % CHECKPOINT_INTERVAL < args.workers:
                    WORK_DIR.mkdir(parents=True, exist_ok=True)
                    with open(CHECKPOINT_PATH, "wb") as f:
                        pickle.dump({"labels": labels}, f)

            bar.close()

        else:
            # ── Sequential direct mode ──
            bar = tqdm(range(start_idx, n), initial=start_idx, total=n, desc="Labeling")

            for i in bar:
                try:
                    label, raw, elapsed = label_one(model, sentences[i])
                    labels.append(label)
                    times.append(elapsed)
                except Exception as e:
                    tqdm.write(f"  [error at {i}] {e}")
                    labels.append(-1)
                    times.append(0)

                if times:
                    avg = sum(times[-100:]) / min(len(times), 100)
                    remaining = (n - i - 1) * avg
                    bar.set_postfix_str(f"{avg:.2f}s/sent  ETA {_fmt_duration(remaining)}")

                if (i + 1) % CHECKPOINT_INTERVAL == 0:
                    WORK_DIR.mkdir(parents=True, exist_ok=True)
                    with open(CHECKPOINT_PATH, "wb") as f:
                        pickle.dump({"labels": labels}, f)

                if (i + 1) % VRAM_CLEANUP_INTERVAL == 0:
                    cleanup_vram()
                    tqdm.write(f"  [VRAM cleanup at {i+1}]")

            bar.close()

    finally:
        if server_proc is not None:
            server_proc.terminate()
            server_proc.wait()
            print("  server stopped")
    total_time = time.time() - wall_start

    # ── Save output ──
    sample = sample.copy()
    sample["label"] = labels

    out_cols = ["idx", "sentence", "label", "drug_key", "drug_class"]
    # Ensure drug_class exists
    if "drug_class" not in sample.columns:
        sample = apply_report_classes(sample, drop_excluded=False)
    out_df = sample[out_cols]

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.output, index=False)

    # Clean up checkpoint
    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()

    # ── Summary ──
    valid = out_df[out_df["label"] >= 0]
    n_failed = (out_df["label"] == -1).sum()
    n_pos = (valid["label"] == 1).sum()

    print()
    print("=" * 64)
    print("  DONE")
    print("=" * 64)
    print(f"  sentences:     {n:,}")
    print(f"  valid labels:  {len(valid):,}  ({len(valid)/n*100:.1f}%)")
    print(f"  failed:        {n_failed:,}")
    if len(valid):
        print(f"  positive rate: {n_pos}/{len(valid)} ({n_pos/len(valid)*100:.1f}%)")
    if times:
        print(f"  avg time/sent: {sum(times)/len(times):.2f}s")
    print(f"  total time:    {_fmt_duration(total_time)}")
    print(f"  output:        {args.output}")
    print("=" * 64)

    # ── Compare with gpt-4.1-mini if available ──
    if Path(LABELS_PATH).exists():
        gpt_df = pd.read_parquet(LABELS_PATH)
        merged = out_df.merge(
            gpt_df[["idx", "label"]].rename(columns={"label": "gpt_label"}),
            on="idx",
            how="inner",
        )
        both_valid = merged[(merged["label"] >= 0) & (merged["gpt_label"] >= 0)]
        if len(both_valid):
            agree = (both_valid["label"] == both_valid["gpt_label"]).sum()
            print(f"\n  Agreement with gpt-4.1-mini: {agree}/{len(both_valid)} "
                  f"({agree/len(both_valid)*100:.1f}%)")


if __name__ == "__main__":
    main()
