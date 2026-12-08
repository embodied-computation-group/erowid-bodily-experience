"""
Embed sentences locally using any sentence-transformers model.

Outputs are saved in a model-tagged subdirectory under
data/processed/embeddings/ to allow easy comparison across models.
Row order matches sentences.parquet exactly.

Usage:
    # Default: Qwen3-Embedding-4B, full corpus
    .venv/Scripts/python.exe src/pipeline/embed_local.py

    # Different model
    .venv/Scripts/python.exe src/pipeline/embed_local.py --model NovaSearch/stella_en_1.5B_v5

    # Limit rows (for testing)
    .venv/Scripts/python.exe src/pipeline/embed_local.py --max-rows 1000

    # Custom batch size
    .venv/Scripts/python.exe src/pipeline/embed_local.py --batch-size 64

    # Resume interrupted run
    .venv/Scripts/python.exe src/pipeline/embed_local.py --resume
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


def _fmt_duration(seconds: float) -> str:
    """Format seconds as e.g. '2h 14m 30s'."""
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    parts = []
    if h:
        parts.append(f"{h}h")
    if h or m:
        parts.append(f"{m:02d}m" if h else f"{m}m")
    parts.append(f"{s:02d}s")
    return " ".join(parts)


def _gpu_mem() -> str | None:
    """Return a string like '4.2 / 12.0 GB' for current GPU memory, or None."""
    try:
        import torch
        if torch.cuda.is_available():
            used = torch.cuda.memory_allocated() / 1e9
            total = torch.cuda.get_device_properties(0).total_memory / 1e9
            return f"{used:.1f} / {total:.1f} GB"
    except Exception:
        pass
    return None

_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.pipeline.pipeline_config import SENTENCES_PATH  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen3-Embedding-4B"
EMBEDDINGS_ROOT = Path("data/processed/embeddings")
CHECKPOINT_INTERVAL = 10_000
DEFAULT_BATCH_SIZE = 32


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def model_dir_name(model_id: str) -> str:
    """Convert a HuggingFace model ID to a filesystem-safe directory name.

    ``Qwen/Qwen3-Embedding-4B`` -> ``qwen3-embedding-4b``
    ``NovaSearch/stella_en_1.5B_v5`` -> ``stella_en_1.5b_v5``
    """
    # Take the part after the last slash (or the whole string)
    name = model_id.rsplit("/", 1)[-1]
    return name.lower().replace(" ", "_")


def load_model(model_id: str, dtype: str = "auto"):
    """Load a sentence-transformers model and detect its embedding dimension.

    Args:
        model_id: HuggingFace model ID.
        dtype: "auto" (model default), "fp16", or "fp32".
    """
    import torch
    from sentence_transformers import SentenceTransformer

    dtype_map = {
        "fp16": torch.float16,
        "fp32": torch.float32,
        "bf16": torch.bfloat16,
    }

    model_kwargs = {}
    st_kwargs = {}
    if dtype != "auto" and dtype in dtype_map:
        st_kwargs["model_kwargs"] = {"torch_dtype": dtype_map[dtype]}
        print(f"Loading model {model_id} (dtype={dtype}) ...")
    else:
        print(f"Loading model {model_id} ...")

    model = SentenceTransformer(
        model_id, trust_remote_code=True, **st_kwargs,
    )

    # Probe for embedding dimension
    probe = model.encode(["hello"], show_progress_bar=False)
    dims = probe.shape[1]
    print(f"  device:    {model.device}")
    print(f"  dims:      {dims}")
    gpu = _gpu_mem()
    if gpu:
        print(f"  VRAM:      {gpu}")
    return model, dims


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def _checkpoint_path(checkpoint_dir: Path) -> Path:
    return checkpoint_dir / "checkpoint.npz"


def save_checkpoint(
    checkpoint_dir: Path,
    embeddings: np.ndarray,
    progress_idx: int,
    sort_indices: np.ndarray,
) -> None:
    """Save partial embeddings and the index mapping for resume."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        _checkpoint_path(checkpoint_dir),
        embeddings=embeddings[:progress_idx],
        progress_idx=np.array(progress_idx),
        sort_indices=sort_indices,
    )


def load_checkpoint(checkpoint_dir: Path):
    """Load a checkpoint. Returns (partial_embeddings, progress_idx, sort_indices) or None."""
    path = _checkpoint_path(checkpoint_dir)
    if not path.exists():
        return None
    data = np.load(path, allow_pickle=False)
    return (
        data["embeddings"],
        int(data["progress_idx"]),
        data["sort_indices"],
    )


def cleanup_checkpoint(checkpoint_dir: Path) -> None:
    path = _checkpoint_path(checkpoint_dir)
    if path.exists():
        path.unlink()
    # Remove directory if empty
    try:
        checkpoint_dir.rmdir()
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

def embed_sentences(
    model,
    sentences: list[str],
    dims: int,
    batch_size: int,
    checkpoint_dir: Path,
    sort_indices: np.ndarray,
    start_idx: int = 0,
    existing_embeddings: np.ndarray | None = None,
    wall_start: float | None = None,
) -> np.ndarray:
    """Encode sentences in batches with periodic checkpointing.

    Returns a (len(sentences), dims) float32 array in *sorted* order
    (caller is responsible for unsorting).
    """
    n = len(sentences)
    if wall_start is None:
        wall_start = time.time()

    # Pre-allocate or extend from checkpoint
    if existing_embeddings is not None and start_idx > 0:
        embeddings = np.zeros((n, dims), dtype=np.float32)
        embeddings[:start_idx] = existing_embeddings
    else:
        embeddings = np.zeros((n, dims), dtype=np.float32)

    # Ramp down batch size for the longest sentences (last 5% of sorted corpus)
    tail_start = int(n * 0.95)
    tail_batch_size = max(batch_size // 4, 1)

    total_batches = (n + batch_size - 1) // batch_size
    done_batches = start_idx // batch_size
    embed_start = time.time()

    bar = tqdm(
        total=n - start_idx,
        desc="Embedding",
        initial=0,
        unit="sent",
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
    )

    i = start_idx
    while i < n:
        # Use smaller batches for the long-sentence tail
        bs = tail_batch_size if i >= tail_start else batch_size
        end = min(i + bs, n)
        batch = sentences[i:end]

        try:
            vecs = model.encode(batch, show_progress_bar=False, normalize_embeddings=True)
        except (RuntimeError, torch.AcceleratorError) as e:
            if "cuda" not in str(e).lower():
                raise
            # Save checkpoint BEFORE attempting recovery (CUDA context may be dead)
            save_checkpoint(checkpoint_dir, embeddings, i, sort_indices)
            tqdm.write(f"  [CUDA error at {i}-{end}, saved checkpoint at {i:,}]")
            try:
                torch.cuda.empty_cache()
                tqdm.write(f"  [retrying 1-by-1]")
                vecs = np.zeros((end - i, dims), dtype=np.float32)
                for j, s in enumerate(batch):
                    torch.cuda.empty_cache()
                    vecs[j] = model.encode(
                        [s], show_progress_bar=False, normalize_embeddings=True
                    )[0]
            except (RuntimeError, torch.AcceleratorError):
                bar.close()
                tqdm.write(f"  [CUDA context corrupted, cannot recover]")
                tqdm.write(f"  [checkpoint saved at {i:,}/{n:,} — resume with --resume]")
                sys.exit(1)

        embeddings[i:end] = vecs
        bar.update(end - i)
        i = end

        # Update postfix
        elapsed_so_far = time.time() - embed_start
        done_since_start = i - start_idx
        rate = done_since_start / elapsed_so_far if elapsed_so_far > 0 else 0
        remaining = (n - i) / rate if rate > 0 else 0
        bar.set_postfix_str(
            f"{i:,}/{n:,} sent  {rate:.0f} s/s  ETA {_fmt_duration(remaining)}"
        )

        # Checkpoint every CHECKPOINT_INTERVAL sentences
        if (i % CHECKPOINT_INTERVAL < bs) and i < n:
            save_checkpoint(checkpoint_dir, embeddings, i, sort_indices)
            pct = i / n * 100
            wall_elapsed = time.time() - wall_start
            gpu = _gpu_mem()
            gpu_str = f"  VRAM {gpu}" if gpu else ""
            tqdm.write(
                f"  [checkpoint] {i:>10,}/{n:,} ({pct:5.1f}%)  "
                f"elapsed {_fmt_duration(wall_elapsed)}  "
                f"rate {rate:.0f} sent/s  "
                f"ETA {_fmt_duration(remaining)}{gpu_str}"
            )

    bar.close()
    return embeddings


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def save_outputs(
    embeddings: np.ndarray,
    model_id: str,
    dims: int,
    output_dir: Path,
    elapsed: float,
    n_sentences: int,
    source_file: str,
) -> None:
    """Save embeddings.npy and metadata.json."""
    output_dir.mkdir(parents=True, exist_ok=True)

    npy_path = output_dir / "embeddings.npy"
    np.save(npy_path, embeddings)
    print(f"Saved {npy_path}  shape={embeddings.shape}  dtype={embeddings.dtype}")

    throughput = n_sentences / elapsed if elapsed > 0 else 0
    metadata = {
        "model_id": model_id,
        "dimensions": dims,
        "n_sentences": n_sentences,
        "dtype": str(embeddings.dtype),
        "created": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed, 1),
        "throughput_sent_per_sec": round(throughput, 1),
        "source_file": source_file,
    }

    meta_path = output_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2))
    print(f"Saved {meta_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Embed sentences locally with sentence-transformers"
    )
    parser.add_argument(
        "--model", type=str, default=DEFAULT_MODEL,
        help=f"HuggingFace model ID (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--input", type=str, default=str(SENTENCES_PATH),
        help="Path to sentences parquet",
    )
    parser.add_argument(
        "--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
        help=f"Encoding batch size (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--max-rows", type=int, default=0,
        help="Limit to first N rows (0 = all)",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from checkpoint",
    )
    parser.add_argument(
        "--dtype", type=str, default="auto",
        choices=["auto", "fp16", "fp32", "bf16"],
        help="Model precision (default: auto). Use fp16 for large models.",
    )
    args = parser.parse_args()

    wall_start = time.time()

    # ── Header ──
    dir_name = model_dir_name(args.model)
    output_dir = EMBEDDINGS_ROOT / dir_name

    print("=" * 64)
    print("  LOCAL EMBEDDING")
    print("=" * 64)
    print(f"  model:       {args.model}")
    print(f"  output:      {output_dir}/")
    print(f"  batch size:  {args.batch_size}")
    print(f"  dtype:       {args.dtype}")
    print(f"  max rows:    {'all' if args.max_rows == 0 else f'{args.max_rows:,}'}")
    print(f"  resume:      {args.resume}")
    print(f"  started:     {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 64)

    # ── Load sentences ──
    print(f"\nLoading sentences from {args.input} ...")
    sentences_all = pd.read_parquet(args.input)["sentence"]
    if args.max_rows > 0:
        sentences_all = sentences_all.iloc[:args.max_rows]
    n = len(sentences_all)
    print(f"  {n:,} sentences loaded")

    # ── Sort by length for padding efficiency ──
    lengths = sentences_all.str.len().values
    sort_indices = np.argsort(lengths)
    sorted_sentences = sentences_all.iloc[sort_indices].tolist()
    print(f"  length range: {lengths[sort_indices[0]]}-{lengths[sort_indices[-1]]} chars")

    # ── Output directory ──
    checkpoint_dir = output_dir / "_checkpoint"

    # ── Resume handling ──
    start_idx = 0
    existing_embeddings = None

    if args.resume:
        ckpt = load_checkpoint(checkpoint_dir)
        if ckpt is not None:
            existing_embeddings, start_idx, saved_sort = ckpt
            # Verify the sort order matches (same data, same model)
            if len(saved_sort) == n and np.array_equal(saved_sort, sort_indices):
                pct = start_idx / n * 100
                print(f"\nResuming from checkpoint: {start_idx:,} / {n:,} ({pct:.1f}%)")
            else:
                print("\nWARNING: checkpoint sort order doesn't match current data. Starting fresh.")
                start_idx = 0
                existing_embeddings = None
        else:
            print("\nNo checkpoint found. Starting from scratch.")

    # ── Load model ──
    print()
    model, dims = load_model(args.model, dtype=args.dtype)

    # ── Estimated output size ──
    npy_bytes = n * dims * 4  # float32
    print(f"  output size: ~{npy_bytes / 1e9:.1f} GB (float32)")

    # ── Embed ──
    print()
    t0 = time.time()
    embeddings_sorted = embed_sentences(
        model,
        sorted_sentences,
        dims,
        args.batch_size,
        checkpoint_dir,
        sort_indices,
        start_idx=start_idx,
        existing_embeddings=existing_embeddings,
        wall_start=wall_start,
    )
    embed_elapsed = time.time() - t0

    # ── Unsort back to original row order ──
    print("\nReordering to match sentences.parquet row order ...")
    embeddings = np.empty_like(embeddings_sorted)
    embeddings[sort_indices] = embeddings_sorted

    # ── Save ──
    total_elapsed = time.time() - wall_start
    save_outputs(embeddings, args.model, dims, output_dir, embed_elapsed, n, args.input)

    # ── Clean up checkpoint ──
    cleanup_checkpoint(checkpoint_dir)

    # ── Final summary ──
    rate = n / embed_elapsed if embed_elapsed > 0 else 0
    npy_path = output_dir / "embeddings.npy"
    file_mb = npy_path.stat().st_size / 1e6 if npy_path.exists() else 0

    print()
    print("=" * 64)
    print("  DONE")
    print("=" * 64)
    print(f"  sentences:   {n:,}")
    print(f"  dimensions:  {dims}")
    print(f"  embed time:  {_fmt_duration(embed_elapsed)}")
    print(f"  wall time:   {_fmt_duration(total_elapsed)}")
    print(f"  throughput:  {rate:,.0f} sent/s")
    print(f"  file size:   {file_mb:,.0f} MB")
    print(f"  output:      {output_dir}/")
    print("=" * 64)


if __name__ == "__main__":
    main()
