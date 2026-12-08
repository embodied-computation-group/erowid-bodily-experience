"""
Setup script for local embedding inference with Qwen3-Embedding-4B.

Steps:
  1. Reinstall PyTorch with CUDA support (replaces CPU-only build)
  2. Install flash-attn for faster transformer inference
  3. Download the Qwen3-Embedding-4B model to a local cache
  4. Run a quick smoke test to verify GPU inference works

Usage:
    .venv/Scripts/python.exe src/core/setup_local_embeddings.py
    .venv/Scripts/python.exe src/core/setup_local_embeddings.py --skip-install   # model download + test only
    .venv/Scripts/python.exe src/core/setup_local_embeddings.py --test-only      # smoke test only
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

VENV_PIP = str(Path(sys.executable).parent / "pip.exe")
VENV_PYTHON = sys.executable

MODEL_ID = "Qwen/Qwen3-Embedding-4B"


# ---------------------------------------------------------------------------
# Step 1: Install CUDA-enabled PyTorch
# ---------------------------------------------------------------------------
def install_torch_cuda():
    print("=" * 60)
    print("Step 1: Installing PyTorch with CUDA support")
    print("=" * 60)

    # Uninstall CPU-only torch first to avoid conflicts
    subprocess.check_call([
        VENV_PIP, "uninstall", "-y", "torch", "torchvision", "torchaudio",
    ])

    # Install CUDA 12.8 build (compatible with CUDA 12.x drivers)
    subprocess.check_call([
        VENV_PIP, "install",
        "torch", "torchvision", "torchaudio",
        "--index-url", "https://download.pytorch.org/whl/cu128",
    ])

    # Verify
    result = subprocess.run(
        [VENV_PYTHON, "-c",
         "import torch; print(f'torch {torch.__version__}'); "
         "print(f'CUDA: {torch.cuda.is_available()}'); "
         "print(f'Device: {torch.cuda.get_device_name(0)}') if torch.cuda.is_available() else print('NO GPU')"],
        capture_output=True, text=True,
    )
    print(result.stdout)
    if "CUDA: False" in result.stdout or "NO GPU" in result.stdout:
        print("WARNING: CUDA not available after install.")
        print("  Check that NVIDIA drivers are installed and up to date.")
        print("  Run: nvidia-smi")
        return False
    return True


# ---------------------------------------------------------------------------
# Step 2: Install flash-attn (optional, speeds up attention)
# ---------------------------------------------------------------------------
def install_flash_attn():
    print("=" * 60)
    print("Step 2: Installing flash-attn")
    print("=" * 60)

    try:
        subprocess.check_call([
            VENV_PIP, "install", "flash-attn", "--no-build-isolation",
        ])
        print("flash-attn installed successfully.")
        return True
    except subprocess.CalledProcessError:
        print("WARNING: flash-attn install failed.")
        print("  This is optional -- the model will fall back to standard attention.")
        print("  flash-attn requires a C++ compiler and matching CUDA toolkit.")
        return False


# ---------------------------------------------------------------------------
# Step 3: Download model
# ---------------------------------------------------------------------------
def download_model():
    print("=" * 60)
    print(f"Step 3: Downloading {MODEL_ID}")
    print("=" * 60)

    from huggingface_hub import snapshot_download

    path = snapshot_download(
        MODEL_ID,
        ignore_patterns=["*.gguf", "*.onnx"],  # skip formats we don't need
    )
    print(f"  Model cached at: {path}")
    return path


# ---------------------------------------------------------------------------
# Step 4: Smoke test
# ---------------------------------------------------------------------------
def smoke_test():
    print("=" * 60)
    print("Step 4: Smoke test -- embedding sample sentences")
    print("=" * 60)

    import torch
    from sentence_transformers import SentenceTransformer

    print(f"  torch {torch.__version__}, CUDA {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("  ERROR: No CUDA device. Cannot run GPU smoke test.")
        return False

    device = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"  GPU: {device} ({vram:.1f} GB)")

    print(f"\n  Loading {MODEL_ID} ...")
    t0 = time.time()
    model = SentenceTransformer(MODEL_ID, trust_remote_code=True)
    load_time = time.time() - t0
    print(f"  Loaded in {load_time:.1f}s")

    # Memory usage after loading
    alloc = torch.cuda.memory_allocated() / 1024**3
    print(f"  GPU memory used: {alloc:.1f} GB")

    # Test sentences (mix of interoceptive and non-interoceptive)
    sentences = [
        "My heart was pounding so hard I could feel it in my throat.",
        "The room was decorated with colorful tapestries.",
        "A wave of nausea hit me and I had to lie down.",
        "I talked to my friend about the music we were listening to.",
        "My skin felt like it was on fire, every nerve ending tingling.",
        "I decided to go for a walk in the park.",
        "I was so dizzy the whole room was spinning around me.",
        "The trees outside looked incredibly beautiful.",
        "I felt a warmth spreading through my chest and stomach.",
        "We drove to the store to buy some snacks.",
    ]

    print(f"\n  Encoding {len(sentences)} test sentences ...")
    t0 = time.time()
    embeddings = model.encode(sentences, show_progress_bar=False)
    encode_time = time.time() - t0

    print(f"  Shape: {embeddings.shape}")
    print(f"  Dtype: {embeddings.dtype}")
    print(f"  Time:  {encode_time:.3f}s ({len(sentences)/encode_time:.0f} sent/s)")

    # Quick similarity check -- interoceptive sentences should cluster
    from sklearn.metrics.pairwise import cosine_similarity
    sims = cosine_similarity(embeddings)

    print(f"\n  Similarity sanity check:")
    # Interoceptive: indices 0, 2, 4, 6, 8
    # Non-interoceptive: indices 1, 3, 5, 7, 9
    intero_idx = [0, 2, 4, 6, 8]
    non_idx = [1, 3, 5, 7, 9]

    intra_intero = sims[intero_idx][:, intero_idx]
    intra_non = sims[non_idx][:, non_idx]
    cross = sims[intero_idx][:, non_idx]

    # Exclude diagonal for intra-group
    import numpy as np
    mask = ~np.eye(5, dtype=bool)
    avg_intero = intra_intero[mask].mean()
    avg_non = intra_non[mask].mean()
    avg_cross = cross.mean()

    print(f"    Intero-intero avg sim:     {avg_intero:.3f}")
    print(f"    Non-intero avg sim:        {avg_non:.3f}")
    print(f"    Cross-group avg sim:       {avg_cross:.3f}")
    sep = avg_intero - avg_cross
    print(f"    Separation (intra-cross):  {sep:+.3f} {'(good)' if sep > 0.02 else '(weak)'}")

    # Throughput benchmark -- 1000 sentences
    print(f"\n  Throughput benchmark (1000 sentences) ...")
    bench_sentences = sentences * 100  # 1000 sentences
    t0 = time.time()
    _ = model.encode(bench_sentences, batch_size=32, show_progress_bar=False)
    bench_time = time.time() - t0
    throughput = len(bench_sentences) / bench_time

    print(f"    {len(bench_sentences)} sentences in {bench_time:.1f}s")
    print(f"    Throughput: {throughput:.0f} sent/s")
    print(f"    Estimated time for 2.1M sentences: {2_100_000 / throughput / 3600:.1f} hours")

    print(f"\n  Smoke test passed.")
    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Setup local embedding inference")
    parser.add_argument("--skip-install", action="store_true",
                        help="Skip pip installs, just download model and test")
    parser.add_argument("--test-only", action="store_true",
                        help="Only run the smoke test (assumes everything is installed)")
    args = parser.parse_args()

    if args.test_only:
        smoke_test()
        return

    if not args.skip_install:
        cuda_ok = install_torch_cuda()
        if not cuda_ok:
            print("\nFix CUDA installation before continuing.")
            return
        install_flash_attn()

    download_model()
    smoke_test()
    print("\n" + "=" * 60)
    print("Setup complete. Ready for local embedding.")
    print("=" * 60)


if __name__ == "__main__":
    main()
