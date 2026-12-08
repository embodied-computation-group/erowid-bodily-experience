# Qwen 3.5 Model Upgrade

Testing upgrades from current Qwen3 models to Qwen 3.5 for improved labeling, plus Qwen3-Embedding-8B for embeddings.

## Current Pipeline

| Step | Model | Notes |
|------|-------|-------|
| Embeddings | Qwen3-Embedding-4B (2560d) | 624 sent/s, ~56 min for 2.1M |
| LLM labeling | gpt-4.1-mini (API) | 20K sample, Rathje-style prompt |
| Classification | LogisticRegression | Trained on labeled embeddings |

## Embedding Upgrade: Qwen3-Embedding-8B

Qwen3.5 does not have dedicated embedding models. The embedding family tops out at **Qwen3-Embedding-8B** (MTEB #1 multilingual). This is a drop-in replacement.

| Metric | 4B (current) | 8B (fp16) |
|--------|-------------|-----------|
| Dimensions | 2560 | 4096 |
| Throughput | 624 sent/s | 109 sent/s |
| Full corpus time | ~56 min | ~5.3 hrs |
| VRAM | ~8 GB | ~16 GB |

**Important**: The 8B model must be loaded in fp16 (`--dtype fp16`). In fp32 it exceeds 24 GB VRAM and falls back to CPU (~1.2 sent/s, unusable).

```bash
.venv/Scripts/python.exe src/pipeline/embed_local.py \
    --model Qwen/Qwen3-Embedding-8B --dtype fp16
```

## Labeling Upgrade: Qwen3.5-27B (GGUF)

### Setup

Requires the **JamePeng fork** of llama-cpp-python (v0.3.30+). The official `abetlen/llama-cpp-python` on PyPI (v0.3.16) does not support Qwen3.5.

```bash
# Download pre-built CUDA wheel from JamePeng releases:
# https://github.com/JamePeng/llama-cpp-python/releases
# Look for: llama_cpp_python-*+cu128*-cp310-cp310-win_amd64.whl
gh release download v0.3.32-cu128-Basic-win-20260308 \
    --repo JamePeng/llama-cpp-python \
    --pattern "*cu128*cp310*win_amd64.whl" \
    --dir ~/Downloads

.venv/Scripts/python.exe -m pip install --force-reinstall ~/Downloads/llama_cpp_python-*.whl
```

Also requires CUDA Toolkit 12.8 installed so that CUDA runtime DLLs are available at runtime. The test script adds the CUDA bin directory to PATH automatically.

### GGUF Model

Using Unsloth's dynamic 4-bit quantization: `unsloth/Qwen3.5-27B-GGUF` (`UD-Q4_K_XL`, 16.4 GB).

### Disabling Thinking Mode

Qwen3.5-27B has thinking/reasoning enabled by default. For binary classification, thinking mode wastes tokens. The workaround is to pre-fill the assistant turn with an empty think block:

```python
prompt = (
    f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
    f"<|im_start|>user\n{sentence}<|im_end|>\n"
    f"<|im_start|>assistant\n<think>\n</think>\n"
)

resp = model.create_completion(
    prompt=prompt,
    max_tokens=5,
    temperature=0.0,
    stop=["<|im_end|>", "<|endoftext|>"],
)
```

This produces clean `0` or `1` output without thinking preamble.

### Test Results (n=20)

| Metric | Value |
|--------|-------|
| VRAM | ~17 GB / 24 GB |
| Load time | 8s |
| Speed | 4.82 s/sentence |
| Valid labels | 20/20 (100%) |
| Agreement with gpt-4.1-mini | **17/20 (85%)** |
| 20K sample ETA | ~27 hrs |

> **Superseded by the full run.** The 85% figure above is from the n=20 smoke test only and should not be quoted. On the full 20,000-sentence stratified sample, Qwen3.5-27B agreed with gpt-4.1-mini on **96.3%** of labels (19,266 / 20,000; Cohen's kappa = 0.802, "almost perfect"), with near-identical positive rates (GPT 10.3%, Qwen 10.4%) and symmetric disagreements. See `src/analysis/pipeline_comparison.py` and `results/pipeline_comparison/`.

The 3 disagreements were all sentences where gpt-4.1-mini labeled interoceptive (1) but Qwen3.5 labeled non-interoceptive (0). Manual review suggests Qwen3.5 was more accurate in these cases.

### Potential speedups

- **35B-A3B MoE variant**: Only 3B active params per token — potentially much faster inference at similar quality.
- **Batch processing / continuous batching**: Not yet tested.
- **Flash-linear-attention + causal-conv1d**: Required for fast bitsandbytes/transformers path (Qwen3.5 uses hybrid Mamba+Attention architecture).

## Files

| File | Purpose |
|------|---------|
| `src/pipeline/embed_local.py` | Embedding pipeline (now supports `--dtype` flag) |
| `src/pipeline/test_qwen35_labeling.py` | GGUF labeling test script |
| `src/core/labeling_prompts.py` | Rathje-style prompt (unchanged) |
