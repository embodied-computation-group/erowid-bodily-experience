# Embedding Model Comparison for Interoceptive Classification

> **Status:** Qwen3-Embedding-4B remains the primary pipeline; the 8B model was subsequently run on the full corpus for the robustness replication (`src/analysis/pipeline_comparison.py`, outputs in `results/pipeline_comparison/`).

Evaluating local open-weights embedding models for embedding 2.1M Erowid
sentences on a single RTX 3090 (24 GB VRAM).

**Task:** Binary classification (interoceptive vs. non-interoceptive) using
logistic regression trained on 20K LLM-labeled embeddings.

---

## Candidate Models

### 1. NVIDIA llama-embed-nemotron-8b

| Spec | Value |
|------|-------|
| **HuggingFace** | `nvidia/llama-embed-nemotron-8b` |
| **Parameters** | 7.5 B |
| **Dimensions** | 4096 |
| **Max seq length** | 32,768 |
| **Architecture** | Llama-3.1-8B with bi-directional attention |
| **VRAM (BF16)** | ~16 GB |
| **License** | NVIDIA NSCL v1 (non-commercial / research) |

**MTEB (multilingual v2):** #1 overall (69.46 mean across 1,038 languages).
English-specific classification/clustering scores not broken out on the card.

**Instruction format:** Queries require `Instruct: {task}\nQuery: {text}`;
documents are plain text.

**Pros:** Top of the multilingual leaderboard; high retrieval scores.
**Cons:** Non-commercial license. ~16 GB VRAM leaves limited room for batching.
Slower throughput (~50-150 sent/s). English classification benchmarks not
separately reported.

---

### 2. Qwen3-Embedding-8B

| Spec | Value |
|------|-------|
| **HuggingFace** | `Qwen/Qwen3-Embedding-8B` |
| **Parameters** | 8 B |
| **Dimensions** | 32-4096 (Matryoshka) |
| **Max seq length** | 32,768 |
| **Architecture** | Qwen3-8B-Base, 36 layers |
| **VRAM (BF16)** | ~16 GB |
| **License** | Apache 2.0 |

**MTEB English v2:**

| Metric | Score |
|--------|------:|
| Overall | 75.22 |
| Classification | **90.43** |
| STS | 88.58 |
| Retrieval | 69.44 |

**Instruction format:** `Instruct: {task}\nQuery:{text}` for queries; plain
text for documents. Instructions in English even for multilingual tasks.

**Pros:** Highest English classification score (90.4). Matryoshka support lets
you test smaller dimensions. Apache 2.0 license. 100+ languages.
**Cons:** ~16 GB VRAM, limited batch sizes. Estimated 4-12 hours for 2.1M
sentences. Marginal gain over the 4B variant (+0.6 classification) at double
the compute.

---

### 3. Qwen3-Embedding-4B (recommended)

| Spec | Value |
|------|-------|
| **HuggingFace** | `Qwen/Qwen3-Embedding-4B` |
| **Parameters** | 4 B |
| **Dimensions** | 32-2560 (Matryoshka) |
| **Max seq length** | 32,768 |
| **Architecture** | Qwen3-4B-Base, 36 layers |
| **VRAM (BF16)** | ~8 GB |
| **License** | Apache 2.0 |

**MTEB English v2:**

| Metric | Score |
|--------|------:|
| Overall | 74.60 |
| Classification | **89.84** |
| Clustering | 57.51 |
| STS | 88.72 |
| Retrieval | 68.46 |

**Instruction format:** Same as 8B (`Instruct: {task}\nQuery:{text}`).

**Pros:** Classification within 0.6 points of the 8B at half the VRAM. Leaves
16 GB free for batching on a 3090 -- roughly 2x throughput vs. 8B. Estimated
2-6 hours for 2.1M sentences. Apache 2.0 license. Matryoshka support.
**Cons:** Still a multi-hour job. Requires `transformers >= 4.51.0`.

---

### 4. stella_en_1.5B_v5 (fast alternative)

| Spec | Value |
|------|-------|
| **HuggingFace** | `NovaSearch/stella_en_1.5B_v5` |
| **Parameters** | 1.5 B |
| **Dimensions** | 256-8192 (Matryoshka); **1024 recommended** |
| **Max seq length** | 512 |
| **Architecture** | gte-Qwen2-1.5B-instruct (distilled) |
| **VRAM (BF16)** | ~3 GB |
| **License** | MIT |

**MTEB English v2 (from Qwen3 paper comparison):**

| Metric | Score |
|--------|------:|
| Overall | 69.43 |
| Classification | **89.38** |
| Clustering | 57.06 |

**Instruction format:** `Instruct: Retrieve semantically similar text.\nQuery:
{text}` for similarity; plain text for documents. Uses `prompt_name="s2p_query"`
or `prompt_name="s2s_query"` in sentence-transformers.

**Pros:** Classification nearly identical to the 8B models (89.4 vs 90.4) at
1/5 the parameters. Only 3 GB VRAM -- the 3090 can run batch sizes of 64+.
Estimated 44 min to 2 hours for 2.1M sentences. Native sentence-transformers
support. MIT license.
**Cons:** Max sequence length of 512 tokens (may truncate long sentences, though
most Erowid sentences are well under this). Lower retrieval scores (not relevant
to our task).

---

## Comparison Summary

| Model | Params | Dims | Classification | Clustering | VRAM | Est. time (2.1M) | License |
|-------|-------:|-----:|---------------:|-----------:|-----:|------------------:|---------|
| Qwen3-Embedding-8B | 8 B | 4096 | **90.43** | 58.57 | 16 GB | 4-12 h | Apache 2.0 |
| Qwen3-Embedding-4B | 4 B | 2560 | 89.84 | 57.51 | 8 GB | 2-6 h | Apache 2.0 |
| llama-embed-nemotron-8b | 7.5 B | 4096 | -- | -- | 16 GB | 4-12 h | Non-commercial |
| stella_en_1.5B_v5 | 1.5 B | 1024 | 89.38 | 57.06 | 3 GB | 1-2 h | MIT |

---

## Recommendation

**Qwen3-Embedding-4B** is the best balance for this project:

- Classification score (89.8) is effectively equivalent to the 8B (90.4) --
  the 0.6 point difference will not matter for binary logistic regression
  with 20K training labels.
- At ~8 GB VRAM it leaves 16 GB for batching, roughly doubling throughput
  vs. the 8B variant.
- Apache 2.0 license allows unrestricted use in publications.
- Matryoshka support means we can test smaller dimension cuts (e.g., 1024)
  without re-embedding.

**stella_en_1.5B_v5** is worth running as a speed comparison -- its
classification score is within 0.5 points of the 4B and it would finish
5-10x faster. If classification accuracy is comparable on our held-out test
set, the faster model wins.

**llama-embed-nemotron-8b** is excluded due to its non-commercial license.

---

## Throughput Optimization Notes

- **Sort sentences by length** before encoding to minimize padding.
- Use **BF16 precision** (all models support it natively).
- For sentence-transformers: `model.encode(sentences, batch_size=N, show_progress_bar=True, device='cuda')`.
- Save embeddings incrementally (e.g., per 100K sentences) to avoid losing
  progress.
- Flash Attention 2 recommended for the Qwen models (`pip install flash-attn`).

---

## References

- [MTEB Leaderboard](https://huggingface.co/spaces/mteb/leaderboard)
- [Qwen3 Embedding paper (arXiv:2506.05176)](https://arxiv.org/html/2506.05176v1)
- [stella distillation paper (arXiv:2412.19048)](https://arxiv.org/abs/2412.19048)
- [NVIDIA Nemotron report (arXiv:2511.07025)](https://arxiv.org/abs/2511.07025)
