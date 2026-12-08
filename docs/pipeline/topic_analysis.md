# Topic Analysis Pipeline

BERTopic-based topic modeling of interoceptive sentences from Erowid trip reports.

## Overview

Three scripts form the topic analysis pipeline:

1. **`src/analysis/topic_analysis.py`** — Fits a BERTopic model on classified interoceptive sentences using pre-computed embeddings. Exports topic assignments, summaries, and drug-class cross-tabulations.
2. **`src/analysis/topic_reduce_llm.py`** — Loads an already-fitted BERTopic model and uses the project's 10 interoceptive domains to guide single-pass topic merging. Classifies topics by body system, then merges only within each domain.
3. **`src/visualization/topic_figures.py`** — Generates publication-quality static figures (PNG + PDF) and interactive HTML explorers from the analysis outputs.

### Prerequisites

| Artifact | Source | Path |
|----------|--------|------|
| Classified sentences | `classify.py` | `data/processed/classified_sentences.parquet` |
| Embeddings | `embed_local.py` | `data/processed/embeddings/qwen3-embedding-4b/embeddings.npy` |
| Drug class map | `pipeline_config.py` | `src/pipeline/pipeline_config.py` |

Both scripts assume embeddings and classified sentences are row-aligned (same order, same count).

---

## Script 1: Topic Analysis

### Usage

```bash
# Dev smoke test (5K subsample)
.venv/Scripts/python.exe src/analysis/topic_analysis.py --sample 5000 --run-name smoke-test

# Full run (~202K interoceptive sentences)
.venv/Scripts/python.exe src/analysis/topic_analysis.py

# Full run with POS filtering disabled (baseline comparison)
.venv/Scripts/python.exe src/analysis/topic_analysis.py --run-name baseline --no-pos

# Custom parameters
.venv/Scripts/python.exe src/analysis/topic_analysis.py --min-topic-size 200 --nr-topics 30
```

### CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--classified` | `data/processed/classified_sentences.parquet` | Path to classified sentences parquet |
| `--embeddings` | `data/processed/embeddings/qwen3-embedding-4b/embeddings.npy` | Path to embeddings .npy file |
| `--output` | `results/topic_analysis/<model_name>/` | Output directory |
| `--run-name` | *(none)* | Custom output subdirectory name (overrides model name) |
| `--min-topic-size` | 100 | HDBSCAN `min_cluster_size` |
| `--n-neighbors` | 15 | UMAP `n_neighbors` |
| `--n-components` | 10 | UMAP internal dimensions for clustering |
| `--min-dist` | 0.0 | UMAP `min_dist` |
| `--min-samples` | 10 | HDBSCAN `min_samples` |
| `--min-df` | 10 | CountVectorizer `min_df` (auto-capped to 2 for small corpora) |
| `--nr-topics` | 0 | Reduce to N topics after fitting; 0 = no reduction |
| `--sample` | 0 | Subsample N sentences for dev; 0 = use all |
| `--no-pos` | *(off)* | Disable POS-tag filtering; use raw c-TF-IDF labels |
| `--seed` | 42 | Random seed |

### Pipeline Steps

1. **Load sentences** — Reads `classified_sentences.parquet`, filters to rows where `is_interoceptive & ~exclude_nondrug & ~exclude_few_sentences`. Records global row indices for embedding alignment.
2. **Load embeddings** — Memory-maps the full .npy file, extracts only the rows matching global indices into a dense float32 array.
3. **Add drug class** — Joins the report-level drug class from `data/processed/report_classes.parquet` via `pipeline_config.apply_report_classes()` ("Excluded" reports are kept in the topic model and dropped by every class analysis).
4. **Build BERTopic model**:
   - **UMAP** reduces from embedding dim (2560) to `n_components` (default 10) using cosine metric.
   - **HDBSCAN** clusters in this reduced space using euclidean metric. (Standard practice: UMAP output is Euclidean-interpretable.)
   - **CountVectorizer** with English stop words, unigrams + bigrams.
   - **PartOfSpeech** representation (spaCy `en_core_web_sm`) filters c-TF-IDF words by POS tag, keeping nouns and adjectives. Suppresses narrative verbs ("felt", "started") and surfaces body-specific terms ("nausea", "heart", "chest"). Disabled with `--no-pos`.
5. **Fit topics** — `model.fit_transform(sentences, embeddings)`. Optionally calls `model.reduce_topics()` if `--nr-topics` is set.
6. **2D UMAP** — Separate UMAP reduction (2 components, min_dist=0.3, cosine) for scatter plots.
7. **Summaries** — Topic summary table and drug-class cross-tabulations.
8. **Save** — All artifacts to output directory.

### Architecture Notes

**Why cosine UMAP + euclidean HDBSCAN?** UMAP with `metric="cosine"` constructs a graph in the original high-dimensional space using cosine similarity, then optimizes a low-dimensional embedding where Euclidean distances approximate the manifold structure. HDBSCAN operates on this output space, where euclidean is the appropriate metric.

**Why PartOfSpeech instead of KeyBERTInspired?** KeyBERTInspired requires the document embedding model at inference time to compute cosine similarity between topic and candidate-word embeddings. Since we use pre-computed Qwen3-Embedding-4B embeddings (2560d), substituting a different model (e.g., MiniLM at 384d) creates a dimension mismatch. PartOfSpeech achieves a similar goal (better topic labels) without requiring embeddings.

### Outputs

All saved to `results/topic_analysis/<run-name>/`:

| File | Description |
|------|-------------|
| `topic_model/` | Serialized BERTopic model (safetensors + c-TF-IDF) |
| `sentences_with_topics.parquet` | Full DataFrame with `topic`, `umap_x`, `umap_y` columns |
| `embeddings_2d.npy` | (N, 2) float32 UMAP coordinates |
| `topic_summary.csv` | topic_id, name, count, top_words, word_scores |
| `drug_class_topic_counts.csv` | Drug class x topic cross-tab (raw counts) |
| `drug_class_topic_proportions.csv` | Drug class x topic cross-tab (row-normalized) |
| `run_config.json` | All CLI args, timestamp, sentence count, topic count, elapsed time |

### Memory

| Stage | Estimate |
|-------|----------|
| Full embeddings .npy (mmap) | 21.5 GB on disk, minimal RAM |
| Dense interoceptive subset | ~202K x 2560 x 4B = ~2 GB |
| Peak (UMAP + HDBSCAN intermediates) | ~6-8 GB |

---

## Script 2: LLM Topic Reduction (Domain-Guided)

Standalone post-processing step that loads a fitted BERTopic model and uses the project's 10 interoceptive domains to guide topic merging. Two-step approach: first classify topics by body system, then merge only within each domain. No re-fitting required.

### Usage

```bash
# Default: domain-guided reduction
.venv/Scripts/python.exe src/analysis/topic_reduce_llm.py \
    --input results/topic_analysis/pos-repr/

# Custom output directory
.venv/Scripts/python.exe src/analysis/topic_reduce_llm.py \
    --input results/topic_analysis/pos-repr/ --output results/topic_analysis/llm-v2/
```

### CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--input` | *(required)* | Path to a topic_analysis.py run directory (must contain `topic_model/` and `sentences_with_topics.parquet`) |
| `--output` | `<input>/llm_reduced/` | Output directory for reduced model + artifacts |
| `--model` | `gpt-4.1-mini` | OpenAI model for LLM calls |
| `--seed` | 42 | Random seed |

### How It Works

**Step 1 — Domain Assignment** (single LLM call):
1. Loads the 10 predefined interoceptive domain definitions from `results/domain_definitions/interoceptive_domains.json`.
2. Formats all topics (ID, sentence count, top-10 words) into a single prompt.
3. The LLM classifies each topic into one of 10 body-system domains or `non_interoceptive` (drug-specific, route-of-administration, timing topics).
4. Validates all assignments; missing topics default to `non_interoceptive`.

**Step 2 — Within-Domain Merge** (one LLM call per domain):
5. For each domain with 3+ topics, asks the LLM which topics are truly redundant (same body sensation, not merely related).
6. Domains with ≤2 topics are left as-is. `non_interoceptive` topics are never merged.
7. Validates merge groups (deduplication, ID existence, no cross-group overlap).
8. Executes a single `model.merge_topics()` call with all validated groups.

**Key constraints:**
- Topics in different domains can never be merged (structurally impossible).
- Single-pass (no iterative collapse).
- Drug-identity topics go to `non_interoceptive` and are never merged with symptom topics.

### Outputs

Saved to `--output` directory (default `<input>/llm_reduced/`):

| File | Description |
|------|-------------|
| `topic_model/` | Updated serialized BERTopic model (post-merge) |
| `sentences_with_topics.parquet` | Updated DataFrame with `topic` and `intero_domain` columns |
| `topic_summary.csv` | Rebuilt topic summary with `domain` column |
| `drug_class_topic_counts.csv` | Rebuilt cross-tab |
| `drug_class_topic_proportions.csv` | Rebuilt cross-tab |
| `reduction_config.json` | Full metadata: domain assignments, per-domain merge groups, final counts |

The `intero_domain` column maps each topic to its interoceptive domain, enabling downstream analysis like "proportion of cardiac interoception by drug class."

The output directory is compatible with `topic_figures.py` — 2D UMAP coordinates are preserved in `sentences_with_topics.parquet` from the input run.

### Visualization

```bash
.venv/Scripts/python.exe src/visualization/topic_figures.py \
    --input results/topic_analysis/pos-repr/llm_reduced/
```

---

## Script 3: Visualization

### Usage

```bash
# Default: reads from qwen3-embedding-4b results
.venv/Scripts/python.exe src/visualization/topic_figures.py

# Specific run
.venv/Scripts/python.exe src/visualization/topic_figures.py --input results/topic_analysis/baseline/

# Static only (no interactive HTMLs)
.venv/Scripts/python.exe src/visualization/topic_figures.py --no-interactive
```

### CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--input` | `results/topic_analysis/qwen3-embedding-4b/` | Input directory from topic_analysis.py |
| `--output` | `<input>/figures/` | Output directory for figures |
| `--dpi` | 300 | Resolution for PNG output |
| `--top-n-topics` | 20 | Number of topics to show in charts |
| `--sample-scatter` | 50000 | Max points for scatter plots |
| `--no-interactive` | *(off)* | Skip interactive HTML generation |

### Static Figures (PNG + PDF)

| Figure | File | Description |
|--------|------|-------------|
| 1 | `fig1_topic_barchart` | Horizontal bars, top 20 topics labeled with top words + counts |
| 2 | `fig2_umap_by_topic` | 2D UMAP scatter, colored by topic (top 20 distinct, rest gray) |
| 3 | `fig3_umap_by_drug_class` | 2D UMAP scatter, colored by drug class (canonical palette) |
| 4 | `fig4_drug_topic_heatmap` | Drug class x topic heatmap, z-score normalized (RdBu_r diverging), cell values show raw proportions |
| 5 | `fig5_topic_hierarchy` | Dendrogram from BERTopic hierarchical clustering (HTML + static) |

### Interactive HTMLs

| File | Description |
|------|-------------|
| `umap_interactive.html` | Plotly UMAP scatter with hover (sentence, drug, topic) |
| `topic_explorer.html` | Browse topics: keyword filter, top words, sample sentences, drug class breakdown bars |

### Style

- Matplotlib style: `seaborn-v0_8-whitegrid`
- Font: Arial / DejaVu Sans
- Drug class palette: `DRUG_CLASS_COLORS` in `src/core/style.py`
- Scatter: s=1.5, alpha=0.3, rasterized, 50K subsample
- Heatmap: z-score within each topic column, "Other" class excluded

---

## Comparing Runs

Use `--run-name` to isolate outputs and compare configurations:

```bash
# Baseline: c-TF-IDF only
.venv/Scripts/python.exe src/analysis/topic_analysis.py --run-name baseline --no-pos

# POS-filtered labels
.venv/Scripts/python.exe src/analysis/topic_analysis.py --run-name pos-repr

# Visualize each
.venv/Scripts/python.exe src/visualization/topic_figures.py --input results/topic_analysis/baseline/
.venv/Scripts/python.exe src/visualization/topic_figures.py --input results/topic_analysis/pos-repr/
```

Each run's `run_config.json` records the full parameter set for reproducibility.
