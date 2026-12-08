# Embedding & Classification Pipeline

Embed, label, and classify 2.1M sentences for interoception detection on the full 40K-report Erowid corpus.

## Overview

Three standalone scripts replace the monolithic `run_pipeline.py` used for the pilot study. They are designed to run independently and resume from interruptions.

| Script | Purpose | Cost | Runtime |
|--------|---------|------|---------|
| `embed_local.py` | Embed all 2.1M sentences locally on GPU | $0 | ~56 min (GPU) |
| `label_sample.py` | Label 20K stratified sample with gpt-4.1-mini via Batch API | ~$0.15 | Batch API turnaround |
| `classify.py` | Train classifier, apply to all sentences | $0 | Needs ~26 GB RAM |

`embed_local.py` runs Qwen3-Embedding-4B on a local CUDA GPU (~624 sentences/sec) and produces 2560-dimensional embeddings. This is the embedding used for all results.

`embed_local.py` and `label_sample.py` can run in parallel. `classify.py` requires embeddings and labels to both complete first.

---

## Prerequisites

- Python virtual environment with project dependencies installed
- `data/processed/sentences.parquet` (2,099,215 rows) produced by `reports_to_sentences.py`
- ~30 GB free disk space for embedding `.npy` files and intermediate files
- ~26 GB free RAM for the classification step
- **For local embeddings:** CUDA GPU + PyTorch with CUDA (run `src/core/setup_local_embeddings.py` once)
- **For labeling:** `OPENAI_API_KEY` set in environment or `.env` file

All commands below assume the working directory is the project root.

---

## Shared configuration

Constants are defined once in `src/pipeline/pipeline_config.py`:

| Constant | Value | Notes |
|----------|-------|-------|
| `DEFAULT_MODEL` (local) | `Qwen/Qwen3-Embedding-4B` | 2,560-dim embeddings, used for current results |
| `LABELING_MODEL` | `gpt-4.1-mini` | Binary interoception labeling |
| `CLASSIFICATION_THRESHOLD` | `0.75` | Conservative; prioritises precision |
| `MIN_SENTENCES_PER_REPORT` | `5` | Reports below this are flagged |
| `NONDRUG_KEYS` | 16 values | dreams, meditation, yoga, breathwork, fasting, etc. |
| `DRUG_CLASS_MAP` | 140 entries | Canonical drug-to-class mapping |

The `drug_key` column in `sentences.parquet` uses mixed case (e.g. `Mushrooms`, `LSD`). Key lookups normalise to lowercase (`is_nondrug()`; `DRUG_CLASS_MAP`). Drug class is report-level: `src/pipeline/build_report_classes.py` writes `data/processed/report_classes.parquet` and analyses join it on `exp_id` with `pipeline_config.apply_report_classes()` (harmala co-substance rule and excluded vaults).

---

## Step 1: Embed sentences

Embeddings are computed locally on a GPU; this path produced all results.

### Local GPU (`embed_local.py`)

Embeds all 2.1M sentences using a local transformer model on a CUDA GPU. No API key or network access required.

#### Prerequisites

- CUDA-capable GPU with sufficient VRAM (tested with Qwen3-Embedding-4B, ~4B parameters)
- PyTorch with CUDA support (run `src/core/setup_local_embeddings.py` for one-time environment setup)

#### Full run

```bash
.venv/Scripts/python.exe src/pipeline/embed_local.py
```

Loads the model, encodes all sentences in batches with checkpointing, and writes the output `.npy` file. Sentences are sorted by length before encoding (shorter sentences first) to maximise GPU throughput, then unshuffled back to original row order.

#### CLI options

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `Qwen/Qwen3-Embedding-4B` | HuggingFace model ID |
| `--input` | `data/processed/sentences.parquet` | Input sentences |
| `--batch-size` | `32` | Encoding batch size (ramped down to `batch_size/4` for the longest 5% of sentences) |
| `--max-rows` | `0` (all) | Limit to first N rows (for testing) |
| `--resume` | off | Resume from checkpoint |

#### Efficiency features

- **Length-sorted batching:** Sentences are sorted by length before encoding. The first 95% use the full batch size; the longest 5% use `batch_size / 4` to avoid GPU OOM errors.
- **Checkpointing:** Progress is saved every 10,000 sentences to `data/processed/embeddings/<model>/_checkpoint/checkpoint.npz`. Use `--resume` to continue after interruption.
- **CUDA error recovery:** If a batch fails with a CUDA error, the script clears the cache and retries encoding sentence-by-sentence.

#### Output

| File | Size | Description |
|------|------|-------------|
| `data/processed/embeddings/qwen3-embedding-4b/embeddings.npy` | ~21.5 GB | float32, shape `(2099215, 2560)` |
| `data/processed/embeddings/qwen3-embedding-4b/metadata.json` | ~300 B | Model ID, dimensions, timing, throughput |

#### Verification

```python
import numpy as np
arr = np.load("data/processed/embeddings/qwen3-embedding-4b/embeddings.npy", mmap_mode="r")
assert arr.shape == (2099215, 2560)
assert arr.dtype == np.float32
assert not np.any(np.isnan(arr[:1000]))
norms = np.linalg.norm(arr[:1000], axis=1)
assert np.all(norms > 0)
```

---

## Step 2: Label sample (`label_sample.py`)

Draws a stratified sample of 20,000 sentences and labels each with a binary interoception judgment via gpt-4.1-mini. Two execution modes:

| Mode | Command | Cost (20K) | Turnaround | Use case |
|------|---------|-----------|------------|----------|
| **Batch** | `run` | ~$0.15 | 30 min - 24 hr | Production runs, cheapest |
| **Sync** | `sync` | ~$0.30 | ~100 min | Prompt iteration, live progress |

### Batch mode (recommended for production)

```bash
.venv/Scripts/python.exe src/pipeline/label_sample.py run
```

This executes: sample -> submit -> poll -> retrieve. The Batch API has a 24-hour completion window but small jobs (20K lightweight calls) often finish much sooner.

### Synchronous mode

```bash
.venv/Scripts/python.exe src/pipeline/label_sample.py sync
```

Labels one sentence at a time with a tqdm progress bar. Checkpoints every 100 rows. Resume after interruption:

```bash
.venv/Scripts/python.exe src/pipeline/label_sample.py sync --resume
```

Useful for prompt development -- you can Ctrl-C early, inspect partial results, tweak the prompt, and resume or restart.

### Batch step-by-step

Use individual subcommands for more control over the batch flow.

#### 2a. Draw stratified sample

```bash
.venv/Scripts/python.exe src/pipeline/label_sample.py sample
```

Saves `data/processed/label_batch/sample.parquet`.

#### 2b. Preview (dry run, no API calls)

```bash
.venv/Scripts/python.exe src/pipeline/label_sample.py sample --dry-run
```

Expected output:

```
Filtering sampling pool:
  after excluding non-drug keys: 2,066,399  (removed 32,816)
  after min-sentences filter:    2,065,308  (removed 1,091)

Drawing stratified sample (n=20,000) ...

  Sampling allocation (20,000 total):
    Psychedelic     7,591  (pop 789,850)
    Other           6,498  (pop 676,004)
    Cannabinoid     1,527  (pop 158,852)
    Dissociative      955  (pop 99,330)
    Stimulant         906  (pop 94,290)
    Empathogen        814  (pop 84,729)
    Depressant        733  (pop 76,217)
    Opioid            505  (pop 52,539)
    Deliriant         471  (pop 48,994)
```

#### 2c. Submit batch job

```bash
.venv/Scripts/python.exe src/pipeline/label_sample.py submit
```

- Writes a single JSONL file (20K lines) with chat completion requests
- Each line has the format:
  ```json
  {"custom_id":"lbl-000000","method":"POST","url":"/v1/chat/completions","body":{"model":"gpt-4.1-mini","messages":[...],"temperature":0,"max_tokens":5}}
  ```
- Uploads to OpenAI Files API and creates a batch job
- Records batch ID in `data/processed/label_batch/state.json`

#### 2d. Check status

```bash
.venv/Scripts/python.exe src/pipeline/label_sample.py status
```

#### 2e. Retrieve results

```bash
.venv/Scripts/python.exe src/pipeline/label_sample.py retrieve
```

- Downloads the result JSONL
- Parses each response, extracts the "0" or "1" label
- Joins labels back to the sample DataFrame
- Saves final output to `data/processed/llm_labels.parquet`

### Sampling strategy

1. Exclude sentences from non-drug reports (`NONDRUG_KEYS`: dreams, meditation, yoga, breathwork, sleep deprivation, fever, endogenous, humor)
2. Exclude sentences from reports with fewer than 5 sentences
3. Map each `drug_key` to a drug class via `DRUG_CLASS_MAP` (unmapped keys become "Other")
4. Allocate proportionally to class population, with a floor of 50 per class
5. Record the original DataFrame row index as `idx` (used by `classify.py` to look up embeddings)

### Labeling prompt

The labeling prompt (`INTEROCEPTION_PROMPT` in `src/core/labeling_prompts.py`):

```
Task: Decide whether the text contains interoceptive content.

Definition:
Interoceptive content refers to perception, attention, or interpretation
of internal bodily signals (e.g., heartbeat, breathing changes, gut
sensations, temperature changes, dizziness, pain, muscle tension, fatigue,
nausea), described as directly felt bodily sensations.

Count only explicit, literal bodily sensations. Do not count:
- metaphorical or symbolic body language
- emotions without described bodily sensation
- general drug-state or intensity descriptions without a bodily signal

Instructions:
Answer only with a single number:
1 = interoceptive content is present
0 = interoceptive content is absent
```

See `src/core/labeling_prompts.py`.

### CLI options

| Flag | Default | Description |
|------|---------|-------------|
| `--input` | `data/processed/sentences.parquet` | Input sentences |
| `--output` | `data/processed/llm_labels.parquet` | Output labels |
| `--sample-size` | `20000` | Number of sentences to label |

Subcommands: `sample` (with optional `--dry-run`), `submit`, `status`, `retrieve`, `run` (with optional `--dry-run`), `sync` (with optional `--resume`).

### Output

| File | Rows | Columns |
|------|------|---------|
| `data/processed/llm_labels.parquet` | 20,000 | `idx`, `sentence`, `label`, `drug_key`, `drug_class` |

Where `label` is `1` (interoceptive), `0` (not), or `-1` (LLM failure / unparseable response).

### Verification

- Valid labels (0 or 1) should be >99% of rows
- Positive rate should be roughly 10-25%
- Drug-class proportions should approximately match the corpus

---

## Step 3: Train and classify (`classify.py`)

Trains a logistic-regression classifier on the labeled embeddings, then applies it to all 2.1M sentences.

### Full run (train + classify)

```bash
.venv/Scripts/python.exe src/pipeline/classify.py
```

The default `--embeddings` path is the Qwen3-Embedding-4B matrix.

### Train only

```bash
.venv/Scripts/python.exe src/pipeline/classify.py --train-only
```

Saves `data/processed/classifier.pkl` and prints evaluation metrics without classifying the full corpus.

### Classify only (reuse existing classifier)

```bash
.venv/Scripts/python.exe src/pipeline/classify.py --classify-only
```

Loads `classifier.pkl` and applies to the full embedding matrix without retraining.

### Training procedure

1. Load embedding vectors for the 20K labeled rows: `X = embeddings[labels.idx.values]`
2. Drop any rows where `label == -1` (LLM failures)
3. 80/20 stratified train/test split (`random_state=42`)
4. Undersample the majority class in the training set for balance
5. Fit `LogisticRegression(max_iter=1000, random_state=42)`
6. Print accuracy and `sklearn.classification_report`
7. Save to `data/processed/classifier.pkl`

Expected test accuracy: >80% (pilot study achieved 88.6%).

### Classification procedure

1. Load the embedding array via `np.load(mmap_mode="r")` (~21.5 GB for Qwen3-Embedding-4B)
2. Run `predict_proba()` in chunks of 100,000 rows (with tqdm progress bar)
3. Apply threshold: `is_interoceptive = prob >= 0.75`

The classifier treats embeddings as generic feature vectors -- no model-specific logic. However, a classifier trained on one embedding model's vectors cannot be reused with a different model; retrain when switching embedding sources.

### Exclusion columns

The output includes boolean metadata flags for common filtering criteria. These flag rows rather than removing them, so downstream analyses can apply filters selectively.

| Column | Logic | Expected rate |
|--------|-------|---------------|
| `exclude_nondrug` | `drug_key` is in `NONDRUG_KEYS` (lowercase-normalised) | ~0.8% |
| `exclude_few_sentences` | Report has < 5 sentences total | ~0.05% |

### CLI options

| Flag | Default | Description |
|------|---------|-------------|
| `--embeddings` | `data/processed/embeddings/qwen3-embedding-4b/embeddings.npy` | Embedding matrix |
| `--labels` | `data/processed/llm_labels.parquet` | Labeled sample |
| `--sentences` | `data/processed/sentences.parquet` | Full sentence metadata |
| `--output` | `data/processed/classified_sentences.parquet` | Output |
| `--threshold` | `0.75` | Classification threshold |
| `--train-only` | off | Train without classifying |
| `--classify-only` | off | Use existing `classifier.pkl` |

### Output

| File | Rows | Description |
|------|------|-------------|
| `data/processed/classified_sentences.parquet` | 2,099,215 | Original 24 cols + 4 new |

New columns:

| Column | Type | Description |
|--------|------|-------------|
| `interoceptive_prob` | float32 | Classifier probability [0, 1] |
| `is_interoceptive` | bool | `interoceptive_prob >= 0.75` |
| `exclude_nondrug` | bool | Non-drug report flag |
| `exclude_few_sentences` | bool | Short-report flag |

### Summary output

After classification, the script prints a summary to stdout:

```
============================================================
CLASSIFICATION SUMMARY
============================================================
Total sentences:        2,099,215
Interoceptive:            XXX,XXX  (X.X%)
Threshold:                   0.75

Drug class           Total     Intero     Rate
----------------------------------------------
Cannabinoid        158,905      X,XXX    X.X%
Deliriant           49,044      X,XXX    X.X%
...

Exclusion flags:
  exclude_nondrug                 32,816  (1.56%)
  exclude_few_sentences            1,099  (0.05%)

  analysis-ready sentences:    2,065,308
  analysis-ready intero:         XXX,XXX
```

### Verification

```python
import pandas as pd
df = pd.read_parquet("data/processed/classified_sentences.parquet")
assert len(df) == 2_099_215
assert df["interoceptive_prob"].between(0, 1).all()
assert (df["is_interoceptive"] == (df["interoceptive_prob"] >= 0.75)).all()
assert df["exclude_nondrug"].sum() > 0
assert df["exclude_few_sentences"].sum() > 0
```

---

## File inventory

### Scripts

| File | Description |
|------|-------------|
| `src/pipeline/pipeline_config.py` | Shared constants, drug-class map, helper functions |
| `src/pipeline/embed_local.py` | Local GPU embedding (Qwen3-Embedding-4B) |
| `src/pipeline/label_sample.py` | Stratified LLM labeling via Batch API |
| `src/pipeline/classify.py` | Classifier training and full-corpus application |
| `src/core/setup_local_embeddings.py` | One-time setup for local embedding environment (PyTorch CUDA, model download) |

### Inputs

| File | Description |
|------|-------------|
| `data/processed/sentences.parquet` | 2,099,215 sentences with 24 metadata columns |

### Intermediate files

| File | Description |
|------|-------------|
| `data/processed/embeddings/<model>/_checkpoint/checkpoint.npz` | Local embedding progress checkpoint |
| `data/processed/label_batch/sample.parquet` | Stratified sample before labeling |
| `data/processed/label_batch/label_input.jsonl` | Labeling JSONL input file (20K lines) |
| `data/processed/label_batch/label_result.jsonl` | Labeling JSONL result file from OpenAI |
| `data/processed/label_batch/state.json` | Labeling batch progress tracker |

### Outputs

| File | Size | Description |
|------|------|-------------|
| `data/processed/embeddings/qwen3-embedding-4b/embeddings.npy` | ~21.5 GB | float32 `(2099215, 2560)` -- local Qwen3 |
| `data/processed/embeddings/qwen3-embedding-4b/metadata.json` | ~300 B | Embedding run metadata (model, timing, throughput) |
| `data/processed/llm_labels.parquet` | ~1 MB | 20K labeled sentences |
| `data/processed/classifier.pkl` | ~25 KB | Trained logistic regression |
| `data/processed/classified_sentences.parquet` | ~60 MB | All sentences with classification + flags |

---

## Quick reference

```bash
# 1. Embed (can run simultaneously with step 2)
.venv/Scripts/python.exe src/pipeline/embed_local.py                # local GPU

# 2. Label (can run simultaneously with step 1)
.venv/Scripts/python.exe src/pipeline/label_sample.py run

# 3. Classify (requires steps 1 and 2)
.venv/Scripts/python.exe src/pipeline/classify.py
```
