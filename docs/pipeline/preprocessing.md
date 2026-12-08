# Sentence Tokenization and Preprocessing

Conversion of 40,409 raw Erowid reports into 2,099,215 analysis-ready sentences.

**Script:** `src/pipeline/reports_to_sentences.py`

## Text Cleaning

Before tokenization, each report's text is cleaned via `clean_text()`:

1. **HTML removal** -- BeautifulSoup strips any residual HTML markup
2. **Whitespace normalization** -- Multiple consecutive whitespace characters are collapsed to a single space (`re.sub(r'\s+', ' ', text)`)
3. **Punctuation normalization** -- Runs of 3+ identical sentence-ending characters (`.`, `!`, `?`) are reduced to 3 (`re.sub(r'([.!?]){3,}', r'\1\1\1', text)`)

## Sentence Tokenization

**Tokenizer:** NLTK `sent_tokenize` with the `punkt_tab` model.

The `punkt_tab` tokenizer is a pre-trained unsupervised sentence boundary detector that handles abbreviations, initials, and other ambiguous periods. It is downloaded automatically if not already present.

This differs from Noah et al. (2024), who used a simpler period-based split. NLTK's trained tokenizer provides more accurate boundary detection for informal narrative text.

## Sentence Filtering

After tokenization, sentences are filtered and constrained:

| Parameter | Value | Behavior |
|-----------|-------|----------|
| Minimum length | 10 characters | Sentences shorter than 10 characters are discarded |
| Maximum length | 2,000 characters | Sentences longer than 2,000 characters are truncated to 2,000 + "..." |

The minimum length filter removes fragments and artifacts (e.g., lone punctuation, single words). The maximum length truncation handles edge cases where the tokenizer fails to split long passages (e.g., reports with minimal punctuation).

## Output

### Descriptive statistics

| Metric | Value |
|--------|-------|
| Total sentences | 2,099,215 |
| Mean sentences/report | 51.9 |
| Median sentences/report | 38.0 |
| Std dev sentences/report | 50.9 |
| Min sentences/report | 1 |
| Max sentences/report | 1,949 |
| Mean sentence length | 94.6 chars |
| Median sentence length | 82.0 chars |
| Std dev sentence length | 64.4 chars |
| Min sentence length | 10 chars |
| Max sentence length | 2,003 chars |

### Output schema (`sentences.parquet`)

2,099,215 rows x 28 columns. Each row is one sentence with all report-level metadata preserved.

**Added columns:**

| Column | Type | Description |
|--------|------|-------------|
| `sentence_id` | int | 0-based index of the sentence within its report |
| `sentence` | string | The tokenized sentence text |
| `sentence_length` | int | Character count of the sentence |

All other columns are carried over from `reports.parquet` (except `text`, which is replaced by the individual sentences).

A 10,000-row CSV sample is also saved to `data/processed/sentences.sample.csv` for manual inspection.

## Processing Configuration

| Parameter | Default | CLI flag |
|-----------|---------|----------|
| Input | `data/reports.parquet` | `--input` |
| Output | `data/processed/sentences.parquet` | `--output` |
| Workers | CPU count | `--workers` |
| Chunk size | 1,000 reports | `--chunk-size` |
| Sample size | All reports | `--sample` (for testing) |

Reports are processed in chunks of 1,000, distributed across worker processes. Each chunk is split, filtered, and returned; results are concatenated into the final parquet file.

## Usage

```bash
# Full run
.venv/Scripts/python.exe src/pipeline/reports_to_sentences.py

# Test with 100 reports
.venv/Scripts/python.exe src/pipeline/reports_to_sentences.py --sample 100
```
