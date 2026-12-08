# LLM-Guided Topic Reduction

Domain-guided reduction of 224 raw BERTopic topics to 169 interpretable topics assigned to 10 interoceptive body-system domains.

**Script:** `src/analysis/topic_reduce_llm.py`
**Configuration record:** `results/topic_analysis/pos-repr/llm_reduced/reduction_config.json`
**Upstream dependency:** `docs/pipeline/topic_analysis.md` (Script 1: Topic Analysis)

---

## 1. Motivation

BERTopic, when applied to the 202,031 interoceptive sentences in the corpus (the subset classified as interoceptive from the full 2.1M), discovers 224 topics plus an outlier cluster (92,914 sentences). While these fine-grained topics capture specific sensory phenomena (e.g., separate topics for "nausea," "dry mouth," "stomach discomfort," and "vomiting"), they present two problems for analysis.

**Interpretability.** Comparing 224 topics across drug classes, genders, and experience types produces unwieldy tables and figures. Readers and reviewers need a higher-level summary that maps topics to body systems a clinician or interoception researcher would recognize.

**Redundancy.** BERTopic often splits a single body sensation into multiple topics. For example, the pre-reduction model contains separate topics for "cold/shivering" (Topic 51) and "hot/cold/heat" (Topic 34), both of which describe thermoregulatory experiences. Similarly, multiple nausea-adjacent topics exist (Topics 1, 9, 27, 37, 83, 96, 101, 104, 131, 150, 164) that could be consolidated under a single gastrointestinal super-topic.

**Design requirement.** The project uses 10 predefined interoceptive domains (`results/domain_definitions/interoceptive_domains.json`). These domains -- cardiac, respiratory, gastrointestinal, thermoregulatory, vestibular, pain, fatigue, hunger/thirst, urogenital, and somatosensory -- provide a natural taxonomy grounded in the interoception literature. The topic reduction pipeline maps BERTopic topics onto this taxonomy, creating a bridge between data-driven topic discovery and theory-driven domain classification.

**Relationship to other reduction methods.** Standard BERTopic reduction (`model.reduce_topics()`) merges topics based on embedding similarity without domain constraints, which can merge topics across body systems (e.g., combining a pain topic with a fatigue topic because both mention "body"). The LLM-guided approach enforces domain boundaries: topics in different body systems can never be merged.

---

## 2. Method

### 2.1 Two-Step Architecture

The reduction proceeds in two steps, each implemented as one or more LLM calls (OpenAI Chat Completions API, JSON mode, temperature=0).

**Step 1 -- Domain Assignment.** A single LLM call classifies all 224 topics into one of 11 categories: the 10 interoceptive domains or `non_interoceptive`. The prompt provides the LLM with:

- Domain definitions and example terms loaded from `results/domain_definitions/interoceptive_domains.json`
- Each topic's ID, sentence count, and top-10 representative words (from c-TF-IDF with POS filtering)

**Step 2 -- Within-Domain Merge.** For each interoceptive domain with 3 or more topics, a separate LLM call identifies truly redundant topic pairs or groups (same body sensation, not merely related). Domains with 2 or fewer topics are left as-is. The `non_interoceptive` category is never merged.

All validated merge groups are executed in a single `model.merge_topics()` call on the BERTopic model.

### 2.2 Prompting Strategy

The prompting strategy is designed to produce conservative, explainable classifications with minimal hallucination risk.

**Domain assignment prompt.** The system prompt (`DOMAIN_ASSIGN_SYSTEM_PROMPT` in `topic_reduce_llm.py`) instructs the LLM to act as an "interoception researcher classifying topics by body system." Key rules embedded in the prompt:

1. Drug-identity topics are classified as `non_interoceptive`. If the top 2--3 representative words are drug names (e.g., "mushrooms," "2cb," "kratom"), the topic is non-interoceptive even if body-sensation words appear later in the word list.
2. Mixed drug-sensation topics (e.g., "opiates, opiate, itching, itch") go to `non_interoceptive` because the topic is about a drug's side-effect profile, not the sensation in isolation.
3. When a topic spans two body systems, the LLM chooses the more specific one.
4. Response format is constrained to JSON: `{"assignments": {"0": "cardiac", "1": "gastrointestinal", ...}}`.

**Within-domain merge prompt.** The system prompt (`DOMAIN_MERGE_SYSTEM_PROMPT`) instructs the LLM to merge only topics that describe "the SAME body sensation, not merely related ones." Specific guidance:

1. "nausea" and "vomiting" are both gastrointestinal but distinct experiences -- do NOT merge.
2. "headache" and "migraine" describe the same sensation at different intensities -- merge.
3. Sentence counts should be considered: merging a tiny topic into a large one is acceptable, but merging two large distinct topics is usually wrong.
4. Response format: `{"merge_groups": [[id1, id2], ...]}` or `{"merge_groups": []}` if no merges are warranted.

### 2.3 Domain Taxonomy

The 10 interoceptive domains and their definitions are predefined (`results/domain_definitions/interoceptive_domains.json`):

| Domain | Definition |
|--------|-----------|
| cardiac | Heart and cardiovascular sensations |
| respiratory | Breathing and lung sensations |
| gastrointestinal | Stomach, gut, and digestive sensations |
| thermoregulatory | Temperature and thermal sensations |
| vestibular | Balance, spatial orientation, and dizziness |
| pain | Pain, discomfort, and nociceptive sensations |
| fatigue | Energy level, tiredness, and arousal state |
| hunger_thirst | Hunger, thirst, and appetite sensations |
| urogenital | Bladder, urinary, and genital sensations |
| somatosensory | Skin, touch, and general body sensations |

The 11th category, `non_interoceptive`, captures topics primarily about drug identity, route of administration, dosage/timing, treatment/remediation, or general drug comparison.

### 2.4 Validation and Safeguards

Multiple validation layers prevent errors from propagating:

1. **Domain validation.** Any LLM-assigned domain not in the valid list defaults to `non_interoceptive` with a warning.
2. **Missing topics.** Any topic IDs not returned by the LLM default to `non_interoceptive`.
3. **Merge group validation.** Groups must contain 2+ distinct IDs, all IDs must exist in the current model, and no ID may appear in multiple groups. Groups containing self-merges (e.g., `[221, 221]`) are detected and dropped.
4. **Cross-domain isolation.** By construction, the within-domain merge step only receives topics from one domain. Topics in different domains can never be merged.
5. **Single-pass execution.** All validated merges are applied in a single `model.merge_topics()` call, avoiding iterative collapse.

### 2.5 Post-Merge Domain Mapping

After merging, the script must map new (post-merge) topic IDs back to domains. When BERTopic merges topics, the surviving topic ID may differ from the original. The `_build_domain_map()` function resolves this by comparing each sentence's pre-merge and post-merge topic assignment, counting which original topics (and thus domains) contributed to each new topic, and assigning the domain of the plurality contributor.

The resulting domain mapping is stored as the `intero_domain` column in the output DataFrame, enabling downstream analysis at the body-system level.

---

## 3. Configuration and Reproducibility

### 3.1 Production Run Parameters

The production run was executed on 2026-02-01 with the following configuration (from `reduction_config.json`):

| Parameter | Value |
|-----------|-------|
| Input directory | `results/topic_analysis/pos-repr/` |
| LLM model | `gpt-4.1-mini` |
| Random seed | 42 |
| LLM temperature | 0 |
| LLM response format | `json_object` |
| LLM max tokens | 4,096 |
| Elapsed time | 63.8 seconds |

### 3.2 Upstream Dependencies

The LLM reduction operates on a fitted BERTopic model. The base model was fitted with these parameters (from `results/topic_analysis/pos-repr/run_config.json`):

| Parameter | Value |
|-----------|-------|
| Embeddings | Qwen3-Embedding-4B (2,560d) |
| UMAP n_neighbors | 15 |
| UMAP n_components | 10 |
| HDBSCAN min_cluster_size | 100 |
| HDBSCAN min_samples | 10 |
| CountVectorizer min_df | 10 |
| Representation | PartOfSpeech (nouns + adjectives via spaCy `en_core_web_sm`) |
| Input sentences | 202,031 interoceptive sentences |

### 3.3 How to Reproduce

```bash
# Step 1: Fit the base BERTopic model (requires ~8 GB RAM, ~9 min)
.venv/Scripts/python.exe src/analysis/topic_analysis.py --run-name pos-repr

# Step 2: Run domain-guided LLM reduction (~1 min, requires OPENAI_API_KEY)
.venv/Scripts/python.exe src/analysis/topic_reduce_llm.py \
    --input results/topic_analysis/pos-repr/

# Step 3: Generate domain-level figures
.venv/Scripts/python.exe src/visualization/intero_comparison_figures.py \
    --input results/topic_analysis/pos-repr/llm_reduced/

# Step 4 (optional): Difficulty deep dive
.venv/Scripts/python.exe src/visualization/difficulty_domain_deepdive.py
```

**Important:** Because LLM outputs are deterministic only at temperature=0 with the same model version, exact reproduction of domain assignments requires the same `gpt-4.1-mini` model checkpoint. The `reduction_config.json` file serves as the authoritative record of the production run's assignments.

---

## 4. Results

### 4.1 Summary Statistics

| Metric | Value |
|--------|-------|
| Input topics | 224 |
| Output topics | 169 |
| Topics merged away | 55 (via 24 merge groups) |
| Interoceptive topics (post-merge) | 95 |
| Non-interoceptive topics | 74 |
| Outlier sentences | 92,914 (unchanged) |
| Non-outlier sentences | 109,117 |

### 4.2 Pre-Merge Domain Assignment

The initial LLM call classified all 224 topics:

| Domain | Topics assigned | Percentage of interoceptive |
|--------|:-:|:-:|
| somatosensory | 31 | 20.5% |
| pain | 28 | 18.5% |
| gastrointestinal | 23 | 15.2% |
| thermoregulatory | 18 | 11.9% |
| respiratory | 16 | 10.6% |
| fatigue | 13 | 8.6% |
| vestibular | 12 | 7.9% |
| cardiac | 4 | 2.6% |
| hunger_thirst | 3 | 2.0% |
| urogenital | 2 | 1.3% |
| **Interoceptive total** | **150** | **100%** |
| non_interoceptive | 74 | -- |
| **Grand total** | **224** | -- |

### 4.3 Within-Domain Merges

The second step identified 24 merge groups across 9 domains (urogenital had only 2 topics and was skipped):

| Domain | Pre-merge | Merge groups | Topics merged | Post-merge |
|--------|:-:|:-:|:-:|:-:|
| somatosensory | 31 | 6 | 15 -> 6 | 22 |
| pain | 28 | 4 | 13 -> 4 | 19 |
| gastrointestinal | 23 | 1 | 10 -> 1 | 14 |
| thermoregulatory | 18 | 5 | 12 -> 5 | 11 |
| respiratory | 16 | 1 | 8 -> 1 | 9 |
| fatigue | 13 | 3 | 10 -> 3 | 6 |
| vestibular | 12 | 2 | 7 -> 2 | 7 |
| cardiac | 4 | 1 | 2 -> 1 | 3 |
| hunger_thirst | 3 | 1 | 2 -> 1 | 2 |
| urogenital | 2 | 0 | -- | 2 |
| non_interoceptive | 73 | 0 | -- | 73 |
| **Total** | **224** | **24** | | **169** |

### 4.4 Illustrative Examples

**Largest post-merge topics** (by sentence count):

| Topic | Top words | Sentences | Domain |
|-------|-----------|:-:|--------|
| T0 | heart, rate, beating, pulse, chest | 7,645 | cardiac |
| T1 | nausea, nauseous, stomach, sick | 3,973 | gastrointestinal |
| T2 | tired, woke, exhausted, morning, sleep | 3,916 | fatigue |
| T3 | eat, hungry, appetite, food | 3,610 | hunger_thirst |
| T4 | bathroom, pee, urinate, bladder | 3,492 | urogenital |
| T5 | pain, hurt, painful, sore | 2,638 | pain |

**Example non-interoceptive topics** (correctly excluded from body-system analysis):

| Topic | Top words | Rationale |
|-------|-----------|-----------|
| T6 | taste, bitter, metallic, flavor | Gustatory, not interoceptive |
| T14 | minutes, hour, ingestion, pill | Timing/onset, not body sensation |
| T22 | smoking, cigarette, nicotine, bong | Drug identity / ROA |
| T48 | withdrawal, symptoms, suboxone | Treatment/clinical context |

**Example merge decision** (thermoregulatory domain):

Topics 24 ("cold/shivering/freezing"), 132 ("second hit/hit"), 177, and 216 were merged into a single topic because the LLM identified them as describing the same cold-sensation experience at different levels of specificity. Meanwhile, Topic 34 ("hot/cold/heat") and Topic 21 ("sweat/sweating") were kept separate because they represent distinct thermoregulatory phenomena.

### 4.5 Post-Hoc Manual Corrections

After visual inspection of the domain assignments, one topic was manually reassigned:

| Topic | Top words | Original domain | Corrected domain | Rationale |
|-------|-----------|:-:|:-:|-----------|
| T75 | nitrous, balloon, nitrous oxide, oxide, inhaling, oxygen, gas, inhaled, inhale, n2o | respiratory | non_interoceptive | Topic describes the route of administration for nitrous oxide (inhaling from a balloon), not a respiratory interoceptive sensation. The LLM likely assigned it to respiratory because of the word "inhaling," but the topic is about drug delivery, not breathing sensations. |

This correction was applied directly to the three output files (`reduction_config.json`, `topic_summary.csv`, `sentences_with_topics.parquet`), affecting 391 sentences. The tables in sections 4.1--4.3 reflect the corrected counts.

---

## 5. Output Files

All outputs are saved to `results/topic_analysis/pos-repr/llm_reduced/`:

| File | Format | Description |
|------|--------|-------------|
| `topic_model/` | safetensors + JSON | Updated BERTopic model with merged topics; loadable via `BERTopic.load()` |
| `sentences_with_topics.parquet` | Parquet | 202,031 rows; `topic` column updated to post-merge IDs; `intero_domain` column added |
| `topic_summary.csv` | CSV | 170 rows (169 topics + 1 outlier); columns: `topic_id`, `name`, `count`, `top_words`, `word_scores`, `domain` |
| `drug_class_topic_counts.csv` | CSV | Drug class x topic cross-tabulation (raw counts) |
| `drug_class_topic_proportions.csv` | CSV | Drug class x topic cross-tabulation (row-normalized proportions) |
| `reduction_config.json` | JSON | Full provenance record: timestamp, parameters, all 224 domain assignments, all 24 merge groups, domain counts, elapsed time |

### 5.1 Key Columns in `sentences_with_topics.parquet`

| Column | Type | Description |
|--------|------|-------------|
| `sentence` | str | The tokenized sentence text |
| `exp_id` | int | Erowid report ID |
| `drug_key` | str | Primary substance identifier |
| `drug_class` | str | Canonical drug class (from `pipeline_config.DRUG_CLASS_MAP`) |
| `topic` | int | Post-merge BERTopic topic ID (-1 = outlier) |
| `intero_domain` | str | Interoceptive domain (e.g., "cardiac", "pain") or empty for outliers |
| `umap_x`, `umap_y` | float | 2D UMAP coordinates (inherited from base run) |

---

## 6. Downstream Visualization

The domain assignments enable two tiers of downstream figures, all generated by `src/visualization/intero_comparison_figures.py` and `src/visualization/difficulty_domain_deepdive.py`.

### 6.1 Topic-Level Figures (fig1--fig10)

These figures operate on the top N individual topics (default 10) and do not require domain assignments. They are generated from any BERTopic output directory, including the LLM-reduced one.

| Figure | Script | Description |
|--------|--------|-------------|
| fig1 | `intero_comparison_figures.py` | Drug class x topic heatmap (z-score, FDR-corrected ANOVA) |
| fig2 | " | Effect size forest plot (Cohen's d, each drug class vs. rest) |
| fig3 | " | Radar chart overlay of topic profiles for key drug classes |
| fig4 | " | Gender x topic bars with FDR correction |
| fig5 | " | Gender x drug class interaction (topic-level) |
| fig6 | " | Difficulty x topic bars (Difficult vs. Positive) |
| fig7 | " | Difficulty x drug class heatmap |
| fig8 | " | Social setting x topic bars (Alone / Small Group / Large) |
| fig9 | " | Social setting x drug class interaction |
| fig10 | " | Multi-panel summary combining key findings |

### 6.2 Domain-Level Figures (fig11--fig19)

These figures require the `intero_domain` column and aggregate sentence-level topics to body-system proportions per report. They are only generated when the input directory contains domain-enriched data (i.e., LLM-reduced output).

| Figure | Script | Description |
|--------|--------|-------------|
| fig11 | `intero_comparison_figures.py` | Drug class x interoceptive domain heatmap (z-score, FDR-corrected ANOVA) |
| fig12 | " | Radar chart overlay of domain profiles for 6 drug classes |
| fig13 | " | Domain effect size forest plot (Cohen's d, filtered to \|d\| > 0.1) |
| fig14 | " | Gender x domain bars with FDR correction |
| fig15 | " | Gender x drug class interaction (domain-level) |
| fig16 | " | Difficulty x domain bars (Difficult vs. Positive, Welch's t-test) |
| fig17 | " | Difficulty x drug class x domain difference heatmap |
| fig18 | " | Social setting x domain bars (ANOVA) |
| fig19 | " | Social setting x drug class interaction (domain-level) |

### 6.3 Difficulty Deep Dive (standalone)

`src/visualization/difficulty_domain_deepdive.py` generates 6 additional figures exploring the interaction between drug class, interoceptive domain, and trip difficulty.

| Figure | Description |
|--------|-------------|
| fig1 | Side-by-side raw heatmaps (Difficult vs. Positive) |
| fig2 | Difference heatmap (Positive minus Difficult) |
| fig3 | Small multiples: per-drug-class domain bars |
| fig4 | Dumbbell plot: domain proportion shifts |
| fig5 | Effect size forest plot (Cohen's d per drug class x domain) |
| fig6 | Radar overlays per drug class (Difficult vs. Positive) |

**Output locations:**

| Script | Output directory |
|--------|-----------------|
| `intero_comparison_figures.py` | `results/intero_comparison/figures/` |
| `difficulty_domain_deepdive.py` | `results/intero_comparison/difficulty_deepdive/` |

### 6.4 Statistical Methods in Figures

All domain-level figures use the same statistical framework:

- **Group comparisons:** Welch's t-test (2 groups) or one-way ANOVA (3+ groups)
- **Multiple comparisons:** Benjamini-Hochberg FDR correction via `statsmodels.stats.multitest.multipletests`
- **Effect sizes:** Cohen's d with pooled standard deviation and approximate 95% confidence intervals
- **Significance markers:** *** (p < 0.001), ** (p < 0.01), * (p < 0.05) after FDR correction
- **Minimum group size:** Default 100 reports per group (configurable via `--min-n`)

### 6.5 Base Topic Figures

`src/visualization/topic_figures.py` generates basic BERTopic visualization from any run directory (including the LLM-reduced output):

| Figure | Description |
|--------|-------------|
| fig1 | Topic bar chart (top 20 topics by sentence count) |
| fig2 | 2D UMAP scatter colored by topic |
| fig3 | 2D UMAP scatter colored by drug class |
| fig4 | Drug class x topic heatmap (z-score) |
| fig5 | Topic hierarchy dendrogram |
| fig6 | UMAP small multiples (one panel per drug class) |

```bash
.venv/Scripts/python.exe src/visualization/topic_figures.py \
    --input results/topic_analysis/pos-repr/llm_reduced/
```

---

## 7. Design Decisions

### 7.1 Why LLM-guided rather than algorithmic reduction?

BERTopic's built-in `reduce_topics(nr_topics=N)` merges topics based on c-TF-IDF similarity. This approach is domain-agnostic: it might merge a pain topic with a fatigue topic if their word distributions are similar. The LLM approach enforces the project's interoceptive domain taxonomy as a structural constraint, ensuring that the reduced topics remain interpretable within the interoception framework.

### 7.2 Why gpt-4.1-mini?

The classification task (mapping 224 short keyword lists to 11 categories) requires reading comprehension and domain knowledge but not reasoning at the level of larger models. At temperature=0 with JSON mode, gpt-4.1-mini produces reliable structured output at low cost and latency. The total cost of the production run (2 LLM calls for assignment + ~9 merge calls) was under $0.05.

### 7.3 Why not merge across domains?

Maintaining domain boundaries ensures that the resulting mega-topics have a clear interpretation. If a "cold/shivering" topic (thermoregulatory) were merged with a "numbness/tingling" topic (somatosensory) based on word overlap, the resulting topic would span two body systems and lose interpretive value. Cross-domain isolation is enforced structurally: each merge call receives only topics from a single domain.

### 7.4 Why are non-interoceptive topics preserved?

The 73 non-interoceptive topics (drug identity, ROA, timing, clinical context) are intentionally retained in the model rather than discarded. They serve as a denominator in downstream analysis: the proportion of a report's non-outlier sentences assigned to interoceptive domains, relative to all assigned topics, is a meaningful metric. Dropping non-interoceptive topics would inflate interoceptive proportions.

### 7.5 Why a single-pass merge?

Iterative reduction (merge, re-assess, merge again) risks progressive topic collapse. A single-pass approach is more conservative: the LLM sees the full pre-merge topic landscape and makes all decisions simultaneously. The `reduction_config.json` records every merge group, enabling post-hoc review of each decision.

---

## 8. Relationship to Other Pipeline Components

```
classified_sentences.parquet (2.1M rows)
         |
         v
   topic_analysis.py             <- BERTopic fitting (224 topics)
         |
         v
   topic_reduce_llm.py           <- Domain assignment + merge (169 topics)
         |
         v
   intero_comparison_figures.py   <- fig1-fig19 (topic + domain figures)
   difficulty_domain_deepdive.py  <- fig1-fig6 (difficulty deep dive)
   topic_figures.py               <- fig1-fig6 (base BERTopic figures)
```

**Relationship to `topic_analysis.md`.** The existing documentation at `docs/pipeline/topic_analysis.md` contains a concise section (Script 2) covering the LLM reduction. This document expands on that section with full detail on the prompting strategy, validation logic, results, and downstream figures. The `topic_analysis.md` section should be treated as the quick reference; this document is the comprehensive record.

---

*Reflects the production run of 2026-02-01.*
