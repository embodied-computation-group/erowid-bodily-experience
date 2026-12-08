"""
Pipeline steps: sentences -> embeddings -> labels -> classification.

Modules:
    - pipeline_config: shared paths, model names and thresholds
    - reports_to_sentences: sentence tokenization
    - embed_local: local (GPU) Qwen3 embeddings
    - label_sample / label_local: LLM labeling of the stratified sample
    - classify: train the classifier and classify all sentences
    - test_qwen35_labeling: local model check

No symbols are re-exported here: each step is run as a standalone script.
"""
