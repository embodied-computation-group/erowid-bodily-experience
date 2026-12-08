"""
Core utilities and shared definitions.

Modules:
    - style: canonical visual constants (domain order/labels/colours,
      drug-class order/palette, shared matplotlib rc settings)
    - preprocessing: HTML cleaning, sentence splitting, report loading
    - labeling_prompts: the LLM labeling prompt (INTEROCEPTION_PROMPT)
    - setup_local_embeddings: local embedding-model setup helper

No symbols are re-exported here: pipeline and analysis scripts import these
modules directly (`from src.core.style import ...`, having put the repo root
on sys.path), so package-level re-exports would only add import side effects.
"""
