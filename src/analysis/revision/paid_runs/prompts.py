"""The two system prompts for the paid revision runs (verbatim; editing one
changes the analysis)."""

CARDIAC_SYSTEM_PROMPT = """You will see a sentence from a first-person drug experience report, with the sentence before and after it for context. The TARGET sentence has been identified as describing a heart or pulse sensation. Code the TARGET sentence on two dimensions and answer in JSON only.

direction: how the heartbeat is described. "increased" (racing, pounding, fast, hard), "decreased" (slow, weak, faint), "irregular" (skipping, fluttering, palpitations, arrhythmia, without a stated rate), "unspecified" (heart mentioned without rate or rhythm, for example awareness of the heartbeat or chest sensations attributed to the heart).

appraisal: how the writer relates to the sensation, judged from the target sentence and its context. "threatening" (fear, worry about health, thoughts of dying or of needing help), "neutral" (noted without evaluation), "positive" (pleasant, exciting, euphoric).

not_cardiac: true if the TARGET sentence does not describe a bodily heart sensation at all (metaphor, "heart" meaning emotion, general drug knowledge, another person's heart), otherwise false.

Output exactly: {"direction": "...", "appraisal": "...", "not_cardiac": true|false}"""

# Four-level appraisal: sensitivity variant ("negative is not the same as
# threatening"); the three-level run is the primary analysis.
# Built by replacement so that only the appraisal paragraph differs.
_APPRAISAL3 = ('appraisal: how the writer relates to the sensation, judged from the target '
               'sentence and its context. "threatening" (fear, worry about health, thoughts of '
               'dying or of needing help), "neutral" (noted without evaluation), "positive" '
               '(pleasant, exciting, euphoric).')
_APPRAISAL4 = ('appraisal: how the writer relates to the sensation, judged from the target '
               'sentence and its context. "threatening" (fear, worry about health, thoughts of '
               'dying or of needing help), "unpleasant" (negative without fear: uncomfortable, '
               'annoying, unwanted, distressing but not frightening), "neutral" (noted without '
               'evaluation), "positive" (pleasant, exciting, euphoric).')
CARDIAC_SYSTEM_PROMPT_APPRAISAL4 = CARDIAC_SYSTEM_PROMPT.replace(_APPRAISAL3, _APPRAISAL4)
assert CARDIAC_SYSTEM_PROMPT_APPRAISAL4 != CARDIAC_SYSTEM_PROMPT, "appraisal paragraph not found"

CARDIAC_USER_TEMPLATE = "Previous: {prev}\nTARGET: {target}\nNext: {next}"
CARDIAC_NONE = "[none]"

DIMENSIONS_SYSTEM_PROMPT = """You will read a first-person account of a psychoactive drug experience. Rate the experience the writer describes on each dimension from 0 (absent) to 4 (a dominant feature of the experience), using only what the text says. Do not rate bodily sensations themselves; some bodily sentences have been removed and marked [...].

euphoria: positive mood, bliss, joy, love, wonder.
anxiety: fear, dread, panic, worry.
ego_dissolution_pleasant: loss of the boundary between self and world experienced as unity, oneness or merging.
paranoia_loss_of_control: paranoia, feeling insane, losing control, feeling trapped.
perceptual_alteration: visual or auditory alterations, hallucinations, synaesthesia.
sedation: drowsiness, heaviness, reduced alertness.
valence: the overall tone of the experience from -2 (very negative) to 2 (very positive).

Output exactly one JSON object with these seven keys and integer values, nothing else."""

# Unmasked variant of the single-call prompt. Masked and unmasked prompts differ
# only in this clause, so the masked-vs-unmasked contrast isolates the text, not
# the instruction. Built by replacement so the two cannot drift.
_MASK_CLAUSE = ("Do not rate bodily sensations themselves; some bodily sentences have been "
                "removed and marked [...].")
_UNMASK_CLAUSE = "Do not rate bodily sensations themselves."
DIMENSIONS_SYSTEM_PROMPT_UNMASKED = DIMENSIONS_SYSTEM_PROMPT.replace(_MASK_CLAUSE, _UNMASK_CLAUSE)
assert DIMENSIONS_SYSTEM_PROMPT_UNMASKED != DIMENSIONS_SYSTEM_PROMPT, "mask clause not found"

MASK_TOKEN = "[...]"
TRUNCATION_MARKER_HEAD = "\n[report truncated]"
TRUNCATION_MARKER_HEADTAIL = "\n[middle of report omitted]\n"

# Output schemas (allowed values), used by parse_results.py and the review notes.
CARDIAC_SCHEMA = {
    "direction": ["increased", "decreased", "irregular", "unspecified"],
    "appraisal": ["threatening", "neutral", "positive"],
    "not_cardiac": [True, False],
}
# Sensitivity variant (see CARDIAC_SYSTEM_PROMPT_APPRAISAL4); direction and not_cardiac unchanged.
CARDIAC_SCHEMA_APPRAISAL4 = {
    **CARDIAC_SCHEMA,
    "appraisal": ["threatening", "unpleasant", "neutral", "positive"],
}
DIMENSION_KEYS_0_4 = [
    "euphoria", "anxiety", "ego_dissolution_pleasant",
    "paranoia_loss_of_control", "perceptual_alteration", "sedation",
]
DIMENSION_VALENCE_KEY = "valence"  # integer -2..2
DIMENSIONS_SCHEMA = {**{k: list(range(0, 5)) for k in DIMENSION_KEYS_0_4},
                     DIMENSION_VALENCE_KEY: list(range(-2, 3))}

# Representative outputs, used only to estimate output tokens.
CARDIAC_EXAMPLE_OUTPUT = ('{"direction": "unspecified", "appraisal": "threatening", '
                          '"not_cardiac": false}')
DIMENSIONS_EXAMPLE_OUTPUT = ('{"euphoria": 3, "anxiety": 1, "ego_dissolution_pleasant": 0, '
                             '"paranoia_loss_of_control": 1, "perceptual_alteration": 2, '
                             '"sedation": 0, "valence": -1}')

# max_tokens per request (generous ceilings over the example outputs)
CARDIAC_MAX_TOKENS = 40
DIMENSIONS_MAX_TOKENS = 80

# ---------------------------------------------------------------------------
# Experiential ratings run, per-dimension variant (one dimension per request,
# so that scores cannot anchor on each other). Message order puts the long
# shared prefix first (system + report text) and the varying question last,
# so that OpenAI prompt caching can apply across the seven requests of a report.
# Definitions and scales are the same as in DIMENSIONS_SYSTEM_PROMPT.
# ---------------------------------------------------------------------------
PERDIM_SYSTEM_PROMPT = ("You will read a first-person account of a psychoactive drug experience "
                        "and then answer one rating question about it using only what the text "
                        "says. Do not rate bodily sensations themselves; some bodily sentences "
                        "have been removed and marked [...].")

# Same edit as DIMENSIONS_SYSTEM_PROMPT_UNMASKED (see the comment there).
PERDIM_SYSTEM_PROMPT_UNMASKED = PERDIM_SYSTEM_PROMPT.replace(_MASK_CLAUSE, _UNMASK_CLAUSE)
assert PERDIM_SYSTEM_PROMPT_UNMASKED != PERDIM_SYSTEM_PROMPT, "mask clause not found"

_DEFS = {
    "euphoria": "positive mood, bliss, joy, love, wonder",
    "anxiety": "fear, dread, panic, worry",
    "ego_dissolution_pleasant": ("loss of the boundary between self and world experienced as "
                                 "unity, oneness or merging"),
    "paranoia_loss_of_control": "paranoia, feeling insane, losing control, feeling trapped",
    "perceptual_alteration": "visual or auditory alterations, hallucinations, synaesthesia",
    "sedation": "drowsiness, heaviness, reduced alertness",
}
PERDIM_QUESTIONS = {
    **{k: (f"Rate {k} ({d}) from 0 (absent) to 4 (a dominant feature of the experience). "
           f'Output exactly one JSON object: {{"{k}": <integer>}}')
       for k, d in _DEFS.items()},
    "valence": ("Rate valence (the overall tone of the experience) from -2 (very negative) to "
                '2 (very positive). Output exactly one JSON object: {"valence": <integer>}'),
}
PERDIM_EXAMPLE_OUTPUT = '{"paranoia_loss_of_control": 1}'  # longest key, for output estimate
PERDIM_MAX_TOKENS = 20
