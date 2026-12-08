"""
Labeling prompt for interoceptive classification.
"""

# Concise zero-shot binary prompt in the format of Rathje et al. (2024),
# with an explicit list of what does not count as interoceptive content.
INTEROCEPTION_PROMPT = """\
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
0 = interoceptive content is absent"""
