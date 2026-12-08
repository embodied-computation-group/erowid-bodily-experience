# Codebook: interoceptive content in trip-report sentences

This codebook turns the labelling instruction given to the LLM (the labeling prompt, `INTEROCEPTION_PROMPT` in `src/core/labeling_prompts.py`) into rules a human rater can apply consistently. Rate each sentence on its own, as the LLM did. You will not see the substance, the report or the model's answer. Do not guess them.

## The question

Does this sentence describe a bodily signal that the writer directly felt?

- **1 = interoceptive.** The sentence reports perceiving, attending to or interpreting an internal bodily signal, described as a sensation the writer actually felt.
- **0 = not interoceptive.** No such sensation is described.
- **U = unsure.** Use this sparingly, for sentences you cannot decide after applying the rules below (for example, a fragment too short to interpret). Add a note saying why.

## Definition (from the labeling prompt)

Interoceptive content is the perception, attention to or interpretation of internal bodily signals, described as directly felt bodily sensations. Count only explicit, literal bodily sensations.

### Signals that count (the prompt's inclusion list, with close relatives)

- Heartbeat: racing, pounding, skipping, slowing, palpitations, awareness of the pulse.
- Breathing: shortness of breath, breathing becoming deep, shallow, laboured or easy, chest tightness while breathing.
- Gut: nausea, stomach churning, cramps, butterflies, urge to vomit, vomiting itself when the sensation is reported, bowel urgency.
- Temperature: feeling hot, cold, flushed, chills, sweating felt as heat, waves of warmth through the body.
- Dizziness and balance: lightheadedness, vertigo, the room spinning as a felt sensation.
- Pain: headache, aches, stabbing, burning, soreness, jaw pain.
- Muscle: tension, cramps, clenching, twitching, trembling, relaxation felt in the muscles.
- Fatigue and energy: exhaustion, heaviness, feeling drained, a felt surge of physical energy.
- Other internal signals of the same kind: hunger, thirst, dry mouth, need to urinate, tingling, numbness, pins and needles, pressure in the head, sexual arousal felt in the body.

## The three exclusions (from the labeling prompt)

1. **Metaphorical or symbolic body language.** Body words used as figures of speech do not count. A sentence saying a revelation "hit me in the gut", that the writer's "heart went out" to someone, or that music "flowed through my soul" describes no felt signal. Rate 0. If the same words are clearly literal (the writer felt an actual blow-like sensation in the stomach), rate 1.
2. **Emotions without a described bodily sensation.** Fear, joy, anxiety, love, panic or calm named as feelings are not interoceptive on their own. Rate 0. If the sentence adds a bodily signal ("panic, with my heart pounding"), rate 1.
3. **General drug-state or intensity descriptions without a bodily signal.** Statements that the drug "kicked in", "came on strong", that the writer was "very high", "tripping hard", "felt the effects" or "felt great" do not name a bodily signal. Rate 0. "Came up" with a named sensation (a rush of warmth, nausea) is 1.

## Decision rules for edge cases

- **Sensation named without an organ.** A felt signal does not need a body part. Tingling, a rush, a wave of warmth, heaviness or numbness felt as a sensation counts as 1 even when no organ or location is given. A "body high" or "body buzz" counts as 1 only when it is described as a felt sensation, not as a label for the drug state.
- **Pain.** Felt pain anywhere in or on the body counts as 1, including headache and sore muscles. Pain that is only mentioned as a fear or a risk ("I was worried it would hurt") is 0.
- **Fatigue.** Physical tiredness, exhaustion, heaviness or the body feeling drained counts as 1. Being "tired of" something, or boredom, is 0. "Sleepy" counts as 1 when it describes a felt state of the body; going to sleep as an event is 0.
- **Hunger and thirst.** Felt hunger, thirst, loss of appetite felt as an absence of hunger, or a dry mouth count as 1. Eating or drinking as actions, without a felt signal, are 0.
- **Dizziness.** Lightheadedness, vertigo and spinning felt as sensation count as 1. Visual effects of things moving or breathing in the environment are 0 (they are visual, not bodily).
- **Temperature.** Feeling hot, cold, flushed, chills or sweating count as 1. The weather or room temperature described without a bodily feeling is 0.
- **Sexual sensation.** Arousal, genital sensation or orgasm felt in the body counts as 1. Sexual thoughts, desire for a person or descriptions of sexual activity without a felt sensation are 0.
- **Metaphor.** Apply exclusion 1. When literal and figurative readings are both plausible, choose the reading the sentence supports; if it genuinely supports both, rate U and say why in a note.
- **Emotion words.** Apply exclusion 2. Words that name a feeling and a body state at once ("tense", "shaky", "relaxed") count as 1 when the sentence makes the bodily reading clear, and 0 when they describe mood only.
- **Drug-effect generalities.** Apply exclusion 3. Naming the dose, the onset or the strength of the experience is 0.
- **Retrospective descriptions.** Tense does not matter. A sensation the writer felt earlier, or remembers, counts as 1 when it is described as directly felt (an account of last night's nausea is 1). Speculation about sensations that did not happen is 0.
- **Other people's bodies.** Only the writer's own felt signals count. A friend sweating, someone else vomiting or a companion saying their heart was racing is 0, unless the writer also reports their own sensation.
- **Negated sensations.** A sentence reporting the clear absence of a specific signal the writer attended to ("no nausea at all this time", "my heart rate stayed normal") counts as 1, because it reports attention to an internal signal. A generic denial of any effect ("I felt nothing") is 0.
- **External sensation (touch, skin contact).** Touch and texture perceived from the outside (the feel of a blanket, a hand on the arm) is exteroceptive and is 0 unless the sentence reports an internal signal as well (for example, skin tingling or crawling as a felt state of the body counts as 1).
- **Observed signs without feeling.** Physical signs the writer reports only by observation or measurement (pupils dilated in the mirror, a reading on a pulse meter) are 0 unless the sentence also reports the felt sensation.
- **Lists and mixed sentences.** If any part of the sentence describes a literal felt bodily signal, rate 1.

## The body-boundary flag (B)

Some sentences describe the body as a whole object in space rather than a signal from inside it: proprioception and posture, body load, melting into the floor or furniture, floating, sinking, the body dissolving, losing the sense of where the body ends, or the body or its parts feeling larger, smaller or distorted in shape.

For these sentences do two things:

1. **Rate 0 or 1 by the rule above.** If the sentence describes a literal, directly felt bodily sensation (a heavy, sinking body load; limbs feeling enormous), rate 1. If the language is metaphorical or a general description of the drug state ("I melted into the universe"), rate 0. Use U only if the rules do not settle it.
2. **Press B to set the flag.** The flag is additional to the decision and can be toggled before or after it. It records that the sentence is about body boundary, body schema or proprioception, whatever the 0/1 decision.

Do not set the flag for ordinary interoceptive signals (heartbeat, nausea, temperature) or for out-of-body imagery that has no felt bodily component.

## Working rules

- One sentence at a time. Do not look up the report or the substance.
- Rate what the sentence says, not what you think the writer probably felt.
- Use the note (N) for anything the adjudicator should know: an ambiguous reading, a sentence-splitting error, text in another language.
- If you change your mind, go back with the left arrow; the latest answer is kept.
