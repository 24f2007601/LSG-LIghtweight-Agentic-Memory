# Appendix: Labelling protocol (silver labels)

## Status of the labels (read first)

The benchmark labels are **silver labels produced by deterministic rules**
implemented in `lsg/data.py` (stage 1) and `lsg/llm_judge.py` (stage 2).
No human annotated the benchmark and no LLM judge was invoked to produce
the released labels. Earlier drafts incorrectly described them as
"gold-standard human intent labels verified via LLM-as-a-Judge
(κ = 0.84)"; that claim is withdrawn. The κ values now reported are
chance-corrected agreement **between labelling stages** (regex stage-1 vs.
rule-refined silver labels), recomputed in `lsg/revision.py` and reported
per domain. Stage agreement measures rule-edit distance, not correctness.

A 300-item human audit sheet (`results2/revision/human_audit_300.csv`,
sampled from the target test split with seed 42, silver labels pre-filled,
annotator columns blank) is provided so two independent annotators can
label it with the codebook below; Cohen's κ on that audit, with
adjudication, is future work and is required before the labels may be
called anything stronger than silver.

## Task definition given to annotators / encoded by the rules

STORE (1) if the turn contains durable, future-useful information:
a user preference, a personal fact or attribute, an entity attribute,
or actionable task state (slots, commitments, constraints) — **regardless
of redundancy**. A repeated allergy statement is STORE (deduplication /
update happens downstream of the gate and is out of scope).
IGNORE (0) for phatic turns, greetings, acknowledgments, pure questions
with no user information, and speculative/hypothetical statements.

Positive examples: "I have a severe peanut allergy"; "My name is …";
"I live in …"; "I would like to book a train … {{date}}".
Negative examples: "OK, thanks!"; "Do you have any pets?"; "Yes, sure.";
"someday I'd like to …"; "I'm thinking about learning piano".

## Stage 1 — regex rules (`lsg/data.py:_label_single`, `_STORE_RE`, `_IGNORE_RE`)

Applied in order:
1. Full-match phatic/question patterns (`ok|yes|thanks|can you|what is|…`) → IGNORE.
2. Persona pattern `^i (am|'m|have|like|love|hate|prefer|work|live|…)` → STORE.
3. Slot token `{{...}}`, support-domain keyword list (order, refund,
   delivery, address, …), or capitalised multiword proper noun → STORE.
4. Otherwise (including all remaining short turns) → IGNORE.

Domain construction differences (disclosed, not hidden):
- Bitext: the *instruction* utterance is labelled by rules 2–3; the paired
  *response* utterance is always labelled IGNORE. This encodes "agent
  responses are not user-fact-bearing turns" and is a label-function
  assumption reviewers should note.
- PersonaChat: persona statements (`personality` list) are always STORE;
  dialogue utterances (history + final candidate) are labelled by the
  rules above.

## Stage 2 — deterministic correction rules + seeded noise (`lsg/llm_judge.py`)

Substring corrections applied to stage-1 labels: `someday`,
`thinking about`, `favourite book`, `what is your` → IGNORE;
`allergy`, `allergic`, `my name is`, `i live in` → STORE.
Then 3% of labels are flipped by a seeded RNG (`JUDGE_SEED=42,
JUDGE_NOISE_RATE=0.03`) to simulate annotation noise. The flip step is a
noise-injection experiment knob, not annotation, and is disclosed as such.

## What a real LLM judge run would use (not used for these labels)

`JUDGE_PROMPT_TEMPLATE` in `lsg/llm_judge.py` asks a judge model to output
`{"label": 1, "reason": ...}` / `{"label": 0, ...}` for "durable, important
factual information, user preferences, named entities, or actionable
slots". If used in future: freeze model + version + temperature, publish
prompt verbatim, audit ≥300 items against two humans, report per-class
agreement and Cohen's κ (human↔human and human↔judge separately).
Zheng et al. (NeurIPS 2023) validate LLM judges for preference ranking;
that does not by itself license LLM-generated binary ground truth.
