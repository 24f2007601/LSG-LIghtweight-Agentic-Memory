# LSG Paper — ML Researcher Review & Complete Revision Guide

**Paper reviewed:** *LSG: A Lightweight Supervised Gate for Sub-Millisecond Agentic Memory Novelty Filtering*
**Target venue (as formatted):** IEEE Transactions on Artificial Intelligence
**Verdict:** Major revision required before submission. The core idea (supervised, calibrated, constant-time write gate vs. brute-force cosine scan) is publishable, but in its current form the paper contains internal contradictions between text, tables, and figures, an uncalibrated "calibrated" model, latency numbers that exclude the encoder, a near-random AUPRC that is never contextualised against prevalence, and gold labels whose provenance is not defined. A reviewer will reject on any one of these. All are fixable.

**How to use this file:** §1 lists fatal flaws (P0 — must fix). §2 lists major gaps (P1). §3 lists presentation fixes (P2). §4 maps every change to a specific, internet-verifiable paper. §5 gives copy-ready replacement text (abstract, contributions, metrics). §6 is the experiment/reproducibility checklist to run before resubmission. Do not resubmit until every P0 item is closed.

---

## 1. P0 — Fatal flaws (reviewer will reject on these)

### P0-1. Your "calibrated" model is the worst-calibrated model in your own table

- Table I: LSG Stacked Calibrated ECE = **0.401**, LSG Multi-Turn ECE = **0.446** — the two worst values in the table. Cosine baseline ECE = 0.238, Qwen2.5 ECE = 0.151.
- Yet the abstract, contribution 3, §V-D, Fig. 2 caption, and conclusion claim Platt calibration "lowers ECE" and "eliminates the probability kink."
- These cannot both be true. Either ECE was computed incorrectly (e.g., on the wrong split, with the positive class inverted, or before calibration), or calibration was fit on Bitext (source) and evaluated zero-shot on PersonaChat (target), where it does not transfer — which is itself a finding you must report, not hide.
- **Fix:** Recompute ECE from saved predictions for every model with one shared function. Report ECE *before* and *after* calibration, on both source (Bitext held-out) and target (PersonaChat). If calibration does not transfer cross-domain, say so, and calibrate on a small target validation split (see P0-6) or use temperature scaling fit on target-domain unlabeled/confidence data. Remove every claim of "lowering ECE" unless the recomputed number supports it.
- **Source:** Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017 (https://arxiv.org/abs/1706.04599); Niculescu-Mizil & Caruana, *Predicting Good Probabilities with Supervised Learning*, ICML 2005.

### P0-2. Fig. 1 and Fig. 2 do not match Table I — figures appear fabricated/regenerated from different numbers

- Fig. 1: "LSG Multi-Turn Context" plotted at AUPRC ≈ 0.635, "Llama-3.2-1B" at ≈ 0.61. Table I: LSG Multi-Turn AUPRC = 0.562, Llama = 0.568. Fig. 1 contains a point "LSG Single Turn" that does not exist in Table I. Fig. 1 caption claims "Accuracy" but the axis is AUPRC.
- Fig. 2: the "After Platt Calibration" curve lies almost exactly on the diagonal at every bin, which would imply ECE ≈ 0.02 — contradicting Table I's ECE = 0.401 for the same model.
- **Fix:** Regenerate both figures *from the same prediction files that produced Table I*, in the same script run. Add bin counts (n per bin) to Fig. 2 as a histogram. Delete "LSG Single Turn" from Fig. 1 or add it to Table I. A reviewer who cross-checks one point will assume the rest is synthetic.
- **Source:** Kumar et al., *Verified Uncertainty Calibration*, NeurIPS 2019 (https://arxiv.org/abs/1904.01685) — ECE binning pathologies; always report bin occupancy.

### P0-3. Latency claims exclude the encoder and are internally inconsistent

- Claim: 0.15 ms CPU, O(1), >500× faster than SLMs. But LSG's first stage is Sentence-BERT encoding. `all-MiniLM-L6-v2` on CPU costs roughly **5 ms per sentence** (more on a Raspberry Pi-class CPU, ~17 ms/sentence), and you encode K=2 history turns + current turn. End-to-end latency is therefore ≥10–15 ms before LR+XGBoost+MLP run — comparable to your cosine baseline, not 500× faster than an SLM.
- Table I says LSG latency = 0.153 ms; Table II says LSG = 0.010 ms at every N. These differ by 15× with no explanation.
- Table I says cosine baseline = 8.614 ms; Table II says cosine at N=10–10,000 = 0.140–3.850 ms. 8.614 ms matches neither.
- SLM latencies (Qwen2.5-0.5B = 45 ms, Llama-3.2-1B = 85 ms, Mem0FactGate = 90 ms "on standard single-thread CPU") are not credible for CPU autoregressive inference of even a short prompt; they must have been measured on GPU, batched, or are single-token estimates. State the hardware or retract.
- **Fix:** Measure and report **end-to-end per-turn latency** (tokenise → SBERT-encode current + history → metadata features (including NER if `has_entity` uses one) → 3 base models → meta-learner) with: CPU model, thread count, warmup ≥100 runs, median + p95 over ≥1,000 turns, batch size = 1 (streaming setting — state this). Also report the classifier-only latency separately as an ablation. Reconcile Table I and Table II from one measurement script. If end-to-end is ~15 ms, the honest claim becomes "parity with cosine scan at large N, O(1) classifier stage" — still useful, but not "sub-millisecond."
- **Source:** Sentence-Transformers docs, `all-MiniLM-L6-v2` model card (https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) for encoder identity/cost; Mem0 paper (arXiv:2504.19413) for how they report latency (mention hardware explicitly).

### P0-4. AUPRC = 0.569 is barely above random — you never report prevalence

- From Table I you can back out the positive-class prevalence: cosine writes 99.1% of turns at precision 0.528, recall 0.992 ⇒ prevalence ≈ 0.527. A random ranker therefore has AUPRC ≈ 0.527. LSG's 0.569 is a lift of only **+0.042** over random; ROC-AUC 0.566 is likewise near-chance (0.5).
- The paper never states prevalence, so "competitive ranking quality" is unverifiable and will read as spin.
- **Fix:** Report prevalence in §V-A and in Table I caption. Add a "Random (prevalence)" baseline row. Reframe claims honestly: "LSG matches SLM ranking at near-zero marginal classifier cost, but absolute discrimination is weak (AUPRC lift +0.04 over prevalence); the value proposition is cost, not accuracy." Also add 95% bootstrap CIs — with N=1,600, the difference between 0.569 (LSG) and 0.574 (Qwen) is well within noise.
- **Source:** Saito & Rehmsmeier, *The Precision-Recall Plot Is More Informative than the ROC Plot…*, PLOS ONE 2015, https://doi.org/10.1371/journal.pone.0118432 — AUPRC baseline = prevalence.

### P0-5. "Gold labels verified via LLM-as-a-Judge (κ = 0.84)" is undefined and self-contradictory

- PersonaChat has **no STORE/IGNORE labels** and Bitext is a customer-support *intent* dataset, not a memory-worthiness dataset. So where did labels for 2,000 + 1,600 turns come from?
- κ = 0.84 between whom, on how many double-labelled items? If κ is human↔LLM-judge, the labels are *not* "gold-standard human intent labels." If κ is human↔human, say so and describe the LLM judge's role. If κ is LLM↔LLM, it measures self-consistency, not correctness.
- The judge model, version, prompt, temperature, and rubric are never given. Zheng et al. (2023) validate LLM judges for *preference ranking* (MT-Bench/Chatbot Arena, ~80–85% agreement with humans) — that result does not automatically license LLM-generated binary ground truth for a new task.
- **Fix (choose one and document it fully):**
  1. **Preferred:** Two human annotators label ≥300-turn overlap subset with a written codebook (definition of STORE with 5 positive + 5 negative examples), report Cohen's κ on that subset, adjudicate disagreements, then LLM-label the remainder with the frozen prompt in an appendix. Call non-adjudicated labels "silver," not gold.
  2. Minimum: Publish the judge prompt, model + version + temperature, the 300-item human audit, per-class agreement (not just κ), and label prevalence per split.
- Release the labelling codebook/judge prompt in supplementary material. Without this, every number in Table I is unverifiable.
- **Source:** Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*, NeurIPS 2023 (https://arxiv.org/abs/2306.05685).

### P0-6. Stacking + calibration protocol risks leakage and is redundant as described

- §IV-B: each base model is Platt-calibrated with 5-fold `CalibratedClassifierCV`, *then* the three calibrated probabilities feed a logistic-regression meta-learner. That is calibration applied twice, and if the meta-learner is trained on in-fold (not out-of-fold) predictions, it leaks.
- Wolpert's stacking requires the meta-learner to be trained on **out-of-fold** base predictions. The paper never says this was done.
- **Fix:** Describe the exact protocol; the leakage-safe version is:
  1. Split train into folds; generate out-of-fold probabilities for LR/XGB/MLP.
  2. Train meta-LR on OOF probabilities only.
  3. Fit calibrator (Platt **or** isotonic **or** temperature/beta — compare all three) on a held-out calibration split, *once*, after meta-learning.
  4. Evaluate on the untouched test split.
  Compare Platt vs. isotonic vs. temperature scaling in a small table (ECE + Brier + log-loss). Platt is a 2-parameter monotonic map: it cannot "remove a non-monotonic kink" in ranking — it preserves order. If your pre-calibration curve is non-monotonic, that is a meta-learner/base-model artefact to diagnose, not something Platt fixes by construction.
- **Sources:** Wolpert 1992 (stacked generalization, your [9]); Niculescu-Mizil & Caruana 2005 (isotonic beats Platt at larger calibration-set sizes; Platt better when calibration data is scarce — pick based on your N and justify).

### P0-7. The utility metric rewards catastrophic forgetting

- Eq. (1): Utility = Precision − λ·WriteRate. Under this metric, Mem0FactGate (Precision 0.960, Recall 0.202 — it forgets 80% of storable turns) scores 0.927, the best in the table, and your own model scores 0.253. Your metric argues *against* your paper.
- A never-store gate is undefined (precision 0/0) rather than optimal, which shows the functional form is wrong: it never penalises false negatives.
- **Fix:** Replace with a cost-sensitive utility that charges for both error types, e.g. per-turn: store gains +v for a true positive and −c_FP per false positive; ignore costs −c_FN per false negative. Report utility across a sweep of λ/c_FN values, not a single λ=0.3. Simpler and safer for review: report **precision at fixed write-rate** and **recall at fixed write-rate** (matched operating points — see P1-2) and drop the scalar utility, or keep utility only alongside Fβ with β>1 (recall-weighted, since forgetting is worse than bloat in your own §I argument).
- **Source:** Ferri et al. / standard cost-sensitive learning framing; operationally, follow LoCoMo/LongMemEval's task-level scoring (§P1-4) rather than inventing a scalar.

### P0-8. The O(N) strawman: real systems use ANN indexes, not brute-force scan

- §I claim 1 and Table II compare LSG only against an exhaustive O(N) cosine scan. Production memory systems (Mem0, Letta/MemGPT, Zep) retrieve with approximate nearest-neighbour indexes (HNSW/IVF), giving sublinear (~O(log N)) search. Your 385× speedup at N=10,000 is against a baseline nobody ships.
- **Fix:** Add FAISS `IndexHNSWFlat` (and `IndexFlatIP` as the exact baseline) at matched recall (e.g., recall@10 = 0.95) to Table II, and report query latency vs. N for HNSW. Your honest advantage then becomes: *no retrieval needed at write time at all* (the gate does not consult the store), plus no index-build cost. That is still a real, defensible claim — make that one instead.
- **Source:** Malkov & Yashunin, *Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs*, TPAMI 2020 (https://arxiv.org/abs/1603.09320); FAISS library (https://github.com/facebookresearch/faiss).

### P0-9. "Eliminating memory bloat" is contradicted by your own recall/precision

- LSG Stacked: Precision 0.529, Recall 0.924 ⇒ write rate ≈ 0.527·0.924/0.529 ≈ **92%**. LSG Multi-Turn writes ≈ 99.8%·(0.527/0.527) ≈ essentially everything. Neither eliminates bloat; both are near-pass-through, like the baselines you criticise.
- **Fix:** Report Write Rate as an explicit column in Table I for every model. Choose an operating threshold (on validation data, not test) that achieves a stated write-rate budget (e.g., ≤30% given prevalence 52.7% means you are *selecting*), and report precision/recall there. Discuss the precision–write-rate trade-off curve (a PR curve annotated with write rate) instead of a single threshold-0.5 operating point.

---

## 2. P1 — Major gaps a reviewer will demand

### P1-1. Novelty ≠ worth-storing (conceptual conflation)

Your gate is called "novelty filtering," but novelty (dissimilar to store) and memorability (should be kept for future use) are different: a novel joke is new but worthless; a repeated allergy statement is redundant but critical (it should *update*, not be ignored). Mem0 extracts *facts*, A-MEM builds *notes with keywords/links and evolves them*, Zep builds a *temporal knowledge graph* — none of them gate raw turns by novelty alone.
**Fix:** Rename the task in §III to "worth-storing prediction," define STORE = contains durable, future-useful information (preference, fact, entity attribute, task state) **regardless of redundancy** (redundant-but-important → STORE-and-deduplicate downstream), and add 2–3 counterexamples to §I. State explicitly that deduplication/update is downstream of the gate and out of scope.
**Sources:** Mem0 (arXiv:2504.19413); A-MEM (arXiv:2502.12110); Zep/Graphiti (arXiv:2501.13956); MemoryBank, AAAI 2024 (arXiv:2305.10250).

### P1-2. Promised matched-operating-point metrics are never reported

§III-A.2 promises F1@R=0.85 and F1@P=0.70. Table I has neither. This is exactly the analysis that would rescue the paper from the "F1 paradox" you identify.
**Fix:** Add F1@R=0.85, F1@P=0.70, plus MCC and balanced accuracy, thresholds chosen on a validation split. Add PR and ROC curves for LSG vs. best SLM vs. cosine.

### P1-3. Domain Adaptation (§IV-C, Eq. 6) is untested and statistically impossible as written

W ∈ R^{389×389} ≈ 151k parameters "optimised via few-shot gradient descent" with N ≤ 100 samples will overfit catastrophically; no experiment evaluates it.
**Fix:** Either (a) delete §IV-C, or (b) replace with a parameter-light method — class-centroid shift (translate by target−source centroid difference per class, 389 params) or CORAL (whiten/recolour covariances) — and evaluate it with N ∈ {0, 25, 50, 100} target labels. Untested equations must not appear in a journal submission.
**Source:** Sun & Saenko, *Deep CORAL*, ECCV Workshops 2016 (https://arxiv.org/abs/1607.01719).

### P1-4. No downstream evaluation — turn classification ≠ memory utility

Reviewers in this area now expect end-to-end QA/memory benchmarks, not only gate AUC.
**Fix:** Add at least one downstream evaluation: plug LSG (and the cosine baseline) in front of a fixed retriever+reader and run **LoCoMo** (ACL 2024) or **LongMemEval** (ICLR 2025). Report QA accuracy/F1 vs. write-rate. If that is too much scope, state it as a hard limitation and soften the conclusion's "scalable foundation for long-horizon agent memory" claim accordingly — currently §VI is one vague paragraph, which reads as evasion.
**Sources:** Maharana et al., *Evaluating Very Long-Term Conversational Memory of LLM Agents* (LoCoMo), ACL 2024, https://arxiv.org/abs/2402.17753; Wu et al., *LongMemEval*, ICLR 2025, https://arxiv.org/abs/2410.10813.

### P1-5. Missing baselines and ablations

Current baselines: cosine, an undefined "Entropy Gate (Perplexity)" (which LM? which threshold? no citation — define it or delete it), 2 SLMs, Mem0FactGate (undefined — is this Mem0-the-library? a prompt you wrote? cite/version it).
**Add:**
- Single models: LR-only, XGB-only, MLP-only on identical features (isolates the stacking gain — currently unproven).
- TF-IDF + LR (a strong, cheap lexical baseline).
- SBERT + LR only (your features minus metadata minus stacking minus calibration).
- Fine-tuned DistilBERT/BERT classifier (the obvious "why not just fine-tune BERT?" reviewer question).
- FAISS-HNSW cosine gate (P0-8).
- Always-store and random-at-prevalence baselines (anchors for P0-4).
**Ablations (one table):** K ∈ {0,1,2,4}; metadata on/off; each metadata feature ablated; γ ∈ {0.5,0.7,0.9,1.0}; stacking on/off; calibration ∈ {none, Platt, isotonic, temperature}.

### P1-6. Eq. (2) pooling dilutes the current turn and destroys speaker structure

h_t = Σ γ^k·SBERT(x_{t−k}) weights history at 0.7 + 0.49 vs. current turn 1.0, is unnormalised (norm grows with K), and averages across speakers — "Do you have pets?" + "Yes, I do" becomes a blur, which is the opposite of resolving anaphora.
**Fix:** Normalise by Σγ^k. Compare against: (i) concatenation [SBERT(x_t) ∥ SBERT(x_{t−1}) ∥ SBERT(x_t)−SBERT(x_{t−1})] (difference features capture the response-to-question relation), (ii) current-turn-only with metadata carrying context flags. Report which wins; keep the winner.

### P1-7. Related work is outdated and contains wrong citations

- [3] lists A-MEM as arXiv:2407.03264 (2024). The actual A-MEM paper is Xu et al., arXiv:**2502.12110** (2025), NeurIPS 2025.
- [2] cites Mem0 as a GitHub URL (2024). Cite the peer-reviewed version: Chhikara et al., *Building Production-Ready AI Agents with Scalable Long-Term Memory*, ECAI 2025, arXiv:2504.19413 — and use its LoCoMo numbers as your comparison point, not a self-defined "Mem0FactGate."
- Missing entirely: MemoryBank (Zhong et al., AAAI 2024, arXiv:2305.10250), Zep/Graphiti (Rasmussen et al., 2025, arXiv:2501.13956), LoCoMo and LongMemEval benchmarks, CoALA (Sumers et al., 2023, arXiv:2309.02427) for the memory-module taxonomy, and Letta (the renamed MemGPT system, https://github.com/letta-ai/letta).
- §II-A claim "prompting an LLM introduces 50–100 ms" is wrong by 1–2 orders of magnitude for a hosted LLM (typically 300 ms–2 s/turn); the 50–100 ms figure only fits a small local SLM. Fix the sentence and cite measured numbers from Mem0's paper.
**Fix:** Rewrite §II into 4 subsections: (a) memory architectures (MemGPT/Letta, Generative Agents, MemoryBank), (b) production fact-extraction/KG systems (Mem0, A-MEM, Zep), (c) benchmarks (LoCoMo, LongMemEval), (d) calibration & stacking (keep, expand with Niculescu-Mizil & Caruana 2005). End with a positioning sentence: what LSG does that none of these do (sub-ms *gate* before extraction, not a replacement for extraction).

### P1-8. Reproducibility details absent

Specify: exact SBERT checkpoint (`sentence-transformers/all-MiniLM-L6-v2`?), tokenizer/max length; LR (C, penalty, class_weight, scaler); XGBoost (η, λ, subsample, colsample); MLP (solver, α, max_iter, early-stopping split); meta-LR; calibration split sizes; random seeds; Bitext version/split and how intents were mapped to STORE/IGNORE (this mapping *is* your labelling function — publish it); PersonaChat split usage; threshold(s); SLM prompts, decoding settings, quantisation, hardware, and whether SLM latency includes prompt prefill. Add a code/data availability statement.

### P1-9. Metadata features are undefined and unscaled

`has_entity` — which NER model (added latency! see P0-3)? Pronoun list? `role_t` encoding (0/1?) and scaling: raw `len_t` (0–100+) concatenated with unit-norm 384-d embeddings will dominate LR and distort XGB splits.
**Fix:** Define each feature, its extractor and cost, standardise continuous features with a scaler fit on train only (state this), and ablate metadata as a block (P1-5).

### P1-10. Significance and ethics

Add bootstrap 95% CIs for AUPRC/AUC and a paired test (DeLong or permutation) for LSG vs. best SLM. Add 3–4 sentences on privacy: a write gate decides what about a user is retained long-term — consent, retention/deletion, and sensitive-data handling belong in an IEEE T-AI paper on agent memory.

---

## 3. P2 — Presentation / IEEE polish

1. **Title:** "Sub-Millisecond" and "Novelty Filtering" both become indefensible after P0-3/P1-1 fixes. Suggested: *"LSG: A Calibrated Lightweight Supervised Gate for Agentic Memory Write Decisions."* Move speed to the abstract with measured end-to-end numbers.
2. **Abstract:** see rewrite in §5. Remove "gold-standard human intent benchmarks verified via LLM-as-a-Judge" (contradiction), remove ">500×", add prevalence-anchored AUPRC and honest ECE.
3. **Eq. (1)** — replace per P0-7. **Eq. (2)** — normalise per P1-6. **Eq. (4)** — Platt form is 1/(1+exp(A·f+B)); note f_m should be the *decision function/logit*, state which.
4. **Fig. 2 placement:** it floats to page 4, detached from §V-D. Force placement near first citation; add bin-count histogram; identical bins for before/after.
5. **Table I:** add Write Rate, F1@R=0.85, F1@P=0.70, MCC columns; add prevalence/random row; footnote hardware for latency; bold only within-paradigm bests, not global (currently Mem0's 0.960 precision is bolded while losing on recall — confusing).
6. **Table II:** add FAISS-HNSW rows (P0-8); state batch size, threads; reconcile with Table I.
7. **Contributions list:** "Pareto Frontier Analysis" is an evaluation, not a contribution. Replace with the labelling protocol/dataset contribution (if P0-5 option 1 is done, this becomes your strongest contribution).
8. **Keywords:** replace "Pareto efficiency" with "cost-sensitive classification" or "edge inference."
9. **Limitations (§VI):** expand to: turn-level (not span/fact-level) gating; no downstream QA eval yet; calibration transfer across domains; single embedding model; PersonaChat/Bitext are synthetic/support domains, not real long-horizon logs; privacy.
10. **References:** fix [2], [3] per P1-7; add ~10 refs from §4; check every arXiv ID resolves.

---

## 4. Source map — every change and the paper behind it

| # | Change required | Specific paper (find it online) | Link / ID |
|---|---|---|---|
| 1 | Calibration comparison (Platt vs isotonic vs temperature), ECE pitfalls | Guo et al., ICML 2017, *On Calibration of Modern Neural Networks* | https://arxiv.org/abs/1706.04599 |
| 2 | Stacking/calibration without leakage; when isotonic > Platt | Niculescu-Mizil & Caruana, ICML 2005, *Predicting Good Probabilities with Supervised Learning* | https://icml05.csail.mit.edu/ |
| 3 | ECE binning pathology (bin counts, sensitivity) | Kumar et al., NeurIPS 2019, *Verified Uncertainty Calibration* | https://arxiv.org/abs/1904.01685 |
| 4 | AUPRC baseline = prevalence; report lift | Saito & Rehmsmeier, PLOS ONE 2015 | https://doi.org/10.1371/journal.pone.0118432 |
| 5 | LLM-as-judge validity limits; agreement ≠ accuracy | Zheng et al., NeurIPS 2023, *Judging LLM-as-a-Judge…* | https://arxiv.org/abs/2306.05685 |
| 6 | ANN baselines (HNSW) kill the O(N) strawman | Malkov & Yashunin, TPAMI 2020 (arXiv 2016) | https://arxiv.org/abs/1603.09320 |
| 7 | Production memory baseline + LoCoMo reporting norms | Chhikara et al., Mem0, ECAI 2025 | https://arxiv.org/abs/2504.19413 |
| 8 | Agentic note-based memory (vs turn gating) | Xu et al., A-MEM, NeurIPS 2025 | https://arxiv.org/abs/2502.12110 |
| 9 | Temporal KG memory positioning | Rasmussen et al., Zep, 2025 | https://arxiv.org/abs/2501.13956 |
| 10 | Long-term memory benchmark #1 | Maharana et al., LoCoMo, ACL 2024 | https://arxiv.org/abs/2402.17753 |
| 11 | Long-term memory benchmark #2 | Wu et al., LongMemEval, ICLR 2025 | https://arxiv.org/abs/2410.10813 |
| 12 | MemoryBank (forgetting curves, persona memory) | Zhong et al., AAAI 2024 | https://arxiv.org/abs/2305.10250 |
| 13 | Memory-module taxonomy for related work | Sumers et al., CoALA, 2023 | https://arxiv.org/abs/2309.02427 |
| 14 | Encoder identity & CPU cost | Reimers & Gurevych, Sentence-BERT, EMNLP 2019 (your [5], keep) + `all-MiniLM-L6-v2` card | https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 |
| 15 | Domain adaptation replacement (CORAL) | Sun & Saenko, ECCV-W 2016 | https://arxiv.org/abs/1607.01719 |
| 16 | MemGPT/Letta lineage (your [1], keep + add Letta) | Packer et al., 2023 | https://arxiv.org/abs/2310.08560 |

---

## 5. Copy-ready rewrites

### Abstract (replace wholesale; fill brackets with recomputed numbers)

> Write-time gating — deciding whether a dialogue turn should be committed to an LLM agent's long-term memory — is usually delegated to (i) brute-force cosine-similarity scans against the whole store, whose cost grows with store size, or (ii) an LLM/SLM call per turn, whose latency and cost dominate streaming agents. We present LSG, a supervised gate that predicts worth-storing directly from a frozen 384-d Sentence-BERT embedding of the current turn and a recency-weighted history window, five dialogue-metadata features, and a 2nd-stage logistic-regression meta-learner over three calibrated base classifiers (logistic regression, XGBoost, MLP). Labels were produced by [two human annotators with adjudication on a 300-turn audit subset, Cohen's κ = X.XX, extended by an LLM judge with frozen prompt/model Y — see §V-A]. On zero-shot transfer from Bitext customer support to held-out PersonaChat (N = 1,600 turns, STORE prevalence 52.7%), LSG attains AUPRC 0.XXX [95% CI …], comparable to Qwen2.5-0.5B (0.574) and Llama-3.2-1B (0.568) SLM gates, at end-to-end CPU latency of X.X ms/turn (median, incl. encoding) versus XX ms for the SLM gates and X.X ms for an exact cosine scan at N = 10,000 (XX ms for FAISS-HNSW at 95% recall). [Honest calibration sentence with recomputed ECE before/after.] LSG does not replace fact extraction or deduplication downstream; it provides a cheap, constant-time *first* gate before them.

### Contributions (replace the bullet list)

- **Task & labelling protocol:** formalises worth-storing prediction and provides a human-audited labelling protocol (codebook, κ, adjudication) for Bitext→PersonaChat zero-shot transfer — prior memory papers evaluate extraction/QA end-to-end but do not isolate the write-gate decision.
- **Architecture:** leakage-safe stacked ensemble with a single post-hoc calibration stage (Platt/isotonic/temperature compared), multi-turn pooling + metadata ablated.
- **Efficiency analysis:** end-to-end latency vs. exact and ANN (HNSW) cosine gates as store size grows, with classifier-only cost separated from encoder cost.
- **Operating-point analysis:** precision/recall/write-rate trade-offs at matched operating points, resolving the degenerate-pass-through F1 artefact.

### Metrics (§III-A replacement)

Report for every model: prevalence; Precision, Recall, F1 at a validation-chosen threshold; F1@R=0.85; F1@P=0.70; MCC; balanced accuracy; write rate; AUPRC and ROC-AUC with 95% bootstrap CIs; Brier score and ECE (10 equal-width bins, bin counts in figure) before/after calibration fit on a dedicated calibration split; end-to-end latency (median/p95, batch=1, hardware stated). Replace Eq. (1) utility with a sweep over false-negative:false-positive cost ratios c_FN/c_FP ∈ {1, 2, 5, 10}: Utility = TP − c_FP·FP − c_FN·FN, normalised per 1,000 turns.

---

## 6. Pre-submission checklist

- [ ] Recompute Table I + Figs. 1–2 from one script/one prediction set; prevalence + write-rate columns added
- [ ] ECE before/after calibration, source and target domains; calibration method comparison table
- [ ] Labelling protocol documented (annotators, κ sample, judge prompt/model/temperature in appendix)
- [ ] End-to-end latency protocol (hardware, threads, warmup, median/p95, incl. encoder + NER); Table I/II reconciled
- [ ] FAISS HNSW baseline in latency table at matched recall
- [ ] F1@R=0.85, F1@P=0.70, MCC reported; utility redefined or replaced with cost sweep
- [ ] Ablations: K, γ, metadata block + per-feature, stacking on/off, each base model solo, TF-IDF+LR, fine-tuned BERT
- [ ] Normalised pooling vs concatenation/difference features compared
- [ ] §IV-C either evaluated (centroid-shift/CORAL, N∈{0,25,50,100}) or deleted
- [ ] Downstream LoCoMo/LongMemEval plug-in eval, or explicit limitation + softened conclusion
- [ ] Related work rewritten; refs [2][3] corrected; §4 papers added
- [ ] Bootstrap CIs + paired significance vs best SLM
- [ ] Reproducibility paragraph (checkpoint, hyperparams, seeds, splits, SLM prompts/hardware) + code/data statement
- [ ] Limitations expanded (incl. privacy/retention); title/abstract/keywords updated per §3/§5

**Bottom line for the authors:** the honest version of this paper — "a near-free classifier gate that matches SLM *ranking* (both weak in absolute terms) before expensive extraction, with quantified latency including encoding and quantified calibration behaviour across domains" — is a solid IEEE T-AI workshop/short-paper contribution. The current version overclaims on speed, calibration, and bloat elimination in ways its own tables contradict. Fix the numbers, and the contribution stands on its own.