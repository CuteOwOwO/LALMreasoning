# Audio Reasoning Accessibility — Agent Experiment Brief
2026-12-09 | Exploratory pilot, not a claim of novelty

> 2026-12-09 更新：使用者將核心問題澄清為「明明都是表示一個東西，為什麼推理正確率差很多」，並要求參考 CV／world model，以及每輪獨立資料夾與 Markdown 紀錄。原 brief 保留作歷史起點；新的概念框架與文獻見 [v003](../experiments/v003_20261209_representation_computation_review/README.md)，實驗版本見 [INDEX](../experiments/INDEX.md)。不要把本文件全部條目視為已驗證或已執行的方案。

## Objective
Investigate whether representations that encode the same task-relevant concept differ in their usefulness to a frozen LALM's reasoning machinery. Do not assume text alignment is necessary or sufficient. Focus on audio; no vision experiments.

Two tracks: (A) low-cost mechanistic pilot first; (B) Audio-TIGER for the course final, after the pilot. Preserve existing project code and use a separate experiment directory. Inspect current repo/model/environment and GPU availability (e.g. nvidia-smi) before implementation; do not assume a specific server, GPU, or available checkpoint. Start with the existing LALM, preferably Qwen2.5-Omni if already supported. Avoid large downloads/training before smoke tests.

## A. Matched-concept experiment
Construct triples for the same target concept:
- Text: “dog”
- Speech: TTS or human saying “dog”
- Sound: actual dog barking
Use other categories (cat, rooster, rain, thunder, instruments, etc.) and multiple independent clips/voices. ESC-50 is a candidate source; check licensing and available splits. Only ask about properties shared by the three forms; a bark contains extra information that the word dog does not. For temporal questions use matched event sequences with explicit equivalent text/speech descriptions.

Use identical text question and answer choices across conditions, randomize choice order jointly, avoid leaking class names in prompts or filenames. Include label identification, one-step knowledge questions and multi-step questions; prefer unambiguous answers. Add synthetic randomized rules (e.g. dog maps to X, X maps to Y) to separate compositional reasoning from memorized world knowledge. Validate text controls first. Split by clip/source, concept and question template; keep a held-out concept/template set.

Start with 10 concepts × 5 recordings × 3 question types; 3 modalities. Scale only after verifying outputs. Report all examples and the subset where all modalities correctly identify the task-relevant concept, using the same pre-intervention subset for comparisons. Recognition success is not proof of full information equivalence.

## B. Mechanistic measurements (no training initially)
Capture post-projector audio tokens, residual stream at every accessible LLM layer, and final prompt-token activation before any answer is generated. Use consistent question-token anchors for cross-modal comparisons; sequence lengths differ, so don't naively subtract unmatched tokens. Save pooled summaries and selected token sequences, not all activations for all runs if storage is constrained.

Measure:
- Perception accuracy and reasoning accuracy, paired modality gaps, correct-answer logit margin (if MCQ labels are single tokens; otherwise score sequences consistently).
- Layer-wise concept probe accuracy on held-out clips/voices; train probes only on training split. Probe decodability is not causal use.
- Semantic geometry: cosine similarity for matched anchors, CKA across paired examples, within/between-concept distances. Report norm and token length as covariates. CKA is a population metric, not a per-example measure.
- Token redundancy: adjacent-token cosine, effective rank, length, attention mass/entropy where available. Treat correlations as hypothesis-generating.

## C. Controlled interventions (priority order)
Freeze all original weights. Apply only to selected audio/prompt hidden states; document precisely where the hook operates.
1. Repeat exact input embeddings in controlled positions (not merely repeat words in text); compare natural repeated speech, matched length controls, and position handling. Beware RoPE/attention-mask changes and out-of-distribution artifacts.
2. Compress neighboring audio tokens (mean/merge) vs matched token removal and random merging. Measure both perception and reasoning; verify attention masks and position IDs.
3. Patch matched same-layer question-anchor activations from text/speech/sound runs, before answer generation. Include same-modality donor, wrong-concept donor, shuffled donor, and norm-matched random perturbation. Patch before downstream layers run; no answer-token leakage. A rescue indicates causal influence of patched states, not uniquely localized computation.
4. Estimate a low-rank steering direction on training examples (e.g. paired successful-minus-failed matched states). Test held-out concepts/templates with frozen model, small strength sweep on validation only. Compare norm-matched random directions and a semantic text-alignment direction.

Start with steps 1–3. Do not call a successful patch a universal reasoning direction.

## D. Optional learned transformation
Only if C produces a useful signal. Compare identity, text-alignment-only map, reasoning-only low-rank residual map, combined objective, with matched parameter budgets. Example: T(z)=z+U V^T z, initialized near identity. Freeze LLM and encoder; use question-independent mapping at a pre-question audio position when possible. Train on multiple question types per concept, never optimize each test example using its answer.

Reasoning loss can be answer CE; preserve concept and acoustic information with independently measured recognition, temporal/attribute probes, and a small displacement regularizer. Semantic preservation constraints are proxies, not proofs. Include text/speech controls to test whether improvements merely reflect generic task learning.

Main hypothesis: reasoning gains can occur without increased text similarity, and semantic alignment gains need not imply reasoning gains. This is falsifiable. Report failure, including if alignment predicts all observed gains or effects do not generalize. A map may still internally induce text-like states; inspect later layers.

## E. Course final: Audio-TIGER (separate track)
Use disjoint text math/logic training problems with verifiable answers (e.g. GSM8K train, or OpenR1 subset where appropriate). Convert to faithful spoken forms with TTS; normalize math notation and check transcript equivalence. Run text and speech inference on the same model, mine text-correct/speech-wrong D10. Include ASR/control to distinguish transcription errors.
- First run 200–500 candidates; report D11/D10/D01/D00 and sampled rollout reward variance (all-wrong groups provide no relative accuracy signal).
- If feasible train LoRA/SFT as quick baseline, then audio-conditioned GRPO (answer correctness + format; no text alignment loss). Verify actual trainer support for the model and audio inputs; do not silently switch to text-only.
- Compare base, random audio training, difficulty-matched hard audio training, and D10 training using matched data size and compute/rollout budget where feasible. Text GRPO is optional control.
- Evaluate held-out spoken math/logic and independent SAKURA/MMAU subsets, with no train/test overlap. Key question: does speech training transfer to non-speech acoustic reasoning? No guarantee.
- Do not conflate this track with mechanistic pilot; a positive result warrants further analysis, not a proof of mechanism.

## Deliverables / acceptance
Create reproducible scripts/configs, JSONL manifests (sample_id, concept, source, modality, question, choices, gold, split), raw per-example predictions and metrics, plots, and REPORT.md with exact commands, model revision, seeds, hardware, failures, and limitations.
Report paired bootstrap CIs (cluster by concept/clip as appropriate), paired correctness counts/McNemar for fixed matched items, and distinguish inference sampling variability from independent training runs. No fabricated results. Before expensive runs, finish a 3-concept smoke test and inspect concrete examples. Prioritize a small honest pilot over a large incomplete pipeline.

## Reading list (verify full papers before claiming novelty)
- SAKURA: https://arxiv.org/abs/2505.13237 — audio perception vs multi-hop reasoning.
- TIGER: https://arxiv.org/abs/2611.10552 ; https://github.com/minhngh/Tiger — gap-targeted data selection + visual GRPO.
- Anatomy of the Modality Gap: https://arxiv.org/abs/2603.01502 — speech/text internal states and information dilution; repeated-word control has confounds.
- Causal Tracing of Audio-Text Fusion: https://arxiv.org/abs/2603.13768 — layer/token causal tracing.
- ORCA: https://arxiv.org/abs/2607.06014 — connector geometry and preservation.
- DenseAV: https://arxiv.org/abs/2406.05629 — speech vs environmental sound grounding.
- CoAT: https://arxiv.org/abs/2606.18273 — audio latent thinking.
- Acoustic memory: https://arxiv.org/abs/2605.27039 — representation/retrieval mismatch.
- ConvexLLM: https://arxiv.org/abs/2610.23539 — convex text-embedding interface.

Working title: Beyond Semantic Alignment: What Makes Audio Representations Reasoning-Accessible?
