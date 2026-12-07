# ForwardEdit

**An LLM reads a model's weights and writes the weight edit itself. No training, no gradients; the GPU runs inference only.**

[한국어](README.ko.md) · [Full guide (install, tools, past studies)](docs/README_FULL.md) · [Status (KO)](docs/STATUS_1205.ko.md) · [Manuscript draft](paper/cross-task/manuscript_v2.md) · [Experiment names](docs/EXPERIMENT_NAMES.md)

![Summary of results: fact edits with context beat logit bias and steering on sealed data; without context, LoRA/MEMIT win; on IFEval thinking mode the edit is below budget forcing; decoding alone fixes most 4B defects.](docs/assets/summary/results_summary.png)

## Results at a glance (updated 2026-12-06)

| | Result | Verdict |
|---|---|---|
| ✅ Real-knowledge insertion (9B) | 70 rarely used MLP neurons repurposed as memory slots: sealed new facts **+73.3**; known facts, GSM, MMLU and ARC kept. Same-data LoRA +89.2 | Pass; LoRA higher |
| ✅/❌ Weights only vs forward observation (0.8B last letter) | Weights only: found the right head (L19 h5) but the edits had no effect. Forward allowed: an edit of that head passed sealed, **+8.2 ± 2.2** | Effective values needed forward observation |
| ✅ 27B 4-bit knowledge insertion (run 4) | Sealed new facts **+56.7 ± 4.5** (68 wrong→right / 0 right→wrong), known facts −1.25 (n.s.), GSM/MMLU/ARC kept. Run 2 had +70.8 but known capitals −10.0 (fail) | Pass. Same-data LoRA failed the guard on the registered grid, but at lr 3e-5 it passed sealed: +53.3, known −1.25. Comparable |
| ⚠️ 0.8B last-letter comparators | LLM edit +8.2 vs LoRA **+22.5**; full FT +19.3 (ARC −3.4, fail); same-slice FT +15.0 (ARC fail). Same-norm random deltas −1.8..0, sign flip −35.7 | Gain is specific to the designed values; LoRA higher |
| ❌ Weights-only vs forward, 3 more tasks + repeat run 3 (×2) | Weights-only: 4/4 failed validation. Forward: last-letter family sealed pass 1/6; 2 validation passes did not transfer (1 explained by wording dependence) | Forward editing is not reliably reproducible |
| ❌ Coding (4B Go) | One "end the answer" neuron: HumanEval-Go +4.55 ± 2.81 (z 1.6). LoRA +1.95 | Below the bar; above LoRA |
| ✅ Fact edit, fact in context (4B) | Sealed S **.920** vs .758 for the best no-edit setting. The margin holds after removing overlapping items: +.17 / +.13 (95% CI > 0). | Holds under pre-registered controls |
| ⚠️ Fact edit, no context (4B) | .682, below ROME .806, MEMIT .897 and LoRA .898. | Fitted methods win |
| ❌ 9B fact edit vs LoRA, same data | 40 rows: LoRA .743, edit .737 (both neighbours −12.5). 200: LoRA **.994**, edit did not freeze. 620: LoRA **.996**, edit .836 (ARC −0.85). | LoRA equal or better at every data size |
| ⚠️ IFEval loop repair (0.8B, thinking) | 20.8 → 65.6%, but budget forcing alone reaches 70.1%. | Error repair, not a capability gain |
| ⚠️ BFCL irrelevance (4B, real test, run once) | LLM edit **82.23** (+2.1 [1.2, 3.0] vs original 80.14), same-data LoRA 80.23 (+0.1). Edit − LoRA +2.0 [0.8, 3.2]. Prompt instruction alone 82.89. | Beats LoRA, not the prompt baseline |
| ⚠️ "Look at all parameters" (0.8B fact edit) | Editor with a full-parameter atlas: S .860, no-context S **.55** (current method .846 / .21). Full fine-tuning: **.994** with context, .06 without. | Full FT wins in context; atlas edit stores more facts in weights |
| ℹ️ 4B defect audit | Qwen's recommended repetition suppression alone raises accuracy from .775 to .862. | Remaining targets: long MATH reasoning, IFEval loops |

Claims follow three tiers ([protocol](docs/EDIT_EVALUATION_PROTOCOL.md#comparison-tiers-adopted-2026-11-24-prospective)):
1. Edited vs original model under the same recommended settings, and vs LoRA/MEMIT.
2. Edit + the best inference trick vs the trick alone.
3. Inference-only methods as a reference.

## What does not work yet
- No edit beats the best inference-time method on a real benchmark (budget forcing, recommended decoding).
- Without context, LLM-chosen values lose to fitted editors (LoRA, MEMIT). At 9B, LoRA wins even with matched data.
- On BFCL the edit does not beat a plain prompt instruction. In IFBench validation, ~54% of failures are label, conflict or grader problems, not model errors.
- High run-to-run variance: 2 of 5 sealed passes at 0.8B, with a different layer each run.
- The "fires on almost no tokens" claim is withdrawn: the edit changes ~99% of tokens by more than 1%, and ~2% by more than 5%.

## Next
- IFBench: clean the labels, then target truncation from long thinking on letter-counting prompts. Compare the LLM edit (effort max, full-parameter atlas) against LoRA and budget forcing. Then MedXpertQA-MM (vision) and Multi-IF (multi-turn).
- 4B: edit for efficiency (same MATH answers in fewer tokens) or for the remaining IFEval loops, tested on top of the recommended decoding.
- Re-score the remaining arms (no-context, 9B, 0.8B) without overlapping items; run 0.8B specificity controls.
- Paper: a focused workshop paper is feasible; main track is not yet. See the [readiness review (KO)](docs/PAPER_READINESS_1125.ko.md).

## Daily log
| Date | One line |
|---|---|
| 12-05 | 27B knowledge insertion run 4 passed sealed: +56.7, no known-fact damage. 0.8B last letter: LoRA +22.5 > edit +8.2; same-shape random deltas did nothing, sign flip −35.7. Weights-only editor failed 4/4; forward editor passed sealed 1/4. 27B LoRA at 3e-5: +53.3, comparable to the edit. 4B: edit 0/2 arms froze; LoRA 3e-5 passed, +48.3. 9B: edit +41.7 and LoRA +88.3, both pass. **27B independent replication: edit +63.3 passes (known +1.25); LoRA +74.2 fails on known −10.0.** **27B second replication: edit +39.8 (pass), LoRA +68.6 (pass, better on both insert and known). 27B sealed totals: edit 3/3, LoRA 2/3. 9B replication: edit +14.2 (known −8.75, fail), LoRA +36.7 (pass) → 9B totals edit 1/2, LoRA 2/2.** Both fail the reversal probe. Location/value split: right location + fixed rule = 0, LLM values = +8.2. Repeat run 3: 0/2. [log](docs/daily/2026-12-05.ko.md) |
| 12-06 | **4B broad quality edit (MMLU/ARC/GSM/BBH at once): no freeze on validation (all 3 candidates −1.2 to −2.3).** The editor made 1024-token-capped "Wait" loops finish; only 1 of 6 un-cut items became correct and 8 correct items flipped. LoRA self-distillation of the step-by-step prompt, sealed pooled +1.10 ± 0.74 (fails; GSM +4.3, unseen BBH −3.2). The step-by-step prompt alone: sealed −0.32 ± 0.71. No evidence for broad quality gains at 4B by either method. 9B knowledge replication 3 started. **9B replication 3: edit fails validation known (−5 to −7.5, no freeze); LoRA +25.8 passes → 9B edit 1/3, LoRA 3/3.** **Llama-family Tulu-3-8B: edit inserts ~nothing on validation (no freeze; editor best +6.1); LoRA sealed +78.3 but known −10.0 (fail). The edit method did not carry over from Qwen (n=1).** **Fair LoRA (chosen on discovery only, like the editor; 9B r5): no freeze. Validation known −13.75 to −18.75, worse than the edit (−5 to −7.5); the registered LoRA passed only thanks to validation selection.** **4B GSM-only edit: sealed +3.50 ± 0.92 (14/0) PASS, preserves clean. But it is a format repair (append a bare final-number line when the bolded answer is followed by another number); under a lenient grader the gain is 0.** **Fair LoRA on 9B r3/r4: both froze but failed sealed (r3 MMLU −0.9, 2.1 SE; r4 known −11.25). 9B under equal information: edit 1/3, fair LoRA 0/3.** **Tulu r2: edit reached validation insert +83.3 but missed the freeze by one known item (−5.0, 2.04 SE).** **GSM comparators: a "final line with only the number" prompt +2.75 ± 1.43 (22/11); GSM LoRA distill +2.25 ± 1.24 (17/8). The edit (+3.50, 14/0) is +0.75 ± 1.15 over the prompt (n.s.); its advantage is zero collateral flips.** **27B fair LoRA r6b: froze but failed sealed (insert +85.6, known −8.75, ARC −0.43). Equal information: 9B edit 1/3 vs fair LoRA 0/3; 27B 1/1 vs 0/1.** **Sequential editing (9B with 60 inserted capitals, then 60 football-club founding years): sealed PASS. New clubs +49.2 ± 4.7, earlier capitals −0.83 (50 of 51 kept), preserves clean. The two edits touch disjoint parameters (layer-20 MLP vs layer-31 attention).** **Tulu fair LoRA: froze and passed sealed (insert +77.5, known −2.5). Equal-information tally: 9B edit 1/3 vs 0/3, 27B 1/1 vs 0/1, Tulu 0/1 vs 1/1 → the edit advantage holds only on Qwen.** **Sequential LoRA comparator: no checkpoint met the guard (new clubs 60/60 but known clubs 69→≤58, known capitals −7 to −9); only the edit passed this stage.** **Cost: an editor run takes 1.5–8 h and $18–88 of API (median ~$25); a LoRA grid takes 1–3.5 GPU-h with no API cost (5–40 min once the config is known). The edit's advantage is a small, readable change and neighbour preservation, not cost.** **Edit vs prompting (9B sealed): retrieving the one matching fact into the prompt (15 tokens) gives +91.7, above the edit (+41.7) and LoRA (+88.3); 8-shot exemplars +5.8 and thinking +12.5, so the targets were truly absent. Facts not given: neither edit nor LoRA improves them; LoRA loses 10.9 points on other countries' known capitals (3.0 SE), the edits lose nothing significant.** **27B fair LoRA r5: insert +80.0 but ARC −0.43 (2.3 SE), FAIL. Final equal-information tally: edit 3/6, fair LoRA 1/6 (9B 1/3 vs 0/3, 27B 2/2 vs 0/2, Tulu 0/1 vs 1/1).** **Pivot from fact lists to broad code edits. 4B Go/Rust/C++ correctness edit: validation +1.05 ± 1.05 (z 1.0), no freeze. The only cross-item fix was Go formatting (the model appends its own, often wrong, test function); about half of failures are logic errors. LoRA comparator running.** **Unnamed-language requests → Go/Rust/C++ (4B): sealed PASS. Compiling systems-language code 0% → 71.7 ± 2.6% (300 items) vs 48.7% for the same instruction as a system prompt; explicit-language coding, GSM, MMLU and ARC preserved. Four gated dead L31 neurons (30,720 values); routes almost everything to C++, graded on compile validity, not functional correctness.** **Qwen2.5-Coder-7B Go/Rust/C++ correctness edit: no freeze either (validation −0.35 ± 0.61); again only format fixes (Go self-tests, Rust regex import). LoRA comparator for the language edit, sealed: 79.0% (all Go) > edit 71.7% but explicit JavaScript −5.6 (2.5 SE) → FAIL; the edit is the only PASS. Coder-7B and 9B language-edit replications running.** [log](docs/daily/2026-12-06.ko.md) |
| 12-04 | A weights-only editor had no effect; a forward-observing editor passed sealed (+8.2, 0.8B last letter). 27B knowledge insertion failed on neighbour damage. Go coding +4.55 (below bar). 12-02/03: 9B knowledge +73.3 pass (LoRA +89.2); 0.8B verb local edit +66.4 pass (LoRA +84.5). [log](docs/daily/2026-12-04.ko.md) |
| 12-01 | Second letter-constraint run also ended with no freeze (confirmation +3.5±3.3). An LLM-written rule changed all 186 matrices of the 0.8B model: sealed S .833 vs no-edit .836 (PS +10.0±3.4, regression pass). Versus full FT (.994): cosine 0, effect in L0–7 vs FT's L8–15, a different solution. [log](docs/daily/2026-12-01.ko.md) |
| 11-30 | First IFBench letter run ended with no freeze; budget forcing on the test: .617 vs .603 (+1.3, CI [0.0,+3.0]). Second run with edit-design tools (in progress): a gated L29 neuron edit that closes runaway enumeration gives +6.0±3.4 on unexposed letter items (truncation .264→.128), no loss on other constraints; not yet frozen. [log](docs/daily/2026-11-30.ko.md) |
| 11-29 | 4B IFBench "letter-constraint over-thinking" preregistered; budget forcing (16384) chosen as comparator. Editor in progress (19/40): boosting the reasoning-close token cut truncation but is at noise on unexposed items (+2.67±3.53). Failed-candidate postmortem led to edit-design tools (staging). [log](docs/daily/2026-11-29.ko.md) |
| 11-28 | 9B SimpleVQA base reproduced at 51.06% (published 51.2). LLM edit with full-parameter atlas (effort max, no caps) was at noise on unexposed items (−0.3±0.66): no freeze, so no SimpleVQA eval. Editing did not help a missing-knowledge task. [log](docs/daily/2026-11-28.ko.md) |
| 11-27 | BFCL real test: LLM edit +2.1, beats LoRA (+0.1) but not the prompt instruction (+2.8). 0.8B: full-parameter atlas helps the editor; full fine-tuning wins in context. IFBench: ~54% of validation failures are not model errors. [log](docs/daily/2026-11-27.ko.md) |
| 11-26 | Weak-benchmark 4B baselines; BFCL irrelevance labels found mostly wrong; with clean labels LoRA passes all 4 criteria; LLM edit passes confirmation (freeze pending). [log](docs/daily/2026-11-26.ko.md) |
| 11-25 | Controls pass for in-context fact edits; "sparse" claim withdrawn; 9B data-matched (40/200/620 rows): LoRA equal or better at every size. [log](docs/daily/2026-11-25.ko.md) |
| 11-24 | 9B blind fact edit froze but failed regression; MoVA-36B runs on one 24 GB GPU; three-tier comparison adopted. [log](docs/daily/2026-11-24.ko.md) |
| 11-23 | Edit beats logit bias and steering on validation; LoRA/MEMIT beat the edit without context; 2/5 replicate passes. [log](docs/daily/2026-11-23.ko.md) |
| 11-22 | Cross-task study: 15+ tasks, edits help knowledge, not computation. [summary](docs/CROSS_TASK_STUDY_1122.ko.md) |

## Quick start
```bash
git clone https://github.com/AnamKwon/ForwardEdit.git && cd ForwardEdit
python3 -m venv .venv && .venv/bin/python -m pip install -e '.[lm,mcp,test]'
```
Connect an MCP client (Claude, Codex, …) as described in the [full guide](docs/README_FULL.md#connect-an-llm-client). Rules: [inference-only contract](docs/INFERENCE_ONLY_CONTRACT.md) · [data separation](docs/EDIT_EVALUATION_PROTOCOL.md).

Numbers come from host evaluation records. Run artifacts are **not bundled**. Inspired by [Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/); no superiority over WSP is claimed.
