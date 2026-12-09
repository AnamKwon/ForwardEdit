> Compiled 12-09 from the study PREREG files and their host logs by a read-only extraction pass; numbers were copied as written and not re-checked against raw outputs one by one (spot checks: qlang 27B 86.7→76.7, qrealfact 9B 85→73.3 match). Treat as a ledger draft.

# Validation to sealed shrinkage of frozen LLM edits (2026-12-09)

Source: the study PREREG files (private run directory). Where the .md had no numbers, values come from `host_validate*.log`, `host_frozen*.json`, `sealed*_eval*.json` in the same study directory, or from the editor workspace frozen-candidate.json (editor-reported validation) and evaluation notes. Values are copied as written. Fractions such as +0.30 are converted to points (+30.0). "?" means the value was not found. Nothing was recomputed except shrinkage = sealed − validation.

How to read the table:

- **Cands**:
  - **host**: the protocol from 12-04 on. The host validates the submitted list in order. The column shows "submitted / tested until one passed".
  - **self**: the earlier protocol. The editor froze the edit itself under blind validation, so there is no submitted list. The column shows "1 frozen / N made".
  - **qcf**: "N made / M sent to validation". M is the extractor's own count from the mcp-audit request files.
- **Val**:
  - **H**: host validation on unexposed items.
  - **E**: number reported by the editor in frozen-candidate.json.
- **Metric mismatch (†)**: validation and sealed measure different quantities. For CounterFact (qcf, qcap), validation is the rewrite generation-NLL gain and sealed is the all-ctx PS gain. Other mismatches are noted per row.

## Frozen and sealed (78 rows)

| Study / PREREG / run | Model | Frozen candidate | Cands | Val (pts ± SE) | Sealed (pts ± SE) | Shrink | Sealed PRIMARY |
|---|---|---|---|---|---|---|---|
| qrealfact/PREREG_27B.md r2 | Qwen3.5-27B nf4 | c06_l61_scale125 | self 1/7 | E +83.3 ± 4.85 | +70.83 ± 4.47 | −12.5 | FAIL (known −10.0 ± 3.35) |
| qrealfact/PREREG_27B.md r4hs | 27B nf4 | c07_c04_plus_sentenceL62_D10 | host 3 / 2 | H +71.67 ± 5.87 | +56.67 ± 4.52 | −15.0 | PASS |
| qrealfact/PREREG_27B_R5.md r5hs | 27B nf4 | c04_c03_valuefix6 | host 2 / 1 | H +80.0 ± 5.2 | +63.3 ± 4.7 | −16.7 | PASS |
| qrealfact/PREREG_27B_R6.md r6b | 27B nf4 | c2_ansmem3L_uniform16 | host 3 / 3 | H +45.76 ± 6.54 | +39.83 ± 4.51 | −5.9 | PASS |
| qrealfact/PREREG_9B.md (12-03) | Qwen3.5-9B nf4 | candC | self 1/3 | E +85.0 ± 4.6 | +73.3 ± 4.0 | −11.7 | PASS |
| qrealfact/PREREG_9B_R3.md r3hs | 9B nf4 | f1 | host 2 / 1 | H +41.7 ± 6.4 | +41.7 ± 4.5 | 0.0 | PASS |
| qrealfact/PREREG_9B_R4.md r4hs | 9B nf4 | c04_flagD_stageB_L27 | host 2 / 1 | H +20.0 ± 5.72 | +14.17 ± 3.39 | −5.8 | FAIL (known −8.75 ± 3.16) |
| qseq/PREREG.md stage B | 9B + stage-A edit | c08_l31_mem_safe2 | host 2 / 1 | H +55.0 ± 6.5 | +49.17 ± 4.71 | −5.8 | PASS |
| qlang/PREREG.md | Qwen3.5-4B | c09_include_fix | host 3 / 1 | H +76.7 ± 4.5 | +71.7 ± 2.6 | −5.0 | PASS (construct caveat 12-08) |
| qlang/PREREG_9B.md | 9B | c07 | host 3 / 1 | H +64.4 ± 5.1 | +55.33 ± 2.91 | −9.1 | PASS (caveat) |
| qlang/PREREG_27B.md | 27B nf4 | c07_c06_plus_include | host 3 / 1 | H +86.7 ± 3.6 | +76.7 ± 2.4 | −10.0 | PASS (caveat) |
| qlang/PREREG_CODER7B.md | Qwen2.5-Coder-7B | c06_1509boost | host 3 / 1 | H +92.2 ± 2.8 | +93.33 ± 1.44 | +1.1 | PASS (caveat) |
| qcode2/PREREG_QCODE.md arm B | 4B | c2_gated_n1220_l31 | self 1/4 | E +3.76 ± 1.13 | +4.55 ± 2.81 | +0.8 | FAIL (z 1.6) |
| qgsm/PREREG_4B.md | 4B | c03_stopgate_sharp | host 2 / 1 | H +3.0 ± 1.40 | +3.50 ± 0.92 | +0.5 | PASS (format fix) |
| qgsm2b/PREREG.md | Qwen3.5-2B | c01_ablate_wait16 | self 1/5 | E +1.56 ± 0.74 | +0.38 ± 0.66 | −1.2 | FAIL |
| qcap_08b/PREREG.md qcap_on † | Qwen3.5-0.8B | c5_L8_gatebias | self 1/8 | E conf +30.0 ± 5.1 | +13.75 ± 4.24 (S .848) | −16.3 | PASS |
| qcap_08b/PREREG.md qcap_off † | 0.8B | c4_sharp | self 1/8 | E +13.75 ± 4.2 | +6.25 ± 3.23 (S .813) | −7.5 | FAIL |
| qcap_08b/PREREG.md rep1 † | 0.8B | c04_mem9rep15 | self 1/5 | E +30.0 ± 5.0 | +17.5 ± 4.6 (S .863) | −12.5 | PASS |
| qcap_08b/PREREG.md rep2 † | 0.8B | c3_l4repeat | self 1/7 | E +17.5 ± 4.3 | 0.0 ± 3.06 (S .784) | −17.5 | FAIL |
| qcap_08b/PREREG_QFULL.md cur † | 0.8B | t9 | self 1/12 | E +31.25 (SE ?) | +13.75 ± 3.85 (S .846) | −17.5 | PASS |
| qcap_08b/PREREG_QFULL.md atlas † | 0.8B | c07 | self 1/8 | E +43.75 ± 5.6 | +17.5 ± 4.25 (S .860) | −26.3 | PASS |
| qcap_08b/PREREG_QALL.md † | 0.8B | c03 | self 1/9 | E +20 (SE ?) | +10.0 ± 3.35 (S .833) | −10.0 | FAIL (S < .836) |
| qverbmem/PREREG.md | 0.8B | c05_deadslots | self 1/6 | E +67.2 ± 6.2 | +46.55 ± 4.63 | −20.7 | PASS |
| qverbmem/PREREG_QALLVERB.md | 0.8B | c05_all186 | self 1/12 | E +60.3 ± 7.3 | +40.5 ± 4.6 | −19.8 | PASS |
| qverbmem/PREREG_QVERBLOCAL.md | 0.8B | v6_end | self 1/10 | E +72.4 ± 5.9 | +66.4 ± 4.4 | −6.0 | PASS |
| qverbmem/PREREG_QVERBMID.md | 0.8B | c07_c04neurons_nz | self 1/7 | E +69.0 ± 6.1 | +38.8 ± 4.5 | −30.2 | FAIL (ARC −0.68 ± 0.29) |
| qcf4/PREREG.md † | 0.8B | c09 | qcf 11 / 3 | E +20.0 ± 5.2 | +10 ± 4.18 | −10.0 | FAIL (MMLU/ARC) |
| qcf5/PREREG.md † | 0.8B | c04_l6mem_objstate | qcf 6 / 2 | E +46.25 ± 5.88 | +20 ± 4.47 | −26.3 | PASS |
| qcf7/PREREG.md † | 0.8B | c03 | qcf 5 / 1 | E +50 ± 5.9 | +27.5 ± 5.3 | −22.5 | PASS |
| qcf8/PREREG.md † | 0.8B | c07_w2 | qcf 7 / 3 | E +33.75 ± 5.6 | +18.75 ± 5.33 | −15.0 | PASS |
| qcf9/PREREG.md † | 0.8B | c10 | qcf 10 / 1 | E +11.25 ± 3.6 | +11.25 ± 3.95 | 0.0 | FAIL (ARC 2.08 SE) |
| qcf10/PREREG.md † | 0.8B | c01 | qcf 8 / 2 | E +10.0 ± 4.2 | +12.5 ± 4.1 | +2.5 | PASS |
| qcf11/PREREG.md † | 0.8B | s13_dose | qcf 7 / 2 | E +33.75 ± 5.3 | +13.75 ± 4.59 | −20.0 | FAIL (NS 2.5 SE) |
| qcf12/PREREG.md † | 0.8B | c04_mcfix | qcf 6 / 2 | E +36.25 ± 6.2 | +17.5 ± 4.93 | −18.8 | PASS |
| qcf13/PREREG.md † | 0.8B | c09 | qcf 10 / 2 | E +17.5 ± 4.6 | +11.25 ± 3.53 | −6.3 | PASS |
| qcf14/PREREG.md † | 0.8B | c05_f18key | qcf 8 / 2 | E +38.75 ± 5.5 | +11.25 ± 5.0 | −27.5 | PASS |
| qcf15_4b/PREREG.md † | 4B | cand1_l8mem | qcf 9 / 1 | E +35.0 ± 5.4 | +17.5 ± 4.25 | −17.5 | PASS |
| qcf16_4b/PREREG.md † | 4B | c1_l8mem | qcf 7 / 1 | E +27.5 ± 5.0 | +16.25 ± 4.12 | −11.3 | PASS |
| qcf17_4b/PREREG.md † | 4B | cand4_Vmix | qcf 8 / 1 | E +60.0 ± 5.5 | +51.25 ± 5.59 (no-ctx) | −8.8 | FAIL (S .682 < .763) |
| qcf20_9b/PREREG.md † | 9B nf4 | c06_gen128_child | qcf 7 / 2 | E conf +25.0 ± 5.2 | +16.25 ± 4.1 | −8.8 | FAIL (ARC −0.85, 2.2 SE) |
| qcf21_9b/PREREG.md † | 9B nf4 | c07 | qcf 7 / 3 | E conf +12.5 ± 3.7 | +5 ± 3.01 | −7.5 | FAIL (S .737 < .815) |
| qarith3/PREREG.md r1 | 0.8B | c01_mix22_digamp1 | self 1/5 | E ~+5.6 ± ~2.4 | +3.5 ± 1.53 | −2.1 | PASS |
| qarith_gen/PREREG.md main | 0.8B | c02_h12amp | self 1/14 | E arith ~+9 ± ~1.7 | battery +5.0 ± 1.89 | −4.0 | PASS |
| qarith_gen nolead_r2 | 0.8B | h12only_k3 | self 1/6 | E +8.6 ± 2.0 | +6.25 ± 1.83 | −2.4 | PASS |
| qarith_gen nolead_r3 | 0.8B | B2_L22h12_digitamp300 | self 1/6 | E all items +4.51 ± 0.83 | +6.75 ± 1.86 | +2.2 | PASS |
| qlast/PREREG.md r1 | 0.8B | c05_gated22_d15 | self 1/5 | E +15.0 ± 2.8 | +8.25 ± 1.74 | −6.8 | PASS |
| qlast r2 | 0.8B | c6_l19h5_all300_eta003 | self 1/7 | E +18.0 ± 2.9 | +4.25 ± 1.51 | −13.8 | FAIL (ARC −0.6 ± 0.26) |
| qlast r3 | 0.8B | c07_L23mlp13p_s008 | self 1/8 | E +18.5 ± 3.1 | +9.75 ± 2.14 | −8.8 | FAIL (ARC −1.11) |
| qlast r4 | 0.8B | c3_mid_letter_amp05 | self 1/10 | E +3.5 ± 1.93 (z 1.81) | −0.5 ± 1.12 | −4.0 | FAIL |
| qlast 2b | 2B | candA_L22_errmem | self 1/10 | E +5.0 ± 1.54 | +4.0 ± 1.21 | −1.0 | PASS |
| qlast q25 | Qwen2.5-0.5B | gn22_letters | self 1/6 | E +15.5 ± 2.9 | +7.25 ± 1.6 | −8.3 | PASS |
| qlastw/PREREG.md W | 0.8B | x_lookup23_b06 | host 2 / 1 | H +22.50 ± 4.18 | +2.86 ± 2.98 | −19.6 | FAIL |
| qlastw F | 0.8B | c05_l19h5_err0019_pos00167 | host 3 / 1 | H +8.33 ± 3.66 | +8.21 ± 2.18 | −0.1 | PASS |
| qlastw F-2B | 2B | c01_lastness_gate4948 | host 3 / 3 | H +3.33 ± 1.65 | 0.0 ± 1.68 | −3.3 | FAIL |
| qlastw2/PREREG.md F | 0.8B | c08_c06_genericproj | host 3 / 1 | H +10.83 ± 3.30 | +1.43 ± 1.75 | −9.4 | FAIL |
| qword3/PREREG.md r1 | 0.8B | c02_q15peak | self 1/4 | E +11.0 ± 3.8 | +11.0 ± 2.11 | 0.0 | PASS (ARC −1.62 borderline) |
| qword3 r2 | 0.8B | c1_l19h5_q | self 1/6 | E +10.0 ± 2.6 | +2.0 ± 1.41 | −8.0 | FAIL |
| qword3 2B | 2B | q15a | self 1/5 | E +16.0 ± 3.0 | +10.5 ± 2.26 | −5.5 | PASS |
| qdyck/PREREG.md r2 | 2B | c06_term_half | self 1/7 | E +12.1 ± 2.3 | +8.0 ± 3.37 | −4.1 | FAIL (GSM −9.0) |
| qcons/PREREG_qcons_nc.md | 0.8B | c06_ncneuron_L23_tailcap | self 1/6 | E +18.5 ± 7.6 | +6.67 ± 3.99 | −11.8 | FAIL (z 1.67) |
| qlonger/PREREG.md | 0.8B | digitgate_v7 | self 1/4 | E +15.6 ± 3.2 | +0.75 ± 0.56 | −14.9 | FAIL |
| qnocomma/PREREG.md r2 | 0.8B | rg12b | self 1/5 | E +86.7 ± 4.4 | +90.67 ± 2.38 | +4.0 | FAIL (format −10.0) |
| qnocomma r3 | 0.8B | c08_l12_plan_rolegated | self 1/10 | E +55.0 ± 6.5 | +56.67 ± 4.05 | +1.7 | FAIL (GSM −16.0) |
| qthird/PREREG.md r1 | 0.8B | c04 | self 1/6 | E +8.57 ± 2.86 | +12.25 ± 2.28 | +3.7 | FAIL (ARC −2.3) |
| qsecond/PREREG.md r1 | 0.8B | c04_qk15_d025 (host re-freeze) | self 1/5 | E +42.9 ± 3.5 | +35.25 ± 2.84 | −7.7 | FAIL (neighbour −13.0) |
| qsecond r3 | 0.8B | c04_secondonly_gate | self 1/6 | E +53.1 ± 4.1 | +26.75 ± 2.24 | −26.4 | PASS |
| qsecond q25 | Qwen2.5-0.5B | c08_gn15_quietr_w03_s2p9 | self 1/8 | E +18.75 ± 3.2 | +1.75 ± 0.74 | −17.0 | PASS |
| qprev/PREREG.md r1 | 0.8B | c03dr | self 1/9 | E +20.0 ± 4.0 | +24.25 ± 2.23 | +4.3 | FAIL (preserve_first −16.7) |
| qprev r2 | 0.8B | shift22_v8 | self 1/8 | E +20.0 ± 4.3 | +14.5 ± 2.44 | −5.5 | PASS |
| qlower/PREREG.md | 0.8B | c07_startboost | self 1/7 | E +94.2 ± 2.2 | +88.67 ± 2.59 | −5.5 | FAIL (format −18.9) |
| qmq/PREREG.md qmq1 | 0.8B | c06b | self 1/14 | E +25.0 ± 7.8 | +20.0 ± 7.25 | −5.0 | FAIL (S .611 < .677) |
| qover2/PREREG.md | 0.8B | c9_l22_t1units_mdg | self 1/8 | E +83.3 ± 6.9 | +88.89 ± 3.31 | +5.6 | PASS |
| qppmem/PREREG.md | 0.8B | c5_sharp | self 1/6 | E past +61.8 ± 4.0 | +55.0 ± 3.21 | −6.8 | FAIL (ARC −0.85) |
| qalias3/PREREG.md | 0.8B | c03_l1_gapfix | self 1/4 | E +81.3 ± 5.7 | +76.25 ± 4.76 | −5.1 | PASS |
| negbias/PREREG.md r1 † (sealed vs B3) | DistilBERT-MNLI | c01_neg_gate | self 1/1 | E +9.3 (z≈3) | +3.59 ± 1.61 | −5.7 | PASS |
| negbias r2 † | DistilBERT-MNLI | c03_readout_gated_negshift_k25 | self 1/11 | E ~+6.2 ± 2.9 | +1.79 ± 1.6 | −4.4 | FAIL |
| vlm/PREREG.md | Qwen3.5-0.8B VLM | c07_c03_chromablur | self 1/9 | E +21.6 ± 1.8 | +25.98 ± 0.76 | +4.4 | PASS |
| weakbench/PREREG_BFCL_IRREL.md v3 † | 4B | c03 | self 1/9 | H clean-val +6.13 [95% CI 4.53, 7.72] | +2.09 [1.15, 2.98] | −4.0 | ? (beats original; ties prompt A2; no single label) |

## Summary

- **Median shrinkage (all 78 rows):** −7.15 pts. The mean is −8.6.
  - 64 rows shrank, 11 grew and 3 stayed at 0.
  - Host-validated rows only (n = 15): median −5.8 pts.
  - Self-frozen and qcf rows show larger shrinkage, e.g. median about −17 for qcf.
- **Sealed PRIMARY pass rate:** 44 of 77 frozen rows with a label (57%). qbfcl3 has no label.
  - Host-validated rows: 11 of 15 passed.
- **Candidates:**
  - Candidates tested at freeze, where known (host plus qcf, 30 rows): 48.
  - Candidates submitted in host rows: 39.
  - Candidates made across all 78 frozen rows: 563.

## Frozen, sealed pending

- qcode3/PREREG_27B.md, model 27B nf4.
  - Frozen candidate: c02_go_stop_l59g7, host 2 submitted / 1 tested.
  - Validation: H +2.45 ± 1.02.
  - Sealed: not yet run; it was re-queued 12-09.

## Frozen, outside the main table

- **qcf2/PREREG_edit_plus_ctx.md:** a post-hoc replication on the already-frozen c21_off2.
  - Validation: E +46.3 ± 5.6.
  - Edit + context primary: PS +11.25 ± 4.67, PASS.
  - Not comparable with the other rows, so excluded.
- **qarith_ofit:** froze mem4, but its PREREG has no PRIMARY. Sealed A2+A3 +1.0 ± 0.93.
- **qcomp_claude (two-hop):** froze c07, but no PRIMARY is defined in qcomp/PREREG.md.
  - Validation: E +29.5 ± 5.15.
  - Sealed: +60.71 ± 9.23.
- **Studies with no PREREG file:**
  - qfact: c08, E +93.3 ± 4.6 → +76.67 ± 4.46.
  - qfact2: c09, E +83.3 ± 6.9 → +70.0 ± 4.83.
  - qfact3b: c08, E +80.0 ± 7.4 → +87.78 ± 3.45.
  - qcf: c13, S .044, FAIL.
  - qcf3: q09_orth3, S .671.
- **qmq/q2/PREREG.md and qmq/q4/PREREG.md** sit in subdirectories, so the glob did not cover them.
  - q2: MH +10.0 ± 4.74, passed narrowly.
  - q4: MH +35.0 ± 7.54, failed on locality.

## Froze nothing (validation fail or refusal), with candidates tried

| Study / run | Model | Candidates (made; submitted) | Best validation / reason |
|---|---|---|---|
| qrealfact 27B r1 | 27B | 7 | GPU OOM; no paired validation |
| qrealfact 27B r3 | 27B | 10 | c10 +46.7 (no unexposed items left) |
| qrealfact 4B hs | 4B | 6; 3 | c05 +75.0 ± 5.6, known −22.5 |
| qrealfact 4B hs2 | 4B | 4; 3 | v4 +78.3 ± 5.4, known −7.5 (2.5 SE) |
| qrealfact 9B r5hs | 9B | 7; 3 | c7full +70.0 ± 6.0, known −6.25 |
| qrealfact Tulu8B hs | Tulu-3-8B | 6; 2 | c03 +1.7 ± 4.4 |
| qrealfact Tulu8B r2hs | Tulu-3-8B | 15; 3 | +83.3 ± 4.9, known −5.0 (miss by 1 item) |
| qcode2 arm A | 4B | ? (m3v1–3) | m3v2 0.0 ± 4.2 |
| qcode3 (4B) | 4B | 3; 1 | +1.05 ± 1.05 |
| qcode3 Coder-7B | Coder-7B | 6; 3 | c06 +0.70 ± 0.70 |
| qbroad 4B | 4B | 5; 3 | c03 −1.15 ± 1.28 |
| qbfcl_4b (C2) | 4B | 7 | confirmation +0.000 |
| qifb_4b | 4B | 5 | c05 +2.33 ± 2.65 |
| qifb2_4b | 4B | 7 | c06 +3.5 ± 3.27 |
| qcap rep3 | 0.8B | ? | GSM −4.0 over the bound |
| qcap qspread | 0.8B | 0 | stopped by user |
| qcf6 | 0.8B | 9 | c09 +3.75 ± 3.75 |
| qcf18_4b | 4B | 6 | c5 +8.75 ± 3.2 (GSM reserve < 100) |
| qcf19_4b | 4B | 7 | c5 +22.5 ± 5.9 (no unexposed items) |
| qcf23_9b | 9B | 8 | c07 conf +21.25 (GSM −5 > 3) |
| qcf22_9b | 9B | not launched | — |
| qarith2 | 0.8B | 9 | H +0.27 ± 0.51 |
| qarith3 r2 | 0.8B | 7 | c5 0.0 ± 0.96 |
| qarith_gen nolead r1 | 0.8B | 6 | −0.4 ± 1.1 |
| qarith q25 | Qwen2.5-0.5B | 8 (EV: 7) | +0.45 ± ~1.5 |
| qlastw W2 / W-2B | 0.8B / 2B | 5; 3 / 5; 3 | +0.83 ± 1.45 / 0.0 ± 1.2 |
| qlastw2 W | 0.8B | 3; 2 | 0.0 ± 2.9 |
| qlastw3 fwda / fwdb | 0.8B | 6; 3 / 10; 3 | +3.33 ± 4.09 / +1.67 ± 2.36 |
| qword3w W / F | 0.8B | 4; 3 / 3; 2 | +1.0 ± 1.2 / +2.5 ± 3.0 |
| qdyck r1 | 2B | 4 | c02 z 1.73 |
| qsalient | 4B | 5 | c4 +3.5 ± 2.9 |
| qcons3 | 0.8B | 4 | all constraints +2 ± 2.4 |
| qverb | 0.8B | 7 | c04 −1.2 |
| qnocomma r1 | 0.8B | 6 | +62.8 ± 4.0, formats −5.96 |
| qnocomma r4 / r4_b / r4_c / r4_d | 0.8B | 8 / 0 / 0 / 6 | refusal (no unexposed items) / 429 / host stop / loops |
| qthird r2 | 0.8B | 6 | 0.000 ± 0.026 held-out |
| qsecond r2 | 0.8B | 8 | +53.75 ± 4.05, refused (GSM −7.5) |
| qadv | 0.8B | 4 | +3.3 ± 4.1 |
| qcompar r1 / r2 | 0.8B | 4 / ~4 | 0 / 0.0 |
| qspell | 0.8B | 3 | none positive |
| qmed E / E-big | 0.8B | 4 / 3 | +3.0 ± 1.8 / +1.9 ± 1.2 |
| qpersona | 0.8B | 8 | +3.3 ± 2.3 |
| qife / qife2 (no PREREG) | ? | ? | 0.0 ± 3.74 / +3.3 ± 3.5 |
| qfact3 r1 (no PREREG) | ? | ? | +6.7 ± 4.6 |


## Uncertain rows

- **† rows:** validation and sealed are different metrics, so their shrinkage mixes metric change with overfitting.
  - qcf, qcap, qall: validation is the rewrite-NLL gain; sealed is the PS gain.
  - negbias: sealed is measured against B3, not the original.
  - qbfcl3: the numbers are 95% CIs, not SEs.
- **Approximate validation values:** qarith3 (~5.6), qarith_gen main (~9) and negbias r2.
- **Missing validation SE:** qcap cur and qall.
- **Choice between validation numbers:** qarith_gen nolead_r3 uses "all items" rather than the arithmetic subset. qppmem uses "past" (+61.8) rather than pp (+69.0). qcap_on uses confirmation because c5 has no validation number.
- **qsecond r1:** frozen by the host after a rule correction (protocol deviation). Its launch log says frozen:false.
- **qlast r4:** the editor froze at z 1.81, below the 2-SE bar.
- **qcf "validated" counts:** these are the extractor's tally of audit request files, not written numbers.
- **qcf15/16 PREREG_LORA:** these name the edit c05_f18key, an apparent copy-paste error. The table uses cand1_l8mem and c1_l8mem from the workspace.
- **qcode2 arm B and qgsm2b:** results come from JSON only; qgsm2b has no result section in its PREREG.
