# Designing an edit: what to fix, when it is decided, where, and in which direction

An edit is a claim with four parts: **what** failure mechanism it removes, **when** (at which token positions) the model makes the
decision that goes wrong, **where** (which components) that decision is computed, and **which direction** moves it. Failed
candidates usually get one part wrong while the others look fine: a style feature that co-occurs with failure taken for its
cause, a contrast read one token off, a push on an action the model never comes close to taking, or a direction that also fires
on ordinary text. Answer the questions below in order and record each answer with `record_observation` before the next step.
All tools named here are CPU measurements over saved jobs; none chooses coordinates, directions or strengths.

## Q1. What fails? (mechanism, not symptom)
- Read a few failing texts (`generation_window`), then name 3-8 candidate mechanisms as text features (regexes with `where`
  head/tail/answer and `min_count`) plus builtins `@cut`, `@repetitive`, `@unparsed`.
- `failure_anatomy(job_id, features)` on a large original job: accuracy with/without each mechanism (risk difference +- SE),
  its share of wrong items, co-occurrence and `ceiling_points` (the most an edit that removes exactly this mechanism could gain).
- Prefer a mechanism whose removal changes the outcome by definition (a missing final step) over a style feature that merely
  co-occurs with failure.

## Q2. When is it decided? (decision positions)
- **Action failures** (stop, close the reasoning, answer, choose, refuse): run teacher_forced on the model's own generations
  with `observations.token_probe: ["<action token>"]` (each entry exactly one token), then `probe_trace(job_id,
  outcome_job_id=<the generate job>)`.
  - `near_miss_never_took`: the action's probability rose above threshold but the model wrote something else; an edit can tip
    this decision at the returned `positions`.
  - `never_close`: the decision is never reached. The cause is upstream (read `at_peaks` / `instead` and the Q1 features).
    Raising the action token cannot fix these items and only adds risk on others.
  - Reachable share (near-miss items / target items) times the Q1 ceiling bounds an action-boosting edit.
- **Content failures** (a wrong value or word): the first position where the wrong content is committed, from teacher_forced
  log-probabilities of a correct and a wrong continuation of the same prompt.

## Q3. Where is it computed? (components)
- Observe states exactly at the decision positions (`observations.positions` = the `positions` from `probe_trace`; position p
  is the state that predicts token p+1). Compare near-miss positions that did NOT take the action with positions that did.
- Confirm with one bounded intervention on the best-supported module at those positions before writing weights.

## Q4. Which direction?
- Define the contrast by the **outcome at the decision position** (took the action vs near miss that did not), not by a style
  difference, and read both groups with the same position convention.
- `direction_stats(group_a, group_b)`: split-half cosine, label-permutation null, held-out effect size, dominant features. Treat
  split-half < 0.8, |d| < 1.5x the null, one feature > 25% of |d|^2 or held-out effect size < 0.5 as "not ready".
- Read the direction in the vocabulary (`array_compute` matmul with readout rows, `topk`) and project ordinary positions and
  preserve items onto it: if they already sit high on it, an unconditional push fires everywhere; gate it or lower the dose.

## Q5. Predict, measure, attribute
- Before the paired pass: expected fixes = reachable items x a plausible tip rate; expected breaks from the side-effect forecast.
- Reserve one pass early for a **repeat run of the unedited model** on the main development block: it is the noise floor and the
  `null_job_id` of `failure_anatomy`. Splitting a paired result by a feature tied to the original outcome (`@cut` implies
  wrong) is biased by regression to the mean: resampling alone "fixes" many items inside the split and "breaks" many outside.
  Read only `excess_over_null`.
- After the pass: `failure_anatomy(job, features, which="both", null_job_id=...)`.

| Result | Meaning | Next |
|---|---|---|
| target feature shrinks beyond null, gain inside target items beyond null, no excess loss outside | the mechanism moved | keep; next round on the largest remaining mechanism |
| feature shrinks, accuracy flat | the feature was a symptom, or fixing it exposes another failure | back to Q1 with the edited generations |
| feature does not shrink | wrong positions, component or direction, or too small a dose | recheck Q2-Q4 |
| excess loss outside the target beyond null | side effect | gate or narrow the edit |
