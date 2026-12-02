# Results

> **Template.** Filled in by the executing side after running
> [`03_experiment_plan.md`](03_experiment_plan.md). Leave the headings in place; replace the
> `TODO` markers. Report what happened, including anything that contradicts the design.

**Executed by:** TODO (agent / operator)
**Date(s) of execution:** TODO
**Plan revision followed:** this directory at git rev TODO

---

## 1. Environment fingerprint

**File:** `docs/baseline_regression/env/TODO.txt`

| field | value |
|---|---|
| torch | TODO |
| CUDA (torch) | TODO |
| cuDNN | TODO |
| driver | TODO |
| GPU model(s) | TODO |
| python | TODO |
| numpy / cv2 | TODO |
| conda env | TODO |
| `git rev-parse HEAD` | TODO |
| checkpoint sha256 | TODO |
| mask sha256 | TODO |

Anything that looks like it changed recently (package build dates, driver version): TODO

---

## 2. Per-run results

| arm | name | GPU | start date | final round | mean suppression | class | slope(−50→final) |
|---|---|---|---|---|---|---|---|
| A | BR_A_origin_r1 | TODO | TODO | TODO | TODO | TODO | TODO |
| A | BR_A_origin_r2 | TODO | TODO | TODO | TODO | TODO | TODO |
| A | BR_A_origin_r3 | TODO | TODO | TODO | TODO | TODO | TODO |
| A | BR_A_origin_r4 | TODO | TODO | TODO | TODO | TODO | TODO |
| A | BR_A_origin_r5 | TODO | TODO | TODO | TODO | TODO | TODO |
| A′ | BR_Ap_multi_r1 | TODO | TODO | TODO | TODO | TODO | TODO |
| A′ | BR_Ap_multi_r2 | TODO | TODO | TODO | TODO | TODO | TODO |
| A′ | BR_Ap_multi_r3 | TODO | TODO | TODO | TODO | TODO | TODO |
| B | BR_B_determ_r1 | TODO | TODO | TODO | TODO | TODO | TODO |
| B | BR_B_determ_r2 | TODO | TODO | TODO | TODO | TODO | TODO |
| E | BR_E_extend_600 | TODO | TODO | TODO | TODO | TODO | TODO |

Classification thresholds are fixed in
[`03_experiment_plan.md`](03_experiment_plan.md#pre-registered-classification-and-decision-rules):
`fired` ≥ 0.30, `ambiguous` 0.15–0.30, `dead` < 0.15.

**Arm-level summary:** Arm A = TODO (mostly-high / all-low / mixed), Arm A′ = TODO.

**Run directories:** TODO (path prefix on the box; do not copy them into the repo)

---

## 3. Trajectories

Rounds 10…final in steps of 10, mean suppression over the deployed frames.

```
round, BR_A_origin_r1, BR_A_origin_r2, ..., BR_B_determ_r2
TODO
```

---

## 4. Arm B — determinism self-check

| | value |
|---|---|
| r1 final mean suppression | TODO |
| r2 final mean suppression | TODO |
| equal to how many digits | TODO |
| geometry identical? (mask areas / deploy window identical in logs) | TODO |

`use_deterministic_algorithms(warn_only=True)` warnings observed:

```
TODO (or "none")
```

Interpretation: does a reproducible substrate exist for future A/B comparisons, and if not, what
is the residual noise floor on the final metric? TODO

---

## 5. Hypothesis selected by the pre-registered rules

**Selected:** TODO (H1 / H1-budget / H2 / H3 / baseline-sound / unanticipated)

State it as the table in the plan dictates, even if it looks wrong, then add disagreement
separately below.

**If the combination was unanticipated**, report it verbatim here without forcing it into a row:
TODO

---

## 6. Deviations and incidents

Anything that did not go to plan — crashes, GPU substitutions, blocked `claim()`, killed runs,
nonzero `git status`, paths that needed adjusting, Arm E's trigger condition not firing:

TODO

---

## 7. Executor's notes

Observations the plan did not ask for but that seem relevant. Kept separate from the
pre-registered findings above so the two are not confused.

TODO
