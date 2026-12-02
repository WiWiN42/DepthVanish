# Hypotheses

Three hypotheses. They are not mutually exclusive — H1 and H2 can both hold — but each makes a
prediction the others do not, and the plan is built to separate them.

---

## H1 — Bimodal outcome: the transition either fires or it does not

**Statement.** Success is a threshold event, not a continuous quantity. Whether the board
escapes the floor within the round budget is decided by accumulated float noise, so the outcome
distribution is bimodal: a "fired" mode near 0.40 and a "misfired" mode near 0.05. The August
runs sampled the first mode three times, the autumn runs sampled the second four times. Nothing
changed; the earlier calibration simply mistook a two-point sample of one mode for the whole
distribution.

**Supporting observations.** The documented transition onset already varies by 2× between
replicates (round 70 vs round 140). Boards from identical configs are ~95 % decorrelated, and
the board is underdetermined — 37 near-orthogonal frame demands on 1,152 parameters admit many
equal-quality solutions, so rounding noise selects among them. A system that chaotic can
plausibly have a bimodal terminal state.

**Prediction that discriminates it.** Five fresh runs of the reference cell today produce a
**mixed** result: at least one ≥ 0.30 and at least one < 0.15. Under H2 they would be uniformly
low; under H3 the origin script specifically would be uniformly high.

### H1-budget — a sub-case worth separating

**Statement.** The modes are not "fires" and "never fires" but "fires before round 200" and
"fires after round 200". The onset distribution has a long right tail and 200 rounds truncates
it.

**Supporting observation.** `C_learned_seed0` is still climbing at round 200 (0.207 at 170 →
0.285 at 190) — it looks like a run caught mid-transition, not one that failed.

**Prediction that discriminates it.** Runs classified "dead" at round 200 that still show a
positive slope over rounds 150→200 go on to transition when the budget is extended. A run whose
slope is flat or negative over that span (as `A_single_rep0` is: 0.034 → 0.026) does not, and
is a genuine misfire rather than a truncation.

**Why separating it matters.** If H1-budget holds, the fix is a metric change — report onset
round or area under the curve, and run to convergence — and every existing sweep can be
reinterpreted rather than rerun. If plain H1 holds, the fix is replication: n ≥ 5 per cell with
a distributional comparison, which is expensive and should be budgeted for deliberately.

---

## H2 — Environment drift

**Statement.** Something in the GPU box's software stack changed between 2026-09-01 and
2026-10-08 — torch, cuDNN, the CUDA driver, numpy, OpenCV, or the victim checkpoint / dataset
on disk — and that change altered the numerics enough to suppress the transition.

**Supporting observations.** The split is perfectly aligned with calendar date and crosses GPU
indices: GPU 1 produced 0.447 in August and 0.109 in October. The repository pins nothing — no
`requirements.txt`, no lockfile, no conda export, and no version logging in the training
scripts — so an upgrade would leave no trace at all. The attack's effect is known to depend on
exact pixel *values* rather than pattern, which is exactly the kind of property a numerics
change can break.

**Prediction that discriminates it.** Five fresh runs today are **uniformly** low (0/5 reach
0.30). Combined with H1's prediction, the first arm of the plan separates them in one shot.

**What makes H2 hard.** It cannot be tested retrospectively — the August environment was never
recorded. If H2 is selected, confirming it requires reconstructing the old stack, which needs a
decision from the project owner about cost. The plan therefore treats H2 confirmation as a
conditional follow-up and makes the first priority *preventing a recurrence*: Step 0 captures a
fingerprint so this question is answerable the next time it is asked.

---

## H3 — Script difference in the single-scale path

**Statement.** `opt_video_case_multiscale.py` with `n_levels=0` is not in fact equivalent to
`opt_video_case_origin.py`, and the four low runs are low because they were produced by the
multiscale script.

**Supporting observation.** The population split also happens to align with the script: all
three high runs are origin, all four low runs are multiscale. Date and script are confounded in
the existing data and cannot be separated from it.

**Against it.** The code-reading argument in
[`01_evidence.md` §2.5](01_evidence.md#25-a-semantic-difference-in-the-single-scale-path--argued-not-proven),
and round-1 agreement to ~1 %. But as noted there, the unseeded geometry puts a ~1 % floor under
that comparison, so a small real difference would be invisible. **H3 is not excluded.**

**Prediction that discriminates it.** Running both scripts today under identical conditions
(Arms A and A′) yields the same distribution. If instead origin-today is high and
multiscale-single-today is low, H3 is the answer and the multiscale sweep must be rerun on a
corrected script — and, importantly, the conclusion in
[`../multiscale_mixture.md`](../multiscale_mixture.md) would be an artefact of the harness
rather than a result about pyramids.

---

## Decision structure

Arm A and Arm A′ (both run today, non-deterministic, differing only in script) jointly separate
all three:

| Arm A (origin, n=5) | Arm A′ (multiscale `n_levels=0`, n=3) | Selected |
|---|---|---|
| mixed | mixed | **H1** — bimodal; then test H1-budget |
| all low | all low | **H2** — environment drift |
| mostly high | all low | **H3** — script difference |
| mostly high | mostly high | baseline is fine; the autumn runs were an unlucky streak — treat as H1 with a low misfire rate and raise n |

Arm B (determinism self-check) is orthogonal to the choice above and is run regardless: it
establishes whether a reproducible substrate exists for *future* A/Bs, which is needed no matter
which hypothesis wins.
