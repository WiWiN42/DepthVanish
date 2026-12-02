# Baseline Regression: the equalized DeepPruner baseline no longer reproduces

**Status.** Open. Blocking. No experiment has been run against this yet.

**Why this blocks everything.** Every comparison this project makes — the equalization
ablation, the α/γ printability sweep, the resolution sweep, the multiscale mixture — is scored
by round-200 mean `suppression` against the same reference cell: DeepPruner, scene 18 /
frame 296 / id 5, `unit_size=(32,36)`, `lr=0.1`, `equalize_frames=True`, 200 rounds. Three runs
of that cell between Aug 23 and Sep 1 2026 landed at 0.447 / 0.469 / 0.375. Four runs of the
same cell between Oct 8 and Nov 4 2026 landed at 0.109 / 0.221 / 0.071 / 0.021. Nothing in
between.

Until it is known which of those two populations is the baseline, no new arm can be attributed:
a new idea that scores 0.15 is either a modest success or a total failure depending on which
number it is compared against. In particular the nine-run multiscale sweep
(`results/temporal/multiscale/`) was produced entirely inside the second population, so it
cannot currently be compared to anything in the first.

## This directory

| File | Contents |
|---|---|
| [`01_evidence.md`](01_evidence.md) | The measurements, how they were derived, and the explanations already ruled out |
| [`02_hypotheses.md`](02_hypotheses.md) | Three hypotheses, each with a prediction that discriminates it from the others |
| [`03_experiment_plan.md`](03_experiment_plan.md) | The runs to execute, exact commands, cost, and **pre-registered** decision rules |
| [`04_results.md`](04_results.md) | Template for the executing agent to fill in and hand back |
| `env/` | One environment fingerprint file per measurement session (Step 0 of the plan) |

## Division of labour

This directory is **design only**. It specifies what to measure and how to decide, and it fixes
the decision rules *before* the data exists so the outcome cannot be rationalized after the
fact. The executing side runs [`03_experiment_plan.md`](03_experiment_plan.md) verbatim, fills
in [`04_results.md`](04_results.md), and changes nothing else.

Explicitly **out of scope** for this investigation, even though all three are known defects:

- the `u_px` column in `ab_prefilter.py` being computed from `--cfg`'s `unit_size` rather than
  the evaluated board's (see [`01_evidence.md` §5](01_evidence.md#5-adjacent-defects-not-part-of-this-investigation))
- round-200 mean suppression being a snapshot of a late threshold event rather than a
  convergence metric
- the absence of any dependency manifest in the repository

Each is tracked where it is noted; fixing them inside this investigation would confound it.

## Relation to the existing notes

[`../reproducibility_calibration.md`](../reproducibility_calibration.md) is the direct
antecedent: it established that two identical runs produce boards ~95 % decorrelated and set the
sampling rule (n = 1 for binary questions, n ≥ 3 for graded ones). What it did **not** establish
is a distribution for the *outcome* metric — it reported 0.447 vs 0.375 as a two-point spread
and concluded the graded noise was ~16 %. The 0.021 run falsifies that as a complete
description. This investigation replaces that two-point estimate with a real distribution, and
its result should be folded back into that note.
