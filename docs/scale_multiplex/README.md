# Scale-Multiplexed Patch for Stereo Video — design and stage plan

**Status.** Design frozen (Dec 11 2026). Stage D0 is implemented and not yet run; D1-D4 and
P0-P2 are planned. This directory is the reference for the whole line: one overview document,
one document per experimental stage, and no result that was not produced by the stage plan.

**Why this directory exists.** The earlier far-range line (`docs/far_range_experiments/`) answered
"what limits the patch at the far end of a stereo pair". This line answers a different question:
can a single physically printable patch stay effective over a **video trajectory**, and how close
to the physically realisable bound can it get? The design and its evidence live in
[`video_attack_design.md`](video_attack_design.md); the stages below turn it into pre-registered
experiments. The document structure follows `docs/baseline_regression/`: a design/status README,
one document per stage with frozen decision rules, and a Results section that is filled only after
the execution.

## Stage map

```
D0  envelope / frontier pre-analysis        (render-only; no training)
 └─ D1  legal-envelope decisive retraining  (C1 gate: can the legal coarse envelope carry far?)
     ├─ pass ── D2  multiscale decoupling   (only if near/mid bands are insufficient)
     │           └─ D3  trajectory objective / stability / cross-model
     │               └─ D4  digital candidate freeze (n>=3 seeds, print-ready artefact)
     │                   └─ P0  print-capture calibration
     │                       └─ P1  physical verification
     │                           └─ P2  decision tree / iteration
     └─ fail or marginal ── P2 branch (re-define far target, print size, or N)
```

| stage | document | status | gate to the next stage |
|---|---|---|---|
| D0 | [`01_D0_scale_frontier.md`](01_D0_scale_frontier.md) | probe implemented, not run | H1-envelope supported (>= 3/4 boards) and D1 cell candidates identified |
| D1 | [`02_D1_legal_envelope.md`](02_D1_legal_envelope.md) | planned (blocked on D0) | C1 gate: far coverage@0.3 >= 0.5, @0.5 >= 0.1, worst-frame >= 0.2 |
| D2 | [`03_D2_multiscale_decoupling.md`](03_D2_multiscale_decoupling.md) | planned (only if D1 passes and mid/near is insufficient) | far preserved (>= 0.95 x envelope-only) and mid or worst-frame +0.1 |
| D3 | [`04_D3_trajectory_objective.md`](04_D3_trajectory_objective.md) | planned | best coverage objective; cross-model numbers reported |
| D4 | [`05_D4_digital_freeze.md`](05_D4_digital_freeze.md) | planned | n >= 3 seeds; print-ready artefact; legality audit |
| P0 | [`06_P0_print_capture_calibration.md`](06_P0_print_capture_calibration.md) | planned (first physical step, after D4) | measured `r_min`/`K`/`c*`; deployable point on the D1 frontier |
| P1 | [`07_P1_physical_verification.md`](07_P1_physical_verification.md) | planned (after P0) | digital->physical retention per band |
| P2 | [`08_P2_decision_tree.md`](08_P2_decision_tree.md) | decision document, invoked on a failed gate | recorded decision + follow-up stage |

## Fixed settings (all stages)

| item | value |
|---|---|
| scene / trajectory | VKITTI2 scene18 frame296 id5; frames 270-306, 3.1-14.5 m (15 m report boundary) |
| digital victims | per-frame stereo models: PSMNet, DeepPruner (primary), AANet, RAFT-Stereo, STTR |
| print | board 128x181 board px, ~1.40 x 0.99 m (historical setting) |
| bands | far 270-285 (16 frames), mid 286-300 (15), near 301-306 (6) |
| metrics | per-frame `s_i`; coverage@0.3 and @0.5 per band; worst-frame; inter-frame delta; std; achieved/bound |
| training defaults | 300 rounds, deterministic, init_noise 0.02, seed 1 (graded results need n >= 3) |
| workflow | **digital first, physical after**; P0 is the first physical step |
| repo conventions | probes in `experiments/probes/` + Chinese `*.SETUP.md`; results under `results/temporal/`; probes do not edit `src/`; new training options default off; commit before code changes |

## How results are filled

Each stage document ends with `## Results (fill after the run)` and `TODO` markers. The executing
side runs the stage exactly as written, copies the numbers from the result directory into that
section, and does not change the pre-registered rules. If a result contradicts the design, it is
reported as such in the Results section and in this README's status table; the rules are not
re-worded after the fact.

The environments/fingerprints for a stage go next to its results directory (probes write them into
`manifest.json`; training runs write the resolved config). Physical sessions additionally keep a
`docs/scale_multiplex/env/<date>_<host>.txt` fingerprint, following the `baseline_regression`
convention.

## Guardrails (summary; full list in [`video_attack_design.md` §10](video_attack_design.md))

1. **Coverage first, mean second.** A mean-suppression gain that lowers coverage is not a success.
2. **Physicality is decided at representation time.** No post-hoc smoothing/thresholding.
3. **No hand-set interval geometry.** Structure/interval is optimisation-produced; the design
   variables are scale budgets, palette, objective and regularisation.
4. **Multi-scale is a coupling/feasibility device, not a far-ceiling lever.** Far ceiling levers:
   `N`/`w/B`, print size (parked), print-camera fidelity, and the `k` target. If D1 shows the legal
   envelope cannot carry far, stop and go to P2; do not start D2.
5. **Digital first.** No imaging simulation substitutes for P0.
6. **Historical priors are hypotheses.** Any decision leaning on historical data gets a
   prospective test in the relevant stage.
7. **One change at a time.** D2 isolates representation; objective and equalisation ablations come
   later.
8. **Sampling rule** (`../reproducibility_calibration.md`): binary questions n=1; graded questions
   n >= 3 seeds. Single-frame / single-seed differences of one or two frames are not evidence.
