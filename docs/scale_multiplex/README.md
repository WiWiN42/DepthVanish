# Scale-Multiplexed Patch for Stereo Video — design and stage plan

**Status.** Design frozen (Dec 11 2026); stage order updated 2026-12-13: after D1/D1b, **D3 runs
before D2** (user decision; D2 remains planned after D3). D0/D1/D1b are complete; D3 is the next
stage (detailed plan frozen); D2/D4 and P0-P2 are planned. This directory is the reference for the
whole line: one overview document, one document per experimental stage, and no result that was not
produced by the stage plan.

**Why this directory exists.** The earlier far-range line (`docs/far_range_experiments/`) answered
"what limits the patch at the far end of a stereo pair". This line answers a different question:
can a single physically printable patch stay effective over a **video trajectory**, and how close
to the physically realisable bound can it get? The design and its evidence live in
[`video_attack_design.md`](video_attack_design.md); the stages below turn it into pre-registered
experiments. The document structure follows `docs/baseline_regression/`: a design/status README,
one document per stage with frozen decision rules, and a Results section that is filled only after
the execution.

## Branch consolidation (2026-12-24)

`repro-oldcode` and `strict-determinism` were merged into `main` (merge `c792b31`, cleanup
`fe8590e`) and their local/remote branch refs removed; old tips are archived as
`archive/repro-oldcode` (`38389e3`) and `archive/strict-determinism` (`12aa8c2`). Main keeps the
exact B1 old script (`475b9df5`) and the strict-capable D3 fork; see
[`10_session_handoff_20261224.md`](10_session_handoff_20261224.md) for the resumable state.

## Stage map

```
D0  envelope / frontier pre-analysis        (render-only; no training)
 └─ D1  legal-envelope decisive retraining  (C1 partial pass; D1b all-frame is the base)
     ├─ pass/partial ── D3  coverage objective / stability / distance target
     │                   └─ D2  multiscale decoupling (refine the far pattern for mid/near)
     │                       └─ D4  digital candidate freeze (n>=3 seeds, print-ready artefact)
     │                           └─ P0  print-capture calibration
     │                               └─ P1  physical verification
     │                                   └─ P2  decision tree / iteration
     └─ fail ── P2 branch (re-define far target, print size, or N)
```

**Order note (2026-12-13).** D1b showed the mid gap was a training-schedule issue, not a
single-scale representation limit (all-frame B1: far 0.88 / mid 0.60, vs D1 A3 far 0.75 / mid 0.40).
D3 therefore runs first to fix objective/stability and hand D2 a stronger envelope; D2 remains
planned afterwards because the user wants the far-optimised pattern refined for mid/near.

## Parked backlog

- **Optimization fragility** (user decision 2026-12-23): revisit after the final patch scheme is
  fixed. Far success is run-level stochastic (~37% legacy old code; 0/4 vs 2/4 in test-retest);
  the fragile part is finding the far basin, while far effect once found is robust to psf/shift.
  Notes and candidate interventions: [`09_optimization_fragility_backlog.md`](09_optimization_fragility_backlog.md).

## Concept notes

| document | contents |
|---|---|
| [`00_resolution_edge_and_fragility.md`](00_resolution_edge_and_fragility.md) | what "the far attack lives at the camera-resolution edge" means, why that component is physically fragile, and which factors are controllable / measurable / given |

## Stages

| stage | document | status | gate to the next stage |
|---|---|---|---|
| D0 | [`01_D0_scale_frontier.md`](01_D0_scale_frontier.md) | **completed 2026-12-11** (two reproducible runs; canonical `results/temporal/scale_frontier/20261211-151846`) | H1-envelope **not** supported as written; far effect is low-frequency and lives at the legal leaf scale; D1 candidates fixed (cell 4 board px); C1 high risk if P0 finds `c* >= 5.1 board px` |
| D1 | [`02_D1_legal_envelope.md`](02_D1_legal_envelope.md) | **run complete** (D1 4 arms + D1b 2 arms); **C1 partial pass recorded**: D1 far cov@0.3 0.75-0.81; D1b all-frame N4 k1 far 0.88 / mid 0.60 (new best legal candidate, §10.1); order decision: D3 next | C1: far cov@0.3 >= 0.5 + uniformity floor; @0.5 report-only; worst-frame report-only |
| D3 | [`04_D3_trajectory_objective.md`](04_D3_trajectory_objective.md) | **Famous seed panel done: only seed2024 succeeds** (far 1.0/min .303/mid .67); 3407/42/123/1337 fail; seed0 training-feasible but all-frame floor fail. Strict combined 2/14 (seed4, seed2024) vs legacy 7/19 (p=.24). No magic seed. **Strict D3a 3-GPU protocol/launcher prepared 2026-12-25; control gate first, results pending** | D3a objective screen with seed2024+seed4 as disclosed development seeds; independent validation seeds 9-12; D3b/D2 wait |
| D2 | [`03_D2_multiscale_decoupling.md`](03_D2_multiscale_decoupling.md) | **approved; scheduled after D3** (user decision 2026-12-13; remains planned) | far preserved (>= 0.95 x envelope-only) and mid or worst-frame +0.1 |
| D4 | [`05_D4_digital_freeze.md`](05_D4_digital_freeze.md) | planned (after D2, which follows D3) | n >= 3 seeds; print-ready artefact; legality audit |
| P0 | [`06_P0_print_capture_calibration.md`](06_P0_print_capture_calibration.md) | planned (first physical step, after D4) | measured `r_min`/`K`/`c*`; deployable point on the D1 frontier |
| P1 | [`07_P1_physical_verification.md`](07_P1_physical_verification.md) | planned (after P0) | digital->physical retention per band |
| P2 | [`08_P2_decision_tree.md`](08_P2_decision_tree.md) | decision document, invoked on a failed gate | recorded decision + follow-up stage |

## D0 outcome (2026-12-11)

Two reproducible runs (max difference 1.3e-5). Key findings, detail in
[`01_D0_scale_frontier.md` §7](01_D0_scale_frontier.md):

- **detail-only far coverage = 0.000** on all four boards; the far effect is entirely in the
  low-frequency component. H1-envelope as written is **not supported** (1/4 boards) because the
  2.7-board-px envelope construction loses 25-44% of the far coverage; the pixel-aligned legal leaf
  grid (CAP81's native 8x9 = 4x4 board px) keeps coverage 0.69 vs full 0.75. Operative statement:
  far effect is carried at the **legal leaf scale (4 board px ~ 1.5 image px at 15 m)**.
- **Sanity deviation explained**: EQDP/FULL1 (full-resolution boards) lose 15-25% far effect under
  the faithful area4 forward (their archived effect is partly aliasing); CAP81/FAR1 (leaf-capped)
  reproduce to 1-2%. Two runs agree, so this is the forward model, not tooling noise.
- **Frontier**: far coverage collapses once cells exceed ~5 board px; `cell4` (4.0 board px,
  r15=1.49) is the last usable point (across-subject far cover@0.3 = 0.52; CAP81 native 0.69).
  Legality in board px: candidate deployable only if P0 finds `c* <= 4 board px` (~3.1 cm);
  `c* >= 5.1 board px` -> legal frontier ~0.25 -> C1 high risk.
- **near** is content-free (all conditions 0.83-1.00 coverage); **mid** needs fine detail for the
  full-resolution boards but not for the leaf-trained ones (CAP81/FAR1 envelope mid 0.87/0.67), so
  D2 may not be needed if the legal coarse board keeps CAP81-like behaviour.
- **Gate revision (resolved)**: far frames 270-272 are 0.01-0.11 for every board under the faithful
  forward (their archived 0.2-0.33 was aliasing), so worst-frame is reported only; the flat 2x
  clause became report-only after D1 (see §8.3 and the P2 decision log).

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
