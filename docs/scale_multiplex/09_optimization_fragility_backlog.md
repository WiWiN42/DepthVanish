# Optimization fragility — parked until the patch scheme is fixed

**Status.** Parked (user decision, 2026-12-23). This is not a stage gate and does not block D3/D2/D4. Revisit
after the final patch scheme (objective/schedule/representation, then D4 candidate) is fixed and before
making final claims about reliability or transferring the design to new code/releases.

**User decision.** The optimization-fragility question is acknowledged as a necessary part of the
overall picture, but it should be addressed **after** the patch scheme is chosen. Do not spend current
GPU time on basin-stability fixes now; record the evidence and the candidate interventions here so we
can return to it deliberately.

## What we observed

- **Far success is run-level stochastic in the legacy old code.** Exact old code (`56db8fd`, script
  hash `475b9df5`) has 7/19 far successes across all runs (~37%). In the controlled test-retest
  (`oldcode_randomness`, branch `repro-oldcode`, same GPU mapping 0 2 7 4, same config/seed/env):
  Wave A was **0/4**, Wave B was **2/4**. `oldenv seed1` and `plain seed2` both flipped
  fail -> far c03 .875 / min .254 or .208; the conditions are the same seed/env/GPU. Details:
  `04_D3_trajectory_objective.md` §8.20.
- **The first forward/backward is already non-reproducible in legacy mode.** Two 2-round probes
  with identical initial board (`_unit.npy` hash `7eb2a5f4...`) had Round-001 loss
  `1064.770176` vs `1050.028072` (1.38%), 73/74 effect rows differ, max abs suppression diff
  `0.0548`. The divergence is numerical, not initialization.
- **Once far is reached, the effect itself is comparatively stable.** D1 robustness: far coverage
  unchanged under psf 0.3/0.6 and ±0.25 px shift; psf 0.6 lowers far mean ~11%; mid is more
  phase-sensitive; near is stable. The fragile part is *finding the far basin*, not the far effect
  once found.
- **The failure mode is bimodal.** Success: far c03 ~.8-.88, far min ~.20-.25, mid ~.53-.67,
  near 1.0, final loss ~500. Failure: far 0, mid 0, near still ~.4-.8, final loss ~1000. The
  optimization selects between a narrow far basin and a strong near-only attractor; early numerical
  differences are amplified by the chaotic update and by round 100-150.
- **Strict determinism is a measurement tool, not a fix for reachability.** On branch
  `strict-determinism`, `exp.deterministic=true + exp.strict_deterministic=true +
  DPA_STRICT_GRID_SAMPLE_CPU=1` makes both 300-round same-seed pairs bitwise identical (seed1
  `edf8c32a...`, seed2 `b6e12658...`; effect diff empty), while all four strict runs fail far.
  Strict mode changes the numerical path (Round-2 loss 1049.855820 vs strict-only 1049.857324)
  and may move the basin; it does not remove seed dependence. `grid_sampler_2d_backward_cuda`
  (DeepPruner DifferentiablePatchMatch) is the identified unsupported deterministic op;
  `DPA_STRICT_NO_CUDNN=1` triggers the explicit `grid_sampler_2d_backward_cuda` error. A
  pre-registered strict seed panel 1-8: only seed4 reaches far (1/8 vs legacy 7/19; p=.36),
  so strict determinism is usable but strict far success is sparse; D3a protocol decision pending.

## Working hypothesis for why it is fragile

Non-convex pixel optimization + a fixed nonlinear stereo victim; far frames carry weak gradients
(small patch area, near-resolution-limit spatial scale), while near is a strong gradient source;
near-only is a deep local attractor; good far solutions occupy a narrow basin; Adam at lr 0.1 for
300 rounds with random board init has no explicit basin control; finite threshold gates (far c03
>= .75, far min >= .20) sit near the basin boundary. Chaotic amplification turns 1e-5..1e-2
numerical differences into different basin choices around round 100-150.

## To revisit after the patch scheme is fixed

1. **Measure strict vs legacy far-success distributions** with a pre-registered seed panel
   (e.g. seeds 1-6), including s1/s2 strict results and any holdout seeds. Report success rate,
   per-seed far/mid/near and failure modes; never pick a single successful seed post hoc.
2. **Basin-control interventions**, tested one at a time against the same protocol:
   - far-first curriculum then all-frame (D1 A3 vs D1b B2; distinguish phase-2-only-training
     failure from far-first itself);
   - lower lr / warmup / gradient clipping / longer training;
   - D3a coverage-deficit weights and distance-dependent target;
   - multi-restart with a pre-registered training-frame selection rule;
   - if strict is adopted, a deterministic GPU grid_sample backward (to avoid the CPU fallback
     numerical path) or verify strict far reachability over seeds.
3. **Decision rule for the thesis / final method:** report far success probability and seed
   dispersion as a first-class limitation; if the final method still has a low success rate,
   describe multi-restart selection explicitly rather than presenting a lucky single run.
4. **What not to do:** do not hand-pick seeds/configs from a sweep to manufacture a success; do
   not retroactively mix non-strict and strict numbers; do not modify the historical old-code
   baseline while exploring optimization fixes (use a new branch/fork).

## Related

- `04_D3_trajectory_objective.md` §8.20 (randomness test-retest and strict probe)
- `02_D1_legal_envelope.md` §10 / D1 robustness (once-found far stability)
- `04_D3_trajectory_objective.md` §8.19 (old-code worktree reproduction)
