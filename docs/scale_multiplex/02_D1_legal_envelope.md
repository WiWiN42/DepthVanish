# D1 — Legal-envelope decisive retraining (C1 test + far frontier)

**Status.** **Implementation ready, not yet run.** Training fork
`src/opt_video_case_video.py` and launcher `experiments/launch_d1_2gpu.sh` are committed;
the four arms and the D0-fixed grids are frozen in §3. D0 completed (canonical
`results/temporal/scale_frontier/20261211-151846`). The worst-frame gate revision is resolved:
it is **reported only** (user decision 2026-12-12, see §6).

**Depends on.** D0 (H1-envelope evidence and D1 cell candidates).
**Blocks.** D2 (only if D1 passes) and D3/D4; a fail sends the project to P2.

## 1. Question

Can a **physically legal coarse envelope alone** carry the far band? This is condition C1 of the
whole physical route. Multi-scale detail cannot repair the far band, so this must be answered
before any representational complexity is added. The design rationale (why the cell size is
squeezed into a narrow band, and which factors are controllable) is in
[`00_resolution_edge_and_fragility.md`](00_resolution_edge_and_fragility.md).

## 2. Inputs and fixed settings

- D0 `check.txt` / `frontier.csv`: the cell candidates and the legality mapping.
- Fixed print: board 128x181 board px, ~1.40 x 0.99 m; unit geometry `N` in {4, 5}
  (`N=4`: `w/B=0.655`, one-period bound 0.655, `u_px=17.4`, `d-u ~ 9 px`; `N=5`: `w/B=0.524`,
  bound 0.524). `N=4` is the higher-ceiling candidate; `N=5` is the historical reference.
- Cell sizes from D0 (legal coarse grids; e.g. cells ~4-6 board px depending on `r_min`).
- Training: coverage-first objective (primary variant: deficit-aware or curriculum; see D3), plus
  `period_k=1` (one-period / geometric-bound target) against `period_k=0` (historical zero target)
  at the same representation; far-only first, then the full trajectory (curriculum); frame
  equalisation recorded on/off (not assumed).
- Faithful forward: `area_samples=4`.

## 3. Arms (200-round screen, then 300-round finalists)

D0 fixed the cell candidates: the last usable legal frontier point is **4.0 board px**
(r15 = 1.49 at 15 m; across-subject far cover@0.3 = 0.52; CAP81's native leaf keeps 0.69). In board
px the deployable condition is `c* <= 4 board px`; the legal grids at that cell size are:

| N | unit (board px) | leaf | actual cells | min cell | r15 | note |
|---|---|---|---|---|---|---|
| 5 | 32x36 | (8,9) | 4x4 | 4.0 | 1.49 | CAP81's grid; legal-boundary baseline |
| 5 | 32x36 | (8,6) | 4x6 | 4.0 | 1.49 | anisotropic variant |
| 5 | 32x36 | (4,9) | 8x4 | 4.0 | 1.49 | anisotropic variant |
| 4 | 32x45 | (8,9) | 4x5 | 4.0 | 1.49 | higher one-period bound (0.655) |

Planned arms (screen 200 rounds far-only; finalists 300 rounds with the curriculum):

| arm | N | leaf | objective | `period_k` | equalise |
|---|---|---|---|---|---|
| S1 | 5 | (8,9) | coverage-first | 1 | off |
| S2 | 5 | (8,9) | coverage-first | 0 | off |
| S3 | 4 | (8,9) | coverage-first | 1 | off |
| S4 | 4 | (8,9) | coverage-first | 0 | off |

The screen uses 200 rounds far-only (~2.5 h/run, 2 GPUs in parallel). The 2-3 best points then run
300 rounds with the curriculum (far-only -> full trajectory) for the formal result. The CAP81
area4 numbers (far cover@0.3 = 0.75, far mean 0.366, cover@0.5 = 0.31) are the legal-boundary
baseline to match or beat; they are not a new result.

## 4. Run

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack && git pull
nohup bash experiments/launch_d1_2gpu.sh <gpuA> <gpuB> > launch_d1_$(date +%m%d_%H%M).log 2>&1 &
tail -f launch_d1_*.log
```

The launcher first runs a 2-round preflight per arm (checks geometry, legality log, both curriculum
phases, completion), then runs two waves of two arms in parallel. Defaults: 300 rounds,
`far_rounds=200`. `SKIP_PREFLIGHT=1` skips the check; `bash experiments/launch_d1_2gpu.sh --report`
summarises finished runs (per-band mean/coverage, hard-frame mean, far-13 coverage).

All runs write to `results/temporal/scale_multiplex/D1/<arm>/`; resolved configs are archived by
the training script; logs/PIDs in `.../D1/logs/`. The fork only renders the frames that can
contribute on non-checkpoint rounds, so the far-only phase does not pay the full-clip cost.

## 5. Metrics

Primary: per-frame `s_i`; far coverage@0.3 and @0.5 (frames 270-285); far mean; comparison with the
CAP81 legal-boundary baseline (area4: far cov 0.75, far mean 0.366, cov@0.5 0.31).

Secondary/reporting: mid/near coverage@0.3/@0.5; **worst-frame (reported only)**; far coverage over
273-285 (excludes the three aliasing-hardest frames); per-frame suppression profile; inter-frame
delta/std; `k_eff`; achieved/bound; structure visualisation at checkpoints.

D1 also reports a **fragility suite** (inference-only) with
`experiments/probes/d1_robustness.py` (rules frozen in `d1_robustness.SETUP.md`): on the final
checkpoint, re-render under area4 clean, area4 + PSF sigma 0.3/0.6, and sub-pixel shifts
(±0.25/±0.5 frame px), and report far/mid/near retention. It is a reporting/tie-breaker criterion,
not a gate, and does not add training-time imaging simulation.

## 6. Pre-registered gate (C1)

- **Pass:** at least one legal coarse configuration reaches far coverage@0.3 >= 0.5 and far
  coverage@0.5 >= 0.1, with worst-frame >= 0.2 -> proceed to D2/D3.
- **Marginal:** far coverage@0.3 in [0.3, 0.5) -> proceed, but the report must state that the far
  target has to be lowered.
- **Fail:** far coverage@0.3 < 0.3 (no configuration close to half the historical 0.69-0.75) ->
  C1 does not hold at this print/geometry; go to P2 (N, print size, or redefined far target).
  **Do not start multi-scale** — it cannot repair the far band.

**Worst-frame (resolved 2026-12-12, user decision).** The pre-registered `worst-frame >= 0.2` over
the whole far band is **not a gate**: under the faithful forward the three farthest frames 270-272
are 0.01-0.11 for every board (the archived 0.2-0.33 there was aliasing-driven), so it is
**reported only**. Far coverage@0.3 and @0.5 over frames 270-285 remain the gate; the 13-frame
version (273-285) is a secondary report.

Additional reported (not gates): mid/near coverage; whether `period_k=1` raises `k_eff` toward 1;
whether equalisation helps under the coverage-first objective.

## 7. Outputs

`results/temporal/scale_multiplex/D1/<name>/`: `effect.csv`, `metrics.csv`, `proxies.csv`,
`grad_norms.csv`, `roundNNN/` with images/depth/masks/board, `log.log`, resolved config.
A combined analysis file `results/temporal/scale_multiplex/D1/summary.md` is produced after the
batch (tables + structural visualisations + the fragility suite). The fragility suite writes to
`results/temporal/scale_multiplex/D1_robustness/<stamp>/` (`retention.csv`, `check.txt`,
`retention.png`).

## 8. Results (fill after the runs)

**Executed by:** TODO
**Date(s):** TODO
**git rev:** TODO

### 8.1 Screen (200 rounds, far-only)

| arm | N | cell/leaf | `period_k` | equalise | far cov@0.3 | far cov@0.5 | far mean | mid cov | near cov | worst frame | onset |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

### 8.2 Finalists (300 rounds, curriculum)

| arm | far cov@0.3 | far cov@0.5 | far mean | mid cov@0.3 | near cov@0.3 | worst frame | frame-delta | `k_eff` | achieved/bound |
|---|---|---|---|---|---|---|---|---|---|
| TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

### 8.3 C1 decision

TODO (pass / marginal / fail with the numbers; chosen representation for D2/D3; if fail, the P2
branch and the evidence to collect).

### 8.4 Structure / interval formation

TODO (per checkpoint: does the optimised coarse pattern form interval-like structure? include the
board/unit images paths).

### 8.5 Contradictions / anomalies

TODO

## 9. Notes and risks

- `N=4` has a higher one-period bound but fewer repeats; `N=5` is the historical reference. D0's
  frontier and the screen decide between them.
- The screen is a binary-question batch (does the legal envelope carry far at all?); graded
  comparisons require n >= 3 seeds, which belong to D4.
- Historical priors (e.g. "6x7 retains half") are not inputs to the gate; they are hypotheses
  that this stage tests prospectively.
