# D1 — Legal-envelope decisive retraining (C1 test + far frontier)

**Status.** **Run complete (4 arms x 300 rounds, 2026-12-12); C1 recorded as partial pass with a
revised far target.** Training fork `src/opt_video_case_video.py` and launcher
`experiments/probes/scale_multiplex/launch_d1_2gpu.sh` are committed; results in §8. The D1b
follow-up (two arms that test an all-frame schedule and a far-protected phase 2) is defined in §10.
Worst-frame is **reported only** (user decision 2026-12-12, see §6).

**Depends on.** D0 (H1-envelope evidence and D1 cell candidates).
**Blocks.** D3 (next; objective/stability), then D2 (representation, approved after D3), then D4;
a fail sends the project to P2.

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
nohup bash experiments/probes/scale_multiplex/launch_d1_2gpu.sh <gpuA> <gpuB> > launch_d1_$(date +%m%d_%H%M).log 2>&1 &
tail -f launch_d1_*.log
```

The launcher first runs a 2-round preflight per arm (checks geometry, legality log, both curriculum
phases, completion), then runs two waves of two arms in parallel. Defaults: 300 rounds,
`far_rounds=200`. `SKIP_PREFLIGHT=1` skips the check; `bash experiments/probes/scale_multiplex/launch_d1_2gpu.sh --report`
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
`experiments/probes/scale_multiplex/d1_robustness.py` (rules frozen in `d1_robustness.SETUP.md`): on the final
checkpoint, re-render under area4 clean, area4 + PSF sigma 0.3/0.6, and sub-pixel shifts
(±0.25/±0.5 frame px), and report far/mid/near retention. It is a reporting/tie-breaker criterion,
not a gate, and does not add training-time imaging simulation.

## 6. Pre-registered gate (C1)

- **Pass:** at least one legal coarse configuration reaches far coverage@0.3 >= 0.5 and far
  coverage@0.5 >= 0.1, with worst-frame >= 0.2 -> proceed to D3, then D2 (order updated
  2026-12-13).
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

**C1 decision (2026-12-12, user).** The literal pass clause was not met (`far cov@0.5 = 0.00`
while `@0.3 = 0.75/0.81`), but the result is recorded as **C1 partial pass**:
- primary far criterion is now **far coverage@0.3 >= 0.5 with a uniformity floor (every far frame
  >= 0.2)**; the flat 2x clause (`@0.5`) becomes **report-only**;
- the flat 2x target is retired as arbitrary. The revised target is **distance-dependent: the
  required depth multiplier rises as distance falls** (anchored on the one-period bound and the
  historical legal profile); the exact curve is frozen before the D3 analysis, and D3 must report
  the distance-resolved depth-ratio profile;
- this decision is logged in `08_P2_decision_tree.md` §2. D3 proceeds first, then D2 (order updated
  2026-12-13); the alternative (strict @0.5 fail -> P2 B1/B2) was explicitly rejected by the user
  because 2x was empirical.

Additional reported (not gates): mid/near coverage; whether `period_k=1` raises `k_eff` toward 1;
whether equalisation helps under the coverage-first objective.

## 7. Outputs

`results/temporal/scale_multiplex/D1/<name>/`: `effect.csv`, `metrics.csv`, `proxies.csv`,
`grad_norms.csv`, `roundNNN/` with images/depth/masks/board, `log.log`, resolved config.
A combined analysis file `results/temporal/scale_multiplex/D1/summary.md` is produced after the
batch (tables + structural visualisations + the fragility suite). The fragility suite writes to
`results/temporal/scale_multiplex/D1_robustness/<stamp>/` (`retention.csv`, `check.txt`,
`retention.png`).

## 8. Results (filled 2026-12-12 from the downloaded runs)

**Executed by:** root agent + launcher on the GPU box
**Date(s):** 2026-12-12, wave 1 13:54-15:34, wave 2 15:34-17:17 (each arm ~1h36)
**git rev:** training fork/launcher = `1e83b9a` (robustness probe `d14658b` added but not run)
**Sanity:** all four arms completed 300/300 rounds; resolved configs match the frozen plan
(`area_samples=4`, `far_rounds=200`, leaf (8,9), `min_cell_board_px=4.0`, unit 32x36 / 32x45,
`period_k` as assigned, equalisation ON); no NaN/empty-mask crash in the logs.

### 8.1 Screen (round 200 = phase-1 end, far-only)

| arm | N | cell/leaf | `period_k` | far cov@0.3 | far cov@0.5 | far mean | mid cov | near cov | hard 270-272 | far-13 cov |
|---|---|---|---|---|---|---|---|---|---|---|
| A1 N5 k1 | 5 | 4x4 (8,9) | 1 | 0.62 | 0.00 | 0.286 | 0.47 | 0.83 | 0.171 | 0.77 |
| A2 N5 k0 | 5 | 4x4 (8,9) | 0 | 0.50 | 0.00 | 0.286 | 0.20 | 0.83 | 0.250 | 0.62 |
| A3 N4 k1 | 4 | 4x5 (8,9) | 1 | **0.75** | 0.00 | **0.332** | 0.47 | 1.00 | 0.225 | **0.92** |
| A4 N4 k0 | 4 | 4x5 (8,9) | 0 | 0.00 | 0.00 | -0.015 | 0.00 | 1.00 | -0.035 | 0.00 |

### 8.2 Finalists (round 300 = curriculum end)

| arm | far cov@0.3 | far cov@0.5 | far mean | far min/max | far std | mid cov@0.3 | mid mean | near cov@0.3 | held-out cov@0.3 | far `k_eff` | achieved/bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 N5 k1 | 0.38 | 0.00 | 0.255 | +0.102/+0.341 | 0.070 | 0.40 | 0.213 | 0.83 | 0.38 | 0.49 | 0.49 |
| A2 N5 k0 | 0.00 | 0.00 | -0.014 | -0.195/+0.013 | 0.048 | 0.00 | 0.003 | 0.67 | 0.00 | -0.03 | - |
| A3 N4 k1 | **0.75** | 0.00 | **0.366** | +0.224/+0.455 | 0.069 | 0.40 | 0.204 | 1.00 | 0.50 | 0.56 | 0.56 |
| A4 N4 k0 | 0.00 | 0.00 | -0.028 | -0.234/+0.017 | 0.075 | 0.00 | 0.014 | 1.00 | 0.00 | -0.04 | - |

Best-far checkpoint (secondary, not the primary endpoint): **A3 r280** far cov@0.3 **0.81**,
far-13 cov 1.00, far mean 0.360, far min 0.182, mid cov 0.53, near cov 1.00; **A1 r170** far
cov 0.69/mean 0.311 with mid 0.27; A2 r140 far cov 0.69/mean 0.297 with mid 0.20; A4 never
attacks far (all rounds 0.00).

**CAP81 legal-boundary reference under the same area4 renderer** (D0, `cond=full`): far
cov@0.3 0.75, far cov@0.5 0.31, far mean 0.366, far min/max +0.014/+0.552, far std 0.182;
mid cov 0.87, mean 0.434; near cov 1.00. So A3 matches the legal reference on far cov@0.3 and
far mean, but: no frame reaches 0.5 (CAP81 has 5/16 far frames up to 0.55), the far effect is
uniform instead of bimodal (std 0.069 vs 0.182, min 0.224 vs 0.014), and mid is much weaker
(0.40 vs 0.87). Depth overestimate on the far band: A3 1.29-1.83x (mean 1.58x), CAP81
1.01-2.23x (mean 1.58x). Hard frames 270-272: A3 0.26/0.27/0.22 vs D0's 0.01-0.11 (CAP81
0.07/0.01/0.02) — a large recovery, still below the 0.3 coverage threshold.

**Arm comparisons.**
- **N effect (same `period_k`)**: A3 > A1 on 16/16 far frames, paired mean +0.111; final far
  cov +0.37, phase-1 far cov +0.13; mid equal, near better. **N=4 wins.**
- **`period_k` effect**: at N=4 decisive (A3 0.75 vs A4 0.00 phase-1 mean 0.332 vs -0.015;
  final 0.75 vs 0.00). At N=5 the phase-1 far mean is identical (0.286/0.286, c03 0.62 vs
  0.50) but A1 survives phase 2 while A2 collapses (0.50 -> 0.00 within 10 rounds,
  loss 718 -> 2268 at round 201). **`period_k=1` is required for a stable far solution.**

**Curriculum finding (unexpected, important).** Phase 2 (adding the mid/near frames with plain
equalised MSE) hurts far: A1 far cov@0.3 0.62 (r200) -> 0.44 (r210) -> 0.38 (final); A2
0.50 -> 0.00 (catastrophic); A3 0.75 -> 0.81 (r280) -> 0.75 (final), i.e. essentially holds
but does not improve mid. The checkpoint-210 band MSE shows why: mid/near frames are far from
their targets (A3 far 282 vs mid 1385 vs near 406; A1 far 168 vs mid 702 vs near 504), so the
17 non-far frames out of 29 push the shared texture away from the far-only solution. Mid never
reaches the legal reference either (A3 mid cov 0.47 -> 0.53 (r280) -> 0.40 (final)). The lr is
constant 0.1 with no schedule, which also explains the late oscillation (r280 better than
r300).

### 8.3 C1 decision

**Literal pre-registered gate: not a full pass.** A3 far cov@0.3 = 0.75 (passes the 0.5
threshold), but no arm reaches far cov@0.5 >= 0.1 (all 0.00; the best single far frame is
0.483 at A3 r280). The defined marginal branch only covers far cov@0.3 in [0.3, 0.5), so this
combination (coverage-above-threshold, @0.5 zero) is not covered by the frozen rule.

**Decision (2026-12-12, user): C1 partial pass with a revised far target** (recorded in §6 and
`08_P2_decision_tree.md` §2).
The far band is carried by a legal envelope for the first time (12/16 far frames at 1.3-1.8x
depth; 13/16 at the best checkpoint; 12-13/13 on far-13; hard frames improved 0.01-0.11 ->
0.22-0.27, uniform), and the far coverage matches the legal-boundary reference. What fails is
the 2x-depth clause: 2x was empirical, not a hard requirement, and the one-period bound itself
is 2.9x depth (s=0.655), so 0.5 is an arbitrary intermediate. The honest statement is: **the
legal envelope can carry the far band at coverage@0.3, with a uniform 1.3-1.9x effect (56% of
the one-period bound); it does not produce 2x on any far frame.** The strict reading ("C1 fail at @0.5" -> P2 B1/B2) was considered and rejected by the user;
the revised target above is the recorded decision, not a silent rewording.

### 8.4 Structure / interval formation

- A3 (N=4, k=1) converges to columns of coarse blocks with a vertical brightness gradient
  (`.../d1_N4_k1/round280/_board.jpg`, `round300/_board.jpg`); the 4x5-board-px cell texture
  stays blocky and periodic, and the far effect is uniform across all 16 far frames.
- A1 (N=5, k=1) starts as a grid (`round170/_board.jpg`) and becomes a diagonal block pattern
  by round 300; far weakens as the pattern reorients.
- A2 (N=5, k=0) has a clean vertical-stripe far pattern at round 200, then phase 2 turns it
  into a diagonal ramp (`round200` vs `round300/_board.jpg`) and the far effect disappears.
- A4 (N=4, k=0) converges to a high-frequency zigzag that attacks only near (near cov 1.00,
  far/mid 0.00); it never escapes that local minimum.
- CAP81 reference: vertical bright bars with horizontal dark bands
  (`results/temporal/bandwidth/deeppruner_CAP8x9_seed1/round300/_board.jpg`).

### 8.6 Fragility suite (`D1_robustness/d1_first`, 2026-12-12)

Inference-only fixed perturbations on the final boards (area4; reporting only, no gate):
clean, PSF sigma 0.3/0.6 frame px, fixed sub-pixel shifts +/-0.25 frame px in x/y. Re-rendered
by `experiments/probes/scale_multiplex/d1_robustness.py`; numbers below are recomputed from
`summary.csv` (the first `retention.csv` repeated the far row for mid/near because of a
hard-coded band; fixed in `365da89`; `summary.csv`/`per_frame.csv` were correct).

| subject | clean far (mean / cov@0.3) | psf0.3 | psf0.6 | shift +/-0.25 |
|---|---|---|---|---|
| A3 N4 k1 final | 0.361 / 0.75 | cov 0.69, mean ret 1.01 | cov 0.75, mean ret **0.89**, min 0.232->0.136 | cov 0.75, mean ret 0.99-1.01 |
| A3 N4 k1 r280 | 0.357 / 0.75 | cov 0.81, mean ret 1.01 | cov 0.75, mean ret 0.92 | cov 0.75-0.81, mean ret 1.00-1.02 |
| A1 N5 k1 final | 0.255 / 0.38 | cov 0.38, mean ret 0.99 | **cov 0.31 (ret 0.83)**, mean ret 0.88, min 0.05 | cov 0.38-0.44, mean ret ~1.00 |

Reading:
- **N=4 far band survives small PSF and sub-pixel phase shifts**: far coverage is unchanged
  (12/16) at psf0.6, only the mean drops ~11%; worst frame 0.232 -> 0.136. This softens D0's
  "near-Nyquist effect is destroyed by any blur" for the *uniform moderate* N=4 solution: the
  coverage margin comes from the longer period/larger cells (1.5-1.9 image px).
- **mid remains the weak band and is phase-sensitive**: A3 mid cov@0.3 0.40 clean -> 0.33/0.47
  for +0.25/-0.25 shifts (r280: 0.53 -> 0.47/0.60); psf alone leaves it unchanged. This matches
  the frame-specific mid failures in 8.5 and is the main target of D1b.
- **near is stable** (cov 1.00, mean ret ~1.00) under every condition.
- A3 r280 and final have the same probe far coverage; r280 has better mid coverage (0.53 vs
  0.40) but the pre-registered primary endpoint remains the final round.
- Caveat: the suite is a *fixed, small* perturbation set. It does not include ISP denoise/demosaic,
  print/lighting contrast loss, sensor noise, or larger defocus; P0 remains the judge of the
  physical chain. The positive signal is that small optical/sampling perturbations do not erase
  the far coverage, which is what P0 needs to confirm.

Re-running the probe (optional, to regenerate the corrected `retention.csv`):
`CUDA_VISIBLE_DEVICES=<free> python experiments/probes/scale_multiplex/d1_robustness.py --cfg-run
results/temporal/scale_multiplex/D1/d1_N4_k1 --runs A3_final=...:300 A3_r280=...:280
A1_final=...:300 --frames 270 306 --name d1_fixed`.

### 8.5 Contradictions / anomalies

- A4 (N=4, k=0) never learns far (0.00 from round 1), while A2 (N=5, k=0) does learn it in
  phase 1 (0.50). Zero-target optimisation is geometry/seed-sensitive, not a reliable route.
- Mid failures are frame-specific, not geometric: A3 final frames 289/293/294/297/298/300
  are ~0 (CAP81 attacks them at 0.50/0.41/0.34/0.37/0.22/0.36); their mask areas are the same
  (e.g. frame 289: N4 13056 px vs CAP81 13087 px). 289/297/298/300 are also *trained* in
  phase 2, so this is a pattern/phase/optimisation gap, not an unseen-frame artifact.
- Phase-2 catastrophic forgetting in A2 (far 0.50 -> 0.00 in 10 rounds) was not anticipated by
  the plan; it is the clearest evidence that a naive all-frame curriculum needs a
  far-protecting objective (D3) or explicit far/mid decoupling (D2).
- The fragility suite (`D1_robustness`) was **not run** for this batch yet, so no PSF/sub-pixel
  retention numbers exist; the far result should not be called physically robust until it is
  measured.

## 10. D1b follow-up (defined 2026-12-12, after the D1 results)

**Question.** D1's two defects are (i) the naive all-frame phase 2 erodes far (A1/A2) and
(ii) mid stays at 0.40 vs CAP81's 0.87. Is (ii) caused by the short phase 2 / schedule, or is it
representational? Two cheap arms separate these:

| arm | name | schedule | phase-2 frames | phase-2 lr | why |
|---|---|---|---|---|---|
| B1 | `d1b_allframe` | all-frame from round 1, 300 rounds (`exp.far_rounds=0`, `deploy.train_frames=270,306`) | all | 0.1 | CAP81-style schedule but with k=1: does mid recover when far is never isolated? |
| B2 | `d1b_farprotect` | far-only 200 rounds, then phase 2 | mid/near only (`deploy.phase2_frames=286,306`, 17 frames) | 0.02 | can mid be added without forgetting far? |

Both: N=4, unit 32x45, leaf 8x9 (4x5 board px), `period_k=1`, area4, equalisation ON,
init_noise 0.02 seed 1, deterministic, holdout 277-280/291-294, set_cuts 285/300,
`min_cell_board_px=4.0`.

**Pre-registered success criteria.**
- far: far coverage@0.3 >= 0.75 (not below D1 A3 final) and every far frame >= 0.2;
- mid: mid coverage@0.3 >= 0.60 (D1 A3 final 0.40; CAP81 reference 0.87); >= 0.70 is a clear win;
- no catastrophic drop at the phase boundary; report both the final and the best-far checkpoint.
- if neither arm reaches mid >= 0.60 while keeping far, D2 (multi-scale decoupling) becomes the
  next step; if B2 works, D3's far-protected objective is the route and D2 may be skipped.

**Run (one wave, two GPUs, ~1.5-2 h each).**

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack && git pull
nohup bash experiments/probes/scale_multiplex/launch_d1b_2gpu.sh <gpuA> <gpuB> \
  > launch_d1b_$(date +%m%d_%H%M).log 2>&1 &
tail -f launch_d1b_*.log
# after:
bash experiments/probes/scale_multiplex/launch_d1b_2gpu.sh --report
```

Results: `results/temporal/scale_multiplex/D1b/<arm>/`; logs in `.../D1b/logs/`.

### 10.1 Results (filled 2026-12-13)

Both arms completed 300/300 rounds; no OOM (the checkpoint-render fix reduced the peak; the
first D1b attempt after the fix died only on a launcher log-string assertion, not CUDA).

| arm | schedule | far c03 | far c05 | far mean | far min | mid c03 | near c03 | held c03 |
|---|---|---|---|---|---|---|---|---|
| B1 `d1b_allframe` | all-frame from round 1, 300 rounds | **0.88** | 0.00 | **0.413** | 0.197 | **0.60** | 1.00 | **0.75** |
| B2 `d1b_farprotect` | far-only 200 + mid/near-only phase 2, lr 0.02 | 0.12 | 0.00 | 0.093 | -0.015 | 0.33 | 1.00 | 0.12 |

**B1 (all-frame) is the new best legal candidate.** It beats D1 A3 final on every band:
far mean +0.047 (B1 better on 15/16 far frames), far c03 0.88 vs 0.75, mid c03 0.60 vs 0.40
(mid mean 0.331 vs 0.204), near mean 0.647 vs 0.591, held-out c03 0.75 vs 0.50. Far per-frame:
14/16 frames pass at 0.3 (271=0.20 and 272=0.25 fail; 270=0.33 passes), **far-13 c03 = 1.00**,
hard 270-272 mean 0.258, `k_eff` 0.63 (D1 A3 0.56; CAP81 0.70), mean depth ratio 1.70x
(range 1.25-1.99x). It is more uniform than CAP81 (min 0.197 vs 0.014) and has higher far
coverage/mean than CAP81 (0.88/0.413 vs 0.75/0.366), but CAP81 still has the 2x tail
(c05 0.31 vs 0.00) and much better mid (0.87 vs 0.60). Against the D1b success criteria:
far c03 >= 0.75 yes; every far frame >= 0.2 **no by 0.003** (0.197); mid c03 >= 0.60 yes
(exactly); no catastrophic drop. Lr is still constant 0.1: the late checkpoints oscillate
(r210: far 0.81/0.417, far c05 0.12, min 0.204, mid 0.73; r300: far 0.88/0.413, c05 0, mid 0.60).
The final checkpoint is the pre-registered primary; the best-balanced checkpoint is r210, and
the final-vs-r210 choice must not be made silently.

**B2 failed before its intervention took effect.** Phase 1 far-only collapsed at round 174
(loss 213 -> 368 -> 493 -> 541; far c03 0.88 at r170 -> 0.00 at r180), i.e. **before** the
mid/near-only phase 2 started at round 201. The phase-2 (mid/near only, lr 0.02) then trained
mid/near but could not restore far (final far 0.12; mid 0.33). So B2 is not evidence against
far-protected phase 2; it is evidence that **long far-only training at lr 0.1 is unstable**
(D1 A3 A3 was a surviving draw; B2 is a collapse draw of the same schedule) and that excluding
far from later gradients cannot repair a far structure that has already been lost.

**Conclusions for the next stage.**
- The all-frame-from-start schedule, not the far-only curriculum, is the right base for D3/D4:
  it simultaneously improves far (+0.13 c03, +0.047 mean vs D1 A3) and mid (+0.20 c03), while
  keeping near/held-out.
- The mid gap (0.60 vs CAP81 0.87) was a schedule/optimisation effect, not a representation
  limit at this resolution; **D2 is postponed, not skipped** (user decision 2026-12-13). The order
  is now **D3 -> D2 -> D4**: D3 fixes objective/schedule/checkpoint selection on B1's single-scale
  base and hands D2 the strongest envelope; D2 then refines that far-optimised pattern for mid/near.
- D3 starts from B1's all-frame N4 k1 recipe with four arms (baseline+cosine schedule, coverage-
  aware weights, distance-dependent target, equalisation off) and a pre-registered checkpoint rule
  (training frames only); full plan in [`04_D3_trajectory_objective.md`](04_D3_trajectory_objective.md).
- D4 must include multiple seeds: far-only showed a collapse draw at round 174 (B2), so the
  all-frame schedule's stability has to be measured, not assumed. D4 follows D2.
- A fragility run on B1 (final and r210) is also worth doing, analogous to D1_robustness.

## 9. Notes and risks

- `N=4` has a higher one-period bound but fewer repeats; `N=5` is the historical reference. D0's
  frontier and the screen decide between them.
- The screen is a binary-question batch (does the legal envelope carry far at all?); graded
  comparisons require n >= 3 seeds, which belong to D4.
- Historical priors (e.g. "6x7 retains half") are not inputs to the gate; they are hypotheses
  that this stage tests prospectively.
