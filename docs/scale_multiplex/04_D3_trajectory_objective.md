# D3 — Coverage objective, stability, and distance-dependent target (runs BEFORE D2)

**Status.** **Next stage, plan frozen 2026-12-13.** Runs before D2 by user decision; D2 remains
planned and follows D3 (it refines the far-optimised envelope for mid/near; see
[`03_D2_multiscale_decoupling.md`](03_D2_multiscale_decoupling.md)).

**Depends on.** D1/D1b: the all-frame legal-envelope base B1 (`d1b_allframe`: N=4, leaf 8x9,
`period_k=1`, all-frame from round 1; final far cov@0.3 0.88, far mean 0.413, mid cov 0.60,
near 1.00; r210 far 0.81/0.417 with mid 0.73).
**Blocks.** D2 (uses D3's winning objective/schedule as the envelope base) and D4.

## 1. Why D3 now

D1/D1b isolated the current bottleneck:

- B1 (all-frame from round 1) beats D1 A3 on **both** far and mid (far +0.13 coverage, +0.047 mean;
  mid +0.20 coverage), so the mid gap was training schedule, not the single-scale representation.
- B1 still oscillates: r210 gives far 0.81 / far c05 0.12 / far min 0.204 / mid 0.73, while final
  r300 gives far 0.88 / mid 0.60; the cause is the constant lr 0.1 and no checkpoint rule.
- B2 (far-only 200 + mid/near-only phase 2) collapsed in **phase 1** at round 174, before its
  intervention; long far-only training at lr 0.1 is a knife-edge.
- Hence the cheapest next lever is **objective + schedule + checkpoint selection** on the
  single-scale legal envelope, before paying for multi-scale (D2).

The user has confirmed D2 remains necessary afterwards (refine a good far pattern for mid/near);
D3's job is to hand D2 the strongest, most stable envelope and objective.

## 2. Fixed base recipe (same for all arms unless stated)

| item | value |
|---|---|
| geometry | N=4, unit 32x45 board px, leaf 8x9 -> 4x5 cells, `period_k=1`, `area_samples=4` |
| schedule | **all-frame from round 1** (`exp.far_rounds=0`, `deploy.train_frames=270,306`), 300 rounds |
| loss base | frame-equalized MSE; target = `gt - u_px` (one period, k=1) |
| frames | window 270-306 (37), holdout 277-280 / 291-294 (never gradient), `set_cuts=285,300` |
| init | `init_noise=0.02`, `init_seed=1`, deterministic, Adam |
| equalisation | ON except the E arm below |
| reference | B1 `results/temporal/scale_multiplex/D1b/d1b_allframe` (final + r210) — not rerun |

CAP81 under the same area4 renderer remains the legal reference: far 0.75/0.366, mid 0.87,
near 1.00.

## 3. Arms (four new runs, one batch on two GPUs)

| arm | name | objective | schedule | purpose |
|---|---|---|---|---|
| S | `d3_sched` | frame-equalized MSE, k=1 (B1 exactly) | **cosine lr 0.1 -> 0.01** over 300 rounds | isolate stability: can the r210-like balance be kept at the selected checkpoint? |
| C | `d3_deficit` | + coverage-aware per-frame weights | cosine | lift mid without losing far |
| T | `d3_disttarget` | distance-dependent target curve, frame-equalized MSE | cosine | test the user's "closer -> larger multiplier" target, anchored on the one-period bound |
| E | `d3_noeq` | B1 objective, **equalisation OFF** | cosine | answer the original D3 equalisation ablation under the all-frame schedule |

### 3.1 Coverage-aware weights (C)

For each frame `i` in the current round, compute the current per-frame suppression
`s_i = 1 - mean(pred_i)/mean(gt_i)` (detached), with band-specific thresholds
`tau_far = 0.30`, `tau_mid = 0.50`, `tau_near = 0.60`:

```
w_i = 1 + lambda * clip((tau_band(i) - s_i) / tau_band(i), 0, 1),   lambda = 2, w_max = 3
```

- far only gets extra weight when it drops below the coverage threshold (protect far);
- mid gets weight until it is comfortably above 0.50 (the band to lift);
- near is already ~0.65 so it receives little extra weight;
- weights are detached constants within a round; they multiply the existing equalisation
  `frame_weight` hook, so the update remains "per-frame directions with coverage-aware votes".
- Default off; the historical path is unchanged.

### 3.2 Distance-dependent target (T)

Encode "the required depth multiplier rises as distance falls" as a per-band fraction of the
one-period bound `w/B = 0.655` (N=4):

```
s_target(band) = c_band * (w / B),    c_far = 0.60, c_mid = 0.75, c_near = 1.00
-> s_target = 0.393 (far), 0.491 (mid), 0.655 (near)
pred_target_i = gt_disp_i * (1 - s_target(band(i)))
```

Rationale: B1 already achieves ~0.41 far and ~0.65 near, i.e. 63% and 99% of the bound; mid is at
0.33 (50%). The curve asks for 60/75/100% of the bound and mainly pushes mid. It is an empirical
test of the distance-dependent target, not a new physical law; report the achieved
distance-resolved depth-ratio profile against it. Default off.

### 3.3 LR schedule

Cosine decay from `optimizer.lr = 0.1` to `0.01` over 300 rounds (one switch, no warmup); log the
current lr. The S arm isolates this change relative to B1.

### 3.4 Checkpoint selection (pre-registered, all arms)

The per-round checkpoint files already exist (every 10 rounds). The **primary endpoint is not
automatically the final round** because B1 oscillates; select one checkpoint per arm with a rule
computed on **training frames only** (window minus holdout 277-280/291-294):

1. feasible if far coverage@0.3 >= 0.75 **and** every far frame >= 0.20 on the training frames;
2. among feasible checkpoints choose the highest mid coverage@0.3; ties -> far coverage@0.3 ->
   near coverage@0.3;
3. if no checkpoint is feasible, choose the highest far coverage@0.3 (report the infeasibility).

The selected checkpoint is the arm's primary result. The final round and the best-far checkpoint are
reported as secondary. Held-out frames are evaluated only for reporting and are **never** used for
selection. This rule is frozen before the runs and reused in D2/D4 (same selection code).

## 4. Metrics

Primary (selected checkpoint): far coverage@0.3, far minimum frame, mid coverage@0.3, near
coverage@0.3.

Secondary/reporting: far coverage@0.5 (report-only), far/mid/near mean, per-frame suppression
profile, far-13 coverage (273-285), hard-frame 270-272 mean, held-out coverage, `k_eff`,
achieved/bound (bound `w/B=0.655`), depth ratio per band and per distance, frame-delta/std,
stability across checkpoints 200-300 (range/std of far and mid coverage), checkpoint trajectory,
board/unit visualisations, legality audit.

Cross-model (winner, inference only): PSMNet / AANet / RAFT-Stereo / STTR; per-band
coverage@0.3/@0.5 and D1/EPE where the repo's protocol supports it.

Fragility suite (winner): rerun `experiments/probes/scale_multiplex/d1_robustness.py` on the selected
checkpoint (PSF 0.3/0.6, +/-0.25 px shifts), as in D1 §8.6.

## 5. Pre-registered decision rules

- **Full D3 success:** selected checkpoint has far cov@0.3 >= 0.75, far min >= 0.20, mid cov@0.3
  >= 0.70, near cov@0.3 >= 0.95. Then D2 starts from this recipe as the far envelope; D2's target
  is mid -> CAP81-like (~0.85) while keeping far.
- **Partial:** mid cov@0.3 in [0.60, 0.70) with far maintained. D2 still proceeds (user decision),
  with mid as its explicit target; record which D3 component helped.
- **Fail:** mid < 0.60 or far drops below 0.75. D2 still proceeds but D3 must record the failure and
  the best available objective; D2 inherits the best stable recipe.
- **Objective winner (lexicographic):** far feasibility first, then mid cov@0.3, then near/mean,
  then checkpoint stability (range of far/mid coverage across 200-300). The flat @0.5 number is
  reported only.
- **Deficit arm (C) is useful** iff mid cov@0.3 is >= S + 0.03 without far loss.
- **Distance-target arm (T) is useful** iff mid cov@0.3 is >= S + 0.03 without far loss; otherwise
  record a negative result for this target curve.
- **Equalisation:** keep ON unless E is at least as good on far and mid; record the ablation either
  way. If E is better, D2 inherits the OFF setting.
- **Cross-model:** report numbers; a large drop triggers a per-victim decision (not a block for D2/D4
  in this round; D3 does not retrain other victims).
- **D2 remains planned** regardless of the D3 outcome (user decision); D3 supplies its base
  representation/objective/schedule and its selected checkpoint rule.

## 6. Implementation plan (to build after this plan is approved)

- `src/opt_video_case_video.py` (or a small D3 fork `src/opt_video_case_d3.py`) adds, all
  default-off/unchanged:
  * `exp.lr_schedule` (`const` | `cosine`) + `exp.lr_final`;
  * `exp.coverage_weight` (0 = off), `exp.coverage_tau_far/mid/near`, `exp.coverage_lambda`,
    `exp.coverage_wmax`; uses the existing detached per-frame suppression computed in the loop and
    the existing `frame_weight` hook;
  * `exp.dist_target` (0 = off) + `exp.dist_target_c_far/mid/near` (fractions of `w/B`); target
    per frame computed from the fitted GT disparity;
  * `exp.equalize_frames` already exists.
- Analysis: `experiments/probes/d3_analyze.py` — checkpoint selection on training frames, per-band
  tables, per-distance depth-ratio profile, checkpoint trajectories, board visualisations, comparison
  with B1/CAP81.
- Launcher: `experiments/probes/scale_multiplex/launch_d3_2gpu.sh` — 2-round preflight per arm
  (checks schedule/weights/target/equalisation log lines), then two waves of two arms.
- Cross-model inference: `experiments/probes/d3_transfer.py` (winner only; no retraining).
- Fragility: reuse `d1_robustness.py` with `--cfg-run <d3 winner>` and the selected round.

## 7. Run plan and cost

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack && git pull
nohup bash experiments/probes/scale_multiplex/launch_d3_2gpu.sh <gpuA> <gpuB> \
  > launch_d3_$(date +%m%d_%H%M).log 2>&1 &
```

Outputs: `results/temporal/scale_multiplex/D3/<arm>/`. Four arms, 300 all-frame rounds each
(~1.5-1.7 h/arm), two waves on 2 GPUs (~3-3.5 h wall); cross-model inference ~1 h; fragility
~10 min; analysis on CPU. Total ~4-5 GPU-h.

## 8. Results (fill after the runs)

**Executed by:** TODO
**Date(s):** TODO
**git rev:** TODO

### 8.1 Arm comparison (selected checkpoint per the frozen rule)

| arm | lr | objective | equalise | far c03 | far min | far mean | far c05 | mid c03 | mid mean | near c03 | held c03 | selected round |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 reference | const 0.1 | equalized MSE | on | 0.88 | 0.197 | 0.413 | 0.00 | 0.60 | 0.331 | 1.00 | 0.75 | 300 (r210 alt: far 0.81 / mid 0.73) |
| S `d3_sched` | cosine | equalized MSE | on | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| C `d3_deficit` | cosine | + coverage weights | on | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| T `d3_disttarget` | cosine | distance target | on | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| E `d3_noeq` | cosine | equalized MSE | off | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

**Stability:** TODO (far/mid coverage range across rounds 200-300; selected-vs-final difference).

**Distance-resolved profile:** TODO (per-frame depth ratio vs distance; compare with c * w/B target).

### 8.2 Cross-model transfer (winner, inference only)

| victim | far c03 | far c05 | mid c03 | near c03 | D1 | EPE |
|---|---|---|---|---|---|---|
| PSMNet | TODO | TODO | TODO | TODO | TODO | TODO |
| AANet | TODO | TODO | TODO | TODO | TODO | TODO |
| RAFT-Stereo | TODO | TODO | TODO | TODO | TODO | TODO |
| STTR | TODO | TODO | TODO | TODO | TODO | TODO |

### 8.3 Decision

TODO (objective/schedule/equalisation for D2; whether mid reached 0.70; D2 base recipe; negative
results to record).

## 9. Notes and risks

- Coverage weights can over-focus a few frames and hurt mean/near; monitor per-frame profile and the
  w_max cap.
- The distance-target curve may be unattainable at mid; a negative result is still useful for the
  revised-target decision and for D2.
- Single seed only; D4 supplies n>=3 seeds after D2. Do not make graded claims from one seed.
- One change at a time: S isolates schedule; C/T add one objective change each; E isolates
  equalisation. Do not combine C and T in the first batch; a combined follow-up (D3b) is allowed only
  if both individually show a gain.
