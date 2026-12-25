# D3 — Coverage objective, stability, and distance-dependent target (runs BEFORE D2)

**Status.** (Branch consolidation 2026-12-24: strict support is now in main's D3 fork; see `10_session_handoff_20261224.md`.) **Famous/common seed panel finished: only seed2024 reaches far (seed0 training-feasible
but all-frame far-min fails; 42/123/1337/3407 fail).** Strict combined panel seeds 1-8 + famous
panel: 2/14 far successes (seed4, seed2024), ~14% vs legacy 7/19 (p=.24); strict can reach far
with two independent success seeds. No magic seed: 3407/42/etc fail, 2024 succeeds. Next: D3a
objective screen using seed2024 + seed4 as disclosed development seeds, validation on independent
seeds 9-12; D3b/D2 wait. The `d3a_const` control (same B1
config, same code equalised path, same GPU class) did **not** reproduce B1: far/mid stayed 0.00
for 300 rounds, while B1's reference is far .88 / mid .60. The first-batch cosine explanation was
therefore incomplete: run-to-run instability dominates, not one schedule. D3b is deferred until a
seed/reproducibility screen and a stabilised recipe exist; D2 still follows the completed D3
amendment (D3 before D2, D2 not skipped).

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

Cross-model transfer: deferred (user 2026-12-13); not run in this batch.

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
- **Cross-model:** deferred (user 2026-12-13); not part of this batch.
- **D2 remains planned** regardless of the D3 outcome (user decision); D3 supplies its base
  representation/objective/schedule and its selected checkpoint rule.

## 6. Implementation plan (to build after this plan is approved)

- `src/opt_video_case_d3.py` (or a small D3 fork `src/opt_video_case_d3.py`) adds, all
  default-off/unchanged:
  * `exp.lr_schedule` (`const` | `cosine`) + `exp.lr_final`;
  * `exp.coverage_weight` (0 = off), `exp.coverage_tau_far/mid/near`, `exp.coverage_lambda`,
    `exp.coverage_wmax`; uses the existing detached per-frame suppression computed in the loop and
    the existing `frame_weight` hook;
  * `exp.dist_target` (0 = off) + `exp.dist_target_c_far/mid/near` (fractions of `w/B`); target
    per frame computed from the fitted GT disparity;
  * `exp.equalize_frames` already exists.
- Analysis: `experiments/probes/scale_multiplex/d3_analyze.py` — checkpoint selection on training frames, per-band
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
(~1.5-1.7 h/arm), two waves on 2 GPUs (~3-3.5 h wall); fragility ~10 min; analysis on CPU.
Total ~3-3.5 GPU-h. Cross-model transfer is deferred.

## 8. Results (first batch, 2026-12-13)

**Executed by:** launcher on the GPU box
**Date(s):** 2026-12-13, waves 13:54-15:20 and 15:21-16:48
**git rev:** `f68ffdc` (all four arms completed 300/300 rounds; preflight fixed, no OOM/NaN)
**Batch config:** all arms = B1 base (N=4, unit 32x45, leaf 8x9, k=1, all-frame, area4) **plus
cosine lr 0.1 -> 0.01 from round 1**; S baseline, C + coverage weights, T + distance target,
E equalisation OFF. Checkpoint selection used the frozen rule on training frames only.

### 8.1 Arm comparison (selected checkpoint per the frozen rule)

| arm | objective | equalise | selected | far c03 | far min | far mean | far c05 | mid c03 | mid mean | near c03 | held far c03 | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 reference | equalized MSE, **const lr** | on | r210 | 0.8125 | 0.204 | 0.417 | 0.125 | 0.733 | 0.359 | 1.00 | 1.00 | full-success |
| S `d3_sched` | equalized MSE, cosine | on | r10 (no feasible) | 0.00 | -0.059 | -0.010 | 0.00 | 0.00 | 0.001 | 0.833 | 0.00 | fail |
| C `d3_deficit` | + coverage weights, cosine | on | r300 (no feasible) | 0.500 | 0.182 | 0.286 | 0.00 | 0.400 | 0.201 | 1.00 | 0.25 | fail |
| T `d3_disttarget` | distance target, cosine | on | r10 (no feasible) | 0.00 | -0.056 | -0.008 | 0.00 | 0.00 | -0.001 | 0.833 | 0.00 | fail |
| E `d3_noeq` | equalized MSE, cosine | off | r10 (no feasible) | 0.00 | -0.018 | -0.007 | 0.00 | 0.00 | -0.002 | 0.667 | 0.00 | fail |

B1 reference final (r300) is also far c03 0.88 / far mean 0.413 / mid c03 0.60, consistent with
D1b; the selected r210 is the pre-registered rule's result. C is the only arm that escaped the
plateau at all (far c03 0.22 at r100, 0.50 at r300; best far r150 0.50), but it never reached the
B1 level and never met the feasibility clause (far min < 0.20 at selection).

### 8.2 Why the batch failed: the schedule hit the onset, not the oscillation

This is not an objective result; it is a schedule-design error. S differs from B1 only by cosine
lr (same equalized path and objective; modulo the D3 code revision/run GPU, which needs the control
in §8.4). The loss trajectories show the onset failure:

| round | B1 (const 0.1) loss | S (cosine) loss | S lr |
|---|---|---|---|
| 1 | 1057.6 | 1061.5 | 0.1000 |
| 50 | 1242.4 | 1091.8 | 0.0942 |
| 100 | **635.1** | 1079.6 | 0.0779 |
| 150 | **522.2** | 986.3 | 0.0555 |
| 200 | **436.0** | 981.7 | 0.0329 |
| 300 | **458.4** | 982.7 | 0.0100 |

B1's far attack forms between rounds 50-150 while the lr is still 0.1; S decays through that
critical window and never leaves the near-only plateau (far 0.00 for all 300 rounds). C's coverage
weights increase the far frames' influence enough to partially compensate (it starts escaping
around r100), and T/E do not escape. So the cosine-from-round-1 schedule killed the onset; the
late oscillation it was meant to fix (r210 vs r300) never became the binding issue.

**Conclusions.**
- The four-arm D3 batch is **invalid for the objective comparison**; record only the negative
  finding that cosine-decay-from-round-1 is incompatible with this attack's onset.
- **B1 remains the best legal candidate** (far 0.88 / mid 0.60 final; r210 far 0.81 / mid 0.73).
- Coverage weights (C) and distance target (T) cannot be judged from this batch; C's partial
  escape is a hint, not a result.
- The equalisation ablation (E) is likewise confounded.

### 8.3 Distance profile / stability

The selected per-frame files are in `results/temporal/scale_multiplex/D3_analysis/<stamp>/` (local
analysis with the frozen rule). Stability across rounds 200-300: B1 far range 0.8125-0.875, mid
range 0.60-0.733; S/T/E far and mid are zero throughout; C far range 0.3125-0.50, mid 0.333-0.533.
No distance-resolved conclusion is drawn from the confounded batch.

### 8.4 Amendment (D3a: constant-lr comparison; approved 2026-12-13)

**D3a — constant-lr objective comparison (next batch, 4 arms):**

| arm | purpose | lr |
|---|---|---|
| `d3a_const` | control / B1 reproduction on the same code+GPU | const 0.1 |
| `d3a_deficit` | coverage-aware weights | const 0.1 |
| `d3a_disttarget` | distance-dependent target | const 0.1 |
| `d3a_noeq` | equalisation OFF | const 0.1 |

Same B1 base, 300 rounds, frozen checkpoint rule. If `d3a_const` reproduces B1 (far c03 >= 0.75,
far min >= 0.20, mid c03 >= 0.60), the objective comparison is clean; if not, investigate the
code/GPU/seed difference before interpreting C/T/E. Cost ~3-4 GPU-h (two waves).

**Implemented launcher:** `experiments/probes/scale_multiplex/launch_d3a_2gpu.sh`
(two waves: `d3a_const` + `d3a_deficit`, then `d3a_disttarget` + `d3a_noeq`; 2-round preflight
each, checks constant-lr/geometry/legality/weights/target/equalisation-off logs).

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack && git pull
mkdir -p results/temporal/scale_multiplex/D3a/logs
nohup bash experiments/probes/scale_multiplex/launch_d3a_2gpu.sh <gpuA> <gpuB> \
  > results/temporal/scale_multiplex/D3a/logs/launch_d3a.log 2>&1 &
```

After the batch: `bash .../launch_d3a_2gpu.sh --report` and
`python experiments/probes/scale_multiplex/d3_analyze.py --d3-dir results/temporal/scale_multiplex/D3a`
(auto-includes B1 as reference).

**D3b — delayed schedule on the winner (after D3a, 1-2 arms):** keep lr = 0.1 through the onset
(pre-register e.g. round 150 or 200), then cosine/step decay to 0.01 over the remaining rounds.
This targets the late oscillation without touching the onset. One arm against the constant-lr
winner; cost ~1.5 GPU-h. Only after D3a picks the objective/equalisation setting.

Cross-model transfer remains deferred (user 2026-12-13). D2 follows the D3 amendment; its base is
the D3a/D3b winner.

### 8.5 Cross-model transfer

Deferred by user decision (2026-12-13); not part of this batch.

### 8.6 Decision

**First batch: no objective winner; D3a control also failed -> reproducibility problem.**
B1's .88 is a single lucky draw, not a stable baseline. Do not use any D3 objective numbers yet.
Proceed with the seed/reproducibility screen (P2 B5) and recipe stabilisation before repeating D3a;
D3b waits for a stable control. D2 still follows the completed D3 amendment.

### 8.7 D3a execution — control gate failed (2026-12-13/14)

Four constant-lr arms were run with the frozen base (300 rounds, same holdout/selection rule);
all completed without crash.

| arm | selected | far c03 | far min | far mean | mid c03 | near c03 | feasible | verdict |
|---|---|---|---|---|---|---|---|---|
| B1 reference | r210 | 0.8125 | 0.204 | 0.417 | 0.733 | 1.00 | yes | full-success |
| `d3a_const` | r10 (fallback) | 0.00 | -0.011 | -0.005 | 0.00 | 0.833 | no | fail |
| `d3a_deficit` | r10 (fallback) | 0.00 | -0.015 | -0.005 | 0.00 | 0.667 | no | fail |
| `d3a_disttarget` | r190 (fallback) | 0.620 | 0.156 | 0.300 | 0.270 | 1.00 | no | fail |
| `d3a_noeq` | r10 (fallback) | 0.00 | -0.018 | -0.008 | 0.00 | 0.833 | no | fail |

**The control failed, so C/T/E cannot be interpreted.** `d3a_const` is the same B1 recipe
(constant 0.1, all-frame, area4, same seed, same GPU class); the deployment masks are identical
(round-270 mask area 3479 px in both runs), yet the first-round mean loss is 1043.4 vs B1's 1057.6
and the trajectories diverge immediately. This is the run-to-run nondeterminism documented in the
training script: the victim's forward/backward has non-deterministic kernels even with
`torch.use_deterministic_algorithms(warn_only=True)`, and the optimization is chaotic enough that a
sub-percent difference decides whether the far basin is found. B1's .88 is therefore **one lucky
draw, not a reproducible baseline**; the earlier "cosine killed the onset" explanation was
one-sided (constant lr can fail too).

`d3a_disttarget` is the only arm that partially escaped (far c03 .62 at r190, best-far .62), but it
never met the far-min floor (0.156 < 0.20) and its stability is poor (far range .31-.625). It is a
hint, not an objective result.

**Decision:** invoke the P2 seed-instability branch (B5). Before D3a objectives or D3b schedule can
be interpreted:

1. run a **seed/reproducibility screen** of the B1 constant-lr recipe: n>=3 seeds (e.g. init_seed
   1/2/3) plus at least one same-seed repeat (because same-seed runs can diverge); 2 GPUs, ~3-4 h;
   report far/mid/near coverage distribution and success count;
2. if the far attack is bimodal/low-probability, stabilise the recipe (lower lr, longer training,
   warmup/clipping, or multi-restart with the frozen checkpoint rule; deterministic deployment cache
   if feasible) before re-running the D3a objectives;
3. only then re-run D3a and, after a winner, D3b.

Cross-model transfer remains deferred (user 2026-12-13).

### 8.8 D3s — seed/reproducibility screen (approved 2026-12-14)

**Why.** D3a's control failed despite identical config/deployment; before any objective or
schedule comparison we need the distribution of the B1 constant-lr recipe, not another single run.

**Runs (4 GPUs, one parallel wave, ~1.5 h):**

| arm | config | purpose |
|---|---|---|
| `d3s_seed1_a` | seed 1, GPU A (same GPU class as B1) | reference / near-repeat of B1 |
| `d3s_seed1_b` | seed 1, GPU B | same-config repeat: do two identical runs agree? |
| `d3s_seed2` | `patch.init_seed=2` | seed variance |
| `d3s_seed3` | `patch.init_seed=3` | seed variance |

All four: B1 base (N=4, unit 32x45, leaf 8x9, k=1, all-frame, area4, constant lr 0.1,
300 rounds, holdout 277-280/291-294), frozen checkpoint rule.

**Launcher:** `experiments/probes/scale_multiplex/launch_d3s_4gpu.sh`

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack && git pull
mkdir -p results/temporal/scale_multiplex/D3s/logs
nohup bash experiments/probes/scale_multiplex/launch_d3s_4gpu.sh 0 4 6 7 \
  > results/temporal/scale_multiplex/D3s/logs/launch_d3s.log 2>&1 &
```

After the wave:

```bash
bash experiments/probes/scale_multiplex/launch_d3s_4gpu.sh --report
python experiments/probes/scale_multiplex/d3_analyze.py --d3-dir results/temporal/scale_multiplex/D3s
```

**Pre-registered reading.** Success per run = selected checkpoint far c03 >= 0.75, far min >= 0.20,
mid c03 >= 0.60. If `d3s_seed1_a` and `d3s_seed1_b` disagree, the pipeline is not run-to-run
deterministic; if the success count is low (0-1/4), the far attack is bimodal. In both cases the next
step is recipe stabilisation (lower lr/longer training, warmup/clip, or multi-restart with the frozen
selection rule) before D3a objectives or D3b. If >=3/4 succeed, the objective comparison can resume
directly. D3b and D2 wait for this outcome.

### 8.9 D3s results — reproducibility screen (2026-12-14)

Four GPUs, one parallel wave, 300 rounds each, `git=e048c8f`; all completed, no crash. Frozen
checkpoint rule (training frames only) applied.

| run | seed | selected | far c03 | far min | far mean | mid c03 | near c03 | feasible | verdict |
|---|---|---|---|---|---|---|---|---|---|
| B1 reference | 1 | r210 | 0.8125 | 0.204 | 0.417 | 0.733 | 1.00 | yes | full-success |
| `d3s_seed1_a` | 1 | r10 fallback | 0.00 | -0.015 | -0.007 | 0.00 | 0.67 | no | fail |
| `d3s_seed1_b` | 1 | r10 fallback | 0.00 | -0.015 | -0.007 | 0.00 | 0.83 | no | fail |
| `d3s_seed2` | 2 | r10 fallback | 0.00 | -0.027 | -0.006 | 0.00 | 0.83 | no | fail |
| `d3s_seed3` | 3 | r10 fallback | 0.00 | -0.022 | -0.006 | 0.00 | 0.83 | no | fail |

**0/4 runs reproduced B1**, including the same-seed repeat (both seed-1 runs failed, and their
per-frame far/mid patterns still differ: seed1a far min -0.009 vs seed1b -0.208, near mean .534 vs
.568). The first-round losses are 1066.5 / 1081.1 / 1095.6 / 1077.0 (B1: 1057.6) and the final
losses stay at 968-1072 (B1: 458.4): every D3s run is trapped in the near-only plateau, never
finding the far basin. This confirms the D3a control result: **B1's .88 is one lucky draw, not a
reproducible baseline**; the far attack is bimodal/low-probability under the current recipe.

**Consequence.** P2 B5 is the active branch. No objective (D3a) or schedule (D3b) comparison is
interpretable before the recipe is stabilised; D2 remains after D3 is completed. The original
D1/D1b numbers (B1 .88, A3 .75) must be reported as single-run draws, not stable baselines.

**Proposed stabilisation batch (4 GPUs, one wave; arm choices to freeze with the user).**

| arm | change | rationale |
|---|---|---|
| A | all-frame, lr=0.05, 500 rounds | slower steps may avoid the chaotic near-only basin |
| B | all-frame, lr=0.1, 500 rounds | is the original recipe just too short to escape reliably? |
| C | far-only 200 + all-frame 100, lr=0.1 (D1 A3 recipe) | the other historical success was far-first; does it improve the success probability? |
| D | best of A/B/C repeated with a second seed, or multi-restart selection | if a recipe reaches >=3/4 success, freeze it; otherwise use K restarts with the frozen checkpoint rule |

Success per run = selected checkpoint far c03 >= 0.75, far min >= 0.20, mid c03 >= 0.60.
Only after this screen should D3a objectives be repeated; D3b then follows the winner.



TODO


### 8.10 Old-code reproduction vs current code (2026-12-15/16)

The archived B1 script (`results/.../D1b/d1b_allframe/opt_video_case_video.py`, hash `475b9df5`,
identical to `git show 56db8fd:src/opt_video_case_video.py`) was run directly with the current
inference data/config and `PYTHONPATH=src` (2 seeds, GPUs 0/4, same day):

| run | seed | selected | far c03 | far min | far mean | mid c03 (all) | near c03 | verdict |
|---|---|---|---|---|---|---|---|---|
| B1 reference | 1 | r210 | 0.8125 | 0.204 | 0.417 | 0.733 | 1.00 | full-success |
| old-code seed1 | 1 | r170 | 0.8125 | 0.257 | 0.368 | 0.533 | 1.00 | far feasible; mid all .53 |
| old-code seed2 | 2 | r300 | 0.875 | 0.212 | 0.408 | 0.667 | 1.00 | partial (mid .67) |

**Far was reproduced in 2/2 old-code runs** (far c03 .81/.88, far min .257/.212, far-13 .85/1.00),
whereas the current-code D3s runs were 0/4. Yet the static audit (see §8.7 and the code diff)
finds no active logic difference under the B1 config: the only changes are D3 options/non-eq path/
cleanup, all inert for `const/coverage=0/dist_target=0/equalize=true`; configs are identical; the
deployment masks are pixel-identical; first-round losses differ by <0.1% (seed1 1065.7 vs 1066.5;
seed2 1095.0 vs 1095.6) and trajectories agree until roughly r100-150 before one escapes and the
other does not.

Two uncontrolled differences remain:
1. the old run was launched as `python results/.../archived_script.py` with `PYTHONPATH=src`;
   the current runs used `/data3/.../dpa/bin/python src/opt_video_case_video.py`;
2. the runs happened on different days/parallelism (old: 2 parallel; D3s: 4 parallel; D3a: 2).

Also, the shared D1 fork had been edited in place for D3. To remove that risk, the repository now
restores `src/opt_video_case_video.py` to the exact B1 script (`475b9df5`) and keeps all D3 options
in a separate `src/opt_video_case_d3.py`; D3 launchers point at the D3 fork.

### 8.11 Decisive paired A/B (implemented 2026-12-16)

`experiments/probes/scale_multiplex/launch_repro_ab_4gpu.sh` runs four jobs in one wave on
[0,4,6,7], with the **same interpreter, same PYTHONPATH, same config, same day**:

- `d3ab_d1_seed1`: exact B1 script, seed 1;
- `d3ab_d3_seed1`: D3 fork, seed 1;
- `d3ab_d1_seed2`: exact B1 script, seed 2;
- `d3ab_d3_seed2`: D3 fork, seed 2.

The launcher logs the interpreter/torch/CUDA versions and GPU UUIDs and runs a 2-round preflight
for each script before launching. Reading:

- D1 succeeds and D3 fails in the same wave -> a hidden script/runtime difference exists after B1;
  bisect the D3 additions (option block / scheduler / non-eq fix) and fix before any recipe work.
- Both scripts behave similarly in the same wave -> the old-vs-new split was day/parallelism/
  run-level nondeterminism; proceed to recipe stabilisation (lr/training length/multi-restart).
- If both fail together, the far-attack basin is confirmed low-probability; stabilisation is needed.

Run:
```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack && git pull
nohup bash experiments/probes/scale_multiplex/launch_repro_ab_4gpu.sh 0 4 6 7 \
  > results/temporal/scale_multiplex/repro_ab/launch.log 2>&1 &
# after:
python experiments/probes/scale_multiplex/d3_analyze.py --d3-dir results/temporal/scale_multiplex/repro_ab
```


### 8.12 Paired A/B result (2026-12-16): both scripts fail -> logic difference ruled out

`launch_repro_ab_4gpu.sh` ran the exact B1 script (`src/opt_video_case_video.py`, hash `475b9df5`)
and the D3 fork (`src/opt_video_case_d3.py`) in one wave, same interpreter (`dpa` python 3.10.15,
torch 2.5.1, CUDA 12.1, A40 GPUs 2/3/4/5), same config/PYTHONPATH:

| run | script | seed | selected | far c03 | far min | far mean | mid c03 | near c03 | verdict |
|---|---|---|---|---|---|---|---|---|---|
| B1 reference | exact (Dec 13) | 1 | r210 | 0.8125 | 0.204 | 0.417 | 0.733 | 1.00 | full-success |
| old-code (Dec 15) | exact | 1 | r170 | 0.8125 | 0.257 | 0.368 | 0.533 | 1.00 | far success; mid low |
| old-code (Dec 15) | exact | 2 | r300 | 0.875 | 0.212 | 0.408 | 0.667 | 1.00 | far success; partial |
| `d3ab_d1_seed1` | exact B1 | 1 | r10 fallback | 0.00 | -0.014 | -0.007 | 0.00 | 0.83 | fail |
| `d3ab_d3_seed1` | D3 fork | 1 | r10 fallback | 0.00 | -0.015 | -0.005 | 0.00 | 0.83 | fail |
| `d3ab_d1_seed2` | exact B1 | 2 | r10 fallback | 0.00 | -0.011 | -0.007 | 0.00 | 0.83 | fail |
| `d3ab_d3_seed2` | D3 fork | 2 | r10 fallback | 0.00 | -0.014 | -0.007 | 0.00 | 0.83 | fail |

**The old-code and AB D1 runs are the same code**: the archived script hashes are identical
(`475b9df5...` for `D1b/d1b_allframe`, `repro_old/d3r_old_seed1`, and `repro_ab/d3ab_d1_seed1`),
the active configs and deployment masks are identical, and no other source file changed between
Dec 15 and Dec 16 (`git diff d0439e7 d5c4161 -- src` only restores this script and adds the D3
fork). So the Dec-15 old-code runs (2/2 far success) and the Dec-16 AB D1 runs (0/2) are the
**same code behaving differently**: this is a reproducibility/run-condition effect, not a code
difference. The uncontrolled differences are the day/time, GPU set and parallelism (Dec 15:
2 parallel on GPUs 0/4, launched as `python results/.../archived_script.py`; Dec 16: 4 parallel
on GPUs 2/3/4/5, launched as `$PY src/opt_video_case_video.py`), and the old run's interpreter was
not logged (`python` vs the logged `/data3/.../dpa/bin/python`). The script can succeed and fail
with the same code, so the old-vs-D3 split in §8.10 cannot be attributed to the script change.

First-round losses in the A/B wave: D1 seed1 1061.6, D3 seed1 1054.6, D1 seed2 1121.5, D3 seed2
1102.2; final losses ~988-1004 (all trapped in the near-only plateau). The paired exact B1 script
failed 0/2 **on the same day/wave** where D3 also failed 0/2. Therefore:

- **no evidence of a script/logic difference** between B1-exact and D3-fork; both behave the same;
- the old-code 2/2 success on Dec 15 (and B1/A3 on Dec 13) was **run/day-level luck**;
- the far attack is a low-probability basin: across the history, far c03 >= 0.75 occurred in about
  **4/24 runs** (B1, D1 A3, old_s1, old_s2), with long failure streaks; mid >= 0.60 even rarer
  (B1 and old_s2 only);
- the huge sensitivity to sub-percent numerical differences (same seed, first-round loss differs by
  0.7-2% across runs; masks identical) is the documented victim-kernel nondeterminism amplified by
  the chaotic optimisation.

**Conclusion:** the implementation is not the cause; the recipe's success probability is the
problem. D3a objective comparisons and D3b schedule cannot be interpreted until the recipe is
stabilised. Recipe stabilisation is the next batch: test lower lr / longer training / far-first
schedule / multi-restart selection, with the frozen checkpoint rule, and report the success rate
over repeats rather than a single run. Raising the success rate (or using pre-registered restarts)
is now the critical path to P0.

### 8.13 Whole-repo audit and environment A/B (2026-12-20)

The user asked whether the old-code success vs current failure could be an implementation
difference elsewhere in the repo. A full audit was done:

- **Training-relevant source since B1 (`56db8fd`):** only
  `src/config/temporal/deeppruner.py` (+18 D3 default keys),
  `src/opt_video_case_d3.py` (new D3 fork), and `src/opt_video_case_video.py` (restored to the
  exact B1 hash `475b9df5`; net diff zero). `src/model`, `src/utils` (deploy, dataset, loss, tool,
  assemble, metric, plotting, eot, proxies), checkpoint, mask and dataset are unchanged.
- **Whole-repo diff `56db8fd..HEAD`:** docs, probes/launchers, the config keys and the D3 fork only;
  training never imports `experiments/`.
- **Same-code proof for the disputed pair:** archived script hashes for
  `D1b/d1b_allframe`, `repro_old/d3r_old_seed1`, `repro_old/d3r_old_seed2`,
  `repro_ab/d3ab_d1_seed1`, `repro_ab/d3ab_d1_seed2` are all `475b9df5`; active configs identical;
  all 37 deployment masks pixel-identical.
- **Old-code does not "always" succeed:** Dec 15 old-code runs were 2/2 far success, but Dec 16's
  AB D1 runs are the same old code and were 0/2. The split is therefore not code.

The one remaining controlled difference between the Dec-15 manual old-code command and the Dec-16
launcher run is the **environment**: the old command exported neither
`PYTORCH_CUDA_ALLOC_CONF` nor `CUBLAS_WORKSPACE_CONFIG` in the shell (the script sets the latter
only via `setdefault`), whereas the AB launcher exported
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` before
Python started; the old interpreter was not logged (`python`), while AB logged
`/data3/.../dpa/bin/python` (torch 2.5.1, CUDA 12.1, A40). Day/GPU-set/parallelism also differed.

**Environment A/B (implemented):** `experiments/probes/scale_multiplex/launch_repro_env_4gpu.sh`
runs the same archived old script (hash `475b9df5`) four times in one wave, same interpreter and
PYTHONPATH, only the env mode differs:

- `d3env_plain_seed1/2`: no `PYTORCH_CUDA_ALLOC_CONF`/`CUBLAS_WORKSPACE_CONFIG` exported;
- `d3env_launcher_seed1/2`: both exported as in the launchers.

The launcher logs `command -v python`, `$PY`, torch/CUDA and the env vars. Reading: plain 2/2 +
launcher 0/2 -> the launcher env (or interpreter) is harmful; remove/retest. Same/mixed outcomes ->
same-code run nondeterminism; proceed to recipe stabilisation. This test is the last code/env
check; after it, no further script-diff investigation is planned.

### 8.14 Env A/B result (2026-12-20): allocator export is the leading cause

All users confirmed every run has been in the `dpa` environment; the env launcher log also shows
`command -v python` == `$PY` = `/data3/luqi/yxing/conda_env/dpa/bin/python` (3.10.15, torch 2.5.1,
CUDA 12.1). Interpreter difference is excluded.

Four runs, same archived old script (`475b9df5`), same day/wave/PYTHONPATH, only env mode differs:

| run | env | selected | far c03 | far min | far mean | mid c03 | near c03 | verdict |
|---|---|---|---|---|---|---|---|---|
| `d3env_plain_seed1` | no allocator/CUBLAS exports | r300 | 0.875 | 0.208 | 0.403 | 0.667 | 1.00 | far success, partial |
| `d3env_plain_seed2` | plain | r10 fallback | 0.00 | -0.014 | -0.007 | 0.00 | 0.83 | fail |
| `d3env_launcher_seed1` | allocator+CUBLAS exported | r10 fallback | 0.00 | -0.014 | -0.006 | 0.00 | 0.83 | fail |
| `d3env_launcher_seed2` | allocator+CUBLAS exported | r10 fallback | 0.00 | -0.015 | -0.008 | 0.00 | 0.83 | fail |

Plain seed1 reproduced the old-code far phenotype (far .88 / mid .67 / near 1.0; final loss 493.5);
the other three (including plain seed2) stayed near-only (final loss ~997-1016). Initial losses
were similar (plain 1053.3/1119.9, launcher 1060.1/1111.7), so this is a success-probability shift,
not a deterministic switch.

**The env mode is strongly associated with far success across the whole history:**

| environment | far-success runs | total |
|---|---|---|
| no allocator export (D1 arms, Dec-15 old runs, env plain) | 4 (D1 A3, old_s1, old_s2, env_plain_s1) | 8 |
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` exported | 1 (B1 only) | 20 |

Two-sided Fisher exact p = 0.0148. The export was added to the D1b launcher to mitigate the OOM
(commit `74076ec`); all later D3/D3a/D3s/A-B/env-launcher runs inherited it. After the window-only
render fix, memory no longer requires it. CUBLAS export alone was present in successful D1 A3 and is
kept; the allocator export is the distinctive variable. (Caveat: history is not randomized; the
same-day env A/B is the controlled evidence, and the env test still had one plain failure.)

**Conclusion and next action (superseded in part by §8.17):** remove `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` from all
operational launchers (done; they now `unset` it and keep CUBLAS). Run
`launch_repro_ab_plain_4gpu.sh` (plain-env paired D1-exact vs D3-fork) to confirm both scripts can
reach far without it; then rerun D3a in plain env. If plain seed2-like failures persist, the far
attack is still stochastic and recipe stabilisation / multi-restart remains needed.

### 8.15 Plain-env A/B first attempt: CUDA OOM on busy GPU 0 (2026-12-20)

The first `launch_repro_ab_plain_4gpu.sh 0 4 6 7` attempt OOM'd at
`render_patch_stereo` (round render) with:

- GPU 0: 44.67 GiB total, 832 KiB free; other processes 12.30 + 14.44 GiB; our process 17.92 GiB
  (682 MiB allocated, 16.80 GiB reserved-but-unallocated) -> a 2 MiB allocation failed.

This is **memory pressure + allocator fragmentation without `expandable_segments`**, not a training
logic change: removing the allocator export (which the env A/B implicated) removed the fragmentation
cushion. GPU 0 had two other jobs holding 26.7 GiB, so only ~18 GiB was available, while the render
peak is ~18 GiB; the plain-env runs previously succeeded on GPUs with ~12.6 GiB used (~32 GiB free).
**Do not re-enable `expandable_segments` for this batch** — it is the suspected far-success killer.

Launcher fixes applied (`launch_repro_ab_plain_4gpu.sh`):

1. free-memory guard: only uses GPUs with `>= MIN_FREE_MIB` (default 22000 MiB); skips busy GPU 0
   and prints which arm was not launched;
2. preflight on the freest GPU; automatic resume: completed runs (`Round 300 completed`) are skipped,
   incomplete run dirs are moved to `_incomplete/<name>_<stamp>` and relaunched, and missing arms
   are assigned to the available GPUs dynamically;
3. refuses to relaunch while previous wave PIDs are still alive.

**What to do:** just re-run the same command with 0 4 6 7 (or other GPUs with >=22 GiB free). If GPU
0 is still held by the other two jobs, the launcher will run 3 arms and tell you which arm needs a
later resume; re-run the same command when a GPU frees up. If all four GPUs are below 22 GiB free,
wait (or discuss a memory-lean per-frame render fork); do not go back to `expandable_segments`.

### 8.16 OOM persists with 28-29 GiB free: per-frame empty_cache fix (2026-12-20)

The user's `nvidia-smi` after the first OOM showed plenty of free memory: GPU0 used 17.6 GiB / free
28.1 GiB; GPUs 2-7 free 29.4 GiB each (GPU1 9.6 GiB). The updated launcher (>=22 GiB guard) still
OOM'd. This confirms the failure is **caching-allocator fragmentation**, not absolute free memory:
the first error showed our process at only 682 MiB allocated but 16.8 GiB reserved-but-unallocated,
so cached transient render blocks are the problem when `expandable_segments` is off.

**Fix (memory-only, math unchanged):** `src/utils/deploy.py::render_patch_stereo` now calls
`torch.cuda.empty_cache()` once at the start and after each view's `render_patch_torch` call (inside
the frame loop). This releases cached blocks from the previous frame's transient render while leaving
live rendered tensors/graphs untouched. The shared deploy module is used by both D1-exact and D3;
the D1 script itself remains the exact B1 hash `475b9df5`.

Keep the 22 GiB free-memory guard in the launcher (28-29 GiB now passes). Re-run the same plain-env
A/B command; completed arms are skipped and incomplete/missing arms resume automatically.
If OOM persists even with empty_cache, the next step is per-frame streaming rendering (render one
frame, take its gradient, free its graph before the next) to cut the true live peak.

### 8.17 Plain-env paired A/B result (2026-12-21): 0/4, env hypothesis not sufficient

`launch_repro_ab_plain_4gpu.sh` ran the paired D1-exact vs D3-fork A/B in plain env (no
`PYTORCH_CUDA_ALLOC_CONF`; per-frame `empty_cache` fix active; GPUs 4-7, 45.7 GiB free each).

| run | script | seed | last round | far c03 | far min | mid c03 | near c03 | status |
|---|---|---|---|---|---|---|---|---|
| B1 reference | exact | 1 | 300 | 0.8125 | 0.204 | 0.733 | 1.00 | full-success |
| `d3abp_d1_seed1` | exact B1 | 1 | 290 | 0.00 | -0.021 | 0.00 | 0.67 | fail; disk-full crash at r290 |
| `d3abp_d1_seed2` | exact B1 | 2 | 290 | 0.00 | -0.013 | 0.00 | 0.83 | fail; disk-full crash at r290 |
| `d3abp_d3_seed1` | D3 fork | 1 | 300 | 0.00 | -0.013 | 0.00 | 0.83 | fail; complete |
| `d3abp_d3_seed2` | D3 fork | 2 | 290 | 0.00 | -0.019 | 0.00 | 0.83 | fail; disk-full crash at r290 |

Three runs crashed during the round-290 plotting/GIF save with `OSError: [Errno 28] No space left
on device`; training had reached r289, far was 0 throughout. The D3 seed1 run completed r300 with
far 0. So **plain env did not unlock far for either script**; exact D1 and D3 fork both 0/2.

This weakens the allocator hypothesis: re-counting all history, plain-env runs are 4/12 far
successes vs allocator-export 1/20 (two-sided Fisher p=0.053, borderline, not significant);
the env A/B plain 1/2 was consistent with a modest shift, not a deterministic fix. Keep
`expandable_segments` off (memory is fine with the per-frame empty_cache fix; don't risk re-enabling
it), but do **not** treat it as the explanation for the far failures.

**Combined paired A/B (both env modes): D1-exact 0/4, D3-fork 0/4 -> no script difference.**
The far attack is genuinely stochastic/bimodal: ~5/32 runs reach far c03 >= 0.75 across history
(B1, D1 A3, old_s1, old_s2, env_plain_s1), with long failure streaks. The next step is not more
code/env comparison; it is **recipe stabilisation or pre-registered multi-restart selection**.

**Operational blocker:** free disk space before the next batch (`df -h`, `du -sh` the old results;
archive/delete obsolete round images). The current plain A/B lost 3 arms at r290 to disk-full, so
those arms are incomplete and must not be cited as 300-round results.

### 8.18 Exact Dec-13 worktree reproduction (user request, 2026-12-21)

The user asked for a final, fully clean test: **restore the entire Dec-13 old code**, not just the
entry script, and reproduce B1 with it; if the exact old code still fails, stop code-diff hunting
and move to recipe stabilisation / multi-restart.

`launch_b1_exact_dec13_4gpu.sh` implements this:

1. creates a detached **git worktree at B1's commit `56db8fd027d3da34b4f6620f6644a126b5e8fe15`**
   at `/data3/luqi/yxing/stereo_PhysicalAttack_worktrees/b1_56db8fd`;
2. verifies the worktree is clean, `HEAD == 56db8fd`, the old script hash is `475b9df5...` (B1
   archived), and the old config contains **no** D3 `lr_schedule` key;
3. runs the worktree's own `opt_video_case_video.py` with `PYTHONPATH=$WT/src`, cwd `$WT`, the
   worktree's own config/utils/model — no current `src` on the path; only the shared dataset,
   mask and checkpoint files are read from their absolute paths (the mask/checkpoint/dataset are
   unchanged assets, not code);
4. reproduces the exact resolved B1 config (N=4, unit 32x45, leaf 8x9, period_k=1,
   train_frames 270,306, area4, equalization ON, 300 rounds) for seeds 1/2 in **both environments
   in which old code previously succeeded**:
   - `d3b1x_oldenv_seed1/2`: old D1b launcher env (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
     + `CUBLAS_WORKSPACE_CONFIG=:4096:8`), as used by B1 on Dec 13;
   - `d3b1x_plain_seed1/2`: no allocator/CUBLAS exports, as used by the Dec-15 old-code runs;
5. requires >=22 GiB free per GPU and >=6 GiB disk (the previous wave died at r290 with `No space
   left on device`), preflights the old worktree in plain env, and supports skip-complete/resume.
   The preflight log/save paths are absolute (`SAVE_ABS=$REPO/$SAVE`): the preflight subshell
   `cd`s into the old worktree, and relative paths previously resolved inside the worktree and
   failed with `No such file or directory` (fixed 2026-12-21). The disk check now runs on
   `$SAVE_ABS`, so it follows the `results/temporal -> /data2/.../dap_result/temporal` symlink and
   measures the real output filesystem.
   **Git-ignored dependencies:** a clean worktree does not contain `src/model/DeepPruner` (nested
   third-party repo), `src/model/aanet` (its `nets.deform` is imported by DeepPruner's
   submodules.py), `src/model/_checkpoints`, or `assets`. The old run died with
   `ModuleNotFoundError: model.DeepPruner`, then `No module named 'nets'`, until these were linked
   (fixed 2026-12-21). The launcher now symlinks these four unchanged shared dependencies from the
   main checkout into the worktree and imports the old `model.deeppruner_model.DeepPrunerModel`
   wrapper before preflight; the worktree's tracked code stays exactly `56db8fd`.

Run:
```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack && git pull
# free disk first if needed: df -h /data3/luqi/yxing
bash experiments/probes/scale_multiplex/launch_b1_exact_dec13_4gpu.sh 0 4 6 7
# after:
python experiments/probes/scale_multiplex/d3_analyze.py --d3-dir results/temporal/scale_multiplex/B1_exact_56db8fd
```

**Gate:** old code succeeds in either env mode -> old code is sufficient; investigate why the
current fork differs. Old code fails 0/4 in both env modes -> exact old code is not sufficient;
proceed to recipe stabilisation / multi-restart per the user's decision. Results are stored in
`results/temporal/scale_multiplex/B1_exact_56db8fd/` (arms `d3b1x_*`).

### 8.19 Exact Dec-13 worktree result (analysed 2026-12-22): old code works 2/4

`B1_exact_56db8fd` completed all four arms; archived script hashes in all runs are `475b9df5`
(exact B1 old code). Frozen-checkpoint results:

| arm | env | seed | selected | far c03 | far min | far mean | mid c03 | near c03 | verdict |
|---|---|---|---|---|---|---|---|---|---|
| B1 reference | old | 1 | r210 | 0.8125 | 0.204 | 0.417 | 0.733 | 1.00 | full-success |
| `d3b1x_oldenv_seed1` | old D1b launcher env | 1 | r220 | 0.8125 | 0.202 | 0.367 | 0.533 | 1.00 | far success; mid low |
| `d3b1x_oldenv_seed2` | oldenv | 2 | r10 fallback | 0.00 | -0.015 | -0.005 | 0.00 | 0.67 | fail |
| `d3b1x_plain_seed1` | plain | 1 | r10 fallback | 0.00 | -0.016 | -0.005 | 0.00 | 0.67 | fail |
| `d3b1x_plain_seed2` | plain | 2 | r250 | 0.875 | 0.245 | 0.420 | 0.667 | 1.00 | partial (mid .67) |

Both environments in which the old code had succeeded previously reproduced far (oldenv seed1:
final far .75/min .204, selected far .81/min .202; plain seed2: final far .81/min .212, selected
far .88/min .245). Initial/final losses: oldenv seed1 1050.9 -> 580.6; plain seed2 1114.1 -> 388.6;
the two failures stayed at ~967-1046 (near-only). Old code is therefore **sufficient**; the gate
"old code 0/4 -> stop code-diff hunting" was not triggered.

**This changes the diagnosis.** Counting the same old exact script (`475b9df5`) across all runs:
B1 1/1 + Dec-15 old runs 2/2 + exact-worktree Dec-21 2/4 + paired A/B D1 0/2 (Dec 16) + plain A/B
D1 0/2 (Dec 21 morning) = **5/11 far successes (45%)**. Current D3 fork: 0/16 far successes
(D3 4, D3a 4, D3s 4, AB D3 2, plain AB D3 2; best partials D3 C .50, D3a disttarget .62) ->
two-sided Fisher p = **0.0057**. The user's suspicion that the current repo/fork lowered the
success probability is supported; "B1 was just a lucky draw" was too strong.

**Candidate differences between old worktree and current repo:**
1. current `src/utils/deploy.py` has the per-frame `torch.cuda.empty_cache()` added on 2026-12-20
   (old deploy.py has none); current paired D1-exact runs used it and were 0/4, while the old
   worktree (no empty_cache) was 2/4. Empty_cache is memory-only but can alter allocator layout /
   numerical scheduling and hence the chaotic basin;
2. the D3 fork adds the D3 option blocks (const/coverage=0/dist=0; static audit says inert),
   the non-equalized path changes and cleanup;
3. current config has +18 D3 default keys (old script ignores them).

**Next test (implemented):** `launch_repro_noempty_ab_4gpu.sh` runs current D1-exact and D3-fork,
plain env, seeds 1/2, with `DPA_RENDER_EMPTY_CACHE=0` (restores pre-Dec-20 no-empty_cache render
behavior; `deploy.py` now has this env switch; default is still 1). 4 GPUs, one wave. Reading:
- D1 succeeds, D3 fails -> D3 fork is the problem; bisect D3 additions.
- both succeed -> per-frame empty_cache was the culprit; keep it off / retest.
- both fail -> empty_cache is not the only cause; compare against old worktree again.

Run:
```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack && git pull
bash experiments/probes/scale_multiplex/launch_repro_noempty_ab_4gpu.sh 0 4 6 7
# after:
python experiments/probes/scale_multiplex/d3_analyze.py --d3-dir results/temporal/scale_multiplex/repro_noempty_ab
```

### 8.20 Randomness test-retest on repro-oldcode (2026-12-22): confirmed

Branch `repro-oldcode` = `56db8fd` + only a test harness (`38389e3`); `git diff 56db8fd -- src/`
empty. Two waves, same GPU mapping **0 2 7 4** (oldenv seed1 GPU0, oldenv seed2 GPU2, plain seed1
GPU7, plain seed2 GPU4), same old-code config, same 300 rounds:

| arm (condition) | Wave A selected/final far c03, min | Wave B selected/final far c03, min | A->B |
|---|---|---|---|
| oldenv seed1 (GPU0) | r10 fallback; 0.00, -0.017 | **r210; 0.875, 0.255** (mid .667) | **fail -> far success** |
| oldenv seed2 (GPU2) | 0.00 | 0.00 | fail -> fail |
| plain seed1 (GPU7) | r260; 0.4375, 0.202 (partial far; mid .33) | 0.00 | partial -> fail |
| plain seed2 (GPU4) | 0.00 | **r230; 0.875, 0.208** (mid .533) | **fail -> far success** |

Wave A: 0/4 far successes; Wave B: 2/4. The exact same conditions (seed, env, GPU, code, config,
same day) **flipped between waves** for both oldenv seed1 and plain seed2, which had also succeeded
in B1_exact. This is the direct test-retest confirmation: far success is **run-level stochastic**,
not fixed by seed/env/GPU.

Supporting first-round probe (same old code, seed1, plain env, GPU0, two 2-round runs):

- initial `_unit.npy` hash identical (`7eb2a5f42eb63935`) and masks/areas identical;
- Round-001 loss 1064.770176 vs 1050.028072 (1.38% apart); Round-002 1000.510838 vs 1023.272143;
- 73/74 (round, frame) suppression rows differ >1e-6, 44 rows >1e-3, max abs diff 0.0548;
- so floating-point nondeterminism is present from the first forward/backward.

Counts: old exact code far success across B1 (1/1), Dec-15 old (2/2), B1_exact (2/4), randomness
A/B (2/8), AB D1 (0/2), plain AB D1 (0/2) = **7/19 (~37%)**. Wave-level variance is huge (0/4 vs
2/4). Mid is less stable: B oldenv seed1 mid .667 (partial), B plain seed2 mid .533.

**Adopt for D3a onward:** run each objective arm multiple times (n>=3-4 seeds/repeats) with a
pre-registered seed list and frozen checkpoint-selection rule; compare success rates/distributions,
not single runs. Single-run objective winners are not trustworthy. D3a/D3b/D2 resume from old code.

### 8.21 Strict determinism verified at 300 rounds; far reachability under strict still open (2026-12-23)

On branch `strict-determinism` (`exp.deterministic=true exp.strict_deterministic=true`,
`DPA_STRICT_GRID_SAMPLE_CPU=1`, cuDNN enabled, 300 rounds, B1 config), both same-seed pairs are
bitwise identical:

| pair | final round | far c03 | unit hash at r300 | effect diff |
|---|---|---|---|---|
| seed1 a / b | 300 / 300 | 0.00 / 0.00 | `edf8c32a...` / `edf8c32a...` | empty |
| seed2 a / b | 300 / 300 | 0.00 / 0.00 | `b6e12658...` / `b6e12658...` | empty |

The earlier no-cuDNN strict probe identified `grid_sampler_2d_backward_cuda` in DeepPruner's
DifferentiablePatchMatch; moving `F.grid_sample` to CPU made the 2-round probe identical too
(Round1 1049.855820, Round2 983.262456, effect max diff 0.0). Thus strict determinism is a solved
measurement problem for this code path.

**Open issue:** strict seeds 1 and 2 both fall into the near-only plateau (far 0). Strict is a new
numerical path (grid_sample CPU changes rounding; strict-only vs gridcpu Round-2 loss
1049.857324 vs 1049.855820). We cannot assume old non-strict far success transfers to strict.
Next, the pre-registered **strict seed panel is extended to seeds 1-8 before seeing any seed3+ result**
(seed1/2 from strict_full_repeat; seeds 3-6 4-GPU launcher, or seeds 3-8 on 6 GPUs via
`launch_strict_seed_screen_6gpu.sh` when six cards are available). It asks whether strict can reach
far at all; no seed is picked post hoc. If 0/4 further (0/6 total), the
tradeoff is: deterministic GPU grid_sample / basin-control work, or non-strict multi-restart
with a pre-registered selection rule. D3b/D2 wait; optimization fragility is parked per
`09_optimization_fragility_backlog.md`.

### 8.22 Strict seed panel 1-8: determinism holds, strict far success is sparse (seed4 only)

Pre-registered strict seed panel (seeds 1-2 from strict_full_repeat; seeds 3-8 from
`strict_seed_screen`, 6 GPUs, all `strict_deterministic + DPA_STRICT_GRID_SAMPLE_CPU=1`):

| seed | far c03 (selected) | far min | mid c03 | verdict |
|---|---|---|---|---|
| 1 (pair) | 0.00 | — | 0.00 | fail (pair bitwise identical) |
| 2 (pair) | 0.00 | — | 0.00 | fail (pair bitwise identical) |
| 3 | 0.00 | — | 0.00 | fail |
| **4** | **0.9375 at r290** | **0.243** | **0.667** | **partial (far success)** |
| 5 | 0.00 | — | 0.00 | fail |
| 6 | 0.00 | — | 0.00 | fail |
| 7 | 0.00 | — | 0.00 | fail |
| 8 | 0.00 | — | 0.00 | fail |

Seed4: final r300 far .94 / min .268 / mid .67; far-13 .446; far k_eff .64; final loss likely
low; selected far coverage strong. Stability 200-300 far range .8125 (late jump at r290), so the
success is late/narrow. Strict panel far success = **1/8 (12.5%)** vs legacy old exact 7/19
(36.8%), Fisher p = 0.36 (not significant; strict path may be lower). Strict determinism itself is
confirmed: same-seed pairs identical, and a successful seed exists under strict.

**Implication.** Strict mode is usable for controlled experiments, but with only seed4 reaching
far, D3a objective comparisons cannot be run once per seed and assume success. Options (to decide
before running):
1. use **seed4 as a disclosed development seed** for paired objective screening (confirm it
   reproduces bitwise once), then validate any objective winner on independent seeds (e.g. 9-12)
   that were not used to choose it;
2. run a larger pre-registered strict seed panel first to estimate strict success rate (costly);
3. keep strict as the reproducibility/measurement layer and run efficacy comparisons with legacy
   non-strict multi-restart + a pre-registered selection rule, reporting success rates.
Do not cherry-pick a seed after seeing the objective results; any use of seed4 must be reported as
a development choice and followed by independent-seed validation.

### 8.23 Pre-registered famous/common seed panel (user request, 2026-12-23)

**No ML random seed is validated as universally better.** Common conventions are 0 (library
default), 42 (Hitchhiker's Guide), 123/1337 (convention), 2024 (year), and 3407 from David
Picard, *"Torch.manual_seed(3407) is all you need: On the influence of random seeds in deep
learning architectures for computer vision"* (arXiv:2109.08203). That paper scans up to 10^4
seeds on CIFAR-10 and reports the opposite of a universal magic seed: seed variance is modest on
average but it is easy to find better/worse outliers; the title is provocative. The rank of a
seed is architecture/data/init dependent, and choosing the best seed from a scan is selection
bias unless validated on independent seeds.

In this project the varied seed is `patch.init_seed` (the private Gaussian generator for the
board texture; geometry/torch/numpy/cv2 are fixed by strict mode), not the global model-init seed
of those papers. So there is no reason a famous global seed should be good for our board init.
The test is nevertheless a useful pre-registered seed-diversity check.

**Panel (pre-registered before running):** `patch.init_seed` in
`{0, 42, 123, 1337, 2024, 3407}`, 300 rounds, strict+gridcpu, six GPUs one wave; output
`results/temporal/scale_multiplex/strict_famous_seed_screen/`. It uses the same B1 config as the
strict seed panel 1-8 (1/8 far success, seed4 only). Report all six, success count and far/mid/near;
**do not select a lucky seed post hoc** and do not compare its seed-specific result to legacy
non-strict numbers without disclosure. Launcher:
`experiments/probes/scale_multiplex/launch_strict_famous_seed_screen_6gpu.sh` (branch
`strict-determinism`).

### 8.24 Famous/common seed panel result (2026-12-23): no magic seed; seed2024 succeeds

Pre-registered `patch.init_seed` panel {0,42,123,1337,2024,3407}, strict+gridcpu, 300 rounds:

| seed | selected | far c03 (train/all) | far min (train/all) | mid c03 | verdict |
|---|---|---|---|---|---|
| 0 | r290 | .75 / .69 | .213 / .124 | .60 | **fail** (uniformity floor fails all-frame) |
| 42 | r10 fallback | 0 / 0 | — | 0 | fail |
| 123 | r10 fallback | 0 / 0 | — | 0 | fail |
| 1337 | r10 fallback | 0 / 0 | — | 0 | fail |
| **2024** | **r250** | **1.00 / 1.00** | **.303 / .303** | **.67** | **partial** |
| 3407 | r10 fallback | 0 / 0 | — | 0 | fail |

- **No universally good seed**: 3407 (the famous arXiv:2109.08203 seed), 42, 123, 1337 all fail;
  2024 succeeds strongly (selected far c03 1.0/min .303/mid .67; final far c03 1.0/min .302;
  hard 270-272 far c03 1.0; far-13 1.0; held far 1.0). This is consistent with seed selection
  being task-specific/luck, not a validated magic seed.
- **seed0 nuance**: the frozen selection rule is training-frame-only; r290 is feasible on training
  frames (c03 .75, min .213), but all-frame evaluation gives c03 .69/min .124 (final .81/.114), so
  the pre-registered verdict is fail. Report both; do not call seed0 a success.
- **Strict combined**: panel 1-8 (seed4 only) + famous panel (seed2024 only) = **2/14 far
  successes (~14%)** vs legacy 7/19 (~37%); Fisher p=.24 (small n; direction suggests strict may
  lower far rate). Strict can reach far with two independent success seeds: **seed4 and seed2024**.

**Next (D3a protocol):** use **seed2024 + seed4** as disclosed development seeds for paired
objective screening (control vs deficit vs disttarget vs noeq); both were found in pre-registered
seed panels before seeing objective results. Pre-register independent validation seeds 9-12 and
re-run the control/winner on them; do not present seed4/seed2024-only gains as final. Seed2024 is
the stronger development seed (far c03 1.0/min .303); seed4 is the second replication
(far .94/min .243, late jump). D3b/D2 wait; optimization fragility remains parked.

### 8.25 Strict D3a protocol and 3-GPU launcher (prepared 2026-12-25)

Strict D3a runs on **main** with the strict-capable D3 fork (`src/opt_video_case_d3.py`) and the
archived strict seed-panel results. New runs go to `results/temporal/scale_multiplex/D3a_strict/`;
the old `D3a/` directory is the invalidated pre-strict batch and is not reused.

- **Base / seeds:** B1 all-frame, constant lr 0.1, 300 rounds; disclosed development seeds
  **2024** (primary) and **4** (replication), from the pre-registered panels above.
- **Environment:** `exp.deterministic=true`, `exp.strict_deterministic=true`,
  `DPA_STRICT_GRID_SAMPLE_CPU=1`, `DPA_RENDER_EMPTY_CACHE=0`, plain allocator
  (`PYTORCH_CUDA_ALLOC_CONF` unset), `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `PYTHONHASHSEED=0`,
  single-thread BLAS/torch, `PYTHONPATH=$REPO/src`.
- **Control wave (3 GPUs):** `d3as_const_s2024`, `d3as_const_s4`, and
  `repro/d3as_const_s2024_rep`. The gate compares every checkpoint `_unit.npy` and `effect.csv`
  bitwise against the archived strict runs:
  - `d3as_const_s2024` vs `strict_famous_seed_screen/d3fame_s2024`;
  - `d3as_const_s4` vs `strict_seed_screen/d3stscan_s4`;
  - repeat vs first control.
  If the gate fails, stop before interpreting or launching any objective arm.
- **Arms after gate (6 runs, two 3-GPU waves):** `deficit` (`coverage_weight=1.0`, tau
  0.30/0.50/0.60, lambda 2, cap 3), `disttarget` (c 0.60/0.75/1.00 of w/B), `noeq`
  (`equalize_frames=false`), each on seeds 2024 and 4. Selection is the frozen training-frame
  rule in `d3_analyze.py`; all-frame and held-out numbers are reported separately.
- **Launcher:** `experiments/probes/scale_multiplex/launch_d3a_strict_3gpu.sh` plus
  `d3a_control_gate.py`. `all` runs preflight, the control wave, the bitwise gate, and only if the
  gate passes the two arm waves; completed runs are skipped on resume.

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack && git pull --ff-only
mkdir -p results/temporal/scale_multiplex/D3a_strict/logs
nohup bash experiments/probes/scale_multiplex/launch_d3a_strict_3gpu.sh 0 1 6 all \
  > results/temporal/scale_multiplex/D3a_strict/logs/launch_all.log 2>&1 &
```

Preflight is four 2-round strict runs (one per arm); the exact control comparison can be repeated
without GPUs via `... 0 1 6 verify`. **Status:** protocol and launcher prepared; strict D3a has
not yet run (2026-12-25). D3b and validation seeds 9-12 wait for D3a.

## 9. Notes and risks

- Coverage weights can over-focus a few frames and hurt mean/near; monitor per-frame profile and the
  w_max cap.
- The distance-target curve may be unattainable at mid; a negative result is still useful for the
  revised-target decision and for D2.
- Single seed only; D4 supplies n>=3 seeds after D2. Do not make graded claims from one seed.
- One change at a time: S isolates schedule; C/T add one objective change each; E isolates
  equalisation. Do not combine C and T in the first batch; a combined follow-up (D3b) is allowed only
  if both individually show a gain.
- Cross-model transfer is deliberately out of scope for this batch (user decision 2026-12-13).
