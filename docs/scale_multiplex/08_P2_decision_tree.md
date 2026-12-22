# P2 — Decision tree and decision log

**Status.** Decision document. Invoked when a gate fails (C1 fail/marginal, P0 no deployable
candidate, P1 retention below the rule) or when a stage reveals a contradiction. No experiments
are defined here; each branch points to the stage that must be re-planned.

**Depends on.** D1 / P0 / P1 outcomes.
**Blocks.** the next iteration of the design (which may re-enter D1 with a changed geometry).

## 1. Branches

### B1 — C1 fail: the legal envelope cannot carry far (D1 far coverage@0.3 < 0.3)

Options, in the order to evaluate them:

1. **Geometry**: re-examine `N` (4/5/6) and the cell size at the fixed print; `N=4` has the higher
   one-period bound but fewer repeats — did D1 actually cover it? Record the best legal point.
2. **Print size** (parked item, needs a user decision): a larger print raises the image size of
   the same physical structure and therefore the camera-resolvable detail. The E2.1 A route
   (print-scale 1.4-1.6) showed the digital gain; a physical re-assessment is required.
3. **Far target**: redefine the coverage-first target for far (e.g. accept the measured legal
   frontier and report the distance/coverage profile instead of a fixed far threshold).
4. **Multi-scale is not an option here** — it cannot repair the far band (guardrail 4).

### B2 — C1 marginal (far coverage@0.3 in [0.3, 0.5))

Proceed to D3 first, then D2 (order updated 2026-12-13), with the far target explicitly lowered in
the stage documents; P0/P1 evaluate the lower target. Record the revised numbers in the README status table.

### B3 — P0 no deployable candidate (`c*` beyond every frontier point)

1. Check whether the fidelity criterion is too strict for the actual goal (re-freeze the rule with
   the user if it was provisional).
2. Larger print (as B1 option 2).
3. Higher-resolution capture (different camera) if the physical claim needs it.
4. Fall back to the coarsest frontier point and report the coverage price.

### B4 — P1 retention low while the structure is legal

1. Inspect illumination / contrast / material / mounting (imaging issue, not attack structure).
2. Adjust palette K / paper / surface finish; re-capture.
3. If still low, treat as a physical-fidelity failure and go to B3.

### B5 — seed instability (D4 bimodal seeds)

Repeat with more seeds; if bimodal persists, record the candidate as unstable and either
- choose a lower-variance configuration (often coarser cells / simpler representation), or
- treat the instability as a finding and report it; do not start P0 on an unstable candidate.

### B6 — cross-model transfer collapse (D3)

Report the transfer drop; decide between (a) accepting DeepPruner-primary scope for this round,
(b) per-victim training (new scope), (c) reporting transferability as a limitation. No silent
re-scoping.

## 2. Decision log (append only)

| date | branch | condition / numbers | decision | evidence / doc updated |
|---|---|---|---|---|
| 2026-12-22 | Randomness test-retest confirmed | Wave A 0/4, Wave B 2/4 (same 0 2 7 4 mapping); oldenv seed1 and plain seed2 flipped fail -> far .88 with same old code/seed/env/GPU; 2-round probe: identical initial board but round-1 loss 1065.77 vs 1050.03, 73/74 rows differ; old exact 7/19 far success (~37%) | Accept far success as run-level stochastic; stop reproduction; D3a onward uses n>=3-4 repeats/seeds + frozen selection; old code canonical | `04_D3_trajectory_objective.md` §8.20, README |
| 2026-12-22 | User closes reproducibility investigation | Old exact worktree 2/4 far success; old exact 5/11 vs current D3 fork 0/16; current fork and empty_cache suspect but not pursued | **Stop reproducibility debugging; use original old code as canonical baseline.** Resume D3a/D3b from clean old-code fork; use n>=3/restarts + frozen selection; D2 after D3 | `04_D3_trajectory_objective.md` §8.19, README |
| 2026-12-22 | Exact old worktree succeeds | `B1_exact_56db8fd` 2/4 far success (oldenv seed1 far .81/min .202; plain seed2 far .88/min .245); old exact 5/11 vs D3 fork 0/16 (Fisher p=.0057) | Old code sufficient; current repo/fork likely lowers success probability. Test `DPA_RENDER_EMPTY_CACHE=0` paired D1-vs-D3 A/B to isolate empty_cache vs D3 fork; then fix; D3b/D2 wait | `04_D3_trajectory_objective.md` §8.19, README |
| 2026-12-21 | Exact Dec-13 worktree reproduction (user request) | User still suspected code difference; previous old-code tests used archived entry script with current src. Create clean worktree at `56db8fd`, run old repo's own script/config/utils/model, oldenv seeds1/2 + plain seeds1/2 | If old code succeeds -> investigate current fork difference; if old code fails 0/4 in both env -> stop code-diff hunting, proceed recipe stabilisation / multi-restart | `04_D3_trajectory_objective.md` §8.18, README |
| 2026-12-21 | Plain-env paired A/B result | D1 exact 0/2, D3 fork 0/2; all far 0; 3 runs crashed at r290 `No space left on device`, D3 seed1 completed r300; env association now plain 4/12 vs allocator 1/20 (p=.053, borderline) | No code difference; env not sufficient; **free disk**, then recipe stabilisation / pre-registered multi-restart; D3a/D3b/D2 wait | `04_D3_trajectory_objective.md` §8.17, README |
| 2026-12-20 | Plain A/B OOM with 28-29GiB free | nvidia-smi showed 28-29GiB free but still OOM; first error had 682MiB allocated vs 16.8GiB reserved -> caching-allocator fragmentation with expandable_segments off | Add per-frame `torch.cuda.empty_cache()` at start/after each view in shared render_patch_stereo (memory-only; D1 hash unchanged); keep 22GiB guard; rerun; streaming render fallback | `04_D3_trajectory_objective.md` §8.16, README |
| 2026-12-20 | Plain-env A/B OOM (busy GPU 0) | GPU0 44.67GiB total, 832KiB free; other jobs 12.30+14.44GiB; our process 17.92GiB (682MiB alloc, 16.8GiB reserved) -> 2MiB alloc failed; removing expandable_segments exposed fragmentation on a GPU with only ~18GiB free | Do NOT re-enable expandable_segments; launcher now requires >=22GiB free, runs preflight on freest GPU, auto-resumes (skips complete, moves incomplete); re-run same 0 4 6 7 command on free GPUs | `04_D3_trajectory_objective.md` §8.15, README |
| 2026-12-20 | Env A/B result (allocator export) | Plain env old-code 1/2 far success (far .88/min .208, mid .67); launcher env 0/2; history plain 4/8 far successes vs allocator-export 1/20 (Fisher p=.015); dpa interpreter confirmed for both; initial losses similar -> success probability shift | Remove `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` from launchers (done, unset), keep CUBLAS; run plain-env D1-vs-D3 A/B, then D3a plain env; fallback recipe stabilisation | `04_D3_trajectory_objective.md` §8.14, README |
| 2026-12-20 | Whole-repo audit + env A/B | Old-code and AB-D1 are the same archived script hash (475b9df5), same config/masks; training source since B1 changed only config/D3 fork; old-code 2/2 (Dec15) vs AB-D1 0/2 (Dec16); difference between commands: launcher exports PYTORCH_CUDA_ALLOC_CONF + CUBLAS_WORKSPACE_CONFIG, old manual command did not; old interpreter unlogged | Run **environment A/B** on the same old script (plain vs launcher env, 4 GPUs); if plain wins -> remove/retest launcher env; otherwise same-code run nondeterminism -> recipe stabilisation | `04_D3_trajectory_objective.md` §8.13, README |
| 2026-12-16 | B5 A/B result: logic difference ruled out | Same-wave A/B: exact B1 script 0/2, D3 fork 0/2; old-code 2/2 (Dec15) not reproducible; same-seed first-round losses differ 0.7-2% with identical masks; far success ~4/17 runs | No script bug; proceed to **recipe stabilisation** (lower lr/longer training/far-first/multi-restart) and report success rate; D3a/D3b/D2 wait | `04_D3_trajectory_objective.md` §8.12, README |
| 2026-12-16 | B5 A/B required | Old B1 script reproduced far 2/2 (far .81/.88, far min .257/.212) while current D3s was 0/4; static audit found no active logic diff; masks identical, first-round losses within 0.1%, trajectories diverge by r100-150; old runs used different interpreter invocation/day/parallelism and shared fork had been edited | Restore D1 script to exact B1 version (done), isolate D3 options in `opt_video_case_d3.py` (done), run paired same-wave old-vs-D3 A/B with identical env; if D1 wins -> bisect D3 additions; if same -> recipe stabilisation | `04_D3_trajectory_objective.md` §8.10-8.11, README |
| 2026-12-14 | B5 seed screen result (recipe stabilisation needed) | D3s 0/4 feasible; same-seed seed1_a/b both fail but differ; B1 reference far .88/mid .60 remains one lucky draw; D3s initial losses 1066-1096 vs B1 1058, final losses 969-1072 vs B1 458 | Move to B5 recipe stabilisation before D3a/D3b/D2: test lr 0.05/500, lr 0.1/500, far-only+all-frame, and multi-restart selection; freeze a recipe reaching >=3/4 seed success | `04_D3_trajectory_objective.md` §8.9, README |
| 2026-12-14 | B5 seed screen implemented (not a gate branch) | D3a control failed; same-config B1 repeats differ (first-round loss 1043 vs 1058) | Run **D3s** 4-GPU screen: same seed twice + seed2/3, one wave; read success distribution; if same-seed runs diverge or <3/4 succeed, stabilise recipe before D3a/D3b | `04_D3_trajectory_objective.md` §8.8, README |
| 2026-12-14 | B5 seed instability (invoked) | D3a `d3a_const` did not reproduce B1: far/mid 0.00 for 300 rounds vs B1 far .88/mid .60; identical deployment masks, first-round loss 1043.4 vs 1057.6; same config/seed/GPU class -> run-to-run nondeterminism | Invoke B5: run n>=3 seed + same-seed repeat screen of B1 constant-lr; report success distribution; stabilise recipe (lr/training length/restart with frozen selection) before redoing D3a; D3b waits | `04_D3_trajectory_objective.md` §8.7, README |
| 2026-12-13 | D3a approved (not a gate branch) | D3 first batch invalidated by cosine-from-round-1; B1 constant-lr reference far 0.88/mid 0.60 | Run **D3a** (constant-lr control + deficit + distance-target + no-eq); require `d3a_const` to reproduce B1 before interpreting objectives; then **D3b** delayed decay on the winner | `04_D3_trajectory_objective.md` §8.4, README |
| 2026-12-13 | D3 schedule confound (not a gate branch) | D3 first batch (cosine from round 1): S far c03 0.00 (loss flat ~1000), C 0.50, T/E 0.00; B1 constant-lr reference far 0.88/mid 0.60, loss drops after r50-100 | Record batch as **invalid for objective comparison**; negative result for cosine-from-round-1. B1 stays best. Propose **D3a** (constant-lr control + C/T/E) and **D3b** (delayed decay after onset); D2 follows the D3 amendment | `04_D3_trajectory_objective.md` §8, README |
| 2026-12-13 | stage order (not a gate branch) | D1b all-frame N4 k1: far c03 0.88 / far mean 0.413 / mid c03 0.60 (r210: far 0.81, mid 0.73); B2 far-only collapsed in phase 1 at r174 | Run **D3 before D2**; D2 remains planned afterwards (user wants the far-optimised pattern refined for mid/near); D3 = 4 arms: schedule, coverage weights, distance target, equalisation-off; checkpoint rule on training frames only | `04_D3_trajectory_objective.md`, `03_D2_multiscale_decoupling.md`, README |
| 2026-12-12 | C1 partial pass (not B1/B2) | D1 A3 N=4 k=1: far cov@0.3 0.75 (final) / 0.81 (r280), far cov@0.5 0.00, far mean 0.366 (1.3-1.9x, uniform), mid 0.40, near 1.00 | Record C1 as **partial pass**; revise far target to coverage@0.3 + uniformity floor, retire the flat 2x clause (report-only); target multiplier becomes distance-dependent (larger closer); proceed to D1b then D2/D3 | `02_D1_legal_envelope.md` §6/§8.3, README |

## 3. Notes

- Each branch must update the affected stage document, the README status table, and, if a constant
  changes (`r_min`, `K`, far target), the design document's confirmed-decisions section.
- Do not reword pre-registered rules to fit the data; branch decisions are recorded here instead.
