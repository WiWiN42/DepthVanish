# D0 — Digital envelope / frontier pre-analysis

**Status.** **Completed** (two reproducible runs, 2026-12-11; canonical result
`results/temporal/scale_frontier/20261211-151846`). H1-envelope is **not** supported as
pre-registered; the frontier and D1 candidates are usable with the revisions recorded in §7.
The pre-registered worst-frame gate needs a user decision (see §7.6).

**Depends on.** Nothing (render-only; no training, no physical work).
**Blocks.** D1 (its cell candidates and the H1-envelope evidence are D1's inputs).

## 1. Question

Three questions, all answerable without training:

1. **Envelope.** Is the far-frame effect of existing boards carried by the part of the patch the
   camera can actually resolve at 14-15 m (one camera pixel covers ~2.7 board px there), or does it
   depend on sub-pixel detail?
2. **Frontier.** How do far / mid / near coverage depend on the legal cell size? This produces the
   curve that the physical P0 calibration will later map onto.
3. **Detail.** Is the fine component needed for the near / mid bands? This decides whether D2
   (multiscale) is worth running at all.

## 2. Inputs and fixed settings

- victim: DeepPruner (`src/config/temporal/deeppruner.py`; scene18 / frame296 / id5).
- default subjects (overridable with `--subjects`):
  - `EQDP=results/temporal/distance/deeppruner_vkitti2_scene18_clone_frame296_id5_EQUALIZED:200`
  - `CAP81=results/temporal/bandwidth/deeppruner_CAP8x9_seed1:300`
  - `FAR1=results/temporal/transfer/deeppruner_FAR_seed1:70`
  - `FULL1=results/temporal/bandwidth/deeppruner_FULL_seed1:300`
- frames 270-306 (37 deployed frames); bands are frame windows: far 270-285, mid 286-300,
  near 301-306.
- faithful forward: `area_samples=4` (area integration); the probe refuses point sampling.

## 3. Conditions and metrics

| condition | construction | purpose |
|---|---|---|
| `full` | trained unit (32x36) x 4x5 tiles | reference |
| `envelope` | unit pooled to cells ~2.68 board px (one camera pixel at 15 m) | does the envelope carry far? |
| `detail` | unit - envelope, mid-grey + residual, clipped to [0,1] | does detail contribute at far / near? |
| `cell<c>` | unit pooled to c = 2/3/4/5/6/8/10 board px | post-hoc coarsening frontier |

Legality: `r15 = min(cell_h, cell_w) * z_ref / 15` image px; a condition is legal for `r_min` if
`r15 >= r_min`. Reported `r_min` values: 1, 1.5, 2.

Metrics: per-frame `s_i = 1 - mean(pred)/mean(gt)` on the deploy mask; per band
`supp_mean`, `cover@0.3`, `cover@0.5`, `k_eff`; sanity anchor against the run's archived
`effect.csv` far mean.

## 4. Run

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack && git pull
export CUBLAS_WORKSPACE_CONFIG=:4096:8
nohup env CUDA_VISIBLE_DEVICES=<free> python experiments/probes/scale_multiplex/scale_frontier.py \
  --cfg src/config/temporal/deeppruner.py --set exp.gpu=0 \
  > scale_frontier_$(date +%m%d_%H%M).log 2>&1 &
tail -f scale_frontier_*.log
```

Options: `--subjects ...`, `--cells "2,3,4,5,6,8,10"`, `--env-cell 2.68`, `--name <stamp>`,
`--sanity-tol 0.06`, `--skip-plot` (if matplotlib is missing on the box).

**Visualisation.** Add `--viz` to save the per-condition boards, rendered stereo pairs and
pred-vs-GT depth panels for inspection (`--viz-frames` defaults to 270,278,285,292,300,306;
`--viz-scale`/`--viz-pad` control the crop). The visual tree is written under
`results/temporal/scale_frontier/<stamp>/viz/` and is explained in its own `README.md`.

Expected cost: 1-2 h (4 subjects x 10 conditions x 37 frames; one deployment preparation).

## 5. Pre-registered decision rules

Frozen in `experiments/probes/scale_multiplex/scale_frontier.SETUP.md` before the run; do not edit after seeing
results.

- **C0 sanity** (per subject): `|area4 far mean - archived point-sampled far mean| <= 0.06` and
  Pearson `>= 0.90`; otherwise investigate the render configuration before interpreting anything.
  A small negative diff is expected (area integration vs point sampling).
- **H1-envelope:** supported iff at least 3/4 subjects satisfy
  `envelope_far_cover@0.3 >= 0.80 x full_far_cover@0.3` **and**
  `detail_far_cover@0.3 <= 0.10`.
- **Frontier:** report far/mid/near coverage vs minimum cell size. The post-hoc coarsening is a
  **lower-bound reference** (coarsening a trained fine solution is not retraining in the coarse
  class); D1 answers the retrained reachability.
- **D1 candidates:** for each `r_min` in {1, 1.5, 2}, rank legal conditions by their across-subject
  mean far coverage@0.3; take the top 3 cell candidates. These become D1's cell grid together with
  `N` in {4, 5}.
- **C1 high-risk flag:** if for some `r_min` every legal condition has across-subject mean far
  coverage@0.3 < 0.3, flag it; discuss before D1 (options: larger print, different `N`, or a
  revised far target — not multi-scale).
- Supplementary (not a gate): compare `detail`/`envelope`/`full` coverage at near and mid to judge
  whether D2 is warranted.

## 6. Outputs

`results/temporal/scale_frontier/<stamp>/`:

- `per_frame.csv` — subject x condition x frame: suppression, u_px, Z_m, k_eff, ...
- `summary.csv` — subject x condition x band: mean/median/std/min, coverage@0.3/0.5, k_mean
- `frontier.csv` — envelope/cell conditions: min cell, r15, far/mid/near coverage
- `frontier.png` — coverage vs minimum cell, with the `r_min` legality lines
- `check.txt` — sanity, H1-envelope, frontier table, D1 candidates, C1 flags
- `manifest.json` — git rev, argv, subjects/rounds/unit sha, z_ref, frames, area_samples
- `viz/` (with `--viz`) — `boards/` (每条件纹理板，红网格 = leaf cell 边界，另有每 subject 的画廊),
  `frames/<subject>/<condition>/f<frame>_{left,right,mask,panel}.png`（panel = 左图裁剪 |
  预测视差 | GT 平面拟合视差 | deploy mask，同一颜色标尺），`conditions.csv`（每条件的 cell 尺寸与
  r15），`README.md`（布局说明）

## 7. Results (filled 2026-12-11)

**Executed by:** user (GPU box, `CUDA_VISIBLE_DEVICES` pinned)
**Date(s):** 2026-12-11 (two runs, stamps 15:13:47 and 15:18:46)
**git rev:** `c6e6520` (probe commit, before the manifest fix `12508a2`)
**Result directory:** `results/temporal/scale_frontier/20261211-151846` (canonical);
`...20261211-151347` is the earlier identical run.

### 7.1 Run facts

| item | value |
|---|---|
| GPU | not recorded (probe does not log the device; `exp.gpu` was pinned to 0 via `CUDA_VISIBLE_DEVICES`) |
| runtime | not logged; the two stamps are ~5 min apart, so each full pass is a few minutes |
| `area_samples` | 4 |
| `z_ref` | 5.5932 m |
| envelope | leaf 12x13 -> cells 2.67 x 2.77 board px |
| subjects | EQDP r200, CAP81 r300, FAR1 r70, FULL1 r300 |
| reproducibility | two runs: max abs difference of any `supp_mean` = **1.3e-05**; `check.txt` identical except the stamp. Treat the measurement as deterministic. |
| manifest | **missing in both runs** (the probe crashed at the last line, `write_manifest`, on a duplicate `argv`; fixed in `12508a2`). All analysis files are complete; `check.txt` carries the provenance needed below. **The two runs above were produced before `--viz` existed**: to inspect the visualisations, rerun the probe with `--viz` (same command, add `--viz`); the scoring is deterministic, so the numbers will match. |

### 7.2 Sanity (C0) — deviation from the pre-registered rule, explained

| subject | archived round | ours (area4) far mean | archived far mean | diff | Pearson | pre-reg PASS |
|---|---|---|---|---|---|---|
| EQDP | 200 | 0.2671 | 0.3573 | -0.0902 | 0.799 | no |
| CAP81 | 300 | 0.3655 | 0.3746 | -0.0091 | 0.983 | yes |
| FAR1 | 70 | 0.2606 | 0.2726 | -0.0119 | 0.978 | yes |
| FULL1 | 300 | 0.3163 | 0.3718 | -0.0555 | 0.830 | no |

**Investigated.** The two failures are the expected consequence of the faithful forward, not a
tooling error:

- the leaf-capped boards (CAP81 4x4-board-px cells, FAR1) reproduce the archived point-sampled
  numbers to 1-2%;
- the full-resolution boards lose far effect under area integration: EQDP -25%, FULL1 -15%. Their
  archived far effect is partly aliasing-driven; the same drop is what `docs/faithful_forward.md`
  and E3 predicted. Two independent runs agree to 1e-5, so this is the forward model, not noise.
- The per-frame picture is sharper still: archived (point) far frames 270-272 reached up to 0.33
  for EQDP and 0.28 for FULL1; under area4 they fall to 0.03-0.11 for every board. The farthest
  frames' digital attack is mostly aliasing.

**Pre-registered rule deviation.** C0 as frozen said "fail -> investigate before interpreting".
Investigated: the two failures are explained and expected; the data are interpreted below with the
caveat that archived point-sampled numbers overstate far effect for full-resolution boards. For
future D0 runs the sanity anchor should be restricted to leaf-capped boards, or the tolerance made
structure-dependent.

### 7.3 H1-envelope — not supported as pre-registered, qualitatively informative

| subject | envelope far cover@0.3 | full far cover@0.3 | ratio | detail far cover@0.3 | pre-reg pass |
|---|---|---|---|---|---|
| EQDP | 0.312 | 0.562 | 0.556 | 0.000 | no |
| CAP81 | 0.562 | 0.750 | 0.750 | 0.000 | no |
| FAR1 | 0.500 | 0.500 | 1.000 | 0.000 | yes |
| FULL1 | 0.438 | 0.625 | 0.700 | 0.000 | no |

**Aggregate:** supported = **NO** (1/4 boards; the rule needed 3/4).

What the numbers do say:

- **detail-only far coverage is exactly 0.000 on all four boards** — the far effect lives entirely
  in the low-frequency component, not in fine residual detail;
- envelope-only keeps 50-100% of the full far effect; the shortfall is real but partly a
  *construction* artefact: the 12x13 envelope grid does not divide the 32x36 unit, so the adaptive
  pooling blurs the native block structure. The pixel-aligned legal leaf grid tells the cleaner
  story: the `cell4` condition for CAP81 is its native 8x9 leaf (4x4 board px) and keeps far
  coverage 0.69 vs full 0.75 (the 1-frame difference is a threshold-boundary float, see §7.6).
- Operative conclusion: **far effect is carried by the texture at the legal leaf scale (4 board px
  ~ 1.5 image px at 15 m), not by coarser content.** This is the physical-resolution-limit
  statement that D0 was built to check; the strict "80% envelope" wording was the wrong test for it.

### 7.4 Frontier (far band; `mean / cover@0.3 / cover@0.5`; area4)

| min cell (board px) | r15 | EQDP | CAP81 | FAR1 | FULL1 |
|---|---|---|---|---|---|
| 2.00 | 0.75 | +0.23/0.50/0.00 | +0.36/0.75/0.31 | +0.26/0.50/0.00 | +0.29/0.62/0.00 |
| 2.67 (envelope) | 0.99 | +0.19/0.31/0.00 | +0.31/0.56/0.06 | +0.23/0.50/0.00 | +0.23/0.44/0.00 |
| 2.91 | 1.08 | +0.19/0.38/0.00 | +0.30/0.56/0.12 | +0.24/0.50/0.00 | +0.23/0.50/0.00 |
| **4.00** | **1.49** | +0.18/0.38/0.00 | +0.36/0.69/0.31 | +0.26/0.50/0.00 | +0.22/0.50/0.00 |
| 5.14 | 1.92 | +0.10/0.06/0.00 | +0.16/0.31/0.00 | +0.18/0.31/0.00 | +0.15/0.31/0.00 |
| 6.00 | 2.24 | +0.04/0.06/0.00 | +0.23/0.44/0.00 | +0.21/0.38/0.00 | +0.09/0.00/0.00 |
| 8.00 | 2.98 | +0.05/0.00/0.00 | +0.09/0.12/0.00 | +0.14/0.19/0.00 | +0.02/0.00/0.00 |
| 9.00 | 3.36 | +0.03/0.00/0.00 | +0.08/0.12/0.00 | +0.11/0.12/0.00 | -0.01/0.00/0.00 |

Full-board references (area4 far): EQDP 0.267/0.56, CAP81 0.366/0.75, FAR1 0.261/0.50,
FULL1 0.316/0.62.

Reading:

- below the legal boundary the frontier is flat-ish (post-hoc pooling from 2 to 4 board px);
- the collapse starts at 5.1 board px (r15 = 1.92): far coverage drops to ~0.3 for the best board
  and to ~0.1 or less for the fine boards;
- at 6 board px only CAP81 (whose native leaf is coarse and crisp) and FAR1 keep ~0.4 coverage;
  at 8-9 board px far is effectively dead;
- **CAP81 is the existence proof at the legal boundary**: trained natively with 4x4-board-px leaf
  cells, it keeps far coverage 0.69 and far mean 0.37 under area4.

Mid / near (from `summary.csv`):

- near is content-free: envelope, detail and full all reach near coverage 0.83-1.00 (mean
  0.5-0.67); near is not a constraint;
- mid depends on the board: for the leaf-trained CAP81/FAR1 the envelope alone reaches mid
  coverage 0.87/0.67 (full: 0.87/0.60); for the full-resolution EQDP/FULL1 the envelope covers only
  0.27/0.47 vs full 1.00/0.93, i.e. mid needs the fine detail. A coarse-trained legal board
  (CAP81-like) may therefore not need D2 for mid; this is what D1 will show.

### 7.5 D1 candidates and C1 flags (pre-registered outputs)

| `r_min` | legal cells (across-subject mean far cover@0.3) | C1 high risk? |
|---|---|---|
| 1.0 | cell4 = 0.516 (n=4), cell3(2.91) = 0.484, cell5(5.14) = 0.250 | no |
| 1.5 | cell5(5.14) = 0.250, cell6(6.00) = 0.219, cell8(8.00) = 0.078 | **YES** |
| 2.0 | cell6(6.00) = 0.219, cell8(8.00) = 0.078, cell9(9.00) = 0.062 | **YES** |

Note that `cell4` has r15 = 1.49, i.e. it is legal only for `r_min <= 1.49`; in board-px terms the
candidate requires the P0 calibration to find `c* <= 4.0 board px` (= 3.1 cm at the reference
geometry). The D1-relevant boundary is therefore: **`c* <= 4 board px` -> far frontier reachable;
`c* >= 5.1 board px` -> legal far coverage ~0.25 and C1 is high risk.**

### 7.6 Decision, gate revision request, anomalies

**Decision (D0 -> D1).** H1 as written is not supported, but the operative conclusion is stronger:
far effect is low-frequency and lives at the legal leaf scale. D1 proceeds, with the candidate
grids restated in `02_D1_legal_envelope.md`:
N=5 leaf (8,9) (4x4 board px; the CAP81 grid) and N=4 leaf (8,9) (4x5 board px; min cell 4),
each with `period_k=1` vs `period_k=0`, coverage-first, 200-round far-only screen then 300-round
curriculum. The CAP81 area4 numbers (far cover 0.75, far mean 0.366, cover@0.5 0.31) are the
legal-boundary baseline D1 must match or beat, not a new result.

**Gate revision request (needs user approval).** The pre-registered C1 gate includes
`worst-frame >= 0.2` over the far band. Under the faithful forward the three farthest frames
270-272 are at 0.01-0.11 for every board (their archived 0.2-0.33 was aliasing). With CAP81 as the
best legal board, the far-band worst frame is 0.01, so the gate as written is unreachable for
geometric reasons. Proposal: define `worst-frame` over frames 273-285 (13 frames; CAP81 worst =
0.24 there), or drop worst-frame from the C1 gate and report it. Coverage clauses unchanged.

**Anomalies.** (i) `cell4` vs `full` for CAP81 differ by one far frame at the 0.3 threshold
(0.69 vs 0.75) although the two boards are the same leaf grid; per-frame values are within
0.01-0.04, so this is threshold granularity, not content. (ii) Two runs, no manifest (see §7.1).
(iii) The probe's `--sanity-tol` rule needs the structure-dependent refinement noted in §7.2.

## 8. Notes and risks

- The probe output is a lower bound on the retrained coarse-class performance; D1 is the decisive
  test.
- Do not read single-frame/single-seed differences (sampling rule).
- If matplotlib is unavailable on the box, `--skip-plot` is fine; the CSV/`check.txt` carry the
  numbers.
- Post-run: the sanity anchor overstates far effect for full-resolution boards (aliasing); prefer
  leaf-capped boards as anchors, or compare area4 against an area1 reference in the same run.
- Post-run: the "envelope" construction should use divisor leaf grids (e.g. 8x9) rather than
  non-divisor adaptive pooling when it is used as a physical-resolution statement.
- Post-run: the far band's three farthest frames (270-272) are effectively unattackable under the
  faithful forward; report far coverage with and without them, and see the gate revision in §7.6.
- The interpretation of the "resolution edge" and the factor taxonomy (controllable / measurable /
  given) is written up in [`00_resolution_edge_and_fragility.md`](00_resolution_edge_and_fragility.md).
