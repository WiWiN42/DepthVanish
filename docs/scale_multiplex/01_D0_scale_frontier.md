# D0 — Digital envelope / frontier pre-analysis

**Status.** Probe implemented (`experiments/probes/scale_frontier.py`, pre-registered rules in
`experiments/probes/scale_frontier.SETUP.md`); **not yet run**.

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
nohup env CUDA_VISIBLE_DEVICES=<free> python experiments/probes/scale_frontier.py \
  --cfg src/config/temporal/deeppruner.py --set exp.gpu=0 \
  > scale_frontier_$(date +%m%d_%H%M).log 2>&1 &
tail -f scale_frontier_*.log
```

Options: `--subjects ...`, `--cells "2,3,4,5,6,8,10"`, `--env-cell 2.68`, `--name <stamp>`,
`--sanity-tol 0.06`, `--skip-plot` (if matplotlib is missing on the box).

Expected cost: 1-2 h (4 subjects x 10 conditions x 37 frames; one deployment preparation).

## 5. Pre-registered decision rules

Frozen in `experiments/probes/scale_frontier.SETUP.md` before the run; do not edit after seeing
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

## 7. Results (fill after the run)

**Executed by:** TODO
**Date(s):** TODO
**git rev:** TODO
**Result directory:** `results/temporal/scale_frontier/TODO`

### 7.1 Environment / run facts

| item | value |
|---|---|
| GPU | TODO |
| runtime | TODO |
| `area_samples` | 4 |
| `z_ref` | TODO |
| envelope leaf / cells | TODO |
| subjects | TODO |

### 7.2 Sanity (C0)

| subject | archived round | ours (area4) far mean | archived far mean | diff | Pearson | PASS |
|---|---|---|---|---|---|---|
| TODO | TODO | TODO | TODO | TODO | TODO | TODO |

### 7.3 H1-envelope

| subject | envelope far cover@0.3 | full far cover@0.3 | ratio | detail far cover@0.3 | pass |
|---|---|---|---|---|---|
| TODO | TODO | TODO | TODO | TODO | TODO |

**Aggregate:** supported = TODO (n/TODO boards, need >= 3/4).

### 7.4 Frontier (far; board px cells)

| subject | conditions (cell -> far cover@0.3 / far mean) |
|---|---|
| TODO | TODO |

Near/mid: TODO (from `summary.csv`; note whether detail matters).

### 7.5 D1 candidates and C1 flags

| `r_min` | legal cells (ranked by across-subject far cover@0.3) | C1 high-risk? |
|---|---|---|
| 1.0 | TODO | TODO |
| 1.5 | TODO | TODO |
| 2.0 | TODO | TODO |

**Decision:** TODO (H1 supported? D1 `N` x cell grid to use; any deviation from plan and why).

### 7.6 Anomalies / contradictions

TODO

## 8. Notes and risks

- The probe output is a lower bound on the retrained coarse-class performance; D1 is the decisive
  test.
- Do not read single-frame/single-seed differences (sampling rule).
- If matplotlib is unavailable on the box, `--skip-plot` is fine; the CSV/`check.txt` carry the
  numbers.
