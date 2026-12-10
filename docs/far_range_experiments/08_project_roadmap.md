# Handoff: status, evidence ledger and next steps (Dec 7 2026)

**Purpose.** This note lets a new agent (or the author after a break) continue the far-range work without
the conversation history. It states the goal and the user's decisions, what was done and where the results
are, what is established / likely / unlikely / unknown, what was retracted, which tools exist, and what to do
next. It is a summary: the pre-registered probe documents (`experiments/probes/*.SETUP.md`) and the notes
in this directory hold the detail. Everything measured is **one scene (Virtual KITTI 2 scene 18, frame 296,
id 5), one victim (DeepPruner), point-sampling renderer, no printed patch**.

**Read first, in this order:** `CLAUDE.md` (repo guide; git-ignored, exists in the working copy),
this note, `06_reframing_and_progress.md`, `07_far_range_plan.md`, then the SETUP result sections of
`interval_probe`, `interval_scan`, `carrier_ablations`.

---

## 1. Goal and fixed decisions

**Project.** Physically realizable adversarial patches against stereo depth estimation: extend NeurIPS 2025
DepthVanish (patch on a static stereo pair) to stereo *video*. A small texture unit is optimized, tiled into
a board (4×5 tiles of a 32×36 unit on a 128×181 board, 7.7 mm per board pixel), rendered with correct
projective geometry along a Virtual KITTI 2 clip (37 deployed frames 270–306, 3.1–14.5 m), and scored by
suppression = 1 − mean(predicted disparity)/mean(true disparity) inside the patch. DepthVanish is the special
case of this general method at a single moment.

**Current goal (narrowed Dec 4).** For a *fixed physical print size*, make the attack work at the **far end**
of the window (tile width in the image `u_px` ≈ 14–16, ≈ 12–14.5 m), with a texture that survives the physical
world. Coverage first (every frame ≥ 0.3), then stability, then mean. The distance window is a *scope to be
reported* (wider is better), not a preset. Middle and near are secondary and are believed to follow.

**Decisions taken by the user** (do not reopen without a reason):
- The patch must be a flat 2D texture; how it is obtained is free. Non-planar patches only after the planar
  route is shown to fail.
- Physical survival is a standing premise. No physical criterion exists yet; the working belief is that clear,
  low-frequency textures survive better. No real-camera measurement for now; imaging conditions, if used,
  follow typical Virtual KITTI 2 and Intel RealSense D435i settings (to be *sourced*, not guessed).
- Training with random blur is **not** a core tool (the far end is weak without blur); it may be run as one
  small side check. The single-frame DepthVanish baseline comes only after a method is roughly settled.
- Tile size/count is not a research core in the sense of "making the board bigger"; for a *given* print size
  how to divide it into tiles is a legitimate design question, to be tied to analytic relations.
- Texel pitch is treated at the level of typical stereo-network design, not tuned against one victim.
- A distance-indexed board is invalid (a printed board has one appearance).
- Experiments must be ordered by what blocks the goal, not by cost, and should test hypotheses; the user
  objects to what looks like a parameter scan or to ever-finer local analysis that does not move the goal.

## 2. Working agreements with the user (follow these)

- Explain any unfamiliar term at first use; avoid coined words ("arm", "texel"); use plain words
  (experiment group, batch, evaluation script, board pixel).
- Repo conventions: fork scripts rather than add flags to the mainline; new options default to historical
  behaviour; commit before code changes; pre-register decision rules and only fill the Results section after
  a run; docs in English, probe SETUP files in Chinese. Relay GPU commands as text (the Mac has no data or
  GPU); the user runs them and downloads results.
- **Commit and push only when asked** (the remote is the public repo WiWiN42/DepthVanish).
- Sampling rule (`docs/reproducibility_calibration.md`): binary questions n = 1, graded questions n ≥ 3.
  Single-frame values flip between runs on an unchanged board (a frame's mean predicted disparity moved 4 px
  between two identical-board renders); far coverage moves by up to 0.19 between checkpoints of one run.
  Do not read differences of one or two frames.
- Report retractions plainly. Check any derived rule against existing data before proposing it.
- Discuss design with the user before writing code or docs for a new direction; keep the answer goal-centred.
- Several answers were stopped by a safety classifier during long planning turns. When that happened the
  work continued with a shorter, text-only planning answer; do not try to reproduce withheld content.

## 3. What was done (chronology, with where to look)

| step | what | where |
|---|---|---|
| Batch 0 | existing boards re-scored under blur σ and sub-pixel shift (`robustness_probe`) | `results/temporal/robustness_probe/batch0_reference`, `experiments/probes/robustness_probe.SETUP.md` |
| Batch 1 | texel-pitch cap (`FULL`, `CAP16x18`, `CAP8x9`), 3 seeds, 300 rounds; scored under blur | `results/temporal/bandwidth`, `robustness_probe/batch1`, `docs/bandwidth_cap_experiments.md` |
| reframing | goal narrowed to far end; two questions (which texture, which optimization) | `docs/far_range_design.md`, `06_reframing_and_progress.md` |
| Batch 2 | train on far / near / all frames with hold-out frames, evaluate everywhere | `results/temporal/transfer`, `05_batch2_transfer_matrix.md` (Results) |
| pre-launch checks | defaults reproduce the earlier script to 0.16 % | `results/temporal/transfer_check` |
| interval probe, step 1 | 24 hand-built single-level interval boards (period 9–60, thin/wide gaps, vertical/grid) over 129 frames | `results/temporal/interval_probe/step1_single`, `interval_probe.SETUP.md` |
| step 2 | 16 nested boards (large intervals with finer intervals inside; raw / mean-preserving) | `interval_probe/step2_nested` |
| step 1b | 16 boards whose elements carry a repeated texture | `interval_probe/step1b_textured` |
| interval scan | fixed far/mid/near frames, period × number of repeats × flat/textured | `results/temporal/interval_scan/scan1`, `interval_scan.SETUP.md` |
| carrier ablation | four trained boards taken apart (zones, profiles, tones, repeats, footprint) | `results/temporal/carrier_ablations/ablate1`, `carrier_ablations.SETUP.md` |

Batch 2 numbers (round 300, coverage = frames with suppression ≥ 0.3; far = frames 270–285, 16 frames;
mid = 286–300, 15; near = 301–306, 6; hold-out frames 277–280 and 291–294 in every run):

| trained on | far | mid | near | onset round |
|---|---|---|---|---|
| `FAR` (12 frames), 3 seeds | 0.69 / 0.75 / 0.75 | 0.60 / 0.80 / 0.53 | 1.00 / 1.00 / 0.83 | 110 / 70 / 80 |
| `ALL` (29 frames), 1 seed | 0.62 | 0.87 | 1.00 | 200 |
| `NEAR` (6 frames), 1 seed | 0.00 | 0.00 | 0.83 | — |
| Batch 1 working boards (anchors) | 0.69–0.75 | 0.87–1.00 | 1.00 | 80–240 |

## 4. Evidence ledger

### A. Established (direct data, consistent, or an identity)
1. `shift_over_u = 1.91 × suppression` exactly (`gt_disp/u_px = B/w_unit` is constant), so "the prediction
   shifts by about one tile" carries no information beyond suppression.
2. The farthest frames (270–272, `u_px` 14–15) stay at 0.17–0.28 even when only far frames are trained (3 seeds)
   and at 0.19–0.33 for the 1152-parameter board of Batch 1; frame 278 and frames 298–299 dip in every board and
   do not follow `u_px` (frame-specific).
3. Near effect (disparity ≳ 85 px, Z ≲ 4.6 m) needs no particular content: every flat naive board works there and
   only there (last passing frame at Z 3.3–4.8 m for all 24 single and 16 nested boards regardless of period;
   the period-36 textured boards are the only exception, see item 4). It rises
   monotonically with the structured area (board width ≤ 60 px: 0.12–0.14; 90: 0.27; 120: 0.35; whole board:
   0.56), independent of period, number of repeats and element texture.
4. No hand-built interval structure produces mid or far effect: single (24 boards) and nested (16) far coverage
   0, mid ≤ 0.07, max suppression beyond 5.5 m ≤ 0.19; textured elements (16 boards) only a few frames of the
   period-36 boards at 5.6–7.7 m (0.33–0.41); fixed-frame scan: all 100 far/mid cells in −0.03…0.04.
5. A trained board's far and mid effect depends on the whole pattern (4 of 4 boards): flattening any third of
   the columns or the lower rows drops far from 0.37 to 0.03–0.08; keeping only row profile, column profile,
   their sum or the residual gives ≈ 0; inversion gives 0.02; breaking the regular repeat (random tile shifts)
   or randomizing tile content (same spectrum) gives ≈ 0–0.10; contrast × 0.5 keeps 0.92; quantizing to 2–3
   tones keeps about half.
6. Transfer is one-directional: far-trained boards work on mid and near, near-trained boards do nothing beyond
   near. Far-only training reached the working state in 3 of 3 seeds at rounds 70–110 (all-frames training:
   round 200; Batch 1: 4 of 9 runs, rounds 80–240).
7. Under blur σ = 1 the far end collapses at `u_px` < 16 whatever the cell size (cells 0.4–1.6 px at the far
   end behave alike); retention by `u_px` bin is in `06_reframing_and_progress.md` §3.
8. Measurement noise: see §2. The optimized boards, rendered into the frames, are mostly near-black with thin
   (1–3 px at the far end) light lines: not physically clear.

### B. Likely (several indications, not directly tested)
1. Part of the far-end effect depends on point-sampling aliasing and would not survive a real pixel: blur of
   σ = 2 board px (< 1 image px at the far end) takes far from 0.37 to 0.12, σ = 0.5 px costs about half,
   σ = 1 px removes it, while a 7×7 median filter does not. **Not yet re-scored under a faithful render.**
2. The farthest frames are limited by the setup (tile width / footprint at that distance), not by the optimizer
   (see A2); one scene and one victim.
3. The effect needs repeated identical tiles plus specific content (A5), consistent with the paper's periodic
   matching ambiguity; the per-pixel prediction distribution has not been measured, so "shifted match" is not
   established.
4. Contrast can be reduced without losing digital effect (helps printing). Four boards, digital only.
5. Effect grows with the number of tiles kept (≤ 6 tiles ≤ 0.07, 12 tiles 0.26, 20 tiles 0.37), but this is
   cropping (a smaller physical patch), not more tiles on the same area.

### C. Unlikely or weakened
1. "The optimizer finds DepthVanish's interval structure and naive intervals reproduce it": no (A4).
2. Naive nested intervals cover far, mid and near: no board does; mean-preserving or not makes no difference;
   nesting lowers near effect by 0.11 on average.
3. Flat elements being the missing ingredient: textured elements add almost nothing.
4. Per-frame reweighting (deficit-aware) lifting the farthest frames above 0.3: unlikely given far-only
   training; it may still help allocation elsewhere.
5. The texel cap alone, or the cell-width "clarity" rule (c ≥ 2.7σ), fixing the far end: refuted by Batch 1 and
   by the table in `06` §3.
6. "Too few tiles" as the cause: 3–20 repeats of naive structure all fail; not tested with the trained pattern
   at constant area.

### D. Unknown
1. Whether any far-end effect exists under a physically faithful render, let alone on a printed patch.
2. The mechanism (per-pixel shifted match, averaging, partly fooled area).
3. How tile counts and aspect move the far-end ceiling at a fixed print size (the old `resolution/` sweep is
   confounded by `B/w_unit` and texel pitch, n = 1 each).
4. Whether a physically clear (coarse, few-tone) texture can be far-effective; no valid clarity definition yet.
5. Other victims (feature strides of 4/4/3 for PSMNet/DeepPruner/AANet are stated but not verified in code),
   other scenes, other cameras (a 50 mm baseline gives `B/w_unit` ≈ 0.18 against 1.91).
6. Whether training-time blur/phase jitter helps (not run; the user considers it not core).
7. The baseline regression (reference cell 0.37–0.47 in Aug–Sep, 0.02–0.22 in Oct–Nov); Batch 2's far-only runs
   all transitioned, an indirect hint only. `docs/baseline_regression/` is unexecuted.
8. Richer nesting or structure/texture-separated parameterizations; the single-frame DepthVanish baseline.

## 5. Retractions and corrections made along the way

- "Mean shift ≈ one tile" is an identity (A1); `period_k` is a ratio target `(1 − k/1.91)·gt`, nothing about periods.
- The proxy gate (high-frequency share ≤ 0.15) is not a test of clarity; boards passing it look unclear.
- The cell-width clarity rule failed its first check against data; the 3 px minimum structure width has no basis.
- The Batch 2 cost model was wrong: ≈ 40 s fixed per round (all clip frames are rendered every round) +
  ≈ 0.4 s per trained frame; runs took 4.2–4.7 h, the batch about 22 GPU-hours.
- Transition instability is a measurement cost, not a goal; the near frames are effective from initialization,
  so a "transition" criterion is meaningless for the `NEAR` group.
- The naive interval family was first built with flat elements and a guessed design; the user has not yet
  described what DepthVanish's own naive intervals looked like.
- The csv bin labels in `interval_probe` (summary_by_*.csv) were unquoted in the first runs (columns shifted);
  fixed in `52050e3`, the step 1 and 2 files on disk still have the old layout.

## 6. Tools (all under `experiments/probes/`, run on the GPU box from the repo root)

| script | use | notable options |
|---|---|---|
| `robustness_probe.py` | score boards under blur σ and sub-pixel shift (`--board LABEL=ROUND_DIR`) | `--psf-sigmas`, `--draws`; reads `_unit.npy` |
| `structural_probe.py` | coarse structure boards in the video geometry; its helpers (`render_subset`, `frame_metrics`, `board_from_unit`) are reused by the others | |
| `interval_probe.py` + `interval_boards.py` | hand-built boards over the whole trajectory | `--family single|nested|both|textured`, `--periods`, `--kinds`, `--orients`, `--textures`, `--nested-pairs`, `--variants`, `--only`, `--psf-sigmas`, `--with-ref-c` |
| `interval_scan.py` | fixed frame groups, period × repeats × flat/textured, metric over the structured part only | `--frames far:275-277,...`, `--periods`, `--repeats`, `--elements`, `--tex` |
| `carrier_ablations.py` | take a trained board apart; footprint variants | `--board LABEL=ROUND_DIR` (needs `_unit.npy`), `--only`, `--no-footprint`, `--frames` |

Training script `src/opt_video_case_eot.py` (fork of the multiscale script) has, all off by default:
`patch.leaf_size`, `model.loss.period_k`, `deploy.eot_*`, `deploy.train_frames`, `deploy.holdout_frames`,
`deploy.set_cuts`; it writes `effect.csv` (with a numeric `split` column), `metrics.csv`, `proxies.csv`.
`src/utils/proxies.py` computes the (invalid, see §5) printability proxies. `render_patch_*` accept
`psf_sigma`, `shift_px`; `prefilter` is a board-space low-pass; **area-integrated rendering is not implemented**.
(Update 2026-12-10: it is implemented as the default-off `deploy.area_samples`, together with
`deploy.patch_scale` and on-demand `frames`; the E1-E3 plan, the geometry law and the scope
decisions are in `docs/faithful_forward.md`, the probes in `experiments/probes/`.)

GPU box: repo `/data3/luqi/yxing/stereo_PhysicalAttack`, interpreter `/data3/luqi/yxing/conda_env/dpa/bin/python`,
training needs `export CUBLAS_WORKSPACE_CONFIG=:4096:8`; the number of free cards varies (recently one).
Probe costs (estimates): about 1.5–2 minutes per board over 129 frames; training about 4–5 hours per
300-round run.

## 7. Recommended next steps (a judgment, not a result)

The decisive unknown is D1: does the far-end effect survive a physically faithful render. If most of it
disappears the goal must be restated as an achievable scope; if it survives, design can start.

1. **Faithful-render re-evaluation of the far end** (no training, minutes): re-score the four Batch 1 and five
   Batch 2 boards, and `MULTI_L4`, with pixel-area integration or σ ∈ {0.3, 0.5, 1}. `robustness_probe`
   already supports σ; area integration needs a small renderer addition. Pre-register: far coverage retained.
2. **Mechanism (per-pixel disparity inside the patch)**: new probe; decides what the analytic conditions
   of the setup look like and what to protect in a design.
3. **Pattern-rescale check**: scale the trained unit (0.5×…2×) and re-tile at constant print area, scored at
   the fixed far/mid/near groups: a no-training test of how tile size and count change the effect of the same
   pattern. Not yet written.
4. **Render only the frames needed per round** in `opt_video_case_eot.py` (the fixed ≈ 40 s): required before
   any batch of short training runs.
5. Then design candidates under the faithful forward, compared on far coverage with hold-out frames:
   structure/texture-separated parameterization with the tiling as low-dimensional structure parameters, nested
   or scale-covariant structure built on what the ablation showed must stay (identical repeated tiles, polarity,
   sharp cell edges, specific content), objective variants (reachable ratio target, deficit weighting), schedule
   (coarse-to-fine, far-first). The small training-time-blur side check fits here.
6. Contingencies: an honest scope statement (the distance up to which a faithful, clear, fixed-size patch works);
   non-planar patches only if the user decides so; the baseline regression only if a training result cannot be
   attributed (run the n = 1 health check first).

Do not: repeat naive interval scans, tune cell widths, scan tile counts blindly, or add further local ablations
before step 1 above has an answer.

## 8. Pending decisions for the user

- Whether step 1 (faithful re-evaluation) is the next action, and whether area integration should be added to
  the renderer for it.
- How DepthVanish's own naive interval looked (form, widths), so a faithful naive family can be built.
- Whether to run the small training-time-blur check, and with what pre-registered threshold (draft: far
  coverage under σ = 1 up by ≥ 0.2 with clean evaluation down by ≤ 0.1).
- The D435i-style second geometry (needs focal length, baseline, resolution sourced).

## 9. Repository state and gotchas

- Pushed up to `6bd4f6b` (the user's commit "carrier ablation", which also added the environment fingerprint
  file and an earlier empty placeholder of this note). Uncommitted at the time of writing: this note, the README
  pointer, and the Results sections of `carrier_ablations.SETUP.md`.
- `CLAUDE.md` is git-ignored; its "NOT yet run" remark on `opt_video_case_eot.py` is stale (it has run).
- Result directories are for the Mac copy: `results/temporal/{bandwidth,transfer,transfer_check,
  robustness_probe,interval_probe,interval_scan,carrier_ablations}`.
- Session transcripts with the full discussion are under
  `/Users/yxing/.claude/projects/-Users-yxing-Project-stereo-PhysicalAttack/*.jsonl` (large; search, do not read whole).
- Docs map: `far_range_design.md` (direction), `far_range_experiments/` 01–04 (candidate catalogue), 05 (Batch 2
  plan and results), 06 (reframing, retractions, resolution chain, geometry as design variables), 07 (staged
  plan), this note (state and handoff).
