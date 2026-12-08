# Far-Range Experiments: Index and Priorities

**What this directory is for.** [`../far_range_design.md`](../far_range_design.md) narrowed the
project to one goal — for a fixed print size, keep the attack working at long range, coverage
first — and posed two questions (which texture, which optimization). This directory turns the
discussion that followed into candidate experiments, **grouped by importance**, one file per
group. Nothing here has been run. Which experiments are run first is decided separately; this
index states what each group is for, what it costs, and what depends on what.

**Status.** Planning only. Decision rules are written per experiment as *drafts*; each one is to
be fixed (and then not changed) at the moment the experiment is chosen, before it runs, per the
repository's convention.

## Order of work: by the goal, not by cost

The experiments are ordered by which uncertainty blocks the goal most, not by how cheap they are.
Three questions, in sequence: **A** does a board exist that covers the far frames at all; **B** what
does sharing it with the near frames cost; **C** how to shrink that cost and find the board
reliably. [`05_batch2_transfer_matrix.md`](05_batch2_transfer_matrix.md) is the first batch and
answers A and B together (train on far / near / all frames, evaluate on every distance). The
cheap diagnostics of group 2 and the offline analyses are **triggered by its outcome** (the branch
table in 05 §5) instead of being run first. The groups below are the catalogue the branches draw from.

## Handoff (Dec 7): read this first

[`08_project_roadmap.md`](08_project_roadmap.md) is the state-of-the-work note for a new reader: goal and the
user's decisions, working agreements, what was done and where the results are, the evidence ledger
(established / likely / unlikely / unknown), retractions, tools, and the recommended next steps.

## Current plan (Dec 6)

After Batch 2 the work was reframed into two parts (the ceiling the setup allows, and reaching it with a
physically clear texture) and re-ordered in stages. The reasoning is in
[`06_reframing_and_progress.md`](06_reframing_and_progress.md) and the ordered plan with each
experiment's specification in [`07_far_range_plan.md`](07_far_range_plan.md). In short: stage 0 makes
the measurement trustworthy (resolution chain audit, faithful-render re-evaluation, render only the
needed frames); stage 1 finds the mechanism and the carrier (per-pixel disparity, per-frame geometry,
carrier ablation); stage 2 maps the ceiling against the setup by re-tiling at fixed print size; stage 3
optimizes the texture under a clarity constraint; stage 4 closes with mid/near, generalization and
physical readouts. Groups 01–05 below remain the catalogue and the record of Batch 2.

## Groups, in order of importance

| # | File | Why it ranks here | Training needed | Depends on |
|---|---|---|---|---|
| 1 | [`01_evaluation_protocol.md`](01_evaluation_protocol.md) | Every later number is read through it. Today all coverage is measured on the frames the board was trained on, and "far" is not defined | one family of runs (hold-out); the rest is offline | — |
| 2 | [`02_diagnostics.md`](02_diagnostics.md) | Cheap, no training. Decides what the texture should be built to do (what the victim does inside the patch) and whether the far-frame weakness is about scale or about those frames | none | 1 only for the definition of "far" |
| 3 | [`03_texture_design.md`](03_texture_design.md) | Question 1 of the design note: the direction chosen (scale-covariant structure). First asks whether a single far-anchored scale is enough | yes | 1, and the outcome of 2 |
| 4 | [`04_optimization.md`](04_optimization.md) | Question 2: deficit-aware objective with a reachable target, a better route to the working state, better far-frame gradients, optimizer dynamics | yes | 1; some items offline first |

Importance here means *how much of the rest is decided by the answer*, not how interesting the
experiment is. Groups 3 and 4 are both core (they are the two questions); 3 is placed before 4
because the shape of a good texture constrains how it should be sought.

## A correction that changes the weight of some items

The earlier notes cite "mean prediction shift of about one tile width (0.7–1.4)" as a hint about
how the attack works. That number is `shift_over_u = (gt_disp − pred_disp) / u_px`, and since
`gt_disp / u_px = B / w_unit = 1.91` is constant across the whole window,

```
shift_over_u = 1.91 × suppression
```

exactly. It carries **no information beyond suppression** (suppression 0.37–0.73 is what 0.7–1.4
means). It does not show that the victim matches to a neighbouring period. Consequences:

- The question of what the victim does inside the patch (one intermediate value, a shifted
  match, or a mixture of fooled and unfooled pixels) is **open**, and only a per-pixel
  measurement can answer it: `02_diagnostics.md` D1.
- The coverage threshold 0.3 corresponds to a mean shift of `0.3 × 1.91 = 0.57` tile widths at
  every distance — a distance-independent requirement in tile units, which is a useful way to
  think about scale, but it is the threshold restated, not a mechanism.
- The implemented target `model.loss.period_k = k` (target disparity `max(gt − k·u_px, 0)`) is the
  same as a **ratio target** `(1 − k/1.91) · gt` with no periodicity in it. It is a reachable
  intermediate target, and is discussed as that in `04_optimization.md` O1.

## Shared settings (unless an experiment says otherwise)

DeepPruner, scene 18 / frame 296 / id 5, window 3.1–14.5 m (37 frames, clip frames 270–306),
`unit_size=(32,36)`, `equalize_frames=True`, `init_noise=0.02`, `exp.deterministic=true`,
script `opt_video_case_eot.py` with new options defaulting to off. Seeds are `patch.init_seed`
0, 1, 2 for graded questions. A single 300-round run costs about 5.2 GPU-hours (Batch 1);
500 rounds is about 8.7 GPU-hours (late onset makes 300 too short). The reproducibility rule
applies throughout: binary questions need n = 1, graded ones n ≥ 3.

## Settled decisions this directory is built on

Carried over from [`../far_range_design.md`](../far_range_design.md) §1 and §3, so the groups need
not restate them:

- Fixed: the physical print size; the patch is a flat 2D texture. Free: how the texture is obtained.
- The distance window is a **scope to be reported**, not a preset limit: the wider the range over
  which the patch works, the better. See `01_evaluation_protocol.md` E4 (reporting) and its note
  on what this clip can and cannot show.
- Priority among the three criteria: coverage first (above all at long range), then stability,
  then mean.
- Texel pitch is treated at the level of the typical stereo-network design, not tuned against
  one victim; tile size and count are not a research core.
- **Physical survival is a standing premise.** No physical criterion is defined yet; the working
  empirical belief is that clear, low-frequency-dominated textures survive the real camera better.
  Experiments therefore use coarse grids and record proxies for every board (high-frequency share,
  tone share, a gate on the former; definitions in 05 §0). Proxies are not a physical validation.
- No real-camera measurement for now; imaging conditions, if used, follow typical Virtual KITTI 2 and
  Intel RealSense D435i settings, which have to be **sourced, not guessed**, before any blur
  value is fixed.

## Open decisions carried over

1. The definition of "far" for the primary metric: `01` E1, to be fixed in writing before any new run.
2. What the earlier frame-reweighting branch did and found: `04` O1 starts by recovering it.
3. Which victims enter cross-model checks (PSMNet, DeepPruner, AANet have updated configs and
   existing runs; RAFT-Stereo and STTR do not): `02` D4, deferred.

## Not in this directory (deliberately)

- Training with random camera blur: shelved (far-range weakness exists without blur).
- Tile size and tile count as a search: not a research core.
- Cross-victim checks (feature stride versus `u_px` threshold): kept as deferred item D4 in
  group 2; they test generality, not the design.
- Distance-indexed boards: invalid (a printed board has one appearance).
