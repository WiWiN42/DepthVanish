# Bandwidth-Capped Boards: Choosing the Texel Pitch From the Deployment Window

**What this document is for.** Every attempt so far to make a working board *printable* — entropy/TV
pressure, straight-through binarization, spatial low-pass — acted on the board **after** the
optimizer had already found a solution, and every one of them removed the effect together with
the thing it removed. This note argues that the failure is not three separate problems but one:
the optimizer is free to use board content that no real camera can resolve, nothing in the
objective distinguishes that content from content that survives imaging, and the only reliable
fix is to take the freedom away at the parameterization rather than penalize its use. It
derives the rule that fixes the texel pitch from the deployment window, states what the rule does
and does not buy, and lists what would falsify it.
[`patch_scale_design.md`](patch_scale_design.md) §9–12 is the antecedent;
[`multiscale_mixture.md`](multiscale_mixture.md) is a different answer to a neighbouring question
and is contrasted in §8.

**Status.** A design hypothesis. **No training run has tested it.** §2 is a measurement on one
existing board; §3 onward is inference and is labelled as such. The experiments that would
confirm or kill it are specified separately, with their decision rules fixed before they run.

> **Update (Dec 4 2026).** Batch 1 tested it ([`bandwidth_cap_experiments.md`](bandwidth_cap_experiments.md),
> Results). Capping the finest detail kept the digital effect and gave a modest gain in blur
> robustness, but did not reach the preset bar and did not help the farthest frames: the cap rule
> `texel ≥ Z_max / f` is necessary, not sufficient. The far end is weak even without blur. The
> project's question was narrowed accordingly in [`far_range_design.md`](far_range_design.md),
> which is now the reference; this note is kept as the record of the reasoning at the time.

---

## 1. The governing quantity is texel-per-pixel, not tile-per-pixel

A deployed board reaches the victim only through printer, optics, sensor and the network's own
downsampling. The binding limit is the camera: a texel can only be seen if it covers about one
image pixel or more. Define

```
    r  =  t · f / Z          t = physical texel pitch,  f = focal length in px,  Z = distance
```

`r < 1` means the texel is smaller than a pixel and the sensor sees an average or an alias of it.
`patch_scale_design.md` collapsed distance, unit size and resolution into `u_px = f·w_unit/Z`, the
width of one *tile* in pixels. That quantity governs how many periods the matcher sees and is
still the right variable for the window invariant. It does **not** say whether the texture inside
the tile is resolvable, because it never mentions how many texels the tile contains:

```
    r  =  u_px / n_texels_across_unit
```

Every run in `results/temporal/` has the same texel pitch, **≈ 7.7 mm** (`size=(128,181)` is fixed;
`unit_size` only changes how many tiles there are and how big each is). With the 36-texel-wide
unit, `r = u_px / 36`:

| Z (m) | u_px | r |
|---|---|---|
| 3.1 | 65 | 1.8 |
| 5.6 | 36 | **1.0** |
| 9.0 | 22.5 | 0.62 |
| 14.5 | 14.0 | 0.39 |

`r = 1` at 5.6 m is not a coincidence. The geometry code sizes the board so that it is 181 px
wide **at the reference frame only** (`patch_scale_design.md` §1), i.e. one board pixel equals one
frame pixel at `Z_ref = 5.593 m`. The texel resolution was inherited from the reference frame,
not chosen from the deployment window. The window is 3.1–14.5 m; most frames are farther than
`Z_ref`, where the board is oversampled relative to the camera.

DepthVanish has the same construction (the board's pixel size is derived from the user's
physical size and design distance `e`, §5.1 of the paper) and is therefore at `r ≈ 1` at its one
design distance. For a single distance, "texel matched to the deployment distance" holds
automatically. That is why the problem only appears once the window has a spread.

## 2. Where the current board's effect lives

**Measured, on one board** (`MULTI_L4_seed0`, round 200; probe run `20261202-135333`, 129 frames,
bands by `u_px`: close ≥ 46, mid 16–46, far < 16; baseline close/mid/far = 0.668 / 0.446 / 0.176):

| intervention | close | mid | far |
|---|---|---|---|
| sensor PSF σ = 0.5 frame px | 0.99 | 0.90 | 0.52 |
| sensor PSF σ = 1 | 0.94 | 0.59 | < 0 |
| sensor PSF σ = 2 | 0.82 | 0.15 | < 0 |
| board low-pass σ = 2 board px | 0.83 | 0.51 | < 0 |
| board low-pass σ = 8 (board nearly flat grey) | 0.87 | 0 | < 0 |
| 18-px checkerboard, untrained | 0.66 | 0.01 | < 0 |

(values are retention relative to the same run's baseline in that band.) On the 37 deployed frames
only, mean suppression / fraction of frames ≥ 0.3 is 0.456 / 0.86 at σ = 0, then 0.411 / 0.78,
0.291 / 0.46, 0.208 / 0.27, 0.136 / 0.19 at σ = 0.5, 1, 1.5, 2.

Three bands, three different regimes:

- **Close** is content-agnostic. A flat grey board and an untrained checkerboard keep most of it.
  This is why post-hoc binarization "works" exactly where `u_px ≥ 45` (§9–11 of the antecedent).
- **Mid** needs fine content. It is the band the window is supposed to be about, and it is the
  band that loses most of its effect to a sub-pixel PSF.
- **Far** is already weak digitally and dies at half a pixel.

**Inferred, not measured:** the content the mid band depends on is the part a real camera
integrates away, so a portion of the digital effect is a renderer artefact. `render_patch_torch`
point-samples with `grid_sample`, so aliased energy survives that a sensor would not keep. The
author's own observation across runs — high-frequency content grows during optimization — points
the same way.

## 3. Why optimization drifts there

Nothing in the objective separates content that survives imaging from content that exists only
in the digital render:

1. The renderer point-samples, so aliased content is *real* digitally and the victim responds to it.
2. Each of the 37 frames has a fixed sub-pixel sampling phase. A free texel at 1,152 parameters
   can be tuned to each frame's particular alias.
3. The board is underdetermined: 37 near-orthogonal frame demands (mean pairwise cosine 0.008) on
   1,152 parameters admit many equal-quality solutions, and rounding noise picks one
   ([`reproducibility_calibration.md`](reproducibility_calibration.md) §3).
4. The three stated goals — every frame effective, frames stable, mean maximal — are all
   **rewarded by per-frame fitting**. Without a physical constraint they select for it.

So the growth of high-frequency content is what the objective asks for, not a malfunction.

## 4. Why the post-hoc attempts failed the same way

| attempt | what it removed | result |
|---|---|---|
| entropy / TV pressure ([§10](patch_scale_design.md)) | mid-tone and fine structure | every binarized arm dead (0.04–0.07 vs 0.447) |
| straight-through binarization ([§11](patch_scale_design.md)) | mid-tone, forced at the render | 0.12; gain confined to `u_px ≥ 45` |
| spatial low-pass (mechanism probe, mode A) | high frequency | σ = 2 board px loses half the mid band |

Each one deleted content the optimizer had already come to depend on. The effect was carried by
that content, so the effect went with it. The retention pattern (survives near, dies mid) is the
signature of §2, not three independent defects.

## 5. Two ways to enforce physical validity

**A. Simulate the physics in the forward pass (expectation over transformations).** The optimizer
sees blurred, jittered renders and has to find solutions that survive. It depends on the forward
model being right, and the camera PSF has never been measured here — the σ range available is
nominal. A wrong range trains robustness to the wrong thing, and the search space still contains
every fragile solution, which the objective merely makes less attractive.

**B. Restrict the hypothesis space.** Let the board express only what the camera can resolve
across the whole window. Then the fragile solutions are not penalized, they are unreachable. The
guarantee is **structural** — it holds whatever the true PSF is, as long as the cap carries a
margin — and it closes the per-frame fitting route of §3 directly, because there are no
sub-resolvable degrees of freedom left to fit.

They are complementary, not alternatives. B supplies a floor that does not depend on an unmeasured
quantity; A handles perturbation (sub-pixel pose, PSF spread, photometric change) that B does not
touch. The cost of B is capacity, and §7 says what that cost might be.

## 6. The rule

Require the farthest deployed frame to still resolve the texel:

```
    t  ≥  Z_max / f        (r ≥ 1 at Z_max)
```

This is a second constraint beside the window invariant of `patch_scale_design.md` §4, and the two
govern different things:

| | rule | governs |
|---|---|---|
| macro | `Z_max/Z_min = W_max / (N_tiles · u_min)` | whether the tile is large enough to matter |
| micro | `t ≥ Z_max / f` | whether the texture inside the tile is resolvable |

With `f = 725.0`, tile width 0.2793 m, unit 32×36 on a 1.396 m board, a single optimized leaf at
resolution `(h, w)` nearest-upsampled to the unit gives:

| leaf | texel pitch | r ≥ 1 out to | free parameters |
|---|---|---|---|
| (32, 36) — current | 7.7 mm | 5.6 m | 1,152 |
| (16, 18) | 15.5 mm | 11.2 m | 288 |
| (8, 9) | 31.0 mm | 22.5 m | 72 |

Degrees-of-freedom accounting, same geometry: one tile covers about 170 resolvable pixels at
14.5 m and about 450 at 9 m, against 1,152 parameters. Frame equalization made every frame's
**influence** equal; it did not make every frame's **visible degrees of freedom** equal. The cap
brings the parameter count to something every frame can see.

## 7. What the cap does not buy, and what could kill it

- **It addresses one physical gap only** — whether the camera can resolve the texture. It does
  nothing about photometric change, pose and phase variation, video compression, or the two
  cameras disagreeing. Those need the forward-model side (A).
- **No training evidence exists.** The only nearby numbers are post-hoc, on one board, and
  mixed: 2-px block quantization to 3–4 tones keeps ~56–59 % of the mid band, 2 tones keeps ~12 %
  (tone quantization is confounded in); coarse-structure boards in the structural probe are
  effective only in `u_px` 20–26. Whether an effective board exists at the coarser pitch is
  exactly the open question.
- **The cap level depends on the real PSF.** At σ ≤ 0.5 the mid band keeps ~90 %, so (16, 18)
  may be too conservative; at σ ≈ 1 the unresolved content is already gone. Setting it properly
  needs the measured PSF, not the nominal one.
- **If a capped board fails to transition at every level** the conclusion is not that the cap is
  wrong but that this geometry and texel pitch cannot carry the effect without sub-pixel
  content. The next move is then the objective (§9) or the hardware condition (a finer or
  larger deployment), not another parameterization.

## 8. Relation to the multi-scale mixture

The mixture adds capacity — a pyramid of textures and a per-pixel learned blend, several
thousand parameters — and lets each pixel keep its finest level. The cap removes capacity and
forbids the fine level. They are close in code (a single-level pyramid is the capped board) and
opposite in intent. The measured status of the mixture is unresolved: within-arm spread exceeds
between-arm gaps, the one gap beyond the noise band is the frozen-blend control sitting *below*
both, and the strongest board of all is also the one that depends on fine content.

A distance-indexed blend — choosing board content from the frame's depth — is **not** a
valid variant: a printed board has one appearance and cannot know the camera's distance. Any
distance dependence has to come from the optics, which is what the cap relies on.

## 9. The objective is a separate lever

The mean shift of the prediction across 5–11 m in the successful runs is about one tile width
(`(gt_disp − pred_disp)/u_px ≈ 0.72–0.91`), and the constant `B/w_unit ≈ 1.91` makes one tile
shift roughly half the disparity at any distance. That is a reading of per-mask means, not a
pixel-level fact, and it is the motivation for trying a period-locked target (`max(d − k·u_px, 0)`)
alongside the cap. It is a second hypothesis and is tested as a separate factor, so that a result
on the cap cannot be attributed to it or the reverse.

## 10. Corrections to earlier notes

- `patch_scale_design.md` §12 calls the printability problem "one of resolution" and lists the
  `unit_size=(64,90)` sweep as pending. The sweep ran on Sep 1–2. DeepPruner scored 0.122
  (16×18) and 0.105 (64×90) against 0.447 for the same period's baseline, n = 1 each. It does not
  test this note: it changed tile count and tile size at a constant 7.7 mm texel, and it also
  moved `B/w_unit` from 1.91 to 3.81 and 0.76. "Resolution" in §12 should be read as the texel
  pitch `r` of §1 above, which that sweep never varied.
- `mechanism_probe.SETUP.md` §6 gives two decision tables that disagree for the observed result
  (`D_eff/d_min = 0.37` with a 98 % prefilter retention): the first reads M1, the second reads
  "contradiction". The probe printed M1. The PSF curves of §2 here are the more reliable
  evidence and are what this note relies on.
- §9's "mean shift of about one tile width" is `1.91 × suppression` by construction
  (`gt_disp / u_px = B / w_unit` is constant), so it was never evidence that the prediction slides
  by a period. The period-locked target is the same as a ratio target `(1 − k/1.91)·gt`. Noted
  Dec 4; see `far_range_experiments/README.md`.
- All probe numbers above come from a single board, and boards from identical runs are ~95 %
  decorrelated. Treat the *shape* (close robust, mid fragile, far dead) as the finding and the
  individual retention values as one sample.
