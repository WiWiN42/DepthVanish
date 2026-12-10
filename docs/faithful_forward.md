# A Physically Faithful Forward Model, and the Geometry Law Behind It

**Status.** Design record for the E1-E3 plan (Dec 10 2026). The code it describes is in
`src/utils/deploy.py` (three new default-off arguments), `src/utils/physics.py`, and the probes
under `experiments/probes/`. Nothing here has been run yet; the acceptance tests are
`forward_selfcheck.SETUP.md` and the readings are `k_audit`, `board_roster`, `geometry_probe`,
`physical_eval` SETUP files.

## 1. Why this note exists

Every number in the suppression era was measured on a point-sampled renderer. Three independent
diagnostics say the far-end effect leans on content a real camera cannot see:

- `mechanism_probe` recorded M1: the effective detail is 15.7 mm while the resolvable scale at the
  far end is 42.7 mm (`experiments/probes/mechanism_probe.SETUP.md`, `bandwidth_cap_design.md`);
- a screen-space PSF of sigma = 1 frame px takes the far band from 0.176 to -0.018
  (`robustness_probe` batch 0/1);
- the carrier ablation shows a Gaussian low-pass of sigma = 2 board px (about 0.8 frame px at
  14.5 m) drops far suppression from 0.37 to 0.12 while a 7x7 median filter does not.

The last two also say what matters for a printable board: the *width* of the structures, not the
contrast. The current training parameterisation (leaf 8x9 on a 32x36 unit, 4x5 tiling) gives
4 board px = 1.54 frame px at 14.5 m -- below the 2 frame px floor. That is why the user's own
reading of the checkpoints is that the optimised board stops looking like a printable texture:
the optimizer is paid in digital effect and spends clarity.

At the same time the archived data give a usable design relation. For a periodic tile,
`u_px = f*w/Z` (period in frame px) and `d = f*B/Z` (disparity), so `u_px/d = w/B` at **every**
distance. If the victim locks onto the k-th neighbouring period its predicted disparity moves by
`k*u_px`, hence

```
suppression  s = k * u_px / d = k * w / B          (w = tile physical width, B = stereo baseline)
```

`w/B` is pure geometry; `k` is whether the victim is pushed, and is not analytic. The archived
`shift_over_u` column *is* `k`, so E1 can read it offline. Consequences for design (the reason the
E1-E3 plan changes geometry before texture):

- **resolvability bound** `Z_max = f*w/u_min`: the current w = 0.279 m gives 14.5 m with
  `u_min = 14 px`, exactly where the clip's far frames die;
- **ceiling** at first order is `w/B`: current 0.52, N=3 at the same print would be 0.87;
- **sign condition** `w <= B`: for w > B the neighbouring period sits at a negative disparity, so
  the "depth overestimate" direction has no valid match (this is why N=2 is expected to fail, and
  what `geometry_probe` tests);
- print size is free (only printable/deployable), the target is 15 m with "depth overestimated at
  least 2x" (suppression >= 0.5) as the working objective -- both decided Dec 10.

The analytic part is the *consequence* of a mistaken match; the texture still has to make the
mistake happen under a real camera. That is why the plan is "geometry first, then texture under a
faithful forward", not "analytic design instead of optimization".

## 2. The renderer additions (all default off, historical render bit-identical)

| argument | default | what it does | why |
|---|---|---|---|
| `prepare_deployment(..., patch_scale)` | 1.0 | scales the board's physical size about the fitted plane's centroid | E2 manipulation A/C: change the physical period w without touching the texture in board pixels |
| `render_patch_torch(..., area_samples)` | 1 | midpoint k x k supersampling of each destination pixel's footprint (area integration); partial border coverage becomes fractional alpha | the pixel integral a sensor performs, instead of one bilinear point sample; kills the aliasing crutch |
| `render_patch_stereo(..., frames)` | None | render only the listed frame indices; other slots stay None | E3 item 0c: far-only rounds need 12 of 339 frames, the rest is ~40 s/round of pure cost |

**Bug found by S2 (2026-12-10).** The first implementation of the area path summed k*k
samples and then divided by the coverage *fraction* instead of the number of valid samples,
so the rendered patch was k*k times too bright and clipped to white. `forward_selfcheck` S2a
(a constant board must render to itself) caught it: 0.3 came back as 1.0, and S2b passed only
vacuously. Fixed before any conclusion was drawn; every area-based number produced before the
fix (geometry_probe `--area-samples 4`, physical_eval `area`/`physical_sim`/`physical_strict`,
board_roster's physical part) is invalid and must be re-run.

`src/utils/physics.py` holds the print/illumination definitions used by the probes and, later, by
the E4 training fork: tone quantization (`quant_levels`, with an optional straight-through
gradient), illumination (`gain_range`, `offset_range`), mounting pose (`rotation_matrix`,
`rotate_corners_about_centroid`), and exposure smear (`motion_blur_patch`). Pose jitter and motion
blur are defined but **not** wired into the probes: `physical_eval` answers "what does the current
board survive", the E4 fork answers "what can training fix", and mixing them would make the E3
baseline uninterpretable.

Config keys for the same quantities are added to `src/config/temporal/deeppruner.py` (defaults
off) because `--set` can only coerce keys that already exist (CLAUDE.md, "Configuration").

## 3. Scope decisions (Dec 10 2026)

1. **E1-E3 run before any new training.** The full Phase-0 audit (baseline regression, the frozen
   A/B/T sampling audit, multi-scene) stays deferred; a fresh reference run in the current
   environment is the anchor for any later comparison instead of the Aug-era numbers.
2. **E2's claim scope.** The digital law and the sign condition are tested on the trained boards
   (they are the only strong-effect instrument available; a physically clear board with far effect
   does not exist yet). The physical half measures *retention trends* against structure width and
   w; the absolute physical law is left to E4, which will train under this forward model.
3. **Target range 14.5 m for now.** The clip ends at 14.5 m; 15 m is extrapolated with
   `Z_max = f*w/u_min` and reported as an inference. A second, farther clip is a later item.
4. **E4's constraint follows from the clarity measurement**: leaf grid sized so that one cell is
   >= 2 frame px at `Z_max` (>= 5.2 board px at 14.5 m), i.e. N=3 with leaf <= 8x9, or N=5 with
   leaf <= 6x7; the probe roster measures which of those keeps enough effect.

## 4. Probe map (all forward-only, no training, no src/ edits)

| probe | question | SETUP |
|---|---|---|
| `k_audit.py` | does `s = k*w/B` hold, what is k per band, N | `k_audit.SETUP.md` |
| `board_roster.py` | which checkpoints/leaf grids keep far effect **and** printable structure | `board_roster.SETUP.md` |
| `geometry_probe.py` | does suppression scale with w/B, does it flip sign at w>B, footprint or period | `geometry_probe.SETUP.md` |
| `physical_eval.py` | clean/area/PSF/quant readout of a board list | `physical_eval.SETUP.md` |
| `forward_selfcheck.py` | are the three new renderer paths correct and default-identical | `forward_selfcheck.SETUP.md` |

`experiments/lib.py` is the shared, probe-only library (board construction, deployment cache,
per-frame render loop copied from `structural_probe.py`, scoring, clarity metrics). It was
extracted when four probes started sharing that code, per `experiments/README.md`.

## 5. What would falsify the plan

- `forward_selfcheck` S1/S2 fails: the forward model is wrong, stop and fix before any reading.
- `k_audit` C1 fails (identity broken) or k has no band structure: the geometry law is not a
  useful design basis; E2 still runs but its scope narrows and D1 (per-pixel inside-patch
  distribution) comes before E4.
- `geometry_probe` P2 fails (N=2 still produces positive suppression): the shifted-match model is
  incomplete, so the "w/B" design rule cannot be trusted and E4 waits for the mechanism diagnostic.
- `board_roster` R2 fails (no candidate is both effective and struct >= 2 px): a physically clear
  far-effective board does not exist in the current training family; E4 must create it under the
  faithful forward, and E2's physical half stays descriptive.

## 6. Relation to the existing notes

- `bandwidth_cap_design.md` said area-integrated rendering was not implemented; it now is, as the
  default-off `deploy.area_samples` (its "post-hoc thresholding destroys the attack" conclusion is
  unchanged: this note is about the *renderer*, not the parameterisation).
- `far_range_design.md` H1/H2/H3 are refined here: H1 (usable structure band) becomes the
  resolvability bound `Z_max = f*w/u_min`; H2 (footprint) is measured by `geometry_probe`
  manipulation C; H3 (what the per-pixel prediction does) is still unmeasured and is the D1
  fallback if E2's sign test fails.
- `far_range_experiments/08_project_roadmap.md` recommended 0b (faithful re-evaluation) first;
  this note implements the tool and E1-E3 measure it before the texture work.
