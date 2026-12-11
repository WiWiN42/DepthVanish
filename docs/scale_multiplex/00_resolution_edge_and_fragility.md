# Resolution Edge and Fragility — what the D0 result means

**Status.** Concept note, 2026-12-11. Derived from the D0 run
(`results/temporal/scale_frontier/20261211-151846`) plus E1/E3; no new measurements. It explains
(a) what "the far attack lives exactly at the camera-resolution edge" means and (b) which factors
can move or break that edge, split into what we control, what we can only measure, and what is
given.

Read with [`01_D0_scale_frontier.md`](01_D0_scale_frontier.md) (numbers) and
[`video_attack_design.md`](video_attack_design.md) §5 (per-scale legality).

---

## 1. The camera pixel is a box average

A pixel is not a point: it integrates the light over a small physical area. At distance `Z`, one
camera pixel covers

```
board px per camera px  =  Z / z_ref          (z_ref = 5.5932 m, f = 725.01 px, p_b = 7.71 mm)
```

so at 3.1 / 7 / 15 m one camera pixel covers **0.55 / 1.25 / 2.68 board px** (equivalently, one
board px spans 1.80 / 0.80 / 0.37 image px — the camera samples the board more coarsely as the
distance grows). A texture cell of `c` board px therefore projects to

```
r(Z) = c * z_ref / Z      image px per cell
```

| cell | physical | 3.1 m | 7 m | 14.5 m | 15 m |
|---|---|---|---|---|---|
| 2 board px | 1.5 cm | 3.6 px | 1.6 px | 0.77 px | 0.75 px |
| **4 board px** | **3.1 cm** | **7.2 px** | **3.2 px** | **1.54 px** | **1.49 px** |
| 5 board px | 3.9 cm | 9.0 px | 4.0 px | 1.93 px | 1.87 px |
| 6 board px | 4.6 cm | 10.8 px | 4.8 px | 2.31 px | 2.24 px |
| 8 board px | 6.2 cm | 14.4 px | 6.4 px | 3.08 px | 2.98 px |

At the far end, a 3 cm cell is about **1.5 camera pixels**. That is the whole story.

## 2. "At the edge" = squeezed between two opposing constraints

The far effect needs a *periodic* structure that the stereo matcher can mis-align. Two
requirements squeeze the cell size from both sides:

1. **The period is fixed by the geometry.** One tile's image width is
   `u_px = w * f / Z`. For the 1.4 m print:
   - N=5: unit 36 board px → **u_px = 13.4 px at 15 m**;
   - N=4: unit 45 board px → **u_px = 16.8 px at 15 m**;
   - N=3: unit 60 board px → **u_px = 22.4 px at 15 m**.
   To create a matching ambiguity, the period must contain several distinguishable internal
   samples. Taking 6–9 samples/period as the working range:
   - N=5: cell ≤ 13.4/6 … 13.4/9 = **2.2 … 1.5 image px**;
   - N=4: cell ≤ 16.8/6 … 16.8/9 = **2.8 … 1.9 image px**.
2. **The camera must resolve the cell.** Below ~1–1.5 image px a cell is averaged into its
   neighbours (and real optics/sensor processing need margin):
   - N=5: cell ≥ ~1.5 image px;
   - N=4: same.

Putting 1 and 2 together (in board px at 15 m):

| design | period @15 m | feature-count ceiling | camera floor | usable cell band |
|---|---|---|---|---|
| N=5 | 13.4 px | cell ≤ ~6 board px (2.2 px) | cell ≥ ~4 board px (1.5 px) | **4–6 board px** |
| N=4 | 16.8 px | cell ≤ ~7.5 board px (2.8 px) | cell ≥ ~4 board px (1.5 px) | **4–7.5 board px** |

The D0 frontier reproduces this: **4 board px is still usable, 5–6 starts to fall, 8–9 is dead.**
"At the edge" is therefore not a single point but this narrow band; outside it, one of the two
constraints fails.

**Design escape hatch.** The band can be widened by making the period longer in the image:
fewer tiles (N=4/N=3) at the same print, or a larger print. A longer period allows more internal
samples at a given camera-pixel size, so the cell can be pushed further above the camera floor.
That is exactly why N=4 is in D1: at the same print it has a 16.8 px period at 15 m (vs 13.4) and
a higher one-period bound (`w/B = 0.655` vs 0.524).

## 3. What "only carrier" means

D0 decomposes every board into a low-frequency part and a residual:

- **detail-only far coverage = 0.000 on all four boards** — sub-pixel residual detail contributes
  nothing at far range; the camera cannot deliver it to the victim, so it cannot be part of the
  attack there;
- the low-frequency part carries the far effect, but not any low-frequency part works: an
  envelope pooled to ~2.7 board px (≈1 camera px) keeps only 50–100% of the full far coverage,
  partly because the pooling grid does not divide the unit and blurs the native block structure;
  the pixel-aligned legal leaf (CAP81's native 8x9 = 4x4 board px) keeps **0.69 vs full 0.75**;
- coarsening beyond ~5–6 board px collapses the effect.

So the far effect is carried by the camera-visible content *whose block structure is still in the
1.5–2.5 px range* — neither 1-px speckle (invisible) nor big smooth regions (too blocky to create
a matching ambiguity). It is "written at the resolution edge" because the period is only 13–17
image px and the matcher needs several internal samples inside it.

## 4. Why it is physically fragile

Fragility = the useful signal lives at a spatial frequency where typical imaging processes
attenuate hardest, and where the sub-pixel phase matters.

| mechanism | what it does to a 1.5-px cell | evidence |
|---|---|---|
| lens PSF / defocus / motion blur | averages neighbouring cells; σ ≈ 0.5 px already costs a large fraction of the contrast | E3 sensitivity: physical_sim far retention ~0.31 (0.02–0.56), strict ~0.09; near retention ~0.88 |
| sampling phase | a 0.3–0.5 px shift changes which part of a cell each pixel integrates; the perceived pattern changes frame to frame | D0 CAP81 far frames range 0.24–0.55; the three farthest frames are 0.01–0.11 while archived point-sampled values were 0.2–0.33 |
| camera ISP: demosaic, denoise, sharpen, JPEG | tuned to suppress near-Nyquist content — exactly the attack signal | not yet measured; P0/P1 |
| print / paper / ink transfer | reduces modulation depth at the cell scale via dot gain and contrast loss | P0 calibration chart |
| lighting / specular | changes local contrast; can wash out fine modulation | P0/P1 |
| victim network stride (≈4 px) | sees the 1.5-px cells only through 4-px feature cells; small blur changes the pooled pattern | fixed architecture; the target's own downsampling |
| distance | the same cell goes from 7.2 px at 3 m to 1.5 px at 15 m | the same board is robust near and fragile far |

The last row is the intuition: **fragility is not a property of the printed board; it is a property
of the board seen at a given distance.** Near the camera, a 3 cm cell is 7 px and survives almost
anything; at 15 m it is 1.5 px and survives almost nothing. The "physical vulnerability" of the
patch is therefore distance-dependent, and the far end is where the patch is at its most fragile.

## 5. Which factors can we control, measure, or neither

### A. Controllable / optimizable (design variables)

| factor | lever | where | expected direction |
|---|---|---|---|
| tile width / repetitions N | period `u_px`, one-period bound `w/B` | D1 | longer period (N=4) widens the usable cell band |
| cell size `c` (leaf grid) | feature image px at each distance | D1/D2 | must stay inside the band; below it invisible, above it too blocky |
| texture content / interval structure | how strongly the victim takes the wrong period; contrast pattern | D1/D2/D3 | optimisation; no hand-set intervals |
| palette K / contrast | modulation depth after print | D1/P0 | binary/high-contrast maximises the surviving modulation |
| attack objective / regularisation | coverage, `period_k`, equalisation, curriculum | D1/D3 | affects the achieved fraction of the bound |
| print size (physical W) | cell physical size at the same cell count | parked | larger print raises feature px, but the user has capped the size; revisit only if P0 fails |
| print material / paper / surface finish | contrast transfer and specularity | P0/P1 | matte, high-contrast material |
| camera settings / streams | focus, exposure, raw/IR pair | P0/P1 | measurement side; may give a clean signal path |
| mounting distance / angle / flatness | feature px and phase | P1 | measurement side; also part of the deployment scenario |
| training-time sub-pixel/blur EOT | phase robustness of the learned pattern | open, not in D1 | could trade a little digital effect for robustness; needs a decision because the premise is "coarse texture", not full imaging simulation |

### B. Measurable but fixed boundary conditions (cannot be changed by training)

| factor | why fixed | how we handle it |
|---|---|---|
| camera focal length / pixel pitch / resolution | the physical camera at hand (D435i); the digital camera is the dataset's | measure `r_min`/`c*` in P0; if too coarse, P2 |
| lens PSF, defocus, motion blur | optics + capture procedure | P0 chart; mount/focus; margin in `c*` |
| camera ISP (denoise/demosaic/sharpening/JPEG/IR projector) | firmware; only indirectly chosen via camera/settings | measure on captured frames; the IR-pair path may bypass some processing |
| printer dot gain / colour profile / paper contrast | print hardware + material | P0 chart; choose material/palette |
| lighting | deployment environment | measure; margin; choose matte surface |
| victim network (stride, receptive field, weights) | fixed model set | evaluate transfer; cannot change the architecture |
| scene geometry / tracking / surface mask | fixed VKITTI scene | fixed for this round |
| distance window 3.1–14.5 m (15 m requirement) | the deployment requirement | fixed scope; the far end sets the fragility |
| physics: diffraction, Nyquist sampling | laws | only mitigated by larger cells/print or a different camera |

### C. Given / uncontrollable (accept or redefine the goal)

- The 15 m far requirement and the available camera (D435i).
- The victim models and the scene.
- Real deployment variability (illumination, motion, viewing angle, print batch): only margin.
- The fact that the attack's carrier is a near-Nyquist signal: this is intrinsic to the geometry
  (period 13–17 px at far) and to the matcher.

**Mitigation note.** "Uncontrollable" does not mean "no lever": the design variables in A can move
the operating point away from the most fragile corner — longer period (N=4), larger cells up to the
feature-count ceiling, higher contrast, larger print (parked), or a better camera in the physical
verification. What none of them can do is make a 1.5-px-scale signal robust to an imaging chain
that removes it.

## 6. What this changes in the plan

- **D1** tunes exactly the factors in table A that are available now: N ∈ {4,5}, legal cell sizes
  (4 board px), palette, objective (`period_k=1` vs `0`, coverage-first). The camera, victim, scene
  and distance window stay fixed.
- **P0** is not a formality: it measures the table-B factors and fixes `c*` and `K`. The digital
  candidate is deployable only if `c* <= 4 board px` (≈3.1 cm at 15 m); if `c* >= 5.1 board px`
  the legal far frontier is ~0.25 and the far target must be lowered (P2).
- **Report the margin**, not just the mean: how far the chosen cell size sits above the camera floor
  and below the feature-count ceiling. A candidate at 4 board px with `c* = 4` has no margin; one
  at 5 board px with `c* = 4` has a margin but loses far coverage (D0 frontier). The trade-off is
  the physical price of the design.
- **Open lever:** if P0/P1 show phase sensitivity (frame-to-frame variability), a small
  sub-pixel/blur EOT during training could buy robustness. It is not in D1; it is a candidate
  follow-up because it changes the "no full imaging simulation" premise and needs its own
  ablation.

## 7. Summary in three sentences

1. The far attack is carried by the camera-visible low-frequency component, and within it only by
   block structure at roughly 1.5–2.5 camera pixels (4–6 board px at 15 m) — smaller is averaged
   away, coarser cannot create the matching ambiguity.
2. That operating point is the camera-resolution edge, so lens blur, sampling phase, ISP
   processing, print contrast and lighting all attack the same component that carries the effect;
   the same patch is robust near and fragile far.
3. We can move the operating point with N (period), cell size, palette/contrast, objective and
   (parked) print size; we can measure camera/print/lighting factors in P0/P1; we cannot make a
   near-Nyquist signal survive an imaging chain that removes it. `c*` from P0 decides how much far
   effect is physically obtainable.
