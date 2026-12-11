# P0 — Print-capture calibration (first physical step)

**Status.** Planned. Starts only after D4 freezes a stable digital candidate and its print-ready
artefact.

**Depends on.** D4 (candidate + cell variants + frontier coordinates).
**Blocks.** P1 (the deployable point and the physical-fidelity constants come from here).

## 1. Question

What is the smallest printed cell that survives the real print-and-capture chain faithfully enough
for the attack? Concretely: measure the **fidelity of the captured low-pass image** against the
designed envelope, and derive

- `r_min` — minimum feature size in camera pixels at the farthest distance,
- `K` — usable number of printable tones,
- `c*` — smallest cell size (board px and mm) that survives.

Then map `c*` onto the D1 frontier and pick the deployable point. The physical mechanisms that make
this calibration decisive (near-Nyquist modulation, lens/ISP/print/lighting sensitivities) are
summarised in [`00_resolution_edge_and_fragility.md`](00_resolution_edge_and_fragility.md).

## 2. Method

- **Test chart.** Cells of sizes 3/4/5/6/8 board px x tones 2/3 (binary and ternary grayscale
  patches, plus gray ramps), printed with reference markers so the captured cell size is known.
  One chart per tone setting; print at the same physical scale as the final board.
- **Capture.** Intel RealSense D435i at 3/5/7/10/12/15 m, multiple angles, with the depth and IR
  streams recorded. Keep lighting notes and the camera settings.
- **Analysis.** For each chart cell, compare the captured image (low-passed to the camera pixel
  scale) with the designed pattern: contrast (Michelson/standard deviation), correlation with the
  intended envelope, and the fraction of cells whose contrast exceeds the noise floor. `r_min` is
  the smallest cell whose captured contrast clears the chosen threshold with margin; `c*` the
  smallest cell that also reproduces the intended pattern.
- **Mapping to the frontier.** Use D1's `frontier.csv`/`check.txt`: candidates are the legal
  conditions with `min cell >= c*`. Pick the highest far-coverage candidate; if the digital winner
  is below `c*`, fall back to the coarser frontier point and record the coverage price.

## 3. Pre-registered rule (frozen before the capture)

- Fidelity PASS for a cell size if the captured contrast is >= 0.5 of the designed contrast **and**
  the correlation with the designed envelope is >= 0.8; `c*` is the smallest PASS cell with a one-
  step safety margin (next larger cell).
- If no candidate at `c >= c*` reaches far coverage@0.3 >= 0.3 on the D1 frontier -> go to P2
  (larger print / redefined far target / higher-resolution camera), do not force the digital winner.
- `r_min` and `c*` are recorded as measured constants and replace the provisional values in the
  design documents.

## 4. Outputs

- `docs/scale_multiplex/env/<date>_<host>.txt` fingerprint;
- `docs/scale_multiplex/P0_calibration.md` (or a results subsection here): chart spec, camera
  settings, per-distance/per-cell fidelity table, `r_min`, `K`, `c*`, chosen deployable candidate;
- raw captures + analysis CSVs under `results/temporal/scale_multiplex/P0/<stamp>/`.

## 5. Results (fill after the session)

**Executed by:** TODO
**Date(s):** TODO
**Camera / firmware / SDK:** TODO
**Printer / paper / ink:** TODO
**Chart version / hash:** TODO

### 5.1 Fidelity per cell size and distance

| cell (board px / mm) | tones | 3 m contrast | 5 m | 7 m | 10 m | 12 m | 15 m | corr@15 m | PASS |
|---|---|---|---|---|---|---|---|---|---|
| TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

### 5.2 Derived constants

| constant | value | notes |
|---|---|---|
| `r_min` | TODO | |
| `K` | TODO | |
| `c*` (board px / mm) | TODO | |
| deployable frontier point | TODO | min cell, r15, expected far coverage |

### 5.3 Decision

TODO (deployable candidate for P1; if no candidate, the P2 branch and evidence).

## 6. Notes

- Digital-first: P0 is the first physical step; no digital result is re-interpreted as physical.
- The commercial D435i depth engine is a separate victim from the five digital models; P0 only
  calibrates the imaging channel.
