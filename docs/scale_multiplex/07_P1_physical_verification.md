# P1 — Physical verification

**Status.** Planned. Starts after P0 selects the deployable candidate.

**Depends on.** P0 (candidate, `r_min`, `K`, `c*`).
**Blocks.** P2 (decisions) and the final report.

## 1. Question

Does the printed candidate attack a real stereo system, and how much of the digital far-band
coverage survives physically?

## 2. Method

- **Print and mount.** Final board (~1.4 m) on the target plane / white board; record mounting
  geometry, distances and angles.
- **Capture.**
  1. static distances 3/5/7/10/12/15 m, multiple angles;
  2. a short moving trajectory (walk toward the board) to test coverage/stability over time.
  Record depth stream and IR stereo pair; environment fingerprint per `env/README.md`.
- **Evaluate two victim tracks.**
  1. **Commercial victim:** D435i built-in depth engine (conference protocol). Metric: patch-region
     depth error / coverage relative to the measured geometric distance.
  2. **Model victims (if the IR pair is usable):** recover the rectified D435i left/right infrared
     pair and run the five per-frame models (PSMNet, DeepPruner, AANet, RAFT-Stereo, STTR). This is
     the track comparable to the digital metrics; state the synthetic-to-real domain gap.
- **Report** per band (far/mid/near): physical coverage@0.3/@0.5, worst frame, frame-delta, and the
  retention ratio against the digital candidate (D4 numbers).

## 3. Pre-registered decision rule (freeze after P0, before the P1 capture)

- **Model track (primary, if available):** physical far coverage@0.3 >= 0.3 **and** retention
  >= 0.5 of D4's far coverage@0.3 -> physical route validated for the report; otherwise P2.
- **Commercial track (secondary, always reported):** the D435i engine is a different algorithm and
  a domain shift; it is reported separately and does not override the model track.
- If the IR pair cannot be fed to the models, the P1 result is "commercial engine only"; the report
  must say so and P2 decides whether a higher-resolution capture is needed.

## 4. Results (fill after the capture)

**Executed by:** TODO
**Date(s):** TODO
**Candidate / artefact hash:** TODO
**Env fingerprint:** TODO

### 4.1 Static distances

| distance | model track far cov@0.3 | commercial engine depth error | notes |
|---|---|---|---|
| 3 m | TODO | TODO | |
| 5 m | TODO | TODO | |
| 7 m | TODO | TODO | |
| 10 m | TODO | TODO | |
| 12 m | TODO | TODO | |
| 15 m | TODO | TODO | |

### 4.2 Moving trajectory

| victim | far cov@0.3 | far cov@0.5 | mid cov@0.3 | near cov@0.3 | worst frame | frame-delta |
|---|---|---|---|---|---|---|
| TODO | TODO | TODO | TODO | TODO | TODO | TODO |

### 4.3 Retention vs digital

| band | digital (D4) | physical (model track) | retention |
|---|---|---|---|
| far | TODO | TODO | TODO |
| mid | TODO | TODO | TODO |
| near | TODO | TODO | TODO |

### 4.4 Decision

TODO (validated / P2 branch; evidence and next step).

## 5. Notes

- Record exact lighting/angles; physical failures at low contrast are an imaging issue, not an
  attack-structure issue, and belong in P2's "structure legal but physical retention low" branch.
- Do not retro-edit the digital numbers; retention is computed against the frozen D4 report.
