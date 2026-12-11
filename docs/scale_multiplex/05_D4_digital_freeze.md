# D4 — Digital candidate freeze

**Status.** Planned. Starts after D3 selects the objective and settings.

**Depends on.** D1/D2 representation + D3 objective.
**Blocks.** P0 (the print-capture calibration needs the print-ready artefact and the frontier
candidates).

## 1. Goal

Freeze the digital candidate that P0/P1 will evaluate physically:

- run the selected configuration with **n >= 3 seeds** (graded conclusion);
- produce the final digital report (per-frame `s_i`, far/mid/near coverage@0.3/0.5, stability,
  achieved/bound, cross-model numbers);
- produce the print-ready artefact (K-tone quantised board PNG at the cell size; physical size and
  material notes; legality audit);
- keep 1-2 cell-size variants so P0 can pick the point that the measured camera fidelity supports.

## 2. Design

| item | value |
|---|---|
| configuration | D1/D2 representation + D3 objective/equalisation |
| seeds | 3 (deterministic seeds with different `patch.init_seed`; same config otherwise) |
| rounds | 300 (or the curriculum schedule used in D3) |
| artefact | board PNG, K=2 (first) or K=3; cells per D1; 128x181 board px |
| legality audit | per band: which cell size is legal at which distance; where the far envelope comes from |

Printing interface (consumed by P0): board PNG with a known physical size (the historical
128x181 board at the reference convention), cell size in board px and mm, palette levels, and the
mapping to the D1 frontier point (min cell, r15).

## 3. Run

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack && git pull
# launcher TBD: experiments/launch_d4_3seeds.sh (written after D3 selects the configuration)
```

Outputs under `results/temporal/scale_multiplex/D4/<name>/`; artefacts and the report under
`results/temporal/scale_multiplex/D4/report/`.

## 4. Gate to P0

- n >= 3 seeds run to completion;
- the seed-mean far coverage@0.3 is within the D3 result's expected range (a collapse in 2/3 seeds
  means the seed lottery is unresolved -> repeat with more seeds or record the risk);
- the print-ready artefact passes the legality audit (every contributing structure is legal at the
  distances it serves) and is reproducible from the archived config;
- the candidate (plus 1-2 cell variants) is listed for P0 with the frontier coordinates.

## 5. Results (fill after the runs)

**Executed by:** TODO
**Date(s):** TODO
**git rev:** TODO

### 5.1 Seeds

| seed | far cov@0.3 | far cov@0.5 | far mean | mid cov@0.3 | near cov@0.3 | worst frame | frame-delta | achieved/bound |
|---|---|---|---|---|---|---|---|---|
| TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

**Seed mean / dispersion:** TODO

### 5.2 Cross-model (seed mean, inference only)

| victim | far cov@0.3 | far cov@0.5 | mid cov@0.3 | near cov@0.3 |
|---|---|---|---|---|
| TODO | TODO | TODO | TODO | TODO |

### 5.3 Print-ready artefact and legality audit

- artefact path: TODO
- board PNG hash: TODO
- physical size / cell sizes / palette: TODO
- legality table (cell px, r15, band it serves): TODO
- frontier coordinates for P0: TODO (min cell, r15, expected far coverage from D1)

### 5.4 Decision

TODO (frozen candidate(s) for P0; residual risks).

## 6. Notes

- The print-ready artefact must be re-generatable from the archived configuration; do not hand-edit
  the PNG.
- If the seeds reveal a bimodal outcome (as in the historical baseline regression), record it
  explicitly and treat the candidate as unstable; P0 should not start on an unstable candidate.
