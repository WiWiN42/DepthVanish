# D3 — Trajectory objective, stability, equalisation ablation, cross-model

**Status.** Planned. Starts after the representation is chosen (D1 pass; D2 if run).

**Depends on.** D1/D2 representation.
**Blocks.** D4.

## 1. Question

Three questions on the selected representation:

1. Which coverage-first objective variant should be used (frame-equalised MSE baseline,
   deficit-aware reweighting, CVaR/worst-case, curriculum)? The far target is the revised one
   (D1 2026-12-12): **far coverage@0.3 + uniformity floor, flat 2x report-only, and a
   distance-dependent depth multiplier that rises as distance falls.** Every objective variant
   must report the distance-resolved depth-ratio profile, not only band means.
2. Does frame equalisation still help under the coverage-first objective (or is it a relabel of the
   same mechanism)?
3. Is the attack DeepPruner-specific? Evaluate the winner on PSMNet / AANet / RAFT-Stereo / STTR
   (no retraining; transfer check).

## 2. Design

Paired runs on the selected representation: (a) frame-equalised MSE (historical baseline); (b)
deficit-aware reweighting (frames below the coverage threshold get larger weight); (c) CVaR/worst-
case over frames; (d) curriculum (far-only -> full trajectory; already used in D1). Two variants
run first on 2 GPUs, chosen by D1's objective experience; the equalisation ablation compares (a)
with equalisation on/off.

Cross-model: inference only on the winner, using the repo's model wrappers; report per-model far/
mid/near coverage@0.3/0.5 and D1/EPE where the repo's protocol supports it.

## 3. Run

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack && git pull
# launcher TBD: experiments/launch_d3_2gpu.sh (written after D1/D2 select the representation)
```

Outputs under `results/temporal/scale_multiplex/D3/<name>/`.

## 4. Pre-registered gate

- **Objective winner:** not worse than the frame-equalised baseline on far coverage@0.3, the
  far uniformity floor (min far frame >= 0.2), and the far/mid distance-resolved multiplier
  profile; better on at least one of {mid coverage@0.3, near coverage@0.3, frame-delta, best-far
  checkpoint stability}. The flat @0.5 number is reported only.
- **Equalisation:** keep it only if it improves at least one primary metric without lowering far
  coverage@0.3; otherwise drop it and record the ablation.
- **Transfer:** report numbers; a large drop on other victims triggers a per-victim decision but
  does not by itself block D4 (the current scope is Digital-victim transfer, not retraining).

## 5. Results (fill after the runs)

**Executed by:** TODO
**Date(s):** TODO
**git rev:** TODO

### 5.1 Objective comparison

| variant | equalise | far cov@0.3 | far cov@0.5 | mid cov@0.3 | near cov@0.3 | worst frame | frame-delta |
|---|---|---|---|---|---|---|---|
| equalised MSE | on | TODO | TODO | TODO | TODO | TODO | TODO |
| equalised MSE | off | TODO | TODO | TODO | TODO | TODO | TODO |
| deficit-aware | TBD | TODO | TODO | TODO | TODO | TODO | TODO |
| CVaR | TBD | TODO | TODO | TODO | TODO | TODO | TODO |

**Winner:** TODO

### 5.2 Cross-model transfer (winner, inference only)

| victim | far cov@0.3 | far cov@0.5 | mid cov@0.3 | near cov@0.3 | D1 | EPE |
|---|---|---|---|---|---|---|
| PSMNet | TODO | TODO | TODO | TODO | TODO | TODO |
| AANet | TODO | TODO | TODO | TODO | TODO | TODO |
| RAFT-Stereo | TODO | TODO | TODO | TODO | TODO | TODO |
| STTR | TODO | TODO | TODO | TODO | TODO | TODO |

### 5.3 Decision

TODO (objective + equalisation setting for D4; whether per-victim training is needed/rejected).

## 6. Notes

- "Stability" for per-frame victims is a coverage/trajectory property; temporal video models are
  out of scope for this round.
- Do not compare single seeds for graded decisions (sampling rule); D4 supplies the seeds.
