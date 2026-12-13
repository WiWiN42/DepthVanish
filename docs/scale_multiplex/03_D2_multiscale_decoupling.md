# D2 — Multiscale decoupling (approved; runs AFTER D3)

**Status.** **Approved; scheduled after D3 (user decision 2026-12-13).** D2 is not skipped: D1b
showed the far band can be carried by a legal single-scale envelope, and the user's premise is that
a good far pattern should be refinable for the mid/near bands. D3 runs first to hand D2 the
strongest, most stable envelope/objective; D2 then adds fine levels above it.

**Depends on.** D1/D1b envelope (B1 all-frame N=4, k=1) + D3 winner (objective, schedule,
checkpoint-selection rule).
**Blocks.** D4.

## 1. Question

Does adding fine levels above the legal envelope recover the mid/near bands **without losing far**?
This tests the "coupling/feasibility device" role of multi-scale — it is not a far-ceiling lever.

## 2. Design

Level 0 = the **D3 winner** (single-scale legal envelope; frozen or at a low learning rate). Add 1-2
finer levels whose cell sizes are legal only over the frame ranges where they are meant to
contribute. `area_samples=4`; all-frame schedule and objective/schedule selected by D3; the same
pre-registered checkpoint-selection rule (training frames only). Three arms:

| arm | representation | purpose |
|---|---|---|
| A | envelope-only (D1 winner) | reference: what the legal far carrier alone gives |
| B | multiscale: envelope + 1-2 fine levels | does detail recover mid/near without hurting far? |
| C | single-scale fine (EQDP-style) | digital ceiling / physical counterexample |

The implementation reuses the existing multiscale machinery (`patch.levels` / `n_levels`, learned
mixture or nested arrangement), with a per-level legality assert added to the D1 fork. No hand-set
interval geometry: the level contents are optimisation-produced; the design variables are the cell
grids, the palette and the objective.

## 3. Run

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack && git pull
# launcher TBD: experiments/probes/scale_multiplex/launch_d2_2gpu.sh (written after D3 selects the envelope/objective)
```

300 rounds per arm, 2 GPUs in two batches. Outputs under
`results/temporal/scale_multiplex/D2/<name>/`.

## 4. Metrics

Same as D1, plus the per-band contribution of each level (render the envelope-only reconstruction
and the full board while auditing; the D0 band tooling is reused for the checkpoint audit).

## 5. Pre-registered gate

- **B has value** iff `B far coverage@0.3 >= 0.95 x A far coverage@0.3` **and** (B mid coverage
  improves by >= 0.1 **or** B worst-frame improves by >= 0.1 over A).
- Even if A (= D3 winner) already meets the revised far target, D2 remains planned per the user
  decision: the question is whether fine levels push mid toward the CAP81-like 0.85 without losing
  far, not whether A is usable. A decision to skip D2 would need an explicit user sign-off.
- If B loses far relative to A, keep A; multi-scale is not a rescue mechanism for the far band.

## 6. Outputs

`results/temporal/scale_multiplex/D2/<name>/` (effect/metrics/proxies/rounds/config) and a
`summary.md` with the A/B/C comparison and the structural audit.

## 7. Results (fill after the runs)

**Executed by:** TODO
**Date(s):** TODO
**git rev:** TODO

| arm | representation | far cov@0.3 | far cov@0.5 | mid cov@0.3 | near cov@0.3 | worst frame | mid or worst delta vs A |
|---|---|---|---|---|---|---|---|
| A | envelope-only | TODO | TODO | TODO | TODO | TODO | - |
| B | multiscale | TODO | TODO | TODO | TODO | TODO | TODO |
| C | single-scale fine | TODO | TODO | TODO | TODO | TODO | TODO |

**Decision:** TODO (D2 has value / not; chosen representation for D4; if B hurt far, the structural
evidence for why; D2 base recipe = D3 winner + chosen level configuration).

## 8. Notes and risks

- The main failure mode is energy split: the fine levels may weaken the far envelope or the
  optimisation may not separate cleanly. Fallbacks are listed in `video_attack_design.md` §9
  (single-scale coarse + structure regularisers; spatially separated regions; distance-band
  reweighting).
- If only near/mid coverage is short while far is fine, D2 is the intended fix; if far is short,
  the answer is P2, not D2.
