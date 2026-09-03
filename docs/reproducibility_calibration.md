# Run-to-Run Nondeterminism, and the Sampling Rule It Implies

**What this document is for.** Every sweep in this project — the α/γ printability arms, the
equalized-vs-summed A/B, the eventual resolution sweep — compares boards produced by different
runs, and that comparison only means something if "same config, run twice" does not itself move
the numbers by more than the effect being measured. This note pins down how much it does, traces
the sources, and fixes an operating rule for how many seeds a question needs before its answer
can be trusted. [`frame_equalization.md`](frame_equalization.md) and
[`patch_scale_design.md`](patch_scale_design.md) both report results measured under this rule.

Measured on a replicate of the deeppruner baseline config (scene-18 / frame-296 / id-5, 200
rounds), isolated with the purpose-built probe `src/diag_determinism.py`.

---

## 1. Two identical runs, two different boards

A replicate of the baseline config exposed that **two identical runs produce different boards**:
RMS 0.382 apart (own std ≈ 0.28; full decorrelation ≈ 0.40), mean suppression 0.447 vs 0.375,
transition at round 70 vs 140. Per-frame effect profiles still correlate at r = 0.889 — *which*
frames are hard is a property of the scene, not the board.

---

## 2. Isolating the source

| component | verdict |
|---|---|
| deployment geometry (`np.random.choice`, `cv2.findHomography` RANSAC, unseeded) | **fixed** — seeding numpy+cv2 made masks bit-identical (0/339 differ, was 113/339) |
| `grid_sample` backward (our renderer) | nondeterministic, rel. error ~3e-7 — no deterministic CUDA kernel in torch 2.5 |
| sparse-matmul reimplementation of the fixed-grid warp | numerically correct (1.8e-7 vs `grid_sample`) but **also** nondeterministic — cuSPARSE uses atomics |
| DeepPruner forward **and** backward | **deterministic, exactly 0.0** — not a source |

Full reproducibility is not reachable cheaply. The residual is float32 epsilon, amplified to a
different board within ~10 rounds.

---

## 3. Why: the board is underdetermined

**This is a finding, not only a nuisance: the board is underdetermined.** 37 frames making
near-orthogonal demands (mean pairwise cosine 0.008) on 1,152 parameters admit many
equal-quality solutions, and rounding noise selects among them. (The near-orthogonality itself
is measured in [`frame_equalization.md` §7](frame_equalization.md#7-the-diagnostic-that-came-free-frame-agreement).)

---

## 4. Operating rule adopted

| question | effect size | run-to-run noise | required n |
|---|---|---|---|
| binary (does the attack transition?) | ~6× | ~1.2× | **1** |
| graded (is A 10–20 % better?) | ~1.2× | mean 16 %, p10 4.5×, worst flips sign | **≥ 3** |

> `p10` and `worst` are unusable as primary metrics at low n. Only distributional claims are
> valid.
