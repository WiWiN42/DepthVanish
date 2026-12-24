# Session handoff — 2026-12-24 (after the determinism/reproducibility detour)

This is the compact state to resume from.

## Git consolidation (2026-12-24)

- `repro-oldcode` (old exact code + randomness harness) and `strict-determinism` (strict
  determinism + seed screens) were merged into `main` (merge commit `c792b31`).
- Old branch tips are archived as tags:
  - `archive/repro-oldcode` -> `38389e3`
  - `archive/strict-determinism` -> `12aa8c2`
- Local/remote feature branches are removed; work continues on `main`.
- `src/opt_video_case_video.py` remains the exact B1 old script (hash
  `475b9df559dc178c59c6841679690ced4df6036a`).
- Strict determinism support is now ported into the main D3 fork:
  `src/opt_video_case_d3.py` + `exp.strict_deterministic` in
  `src/config/temporal/deeppruner.py`; the D3 fork has D3 objective options and strict mode.
- Main `src/utils/deploy.py` has the memory empty_cache switch; for strict runs that should
  match the old strict seed panel, set `DPA_RENDER_EMPTY_CACHE=0` (old deploy had no
  empty_cache). `DPA_STRICT_GRID_SAMPLE_CPU=1` is required for strict determinism.
- Branch operation is complete: merge commit `c792b31`, cleanup commit `fe8590e`; local and
  remote feature branches are deleted. Old tips live in the two archive tags. Server checkout
  should run `git switch main && git pull && git fetch --prune` and optionally delete its old
  local feature branches (untracked `results` and DeepPruner/AANet stay).
- The branch-specific `launch_oldcode_randomness_*` and `launch_strict_*` scripts are kept as
  historical harnesses from the archived branches; they are not the D3a launcher.

## Where the science stands

- **D0 complete:** far effect is low-frequency, legal leaf ~4 board px; cell >~5 collapses.
- **D1/D1b complete (C1 partial):** N=4, k=1, leaf 8x9, area4; B1 all-frame is the base recipe
  (final far .88 / mid .60; selected r210 far .81 / min .204 / mid .733).
- **D3 in progress** (D3a objective comparison -> D3b delayed decay); D2, D4, P0-P2 planned after.
  D2 is not skipped; cross-model transfer deferred.
- **Randomness/determinism findings:**
  - Legacy old code far success is run-level stochastic: 7/19 (~37%); Wave A 0/4 vs Wave B 2/4
    with the same code/seed/env/GPU mapping; first-round probe differed (1.38% loss) despite
    identical initial board.
  - `strict_deterministic + DPA_STRICT_GRID_SAMPLE_CPU=1` gives bitwise-identical 300-round
    repeats for seeds 1 and 2. `grid_sampler_2d_backward_cuda` (DeepPruner
    DifferentiablePatchMatch) was the residual nondeterministic op; CPU grid_sample fixes it.
  - Strict seed panel 1-8: only seed4 far success (selected r290 far .94 / min .243 / mid .67).
  - Famous/common seed panel {0,42,123,1337,2024,3407}: only seed2024 far success (selected
    r250 far 1.00 / min .303 / mid .67, strong); 3407/42/123/1337 fail; seed0 is
    training-feasible at r290 but all-frame far-min .124 -> verdict fail. No magic seed.
  - Strict combined far success: 2/14 (~14%) with two success seeds (seed4, seed2024) vs legacy
    7/19 (~37%), Fisher p=.24 (small n).
- **Optimization fragility is parked** until the patch scheme is fixed:
  `09_optimization_fragility_backlog.md`.

## Next steps (D3a)

1. Build a **strict D3a launcher** on main using `src/opt_video_case_d3.py`,
   `exp.strict_deterministic=True`, `DPA_STRICT_GRID_SAMPLE_CPU=1`,
   `DPA_RENDER_EMPTY_CACHE=0`, plain env. Verify the control reproduces the strict seed2024
   and seed4 results and that repeat is bitwise identical.
2. D3a arms (constant lr, same config): `const` control, `deficit`, `disttarget`, `noeq`.
   Development seeds: **seed2024 + seed4** (disclosed; do not cherry-pick more).
   Pre-register validation seeds **9-12** (run only after choosing a candidate).
3. Pick D3a winner; then D3b delayed decay; then D2 -> D4 -> P0 -> P1 -> P2.

## Key paths

- `docs/scale_multiplex/04_D3_trajectory_objective.md` (D3 status; §8.20-8.24 results)
- `docs/scale_multiplex/09_optimization_fragility_backlog.md` (parked)
- `results/temporal/scale_multiplex/strict_full_repeat/` (seed1/2 strict pairs)
- `results/temporal/scale_multiplex/strict_seed_screen/`, `strict_famous_seed_screen/`
- `results/temporal/scale_multiplex/oldcode_randomness/` (legacy A/B randomness)
- `results/temporal/scale_multiplex/B1_exact_56db8fd/` (exact old-code worktree reproduction)
