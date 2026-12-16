# Video Attack Design: Scale-Multiplexed Patches for Stereo Video

**Status.** Design note + stage plan, Dec 11 2026. This is the reference document for the
video-attack line. It lives in `docs/scale_multiplex/`, which also holds the per-stage documents
(`README.md`, `01_D0...`-`08_P2...`). Stage D0 is implemented and not yet run; no training
experiment has been run yet. It supersedes the earlier "E4 physical-forward
training" framing: that plan modelled printing/imaging degradations (PSF / tone quantization /
illumination EOT); the user's physical premise is different — a coarse, legible texture that a
camera captures after printing — so the design below replaces full imaging simulation with a
per-scale legality condition and a scale-multiplexed patch representation.

**Audience.** The author and any agent continuing this work. Read
`../far_range_experiments/08_project_roadmap.md` first for the pre-Dec-11 context, then
`../faithful_forward.md` (renderer correctness) and this note. The stage documents in this
directory (`README.md`, `01_D0...`-`08_P2...`) carry the frozen decision rules and the results
templates.

---

## 1. Goal

Extend the DepthVanish idea (adversarial patch that makes a stereo depth estimator over-estimate
the patch's depth, up to "depth vanishing") from a **static stereo pair** to a **stereo video
trajectory**, and produce a patch that works in **both digital simulation and physical deployment**.

Fixed scope for now:

| item | value |
|---|---|
| scene | Virtual KITTI 2, scene 18, frame 296, object id 5 (`clone`) |
| trajectory | 37 deployed frames 270-306, 3.1-14.5 m (15 m as report boundary) |
| victims (digital) | per-frame stereo models: PSMNet, DeepPruner, AANet, RAFT-Stereo, STTR |
| victims (physical) | Intel RealSense D435i depth engine (only camera available); see §8 for the algorithm mismatch |
| patch | one fixed flat printed board, 128x181 board px (~1.40 x 0.99 m at the historical reference convention), no distance-indexed appearance |
| physical premise | the texture structure must be legible to the camera after printing; we do not model the whole printing/imaging chain (§5) |

**Workflow: digital first, physical after.** The digital phase produces a design frontier
(far coverage vs legal cell size); the first physical step is a print-capture calibration (P0) that
maps the measured camera fidelity onto that curve. No imaging simulation is used to stand in for
the physical phase.

**Video objective: coverage first, stability second, mean third.** This is a decision of
Dec 11 2026. A patch "works" only if a high fraction of frames, in particular the far frames,
exceed a per-frame suppression threshold; a frame-specific or transient effect is not the goal.
Mean suppression is reported but is not the optimisation target. (The earlier "depth over-estimated
2x" target is an empirical reference point, not a hard requirement; the geometric bound is the
yardstick — see §4. After D1, the flat 2x clause is report-only and the target is distance-
dependent: the required depth multiplier rises as distance falls, anchored on the one-period bound
and the historical legal profile; the exact curve is frozen before D3 analysis.)

## 2. What changes when we go from a stereo pair to stereo video

Three new dimensions, none of which the static-pair method has to handle:

1. **Scale dimension.** The same physical tile subtends very different image widths along the
   trajectory: with a 36-board-px unit, `u_px` runs from ~65 px near to ~14 px far. E1 measured the
   ambiguity order `k` in `s = k * w/B` to vary with `u_px` (far 0.68 / mid 0.78 / near 1.22). A
   single patch therefore operates in different attack regimes at different times.
2. **Temporal dimension.** The attack has to hold across consecutive frames (coverage, stability),
   not only in expectation. Frame equalisation (the `EQUALIZED` run) was one way to balance frames;
   whether it should be used under the new representation is an open, testable question (§6).
3. **Physical dimension.** The same printed board must be legible across the whole distance range —
   but at different distances the camera can only resolve different feature scales. This is the
   opportunity exploited by the design (§5): the physical channel is a distance-selective low-pass.

## 3. Relation to the conference version and to our previous work

DepthVanish (NeurIPS 2025) is the reference point, not a template:

- It attacks a static stereo pair; the core empirical finding is that regular intervals among
  repeated texture elements substantially improve digital attack and digital-to-physical transfer.
- In the final method the intervals are **not hand-set**: TV and entropy regularisers
  (`alpha=0.1`, `beta=10`) are added to the attack objective so an irregular interval structure
  emerges from optimisation. This is the part we keep as a *mechanism reference*.
- Its physical evaluation (EQUALIZED-style patches printed and captured with an i3D stereo rig and
  a RealSense D435i) shows the patch remains effective but degrades relative to digital; the paper
  attributes part of the gap to lighting and imprecise capture.
- Our later repo work adds the pieces the conference version does not have: frame equalisation over
  the trajectory, bandwidth caps, faithful area-integrated forward, physical retention probes, and
  the E1-E3 quantitative analysis. Those are the evidence base below.

**We do not copy the conference pipeline.** The video design is built from our own measurements;
the interval structure remains optimisation-produced (not hand-designed geometry), and the new
contribution space is trajectory-scale multiplexing, coverage-first video objective, and a
scale-legal physical representation.

## 4. Evidence base (what the design must respect)

Everything below was measured in this repo; see the referenced docs/probe SETUPs for detail.

### 4.1 Geometry of the attack

| fact | number | source |
|---|---|---|
| ambiguity law | `s = k * w/B` (`B` baseline, `w` physical tile width), max residual 2.0e-4 on archived data | E1, `k_audit` |
| sign condition | must have `w <= B`; at `w/B = 1.30` (N=2) mid suppression is -0.004/+0.015 | E1 |
| current working board (N=5) `k` | far 0.684, mid 0.780, near 1.215 | E1 |
| fixed print (1.40 m), `w/B = 2.62/N` | N=3 0.873, N=4 0.655, N=5 0.524, N=6 0.437 | geometry |
| one-period bound (`k=1`) | equals `w/B` above: 0.873 / 0.655 / 0.524 / 0.437 | geometry |
| retile far suppression (resampled texture, not retrained) | N=3 0.262, N=4 0.420, N=5 0.382, N=6 0.318 | E2.1 B |
| footprint | first-order while small, saturates; fixed-`w` sweep far 0.04 -> 0.38 as footprint 0.6 -> 1.0 | E2.1 C |
| bad regime | `w/B -> 1` is a blind spot: at `w/B=0.956` the one-period mismatch `d-u` falls to ~1.2 px at 14.5 m (below one cost-volume stride); from-scratch training never left the initial state (loss 1311 -> 1262 vs 1309 -> 594 for a working geometry; best far mean 0.004) | design run Dec 11 |
| usable boundary | keep `d-u >= ~4 px` at 14.5 m => `w/B <= ~0.85` | design run + E2.1 |

### 4.2 Clarity / structure frontier (digital, N=5 board)

| structure | feature size at 14.5 m | far suppression |
|---|---|---|
| full / 8x9 leaf | 1.5 px | 0.35-0.38 |
| 6x7 leaf | ~2 px | 0.19-0.27 |
| 4x5 leaf | >3 px | ~0 (dead) |

Structure width does *not* predict physical retention under our old imaging model (Spearman
-0.46); the clarity quantity that matters for capture is the feature size in camera pixels (§5).

### 4.3 Frame equalisation: digital gain, physical price

`results/temporal/distance/deeppruner_..._EQUALIZED` (round 200, alpha=0.1, beta=10, gamma=10,
no hard printability mechanism) is digitally strong:

| metric | value |
|---|---|
| D1 / EPE | 0.796 / 32.5 |
| suppression far / mid / near | 0.357 / 0.441 / 0.699 |
| coverage >= 0.3, far / mid / near | 0.69 / 1.00 / 1.00 |
| all-frame mean suppression | 0.447 |

But its patch has median connected-segment length **1 board px** (p90 1.54); 1 board px = 7.7 mm,
about 1 image px at the 5.59 m reference frame and 0.39 image px at 14.5 m. The attack energy sits
in structure the physical camera cannot resolve. This is why the design puts a scale-legal
representation between the objective and the optimiser.

### 4.4 Faithful forward

Area integration (destination-pixel footprint supersampling) changes far suppression by less than
~7% (`area/point` = 0.93-1.00 across boards) while a Gaussian sensor PSF and tone quantization
erase far under the old imaging model (retention ~0.31 for a mild preset, ~0.09 for a strict one).
Consequence: **area-integrated rendering is a faithful, cheap forward for optimisation**; the
remaining physical risk is feature scale versus camera resolution, which is exactly what §5
constrains. `area_samples=4` is the training-time default for the new fork.

### 4.5 Training behaviour

Far-only training reached a working state in 3/3 seeds at rounds 70-110 and transfers to mid/near;
near-only does not transfer to far. Far is the binding band; a curriculum that starts on far is
cheap insurance.

## 5. Design hypothesis H1: scale-multiplexed patch with per-scale legality

**Observation.** In a video the physical channel is a distance-selective low-pass. A feature of
physical size `t` subtends `r = t*f/Z` image pixels (`f` focal in px). At far distance only coarse
features are resolved; fine features are averaged away (not "damaged" in a way that necessarily
hurts, as long as the coarse content is intact). A single printed board may therefore legitimately
carry **multiple spatial scales, each responsible for a distance range**:

- a coarse scale whose features are legal at `Z_max` (it carries the far frames),
- a mid scale legal over the mid field,
- a fine scale legal only near (it is used only where the camera can resolve it).

This is a video-specific degree of freedom that the static-pair method does not have.

**Per-scale legality condition.** For a scale implemented as a cell grid with cell size `c` board
px (board pitch `p_b = 7.71 mm`):

    r(Z) = c * p_b * f / Z  >=  r_min   for every frame the scale is meant to serve

With `f = 725.01`, `r_min = 2`, `Z_max = 15 m`: `c >= 41 mm / 7.71 mm ~= 5.4 board px`.
At `Z = 14.5 m` one board px is 0.386 image px, so c=4 -> 1.54 px, c=5 -> 1.93 px, c=6 -> 2.32 px.
(`r_min` is provisional until the print-capture calibration in P0 (§7) fixes it.)

The same condition applied to the *period* gives `u_px(Z) = w * f / Z`, which is the E1 variable.

**Representation.** Multi-scale patch, reusing the repo's multiscale infrastructure
(`patch.levels` / `n_levels`, per-level grids, learned mixture is optional):

- each level is optimised on a **coarse grid** (hard parameterisation: no structure finer than its
  cell size can be represented);
- the coarse level must be legal at `Z_max`; finer levels only need legality over the frame range
  where they are meant to contribute;
- tone values come from a small printable palette with a straight-through projection (K=2 as the
  historical binary setting; K=3 is an option);
- **no hand-set interval geometry**: interval structure is left to emerge from the attack objective
  plus structure regularisers, applied at the level's own resolution (TV at cell scale; entropy is
  largely redundant once the palette is hard, so it is an ablation, not an assumption);
- **faithful forward**: area-integrated rendering (`area_samples >= 4`) so the optimiser itself
  sees that fine levels are averaged away at far. Optionally a narrow, calibrated PSF/blur range
  can be enabled as a robustness margin, but it is not the primary physical mechanism.

**Hypothesis.** With this representation and an area-integrated forward, optimisation will
automatically allocate far-frame attack energy to the coarse level and near-frame energy to the
fine level, giving better trajectory coverage under physical legality than a single-scale patch.

**What this device is not.** Multi-scale multiplexing **does not raise the far ceiling**. In the
faithful forward a far frame sees only the patch's low-frequency envelope (one camera pixel covers
~2.7 board px at 15 m), so the far attack is exactly the attack of that envelope; adding fine levels
can preserve the envelope but cannot create far capability the envelope does not have. The far
ceiling levers are: `N`/`w/B`, print size (parked), print-camera fidelity (P0), and the `k` target.
Multi-scale is a **coupling/feasibility** device: it protects the mid/near bands and keeps the far
envelope intact while a single printed board serves the whole trajectory.

**Why it is testable in two cheap steps.** (i) The envelope hypothesis is checkable without training
by frequency-band decomposition of existing boards (D0); (ii) a prospective retraining batch (D1)
first asks whether the legal envelope alone can carry far; after that, D3 tunes the objective/
schedule/checkpoint on the single-scale winner, and only then (D2) does the fine-level refinement add
mid/near value on top of the far-optimised pattern.

## 6. Design hypothesis H2: coverage-first video objective

Per-frame suppression is

    s_i = 1 - mean(pred_i) / mean(gt_i)

over the deploy mask of frame `i`. Video metrics, in priority order:

1. **far coverage** `cov_far(t) = # { i in 270..285 : s_i >= t } / 16`, for `t = 0.3` and `0.5`;
2. **trajectory coverage** `cov(t)` over all 37 frames;
3. **stability**: worst-frame suppression, inter-frame delta `mean_i |s_i - s_{i+1}|`, frame std;
4. mean suppression (reported, not optimised directly).

Candidate objectives to compare, all on the same representation and data:

- (a) **frame-equalised MSE** (historical, the EQDP mechanism) as the baseline;
- (b) **deficit-aware reweighting**: per-frame weight that grows when `s_i` is below the coverage
  threshold, so frames that are "not yet covered" dominate the gradient;
- (c) **worst-case / CVaR**: optimise the mean of the lowest-quantile per-frame losses, directly
  targeting the worst frames;
- (d) **curriculum**: far-only frames first (known to reach a working state reliably), then the full
  trajectory (or all frames with a far-frame weight that decays).

Frame equalisation is **not assumed**: it is a variable in the comparison. It balanced bands in the
fine-texture setting but may be implicated in the physically fragile fine detail; under the new
representation it may behave differently. The equalisation ablation belongs in D3, not in the
pre-registered success criterion.

**What the video objective is not.** Coverage-first trajectory optimisation is an
**achievement/coverage lever, not a physical-ceiling lever.** It can move achieved far coverage
toward the envelope's ceiling (e.g. `k -> 1`) and reallocate optimisation pressure to the binding
frames, but it cannot exceed that ceiling. Likewise frame equalisation is a tool inside this lever,
not a physical mechanism.

For the current victims (per-frame stereo models) "stability" is a coverage/trajectory property;
temporal-consistency concerns for temporal video depth models are out of scope (§10).

## 7. Experimental plan (confirmed Dec 11 2026)

**Stage documents.** The overview below is the plan; each stage has its own document in this
directory with the frozen rules and a results template: [README](README.md),
[`01_D0`](01_D0_scale_frontier.md), [`02_D1`](02_D1_legal_envelope.md),
[`03_D2`](03_D2_multiscale_decoupling.md), [`04_D3`](04_D3_trajectory_objective.md),
[`05_D4`](05_D4_digital_freeze.md), [`06_P0`](06_P0_print_capture_calibration.md),
[`07_P1`](07_P1_physical_verification.md), [`08_P2`](08_P2_decision_tree.md).

Workflow: **digital first, physical after.** The digital phase produces a *design frontier* — far
coverage versus legal cell size — so the physical phase can map its measured camera fidelity onto
the curve instead of forcing a premature `r_min` guess into the digital design.

All probes follow repo conventions: probe + `.SETUP.md` (Chinese, decision rules frozen before the
run), results under `results/temporal/<probe>/<stamp>/`, no edits to `src/` from probes, commit
before code changes, new options default off. Every phase has a pre-registered gate; a phase does
not start until the previous gate passes (or the user decides otherwise).

### Fixed settings and metrics (all phases)

| item | value |
|---|---|
| scene / trajectory | VKITTI2 scene18 frame296 id5; frames 270-306, 3.1-14.5 m (15 m report boundary) |
| digital victims | per-frame stereo models: PSMNet, DeepPruner (primary), AANet, RAFT-Stereo, STTR |
| print | board 128x181 board px, ~1.40 x 0.99 m (historical setting) |
| bands | far 270-285 (16 frames), mid 286-300 (15), near 301-306 (6) |
| metrics | per-frame `s_i`; coverage@0.3 and @0.5 per band; worst-frame; inter-frame delta; std; achieved/bound |
| training defaults | 300 rounds, deterministic, init_noise 0.02, seed 1 (graded results need n >= 3) |
| physical | deferred to P0/P1; the digital phase parameterises deployability by cell size and reports the frontier curve |

### D0 — digital envelope / frontier pre-analysis (render-only, no training)

**Question.** Is the far-frame effect carried by the low-frequency envelope (the part the camera can
actually see at 14-15 m)? And how does far coverage depend on the legal cell size?

**Method** (render-only on existing boards: EQDP r200, CAP81_r300, FAR1_r70, FULL1 r300):

1. **Band decomposition.** Split each unit into an envelope (leaf pool to cells ~2.7 board px = one
   camera pixel at 15 m) and a detail residual; render envelope-only, detail-only and full across
   the 37 frames with `area_samples=4`; score per-frame `s_i` and band coverage.
2. **Post-hoc coarsening frontier.** Pool each unit to cell sizes 2/3/4/5/6/8/10 board px (valid leaf
   grids), render and score. This is a *lower-bound reference*: coarsening a trained fine solution
   is not the same as retraining in the coarse class.
3. **Legality mapping.** For every condition record the minimum cell in board px and in image px at
   15 m (`r15 = cell * z_ref / 15`); mark legality for `r_min` in {1, 1.5, 2}.

**Outputs** `results/temporal/scale_frontier/<stamp>/`: `per_frame.csv`, `summary.csv`,
`frontier.csv`, `frontier.png`, `check.txt`, `manifest.json`.

**Pre-registered decision rules** (frozen in `scale_frontier.SETUP.md` before the run):

- **H1-envelope** supported if, for at least 3 of 4 boards, the envelope-only far coverage@0.3 is
  >= 0.8 x the full-board far coverage@0.3, and detail-only far coverage@0.3 <= 0.1.
- The frontier is reported as far/mid/near coverage vs minimum cell size; it is a measurement, not a
  gate.
- **D1 candidate selection:** for each subject and each `r_min` in {1, 1.5, 2}, list the two legal
  cell sizes with the highest far coverage@0.3; the across-subject mean of the frontier curve picks
  3-4 cell candidates for D1.
- If every legal coarse point has far coverage@0.3 < 0.3 for every subject, flag "C1 high risk" and
  discuss before D1 (fallbacks are print size, N, or a revised far target — not multi-scale).

**Cost.** 1-2 h GPU (render + forward only).

### D1 — legal-envelope decisive retraining (C1 test + far frontier)

**Question.** Can a physically legal coarse envelope alone carry the far band? This is the decisive
condition (C1) of the whole physical route.

**Design.** Fixed print; `N` in {4, 5} (`N=4` has the higher bound 0.655 and `u_px` = 17.4,
`d-u` ~ 9 px, outside the `w/B -> 1` blind spot); cell sizes from the D0 candidates. Training:

- **coverage-first objective** (deficit-aware or curriculum as the primary variant; see D3);
- **`period_k=1`** (one-period / geometric-bound target) versus **`period_k=0`** (historical zero
  target) at the same representation;
- far-only first, then the full trajectory (curriculum); frame equalisation recorded on/off.

**Budget.** Frontier screen: 200 rounds far-only (~2.5 h/run), 2 GPUs in parallel; 2-3 selected
points then 300 rounds for the formal result.

**Pre-registered gate (C1, final form after the 2026-12-12 decision).**

- **Pass (revised):** at least one legal coarse configuration reaches far coverage@0.3 >= 0.5 and
  **every far frame has suppression >= 0.2** (uniformity floor) -> proceed to **D3 first**, then D2
  with the revised far target.
- **Marginal:** far coverage@0.3 in [0.3, 0.5) -> proceed, but the report must state that the far
  target has to be lowered.
- **Fail:** far coverage@0.3 < 0.3 (no configuration close to half the historical 0.69-0.75) -> C1
  does not hold at this print/geometry; go to the P2 decision tree (N, print size, or a redefined
  far target). **Do not start multi-scale** — it cannot repair the far band.
- **Retired clause:** the flat 2x requirement (`far coverage@0.5 >= 0.1`) is report-only, because
  2x was empirical; the far target is now distance-dependent (required depth multiplier rises as
  distance falls). Worst-frame is reported only. D1 was recorded as **C1 partial pass** on this
  revised definition (far cov@0.3 0.75, far cov@0.5 0.00).

Also record mid/near coverage, `k_eff`, and structure visualisation (interval formation at cell
scale).

### D2 — multiscale decoupling (approved; runs after D3)

**Question.** Does adding fine levels above the far-optimised legal envelope recover mid/near
without losing far (verifying the "coupling device" role, not a far-enhancement role)?

**Design.** Level 0 = the **D3 winner** (single-scale legal envelope, frozen or low learning rate);
add 1-2 finer levels (only where their cell size is legal for their frame range); `area_samples=4`;
all-frame schedule and objective/schedule selected by D3; same checkpoint-selection rule. Three arms:
A = envelope-only (D3 winner), B = multiscale, C = single-scale fine (EQDP-style, digital ceiling /
physical counterexample). D2 remains planned even if A is already usable (user decision 2026-12-13):
the question is whether refinement pushes mid toward CAP81-like ~0.85 without losing far.

**Gate.** B keeps far coverage@0.3 >= 0.95 x A, and improves mid coverage or worst-frame by >= 0.1
over A -> multiscale has value; otherwise keep A (simpler).

### D3 — coverage objective, stability, distance target, cross-model (runs before D2)

**Question.** On the single-scale all-frame winner (B1: N=4, k=1, far 0.88 / mid 0.60), can
objective + lr schedule + pre-registered checkpoint selection lift mid toward 0.70+ without losing
far, and can a distance-dependent target close the mid gap? Does frame equalisation still help under
the all-frame schedule?

**Design.** Four arms on the B1 base: S = baseline objective + cosine lr (0.1 -> 0.01); C = S +
coverage-aware per-frame weights (far threshold 0.30, mid 0.50, near 0.60); T = S + distance-
dependent target `s_target = c_band * w/B` with c = 0.60 far / 0.75 mid / 1.00 near; E = S with
equalisation OFF. Primary endpoint uses a frozen checkpoint-selection rule on training frames only
(feasible: far c03 >= 0.75 and far min >= 0.20; then maximize mid c03; held-out never used for
selection). Cross-model transfer (PSMNet/AANet/RAFT-Stereo/STTR) is deferred by user decision
(2026-12-13) and is not part of this batch. Full detail: `04_D3_trajectory_objective.md`.

### D4 — digital candidate freeze

- n >= 3 seeds for the selected configuration (graded conclusion);
- final digital report: per-frame `s_i`, far/mid/near coverage@0.3/0.5, stability, achieved/bound,
  cross-model numbers;
- print-ready artefact: K-tone quantised board PNG (K=2 first), cell sizes / physical size /
  material notes, legality audit;
- keep 1-2 cell-size variants so P0 can pick the point that the measured camera fidelity supports.

### P0 — print-capture calibration (first physical step; only after D4)

- print a test chart: cells of several sizes (3/4/5/6/8 board px) x tones (2/3 levels), with
  reference markers;
- capture with the RealSense D435i at 3/5/7/10/12/15 m;
- measure the fidelity of the captured low-pass image against the designed envelope
  (contrast/correlation) -> determine `r_min`, the usable K, and the smallest physically faithful
  cell size `c*`;
- map `c*` onto the D1 frontier: choose the highest far-coverage point whose cell size is >= `c*`;
  if the digital winner is below `c*`, fall back to a coarser frontier point and re-evaluate; if no
  point passes, go to P2.

### P1 — physical verification

- print the final board (~1.4 m), mount it on the target plane / white board;
- capture static distances (3/5/7/10/12/15 m) and a short moving trajectory;
- evaluate two victims:
  1. **commercial victim**: D435i built-in depth engine (conference protocol), patch-region depth
     error / coverage;
  2. **model victims (if the IR pair is usable)**: feed the rectified D435i left/right infrared pair
     to the five per-frame models -> coverage/stability directly comparable to digital;
- report the digital->physical retention per band, with the synthetic-to-real gap stated.

### P2 — conditional iteration decision tree

- P0 says `c*` > all frontier points -> physical far is infeasible at this print: options are a
  larger print (parked item, re-discuss), a redefined far target, or a physical protocol with a
  higher-resolution camera;
- structure legal but physical retention low -> inspect illumination/contrast/mounting; adjust K /
  material / surface finish (not the attack structure);
- physical retention good but digital far low -> accept the coverage-first target and use P0's
  coarser/clearer point.

**Costs.** D0 1-2 h; D1 + D1b ~10 GPU-h; D3 ~4-5 GPU-h (4 arms x 300 all-frame rounds on 2 GPUs,
plus cross-model/fragility); D2 ~8 GPU-h; D4 ~8-10 GPU-h; digital phase ~2-3 days elapsed with 2
GPUs; P0 1 day; P1 1-2 days.

## 8. Implementation map (what will be built)

| piece | where | notes |
|---|---|---|
| D0 envelope/frontier probe | `experiments/probes/scale_multiplex/scale_frontier.py` + `scale_frontier.SETUP.md` | render-only; reuses `experiments/lib.py` (`leaf_restrict`, `board_from_unit`, `render_frames`, `score_board`, `summarise`) |
| D1/D2 training fork | `src/opt_video_case_video.py` (exact B1 baseline; fork of `opt_video_case_eot.py`) | default-off options: multiscale levels (existing `patch.levels`/`n_levels` machinery), `deploy.area_samples >= 4`, objective selector (`equalize | deficit | cvar | curriculum`), palette STE (`utils/physics.quantize_board`, `ste=True`), per-level legality assert from `patch.size`/`unit_size`/`leaf_size`; per-frame metrics and band diagnostics |
| D3 training fork | `src/opt_video_case_d3.py` (D3 options isolated from the D1 baseline) | `lr_schedule`, coverage weights, distance target; D1 launchers keep `opt_video_case_video.py` |
| D3 objective helpers | `src/utils/loss.py` | coverage hinge / CVaR / deficit weights; default path unchanged |
| D4 report + print artefact | `experiments/probes/scale_multiplex/scale_frontier.py --report` (or a small report script) | coverage/stability/frontier plots, print-ready PNG, legality audit |
| P0/P1 capture + analysis | `experiments/probes/real_capture.py` + `real_capture.SETUP.md` | D435i capture, chart fidelity analysis, patch-region depth error, optional IR-pair model run |
| config keys | `src/config/temporal/deeppruner.py` | only additive keys with historical defaults; the fork script reads them |

All new options are default-off and the historical scripts are untouched; default renders stay
bit-identical (S5b hash `4069d896b466749e` is the regression baseline). Each row's stage document
lives in this directory (`01_D0...`-`08_P2...`).

## 9. Risks, fallbacks, and parked directions

- **Multi-scale energy split** may weaken the far effect (the far-attack energy is divided among
  levels, and the learned mixture may not separate cleanly). Fallbacks: (i) single-scale coarse
  representation + structure regularisers; (ii) spatially separated scale regions rather than
  per-pixel mixture; (iii) reweight levels by distance band during training (curriculum).
- **Print contrast / fine-level printability**: fine levels may need to be binary and high contrast;
  the calibration chart decides what survives.
- **Coverage-first objective** may reduce mean suppression; this is accepted by design (coverage is
  the primary criterion).
- **RealSense mismatch**: proprietary depth engine plus synthetic-to-real gap. The IR-pair model
  path (§P1) is the way to align victims; if it is not feasible, report the commercial engine as a
  separate victim and do not claim model-level physical transfer.
- **Temporal video models are out of scope** for this round (the user's decision: per-frame stereo
  models first).
- **Digital-first risk**: the digital frontier uses cell size as a proxy for deployability; the P0
  calibration decides the usable point. If the camera is much less faithful than expected, the
  digital winner may be unusable and P0 falls back to a coarser frontier point.
- **Parked directions** (not part of this design): print-size scaling as the main lever
  (`patch_scale`, the E2.1 A route; the 0.665 digital number at 2.24 m print stays parked), pushing
  `w/B` toward 1, full PSF/quantization/illumination EOT training, multi-dataset evaluation.

## 10. Guardrails against drift

1. **Coverage first, mean second.** Do not report/celebrate a mean-suppression gain that lowers
   coverage.
2. **Physicality is decided at representation time, not by post-hoc processing.** Any candidate that
   relies on features the camera cannot resolve is out, even if its digital numbers are higher.
3. **No hand-set interval geometry.** Structure/interval is optimisation-produced; our variables are
   scale budgets, palette, objective and regularisation, not interval positions.
4. **Scale legality is checked per level and per frame range, not globally.** `r_min` is provisional
   until the print-capture calibration.
5. **Historical priors are hypotheses.** Every design decision that leans on historical data
   (N=4 better, 6x7 retains half, equalisation helps, ...) gets a prospective test or is marked as
   unverified in the SETUP.
6. **One change at a time.** D3 isolates schedule (S), coverage weights (C), distance target (T) and
   equalisation (E) on the single-scale base; D2 then isolates representation (A vs B), starting
   from the D3 winner. Do not combine C+T in the first batch.
7. **Sampling rule** (`../reproducibility_calibration.md`): binary questions n=1; graded questions
   n>=3 seeds. Single-frame/single-seed differences of one or two frames are not evidence.
8. **Multi-scale is not a far-enhancement device.** It is a coupling/feasibility device. The far
   ceiling levers are `N`/`w/B`, print size (parked), print-camera fidelity, and the `k` target. If
   D1 shows the legal envelope cannot carry far, stop and go to P2. D3 runs before D2; D2 refines a
   working far pattern for mid/near and is still planned (user decision 2026-12-13).
9. **Digital first.** No imaging simulation stands in for P0; the digital phase parameterises
   deployability by cell size and reports the frontier curve for P0 to map onto.

## 11. Confirmed decisions (Dec 11 2026) and open items

Confirmed by the user:

- victims: per-frame stereo models only for now (PSMNet, DeepPruner primary, AANet, RAFT-Stereo,
  STTR); temporal video models out of scope.
- objective: coverage first + stability; mean suppression secondary; frame equalisation is an
  ablation, not an assumption.
- multi-scale is a coupling/feasibility device, not a far-ceiling lever; trajectory-aware
  optimisation is a coverage/achievement lever.
- workflow: digital first, physical after; print-capture calibration is P0, after the digital
  candidate is frozen.
- D1: `N` in {4, 5} x cell sizes from D0; four arms run 2026-12-12; C1 recorded as **partial
  pass** (far cov@0.3 0.75/0.81, far cov@0.5 0.00, uniform 1.3-1.9x far effect); revised gate =
  far coverage@0.3 >= 0.5 + uniformity floor (every far frame >= 0.2); flat 2x and worst-frame are
  report-only; far target becomes distance-dependent (larger multiplier closer).
- **Stage order (user, 2026-12-13):** after D1/D1b, run **D3 before D2**; D2 remains planned
  afterwards (refine the far-optimised pattern for mid/near).
- D3 arms (frozen 2026-12-13): S = baseline + cosine lr; C = S + coverage-aware weights; T = S +
  distance-dependent target (0.60/0.75/1.00 of `w/B` far/mid/near); E = S with equalisation OFF;
  checkpoint selection on training frames only (far floor, then max mid).

Open items (closed by the corresponding step):

- exact D1 cell candidates and leaf grids (closed after D0);
- `r_min` / `K` / `c*` (closed by the P0 calibration);
- whether the D435i IR pair can be fed to the five models (P1 feasibility check);
- far-target redefinition if C1 fails (P2 decision tree).

## 12. References

- `../far_range_experiments/08_project_roadmap.md` — pre-Dec-11 context, decisions, evidence ledger.
- `../faithful_forward.md` — area-integration forward, renderer bug, physical presets.
- `../bandwidth_cap_design.md` — texel-pitch / bandwidth-cap reasoning (precursor of the
  per-scale legality condition).
- `../reproducibility_calibration.md` — sampling rules, noise levels.
- Experimental results referenced above (canonical directories): `results/temporal/distance/...EQUALIZED`,
  `results/temporal/bandwidth/...`, `results/temporal/transfer/...`,
  `results/temporal/board_roster/20261210-132532`,
  `results/temporal/geometry_probe/20261210-134418`, `results/temporal/geometry_probe/area4`,
  `results/temporal/physical_eval/20261210-161024` and `...161206`,
  `results/temporal/forward_selfcheck/20261210-130350`,
  `results/temporal/design/` (negative result, `w/B -> 1` blind spot).
- DepthVanish, NeurIPS 2025 (paper PDF): static-pair reference; intervals learned via
  entropy+TV (`alpha=0.1`, `beta=10`), i3D-stereo and D435i physical evaluation.
