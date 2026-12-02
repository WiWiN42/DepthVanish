# Evidence

All numbers below were derived from files already in the repository on 2026-11-05. No new runs
were performed. Where a number is a re-derivation rather than something an earlier note
recorded, that is stated.

---

## 1. The two populations

"Baseline-equivalent" means: `opt_video_case_origin.py` or `opt_video_case_multiscale.py` with
`n_levels=0`, DeepPruner, vkitti2 scene 18 / clone / `start_frame_idx=296`, mask
`scene18_frame296_som_id5_mask.jpg.png`, `unit_size=(32,36)`, `size=(128,181)`, `lr=0.1`,
`alpha=0.1 beta=10 gamma=10 delta=1.0`, `equalize_frames=True`, `round=200`,
`binarize_ste=False`.

Metric: mean `suppression` over all 37 deployed frames at round 200, i.e. column 7 of
`effect.csv` filtered to `round == 200`.

| run | dir | date | GPU | script | `init_noise` | round-200 mean suppression |
|---|---|---|---|---|---|---|
| `..._EQUALIZED` | `temporal/distance/` | 2026-08-23 | 1 | origin | n/a (zeros) | **0.447** |
| `..._TV10` | `temporal/sweep/` | 2026-08-26 | 6 | origin | n/a (zeros) | **0.469** |
| `..._REPLICATE` | `temporal/sweep/` | 2026-09-01 | 0 | origin | n/a (zeros) | **0.375** |
| `A_single_seed0` | `temporal/multiscale/` | 2026-10-08 | 1 | multiscale | 0.02 | 0.109 |
| `A_single_seed1` | `temporal/multiscale/` | 2026-10-08 | 3 | multiscale | 0.02 | 0.221 |
| `A_single_seed2` | `temporal/multiscale/` | 2026-10-08 | 3 | multiscale | 0.02 | 0.071 |
| `A_single_rep0` | `temporal/multiscale/` | 2026-11-04 | 5 | multiscale | 0.0 | 0.021 |

`TV10` is included as baseline-equivalent on the strength of
[`../patch_scale_design.md` §10](../patch_scale_design.md): its realized regularizer share is
3.98 % of the gradient, and the note's own finding is that the regularizers are inert at this
scale, so `TV10` is a replicate in all but name. Dropping it does not change the picture.

**The gap `[0.221, 0.375]` is empty.** The split is perfectly aligned with calendar date and
not with GPU index: GPU 1 appears in both populations (0.447 in August, 0.109 in October).

Trajectories, mean suppression at rounds 10…190 in steps of 20:

```
EQUALIZED        0.085 0.076 0.093 0.205 0.292 0.335 0.366 0.401 0.462 0.490
A_single_rep0    0.043 0.045 0.042 0.036 0.031 0.032 0.033 0.034 0.029 0.026
A_single_seed0   0.064 0.058 0.058 0.074 0.084 0.092 0.099 0.107 0.112 0.108
C_learned_seed0  0.061 0.075 0.076 0.078 0.090 0.116 0.139 0.155 0.207 0.285
```

The August baseline shows the documented shape: flat until ~round 70, then a sustained climb.
`A_single_rep0` never leaves the floor and in fact decays. `C_learned_seed0` is included because
it is the one run in the second population that is still climbing at round 200 — relevant to
H1-budget in [`02_hypotheses.md`](02_hypotheses.md).

---

## 2. What has been ruled out

### 2.1 Code drift — ruled out

The entry script is `shutil.copy`'d into every run directory. `diff` against the committed file
is byte-identical for every multiscale run including the Nov 4 one. `git status` is clean, local
`main` equals `origin/main` (fetched 2026-11-04), and the last commit is `d97eda3`
(2026-09-03). The code that produced the October and November runs is the code in the
repository today.

### 2.2 Configuration difference — ruled out

`diff` of the archived resolved configs of `..._EQUALIZED` and `A_single_rep0`, ignoring
comments and `name`/`gpu`/`save_dir`, leaves only the keys the multiscale script added
(`n_levels=0`, `levels=None`, `mix_temp=1.0`, `learn_mix=True`, `init_noise=0.0`,
`init_seed=0`, `binarize_ste=False`, `deterministic=False`), every one of them at its
documented historical default. `lr`, all four loss weights, `unit_size`, `size`, scene, frame,
mask and `round` are identical.

### 2.3 Scene, geometry, data and model loading — ruled out

Both runs log the identical derived geometry: 339 scene frames, tiles 4×5, deploy window
`[270, 307]`, `Visible / Deploy / Total = 129 / 37 / 339`. So the dataset, the mask, the surface
fit and the window arithmetic all agree.

### 2.4 A gross difference in round 1 — ruled out, but see the caveat

| quantity, round 1 | `..._EQUALIZED` | `A_single_rep0` |
|---|---|---|
| `\|sum of unit directions\|` | 6.93 | 7.00 |
| rescale `s` | 3.7669e+03 | 3.7002e+03 |
| Mean Loss (37 frames) | 3306.541651 | 3270.942157 |

Agreement to ~1 %. Both runs therefore start from the same board, the same geometry and the
same loss surface, and the divergence is accumulated during optimization rather than present at
initialization.

> **Caveat, and it matters for the design.** This ~1 % is itself explained by the *unseeded*
> deployment geometry: `prepare_deployment()` draws from `np.random.choice` and
> `cv2.findHomography`'s RANSAC, neither seeded unless `exp.deterministic=True`. So round-1
> agreement at the 1 % level is *consistent with* the two scripts being equivalent but does
> **not** demonstrate it to float precision — a genuine 1 %-scale behavioural difference in the
> single-scale path would hide inside the same band. H3 in [`02_hypotheses.md`](02_hypotheses.md)
> is therefore still live, and Arm A′ exists to close it.

### 2.5 A semantic difference in the single-scale path — argued, not proven

Reading the diff, the single-scale path of `opt_video_case_multiscale.py` is equivalent to
`opt_video_case_origin.py`:

- `Adam(board_manager.parameters(), lr=...)` returns `[_unit]` when `levels is None`, so it is
  the same as `Adam([board_manager._unit], lr=...)`;
- `clamp_units(0.5)` dispatches to `lp_projection(self._unit.data, 0.5, 'inf')` when
  `levels is None` — the same call the origin script makes inline
  ([`../../src/utils/assemble.py:238`](../../src/utils/assemble.py));
- the `binarize_ste` block is skipped entirely when the flag is false;
- the MSE normalization by `gt_scale` is commented out in both files at the same place;
- all 13 `diff -w` hunks are confined to pyramid construction, STE, and logging.

This is a code-reading argument, not a measurement. Arm A′ turns it into one.

---

## 3. What has *not* been ruled out

- **The outcome distribution is bimodal and both populations are samples of it.** Three
  consecutive fires followed by four consecutive misfires is unlikely but not impossible; under
  random assignment of 7 observations into the observed 3/4 split by date, the probability of
  perfect separation is 1/35 ≈ 0.029. Suggestive, not decisive, and that figure assumes
  exchangeability, which is precisely what is in question.
- **The GPU box's environment changed between Sep 1 and Oct 8.** The repository has no
  dependency manifest, no lockfile, and no run-time version logging, so there is currently **no
  way to check this retrospectively**. This is the single most damaging consequence of the
  missing manifest and the reason Step 0 of the plan exists.
- **200 rounds is simply too short, and the transition onset drifted later.** The August
  baseline fires at ~70. If onset is itself a random variable with a long tail, a budget of 200
  converts a timing difference into an apparent effect difference.

---

## 4. Known properties of the nondeterminism, from the existing notes and code

From [`../reproducibility_calibration.md`](../reproducibility_calibration.md) and the comment
block at [`../../src/opt_video_case_multiscale.py:70`](../../src/opt_video_case_multiscale.py):

- Two identical runs produce boards 0.382 RMS apart; own std ≈ 0.28, full decorrelation ≈ 0.40.
- Seeding numpy + OpenCV makes the deployment geometry bit-identical (0/339 masks differ,
  was 113/339). Inside the deploy window the mask area difference without seeding is only
  ~0.01 %, but the optimization amplifies any nonzero difference to a different board within
  ~10 rounds.
- **Setting only the torch determinism flags changes nothing**: measured, two runs with
  `cudnn.deterministic` + `use_deterministic_algorithms` but unseeded numpy/cv2 still diverged
  to 0.382 RMS, the same as no determinism at all.
- `grid_sample`'s backward has no deterministic CUDA kernel in torch 2.5; relative error ~3e-7.
- DeepPruner's forward **and** backward are bit-deterministic and are not a source.
- Per-frame effect profiles still correlate at r = 0.889 across replicates — *which* frames are
  hard is a property of the scene, not of the board.

Two gaps in the existing determinism block worth noting for the plan:

1. `torch.manual_seed()` is **not** called, only the cuDNN/algorithm flags plus
   `np.random.seed(0)` and `cv2.setRNGSeed(0)`. Nothing in the loop is known to draw from
   torch's global RNG (the board init uses a private `torch.Generator`), so this is probably
   inert — but it is unverified.
2. `CUBLAS_WORKSPACE_CONFIG` is set via `os.environ.setdefault` inside the script, which only
   takes effect if no CUDA work has happened yet. The code comment says exporting it in the
   shell is the reliable route. The plan does that.

---

## 5. Adjacent defects, not part of this investigation

Recorded here so they are not rediscovered mid-experiment, and so nobody "helpfully" fixes them
inside this run and confounds it.

**`ab_prefilter.py`'s `u_px` column is wrong for any board not trained at the `--cfg`'s
`unit_size`.** It computes `unit_w_px = cfg.patch.unit_size[1]`
([`../../src/ab_prefilter.py:92`](../../src/ab_prefilter.py)) while the board being evaluated
comes from `--patch`, which may have been trained at another resolution. Demonstration: the
`ret_asis.csv` files of the 16×18, 32×36 and 64×90 runs all report `u_px = 44.11` for frame 300,
whereas the training-time `effect.csv` of those same runs reports 22.06 / 44.11 / 110.31 (the
correct 0.5× / 1× / 2.5× ratios). Any retention conclusion binned by `u_px` across resolutions
needs recomputation; the 32×36 baseline rows are unaffected because there the `--cfg` matched.

**Re-running with an existing `exp.name` destroys the previous run.** `save_dir` is created with
`exist_ok=True` and the log `FileHandler` opens with `mode='w'`. The plan assigns unique names
for this reason.

**`--set` coerces the value to the type of the key's *existing* value.** If the key does not
exist, `old_value` is `None` and the value is stored as a **string** — so a typo in the dotted
path silently creates an inert string attribute instead of raising. Spelling matters.
