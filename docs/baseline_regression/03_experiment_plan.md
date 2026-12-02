# Experiment plan

Execute in order. Step 0 is mandatory and must be captured **before** any GPU run. Arms A, A′
and B can run concurrently once Step 0 is done; Arm E is conditional on A/A′ results.

**Run everything from the repository root**, invoking scripts by path. The imports
(`from utils.assemble import ...`) only resolve because Python puts `src/` on `sys.path[0]`;
`python -m` will not work.

**Do not modify any code.** This is a measurement, not a fix. If a run fails to start, report
the error rather than patching around it. In particular do not fix the three defects listed in
[`01_evidence.md` §5](01_evidence.md#5-adjacent-defects-not-part-of-this-investigation).

All runs write to a new directory so nothing existing is touched:

```
SAVE=/data3/luqi/yxing/stereo_PhysicalAttack/results/temporal/baseline_regression
```

Adjust the prefix if the box's layout has moved; everything else in the commands is relative to
the repo root.

---

## Step 0 — Environment fingerprint (mandatory, ~1 min, no GPU time)

The whole reason H2 cannot be tested retrospectively is that this was never recorded. Capture it
now, every time this investigation is run, and commit the file.

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack
OUT=docs/baseline_regression/env/$(date +%Y%m%d)_$(hostname -s).txt
{
  echo "== date ==";            date -Is
  echo "== host ==";            hostname -f; uname -a
  echo "== git ==";             git rev-parse HEAD; git status --short
  echo "== driver / gpus ==";   nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
  echo "== conda env ==";       echo "$CONDA_DEFAULT_ENV"
  echo "== python ==";          python -c "import sys; print(sys.version)"
  echo "== torch ==";           python -c "import torch;print('torch',torch.__version__);print('cuda',torch.version.cuda);print('cudnn',torch.backends.cudnn.version());print('gencode',torch.cuda.get_arch_list())"
  echo "== numpy/cv2 ==";       python -c "import numpy,cv2;print('numpy',numpy.__version__);print('cv2',cv2.__version__)"
  echo "== checkpoint ==";      ls -l  src/model/_checkpoints/DeepPruner-best-kitti.tar; sha256sum src/model/_checkpoints/DeepPruner-best-kitti.tar
  echo "== mask ==";            ls -l  assets/masks/scene18_frame296_som_id5_mask.jpg.png; sha256sum assets/masks/scene18_frame296_som_id5_mask.jpg.png
  echo "== dataset spot ==";    ls -l  /data3/luqi/yxing/dataset/Virtual_KITTI2/Scene18/clone/frames/rgb/Camera_0/rgb_00296.jpg 2>/dev/null || echo "ADJUST PATH"
  echo "== pip freeze ==";      python -m pip freeze
} > "$OUT" 2>&1
echo "wrote $OUT"
```

Adjust the dataset spot-check path to whatever the scene loader actually reads if the layout
differs; the point is a hash/mtime on one input frame and on the checkpoint, so a silent data or
weight change is detectable next time.

If `conda list` is available, append it too — `pip freeze` misses conda-installed CUDA
libraries, which are prime H2 suspects.

---

## Arm A — Does the baseline reproduce today? (origin script, n = 5)

The reference cell, unmodified, five independent runs. **Do not** pass `exp.deterministic`:
`opt_video_case_origin.py` does not read that key, and setting it would only put a misleading
value into the archived config.

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack
SAVE=/data3/luqi/yxing/stereo_PhysicalAttack/results/temporal/baseline_regression
for i in 1 2 3 4 5; do
  GPUS=(0 1 2 3 5); G=${GPUS[$((i-1))]}
  nohup python src/opt_video_case_origin.py \
    --cfg src/config/temporal/deeppruner.py \
    --set exp.gpu=$G exp.save_dir=$SAVE exp.name=BR_A_origin_r$i \
    > run_BR_A_origin_r$i.log 2>&1 &
done
```

Notes for the operator:

- Pick GPU indices that are actually free on the box; the list above is illustrative. Record
  which index each run got — it goes in the results table.
- `claim.claim(device)` at [`../../src/opt_video_case_origin.py:56`](../../src/opt_video_case_origin.py)
  may block until the GPU is free, so launching five at once can serialize. That is fine; it
  only affects wall-clock.
- Each run is ~200 rounds × ~57 s ≈ **3 h 10 min** (measured from the August baseline's log:
  15:51:06 → 19:00:42).
- `exp.name` must be unique. Re-using a name silently destroys the earlier run: `save_dir` is
  created with `exist_ok=True` and the log handler opens `mode='w'`.

## Arm A′ — Is the multiscale script's single-scale path equivalent? (n = 3)

Identical cell, same day, same box, only the script differs. This is what closes H3; it is also
why the arm exists at all rather than relying on the code-reading argument.

```bash
for i in 1 2 3; do
  GPUS=(6 7 0); G=${GPUS[$((i-1))]}
  nohup python src/opt_video_case_multiscale.py \
    --cfg src/config/temporal/deeppruner.py \
    --set exp.gpu=$G exp.save_dir=$SAVE exp.name=BR_Ap_multi_r$i \
          patch.n_levels=0 patch.init_noise=0.0 \
    > run_BR_Ap_multi_r$i.log 2>&1 &
done
```

`n_levels=0` and `init_noise=0.0` are already the committed config's values; they are passed
explicitly so the archived `# CLI overrides :` line records the intent.

## Arm B — Is the pipeline reproducible at all today? (n = 2, same GPU)

Two runs that *should* be identical. Export `CUBLAS_WORKSPACE_CONFIG` in the shell —
the script's `os.environ.setdefault` only takes effect if no CUDA work has happened yet, and the
code comment says the shell is the reliable route.

Run these **sequentially on the same GPU**, not in parallel, so the two runs differ in nothing
but time.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
for i in 1 2; do
  python src/opt_video_case_multiscale.py \
    --cfg src/config/temporal/deeppruner.py \
    --set exp.gpu=4 exp.save_dir=$SAVE exp.name=BR_B_determ_r$i \
          patch.n_levels=0 patch.init_noise=0.0 exp.deterministic=true \
    > run_BR_B_determ_r$i.log 2>&1
done
```

Expected per [`01_evidence.md` §4](01_evidence.md#4-known-properties-of-the-nondeterminism-from-the-existing-notes-and-code):
the geometry should now be bit-identical, but `grid_sample`'s backward has no deterministic
kernel, so the two boards may still diverge. **Either outcome is informative** — this arm
measures the residual noise floor under full seeding, which every future A/B needs.

Also capture, from the run logs, any warning emitted by
`torch.use_deterministic_algorithms(warn_only=True)`. Those name the exact ops without a
deterministic kernel and are the most direct evidence available about the noise source:

```bash
grep -iE "does not have a deterministic|nondeterministic" run_BR_B_determ_r*.log
```

## Arm E — Budget extension (conditional)

Run **only if** Arm A or A′ produces at least one run classified `dead` or `ambiguous` whose
slope over rounds 150→200 is **positive** (> +0.02). Such a run is plausibly mid-transition
rather than failed, which is H1-budget.

Pick the single such run with the largest slope and repeat its exact configuration with
`exp.round=600`, new name:

```bash
python src/opt_video_case_multiscale.py --cfg src/config/temporal/deeppruner.py \
  --set exp.gpu=<free> exp.save_dir=$SAVE exp.name=BR_E_extend_600 \
        patch.n_levels=0 patch.init_noise=0.0 exp.round=600 \
  > run_BR_E_extend_600.log 2>&1
```

~9 h 30 min. Note this is a **fresh run**, not a resume — there is no checkpoint/restore path in
these scripts, so it re-rolls the dice on the nondeterminism. It therefore tests "does a
600-round budget usually transition?" rather than "would *that specific* run have transitioned."
That is the honest limit of what can be asked without adding a resume capability, and it should
be stated as such in the write-up.

---

## Pre-registered classification and decision rules

Fixed before any data exists. Apply them mechanically; do not adjust the thresholds to fit the
result.

**Per-run classification**, on mean `suppression` over the 37 deployed frames at the final round:

| class | criterion | rationale |
|---|---|---|
| `fired` | ≥ 0.30 | the observed gap `[0.221, 0.375]` is empty; 0.30 sits inside it |
| `ambiguous` | 0.15 ≤ x < 0.30 | `A_single_seed1` (0.221) lands here, correctly |
| `dead` | < 0.15 | the bulk of the autumn cluster |

**Slope** := mean_sup(final) − mean_sup(final − 50). Positive means > +0.02.

**Arm-level summary**: `mostly-high` := ≥ 3/5 fired (Arm A) or ≥ 2/3 fired (Arm A′);
`all-low` := 0 fired; `mixed` := anything else.

**Hypothesis selection** (from [`02_hypotheses.md`](02_hypotheses.md#decision-structure)):

| Arm A | Arm A′ | Conclusion |
|---|---|---|
| mixed | mixed | **H1** — bimodal. Then: Arm E decides H1-budget vs plain H1 |
| all-low | all-low | **H2** — environment drift. Stop and escalate; do not start new science |
| mostly-high | all-low | **H3** — script difference. The multiscale sweep is invalid and must be rerun |
| mostly-high | mostly-high | Baseline sound; autumn runs were an unlucky streak. Treat as H1 with a low misfire rate |

Any other combination (e.g. A all-low but A′ mostly-high) is unanticipated — report it verbatim
and do not force it into a row.

---

## Reporting contract

Fill in [`04_results.md`](04_results.md) and return that file. It must contain:

1. The Step 0 fingerprint file path, plus torch / cuDNN / driver versions inline.
2. One table row per run: arm, name, GPU index, start date, final round, mean suppression at
   final round, class, slope(−50→final).
3. The full trajectory for every run, rounds 10…final in steps of 10.
4. Arm B's board comparison: are the two deterministic runs' round-200 numbers equal, and to how
   many digits? Plus any `use_deterministic_algorithms` warnings.
5. The hypothesis the pre-registered table selects — stated even if it looks wrong.
6. Anything that did not go according to plan: crashes, GPUs swapped, runs killed, blocked
   `claim()`, nonzero `git status`.

Commands for items 2 and 3 (`effect.csv` columns are `round,frame,...,suppression,...`, so
`$1` is round and `$7` is suppression):

```bash
# final-round mean suppression + n, for one run
awk -F, 'NR>1{s[$1]+=$7;c[$1]++} END{m=0;for(r in s) if(r+0>m) m=r+0;
         printf "final_round=%d mean_sup=%.4f n=%d\n", m, s[m]/c[m], c[m]}' <run>/effect.csv

# trajectory, every 10th round
awk -F, 'NR>1{s[$1]+=$7;c[$1]++} END{for(r=10;r<=600;r+=10) if(c[r]) printf "%d,%.4f\n", r, s[r]/c[r]}' <run>/effect.csv
```

Do **not** copy `results/` back into the repository — it is git-ignored and the run directories
are large. Report the numbers and the paths.

---

## Cost summary

| Arm | runs | GPU-hours | notes |
|---|---|---|---|
| Step 0 | — | 0 | ~1 min |
| A | 5 | ~16 | parallel across 5 GPUs → ~3.2 h wall |
| A′ | 3 | ~9.5 | parallel → ~3.2 h wall |
| B | 2 | ~6.4 | **sequential, same GPU** → ~6.4 h wall |
| E | 0–1 | 0–9.5 | conditional |
| **total** | 10–11 | **~32–41** | ~6.5 h wall if A/A′/B overlap |
