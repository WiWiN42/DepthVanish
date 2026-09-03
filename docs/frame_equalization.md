# Making Every Frame Count: Per-Frame Gradient Equalization

**What this document is for.** The temporal attack optimizes *one* board against *many*
frames of a driving clip. Those frames are not equally loud: the patch is large and close in
some, small and distant in others, and the gradient each frame contributes scales sharply
with that. Left alone, a handful of near frames write the board and the rest are along for
the ride — which is exactly the failure mode we are trying to fix, since stability over the
window *is* the goal.

This note explains what was measured, why the obvious analytic fixes do not work, what the
implemented strategy actually does, and what it does and does not buy. It is the companion to
[`patch_scale_design.md`](patch_scale_design.md): that document is about the *physics* of why
far frames are hard, this one is about the *optimization* of not letting near frames drown
them out.

Everything here is measured on scene-18 / frame-296 / id-5, from
`results/temporal/probing/*_GRADPROB/` (30 rounds of instrumentation, no intervention) and
`results/temporal/distance/*_{EQUALIZED,UNEQUALIZED}/` (200 rounds, the A/B; run-to-run variance
and the sample size behind that A/B follow the rule in
[`reproducibility_calibration.md`](reproducibility_calibration.md)). §7's finding that frames make
near-orthogonal demands on the board is the direct motivation for the proposed extension in
[`multiscale_mixture.md`](multiscale_mixture.md).

---

## 1. Background: what one round does

A round of `opt_video_case_origin.py` looks like this:

```
   _unit  (32 x 36, the only tensor with gradients)
     |  tiled 4 x 5, + 0.5
     v
   opt_board  (3 x 128 x 181, values in [0,1])          <-- built ONCE per round
     |
     |  rendered into frame 270, 271, 272, ... 306       (37 frames in the window)
     v
   37 perturbed stereo pairs -> 37 disparity predictions -> 37 loss terms
     |
     |  each frame's loss pushes back on opt_board, then through the tiling onto _unit
     v
   one Adam step
```

The per-frame loss is `regional_mean_square_error`, written `mse_i` below: the mean squared
predicted disparity inside frame `i`'s patch mask. Driving it to zero is the attack. The
historical code added all 37 of them into one total loss `L`,

```
L  =  Σ_i mse_i   +   N · ( α · entropy(board) + γ · TV(board) )
```

and called `L.backward()`. That is the "plain sum", or **unequalized**, path — still available
by leaving `exp.equalize_frames` unset, and the baseline every result below is measured
against. (`α` and `γ` are the entropy and total-variation weights; the stray factor of `N` on
them is a bug discussed in §6.)

The problem is the innocent-looking `Σ_i`. **Summing gradients weights each frame by its own
gradient magnitude** — and those magnitudes turn out to be wildly unequal, for reasons that
have nothing to do with which frames matter.

---

## 2. Symbols

Throughout, `‖x‖` is the Euclidean (L2) norm: the square root of the sum of squares over
every entry of `x`. When `x` is a gradient on the board, that is 3 × 128 × 181 = **69,504**
numbers reduced to one. It measures *how large* the gradient is, saying nothing about *where*
on the board it points.

**The objects being optimized**

| Symbol | Meaning | Shape / range |
|---|---|---|
| `_unit` | the tensor Adam actually updates — the only leaf with gradients | 3 × 32 × 36, values in `[−0.5, 0.5]` |
| `opt_board` | `_unit` tiled 4 × 5 and shifted by `+0.5`; what gets rendered | 3 × 128 × 181, values in `[0, 1]` |

**The deployment window**

| Symbol | Meaning | Unit | Value here |
|---|---|---|---|
| `N` | number of frames the patch is optimized over | — | 37 (frames 270–306) |
| `i` | index of one frame within that window | — | — |
| `Z` | camera-to-surface distance in frame `i` | m | 3.1 – 14.5 |

**Per-frame quantities** (all measured, all logged to `grad_norms.csv`)

| Symbol | Meaning | Unit | Range across the window |
|---|---|---|---|
| `mse_i` | frame `i`'s data-term loss — mean squared predicted disparity in the patch | px² | 7.6e2 – 7.7e3 |
| `d_i` | mean ground-truth disparity over the patch in frame `i` | px | 26.7 – 125.4 |
| `A_i` | patch area in frame `i` | px | 3,500 – 34,839 |
| `g_i` | `∂mse_i / ∂opt_board` — **frame `i`'s vote** on how the board should change | — | the quantity in question |
| `‖g_i‖` | how *loudly* frame `i` votes | — | spans 103–462× within one round |
| `ĝ_i` | `g_i / ‖g_i‖` — **what frame `i` asks for**, with loudness removed | — | unit length by construction |
| `k` | fitted exponent in `‖g_i‖ ∝ d_i^k` | — | 2.25 – 3.72, model-dependent |

**Aggregation across frames**

| Symbol | Meaning | Where it appears |
|---|---|---|
| `g_data` | the accumulated data-term gradient actually applied this round | `board_grad` (equalized) / `board_grad_raw` (plain sum) |
| `g_reg` | regularizer gradient, `α·∂entropy + γ·∂TV` | built once per round |
| `α`, `γ` | entropy and total-variation loss weights | `cfg.model.loss.alpha` / `.gamma` |
| `g_total` | `g_data + g_reg` — what Adam receives | the single `opt_board.backward()` |
| `s` | rescale restoring the plain sum's magnitude after normalization | logged as `rescale s=`, ~5e2–6e2 |
| `frame_weight` | deliberate per-frame prioritization hook, held at `1.0` | in the frame loop |
| `‖Σĝ‖` | **frame agreement** — how aligned the 37 asks are | logged; `√N`=6.08 random, `N`=37 perfect |
| `c̄` | mean pairwise cosine between the `ĝ_i`, derived from `‖Σĝ‖` | §7 |

**Reported metrics** (per-frame suppression at the final round, §8)

| Symbol | Definition |
|---|---|
| `suppression` | `1 − mean(predicted disparity) / mean(true disparity)` over the patch; 0 = no effect, 1 = pushed to infinity |
| `mean` | average suppression over the 37 frames — measures *total* effect |
| `worst` | minimum suppression over the window — the single weakest frame |
| `p10` | 10th-percentile suppression — the honest "does it hold up across the window" number |
| `dead` | fraction of frames with suppression < 0.05 — frames the attack simply fails on |
| `fire` | fraction of frames with suppression > 0.33 — frames the attack clearly wins |
| `≥9 m` | mean suppression restricted to the far half of the window |

---

## 3. The imbalance, measured

`exp.log_grad_norm=True` records `(frame, d_i, A_i, mse_i, ‖g_i‖)` every round. Over 30
probing rounds, per-round medians:

| model | `max/min ‖g_i‖` | `p95/p5 ‖g_i‖` | fitted `k` in `‖g_i‖ ∝ d_i^k` | share of update held by the 5 loudest of 37 |
|---|---|---|---|---|
| aanet | 312× | 115× | 2.25 | **45 %** |
| deeppruner | 103× | 66× | 2.34 | **75 %** |
| psmnet | 462× | 175× | 3.72 | **62 %** |

A fair share for 5 frames out of 37 is 13.5 %. Instead, five frames — always the nearest
ones — carry between a half and three quarters of every update. The other 32 frames are
rounding error. The optimizer is not solving the temporal problem at all; it is solving the
near-field problem and hoping the result generalizes backwards down the window.

This is the mechanism behind the numbers in `patch_scale_design.md`: it is not only that far
frames are physically harder to attack, it is that they were never really being optimized.

---

## 4. Why no analytic normalizer works

The obvious fix is to divide out the cause. Two candidates present themselves — disparity
squared (the loss is quadratic in disparity, and disparity goes as `1/Z`) and patch area
(more pixels, more loss). Both are wrong, and measurably so. Residual `max/min` after
dividing:

| divide `‖g_i‖` by | aanet | deeppruner | psmnet |
|---|---|---|---|
| nothing | 312× | 103× | 462× |
| `d_i²` | 87× | 49× | 149× |
| `A_i` | 91× | 63× | 150× |
| `d_i² · A_i` | 176× | 126× | **100×** |

Three things to read off this table:

1. **Nothing gets close to 1×.** The best single correction still leaves 49–149× spread.
2. **Correcting for both is worse than correcting for one** on two of three models. `d_i` and
   `A_i` are not independent causes — both scale as `1/Z` and `1/Z²` respectively off the same
   distance, so dividing by both double-counts. (They decouple only where near-field clipping
   truncates the patch; see `patch_scale_design.md` §6.)
3. **The exponent is not a constant.** `k` ranges 2.25 to 3.72 across models. It is a property
   of the victim network's sensitivity curve, not of the geometry, so there is no formula to
   write down in advance.

And the residual is not even stable within a run — the same `‖g_i‖/d_i²` spread, measured at
the start and end of the probing run:

| model | residual `‖g_i‖/d_i²` at first probed round | at last | drift |
|---|---|---|---|
| aanet | 19× | 100× | 5.2× |
| deeppruner | 9× | 120× | 14.0× |
| psmnet | 43× | 88× | 2.1× |

So a normalizer calibrated at round 10 is wrong by an order of magnitude by round 300. Any
fixed analytic weight is fitting a moving target.

**Conclusion: normalize the measurement, not a model of it.** We already compute `‖g_i‖`
exactly, every round, for free. Use it.

---

## 5. The strategy

### 5.1 What "equal contribution" has to mean

Frames do not contribute to the board directly — they contribute *gradients*. So "frame `i`
gets an equal say" has to be a statement about `g_i`. Concretely, in the plain sum the share
of the round's update attributable to frame `i` is

```
share_i  =  ‖g_i‖ / Σ_j ‖g_j‖
```

and the target is `share_i = 1/N = 2.70 %` for every frame. That is the whole specification.
Everything below is how to hit it.

(Strictly, `share_i` is frame `i`'s share of the round's total *gradient mass*. It equals its
share of the resulting update only when the frames point the same way, and §7 shows they very
nearly do not. But mass is what the sum actually apportions, and it is what equalization
directly controls — the disagreement is a separate problem, taken up in §9.)

### 5.2 The key observation: a gradient carries two separable things

Any `g_i` splits into a magnitude and a direction:

```
g_i  =  ‖g_i‖  ·  ĝ_i
        ~~~~~~     ~~~
        how loudly  what it
        frame i     actually
        votes       asks for
```

`ĝ_i` is a unit-length vector in the 69,504-dimensional board space. It encodes *which board
pixels to change and in which direction* — frame `i`'s opinion about what the board should
look like. `‖g_i‖` encodes only *how strongly* that opinion is expressed.

Here is the crux. **Distance corrupts the magnitude, not the direction.** A frame at 14 m sees
a small, dim, low-resolution patch, so its loss is small and its gradient is faint — but its
opinion about what the board should be is no less legitimate than the near frame's. It is
being outvoted for a reason that has nothing to do with the merit of its request.

So: **keep every `ĝ_i`, discard every `‖g_i‖`.**

```
plain sum:     g_data  =  Σ_i  ‖g_i‖ · ĝ_i        (loud frames dominate)
equalized:     g_data  =  Σ_i           ĝ_i        (one frame, one vote)
```

### 5.3 What this does, on real numbers

Round 30 of the deeppruner probing run, five of the 37 frames:

| frame | `d_i` (px) | `A_i` (px) | `‖g_i‖` | share under the sum | share under equalization | change |
|---|---|---|---|---|---|---|
| 306 | 125.4 | 28,359 | 3.79e2 | **10.74 %** | 2.70 % | 3.97× → 1× |
| 305 | 116.5 | 28,359 | 4.02e2 | **11.39 %** | 2.70 % | 4.21× → 1× |
| 288 | 50.1 | 12,214 | 1.70e1 | 0.48 % | 2.70 % | 0.18× → 1× |
| 271 | 27.6 | 3,696 | 1.28e1 | **0.36 %** | 2.70 % | 0.13× → 1× |
| 270 | 26.7 | 3,500 | 1.57e1 | 0.44 % | 2.70 % | 0.16× → 1× |

Frame 305 had **32× more say** in the board than frame 271. Not because it was a more
important frame, but because it was 4× closer. After equalization they are equal, by
construction, every round.

### 5.4 The rule, and why it is not a new mechanism

The natural first instinct is to rescale the *loss* instead: divide `mse_i` by some per-frame
constant `c_i` chosen to cancel the distance effect. That instinct is right, and it is worth
seeing that equalization **is exactly that**:

```
if   loss_i = mse_i / c_i        then   ∂loss_i/∂board = g_i / c_i
set  c_i = ‖g_i‖                 and    ∂loss_i/∂board = ĝ_i
```

So this is not a different technique from loss reweighting — it is loss reweighting with the
**correct** coefficient. §4 showed that every *guessed* `c_i` (`d_i²`, `A_i`, `d_i²·A_i`) is
wrong by 49–176× and drifts by up to 14× during a run. The measured `‖g_i‖` is not a guess:
it is the exact coefficient, recomputed from scratch every round at no extra cost, because
autograd has to produce `g_i` anyway.

That is the entire idea. Three failure modes of the analytic approach — wrong functional form,
model-dependent exponent, drift over training — all vanish together, because nothing is being
modelled.

The algorithm per round:

```
board_grad     = 0                          # accumulator: the equalized sum
board_grad_raw = 0                          # accumulator: the plain sum, kept for its norm only

for each frame i in the window:
    render the board into frame i, run the stereo model, compute mse_i
    g_i = autograd.grad(mse_i, opt_board)   # stops at opt_board; frees frame i's graph
    board_grad     += frame_weight * g_i / ‖g_i‖        #  <-- one frame, one vote
    board_grad_raw += g_i                               #  <-- for §6 only

s = ‖board_grad_raw‖ / ‖board_grad‖                     # restore magnitude, see §6
opt_board.backward(gradient = s * board_grad + g_reg)   # one traversal of the shared trunk
optimizer.step()
```

`frame_weight` is left at `1.0` on purpose. It keeps *scale correction* (this section) and
*deliberate prioritization* (a curriculum, a far-frame bias, a pred/GT-ratio reweighting)
as separately tunable concerns. If you later want to over-weight far frames, that belongs
here, layered on top of a clean uniform baseline rather than tangled into the normalization.

### 5.5 Where the cut is taken, and why it matters

`autograd.grad(mse_i, opt_board)` stops at `opt_board` rather than continuing to `_unit`.
Three practical reasons:

- **Direction is only meaningful before the tiling.** `_unit` is shared by all 20 tiles, so a
  gradient there is already summed over tiles and over spatial position. `opt_board` is the
  last point at which a frame's spatial ask is still legible — and it is the direction of that
  ask we are trying to preserve.
- **Memory is unchanged.** Cutting at `opt_board` frees frame `i`'s render-and-forward branch
  immediately, exactly as `loss.backward()` would. Peak memory is identical to the plain path.
- **The shared trunk is traversed once.** Everything below `opt_board` — the tiling, the pad,
  the `+0.5` — is identical for all 37 frames. Walking it once at the end of the round costs
  one traversal instead of 37.

---

## 6. Putting the magnitude back

Normalizing threw away the overall scale, and that scale cannot simply be left where it lands.
Measured on the deeppruner run: the plain sum has norm ≈ 4.6e3, while `‖Σĝ‖ ≈ 7`. Accumulating
bare unit vectors would shrink the data gradient by roughly **660×**.

Why that matters is specifically about Adam. Adam normalizes per-coordinate, so a global
rescale of `g_total` largely washes out — but `g_reg` is added **before** Adam sees anything.
Shrinking only the data half by 660× would silently multiply the regularizers' relative
influence by 660×, changing the character of the board through a side effect of normalization
rather than a decision. Board contrast collapsing for exactly this kind of reason is what
produced the uniform-grey regression earlier in this project.

So the magnitude is restored deliberately:

```
s = ‖ Σ_i g_i ‖  /  ‖ Σ_i ĝ_i ‖
```

which makes `‖s · Σĝ‖` **exactly** the norm the plain sum would have had. Equalization then
changes only the *direction* of the update — which is the entire intent — and the data-versus-
regularizer balance is left untouched.

The tempting alternative `s = median(‖g_i‖)` lands 3–5× away from that target, because the
plain sum's norm is dominated by precisely the loud frames the median exists to ignore.

### The regularizer count

The summed path built `entropy` and `TV` *inside* the frame loop, so they entered the total
`N` times while each data term entered once — an accidental `×37` inflation of `α` and `γ`.
The equalized path builds them once per round, outside the loop, restoring the semantics
`opt_case.py` had when it produced the original binary patterns.

> **Footnote, and it matters.** This fix is correct but currently inconsequential. At
> `α=0.1, γ=10` the regularizer gradient is ~0.003 % of the data gradient, so whether it is
> counted once or 37 times changes nothing measurable. The binary structure in these boards
> comes from the data term and the `lp_projection` box constraint on `_unit`, not from the
> entropy prior. See [`patch_scale_design.md` §10](patch_scale_design.md) before tuning either
> weight.

---

## 7. The diagnostic that came free: frame agreement

`‖Σĝ‖` is logged every round and is worth reading on its own. Because each `ĝ_i` is unit
length, the norm of their sum measures how much the frames *want the same thing*:

- `‖Σĝ‖ = N = 37` — all 37 frames demand an identical board update.
- `‖Σĝ‖ ≈ √N = 6.08` — the frames are mutually orthogonal; each is asking for something
  unrelated, and the sum is a random walk.
- `‖Σĝ‖ → 0` — the frames actively cancel.

Converting to a mean pairwise cosine via `‖Σĝ‖² = N + N(N−1)·c̄`:

| model | `‖Σĝ‖` round 1 | round 200 | `c̄` round 1 | `c̄` round 200 |
|---|---|---|---|---|
| aanet | 6.80 | 6.99 | 0.0069 | 0.0089 |
| **deeppruner** | 6.93 | **10.41** | 0.0083 | **0.0536** |
| psmnet | 7.59 | 7.29 | 0.0155 | 0.0121 |

All three start indistinguishable from random. Only **deeppruner** develops real consensus,
and it is the only model that shows a phase transition rather than a uniform lift in §8 —
the two observations are the same event seen from two sides. When agreement stays at the
random-walk floor, no aggregation rule will save you: the frames genuinely disagree about
what the board should be, and equalization can only make that disagreement *fair*, not
resolve it. That is the argument for multi-resolution parameterization, where different
frames can be served by different levels rather than fighting over the same pixels.

---

## 8. Does it work? The 3/3 ablation

Same config, same 200 rounds, `exp.equalize_frames` the only difference. Per-frame
suppression at round 200: `dead` = fraction of frames below 0.05, `fire` = fraction above
0.33, `≥9 m` = mean suppression over the far half of the window.

| model | arm | mean | worst | p10 | dead ↓ | fire ↑ | ≥9 m |
|---|---|---|---|---|---|---|---|
| aanet | summed | 0.201 | −0.025 | −0.018 | 0.43 | 0.27 | +0.076 |
| aanet | **equalized** | **0.291** | **−0.001** | **+0.061** | **0.08** | **0.35** | **+0.175** |
| deeppruner | summed | 0.132 | −0.018 | −0.012 | 0.65 | 0.19 | +0.039 |
| deeppruner | **equalized** | **0.447** | **+0.039** | **+0.281** | **0.03** | **0.84** | **+0.343** |
| psmnet | summed | 0.157 | −0.062 | −0.048 | 0.51 | 0.24 | −0.025 |
| psmnet | **equalized** | **0.217** | **−0.039** | **−0.011** | **0.16** | **0.14** | **+0.108** |

**Every stability metric improves on all three models.** Dead frames fall 0.43→0.08,
0.65→0.03, 0.51→0.16. `p10` — the tenth-percentile frame, the honest measure of "does this
hold up across the window" — improves on all three. Far-field suppression roughly doubles on
aanet and deeppruner and flips sign on psmnet.

Two honest caveats on this table:

- **`fire` drops on psmnet** (0.24 → 0.14). Equalization redistributes; it does not create
  effect. On a model where the far frames cannot be strongly attacked at any weighting, the
  near frames give up peak effect and the far frames still do not fire. Mean is up, worst is
  up, but fewer frames clear the 0.33 bar. That is the trade, and it is the correct trade for
  a stability objective — but it is a trade.
- **psmnet's worst frame is still negative** (−0.039). Equalizing influence does not make an
  unattackable frame attackable.

deeppruner is the outlier in the other direction: worst-case turns *positive*, `p10` reaches
0.281, and 84 % of frames fire. Its summed arm never transitions at all (mean 0.094 → 0.132
over the whole run). This is why deeppruner is the pilot model for downstream sweeps.

---

## 9. What equalization does not do

**It equalizes influence, not effect.** Every frame now gets an equal vote on the board. That
says nothing about whether the frame is winnable. At 15 m a 32×36 unit renders to roughly
12×13 px and its high-frequency content is simply gone — no gradient weighting recovers
information the imaging pipeline destroyed. That is a resolution problem, and it is the
subject of `patch_scale_design.md`.

**It does not resolve disagreement.** §7 shows the frames are near-orthogonal in what they
ask for. Equalization makes the compromise fair; it does not make it good. A board that must
satisfy 37 near-orthogonal demands with 32×36 free parameters is over-subscribed, which is
the case for multi-resolution parameterization rather than more clever aggregation.

**It does not touch printability.** Suppression here is measured on the continuous-valued
board. Hard-thresholding the round-200 deeppruner board at 0.5 destroys ~81 % of the effect
(0.4317 → 0.0819). Equalization neither causes nor fixes that; it is a separate axis, under
investigation via the α/γ sweep.

**It costs one extra graph traversal per round** — negligible against 37 stereo forward
passes — and nothing in peak memory.

---

## 10. Where this lives in the code

| What | Where |
|---|---|
| Enable | `exp.equalize_frames = True` in `src/config/temporal/*.py` |
| Instrument only (no intervention) | `exp.log_grad_norm = True` → `grad_norms.csv` |
| Per-frame direction extraction | `src/opt_video_case_origin.py`, in the frame loop |
| Rescale, regularizer, single backward | `src/opt_video_case_origin.py`, after the frame loop |
| Agreement + `data:reg` logging | the `[Round NNN] equalized:` and `regularizer split` lines |
| Imbalance summary table | the `Gradient balance` block at the end of each round |

The unequalized path is preserved verbatim under the `else` branch, so the A/B remains
runnable and old runs stay reproducible.
