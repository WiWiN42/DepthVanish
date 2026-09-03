# A Multi-Scale Texture Mixture, Adapted from Adversarial Blur Attack (ABA)

**What this document is for.** [`frame_equalization.md`](frame_equalization.md) shows the 37
frames in a deployment window make near-orthogonal demands (mean pairwise cosine 0.008) on the
single 1,152-parameter board tile — equalization makes that competition fair, but does not
resolve it. [`patch_scale_design.md`](patch_scale_design.md) shows the resolution problem: far
frames lose high-frequency content to minification before the loss ever sees it. This note
adapts a construction from Adversarial Blur Attack (ABA) — accumulating multiple images with
learned per-pixel weights — into a multi-scale texture mixture, so different frames can be
served by different resolution levels instead of fighting over the same pixels.

**Status.** Implementation complete and unit-verified; not yet run against a full sweep.

Reference: Guo et al., *Learning to Adversarially Blur Visual Object Tracking*, ICCV 2021
(arXiv 2107.12085), §3.1.

---

## 1. What was taken, and what was not

### 1.1 ABA's construction

ABA does not optimize a texture; it optimizes the *rendering transform*. Given two adjacent
frames $\mathbf{I}_{t-1}, \mathbf{I}_t$ and the optical flow $\mathbf{U}_t$ between them, it splits the flow into $N-1$
sub-motions with pixel-wise ratios $\mathcal{W}_t = \{\mathcal{W}^i_t\}$,

**(A1)**
$$\mathbf{U}^i_t = \mathcal{W}^i_t \odot \mathbf{U}_t,
\qquad \text{subject to}\quad \sum_{i=1}^{N-1} \mathcal{W}^i_t[\mathbf{p}] = 1 \;\; \forall \mathbf{p}$$

synthesizes `N` instant images $\mathbf{I}^i_t$ by warping along partial sums of those sub-motions, and
accumulates them with pixel-wise weights $\mathcal{A}_t = \{\mathcal{A}^i_t\}$,

**(A2)**
$$\hat{\mathbf{I}}_t = \sum_{i=1}^{N} \mathcal{A}^i_t \odot \mathbf{I}^i_t,
\qquad \text{subject to}\quad \sum_{i=1}^{N} \mathcal{A}^i_t[\mathbf{p}] = 1 \;\; \forall \mathbf{p}$$

Both parameter groups are trained against the tracking objective, parameterized as offsets from
the physically-normal values $\mathcal{W}_{\text{norm}} = 1/(N-1)$ and
$\mathcal{A}_{\text{norm}} = 1/N$, with the simplex constraint on $\mathcal{W}$ enforced by a
softmax and a regularizer
$\mathcal{L}_{\text{natural}} = \sum_i \lVert \mathcal{A}^i_t - \mathcal{A}^i_{\text{norm}} \rVert_2$
holding the result near plausible blur.

Their ablation (Table 4) is the load-bearing evidence: *Norm-Blur*, which uses both groups at
their physical values, causes a 1.2 success-rate drop — nothing. The full attack causes 31.2. The
entire effect lives in the learned deviation, and removing $\mathcal{A}$ costs far more than removing $\mathcal{W}$
(28.1 → 5.5 versus → 24.9 for their one-step variant).

### 1.2 The structural correspondence

| | ABA | this work |
|---|---|---|
| things being combined | $N=17$ instant images $\mathbf{I}^i_t$ | $L$ level textures $u_l$, nearest-upsampled to unit resolution |
| combination weights | accumulation weights $\mathcal{A}^i_t[\mathbf{p}]$ | mixture weights $A_l[p]$ |
| constraint | $\sum_i \mathcal{A}^i_t[\mathbf{p}] = 1$, softmax | $\sum_l A_l[p] = 1$, softmax |
| second parameter group | motion ratios $\mathcal{W}_t$, which *shape* the $\mathbf{I}^i_t$ | the level textures $u_l$ themselves |
| domain of the weights | image pixels, re-solved per frame | **board pixels, shared across all 37 frames** |

The last row is the one adaptation that is forced. ABA's $\mathcal{A}^i_t$ is re-estimated for every frame;
ours must live on the patch and be identical in every frame, or the result is not a single
physical object. So the mixture is defined on the *unit*, not on the image.

### 1.3 The adopted construction

Let $u_l \in [-0.5,\,0.5]^{C \times h_l \times w_l}$ for $l = 1,\dots,L$ be the level textures,
$\varphi_l$ the nearest-neighbour map from a unit pixel $p$ to its level-$l$ coordinate, and
$m \in \mathbb{R}^{L \times h_L \times w_L}$ the mixture logits. Then

**(1)**
$$A_l[p] \;=\; \operatorname{softmax}_l\!\left( \frac{m_l[p]}{\tau} \right),
\qquad A_l[p] \ge 0, \quad \sum_{l=1}^{L} A_l[p] = 1$$

**(2)**
$$\mathrm{unit}[p] \;=\; \sum_{l=1}^{L} A_l[p] \cdot u_l\!\left[\varphi_l(p)\right]$$

**(3)**
$$\mathrm{board} = \operatorname{tile}(\mathrm{unit},\, 4\times 5), \qquad
\mathrm{opt\_board} = \mathrm{board} + 0.5$$

$\{u_l\}$ and $m$ are optimized jointly; $\tau$ (`mix_temp`) sets how winner-take-all the
selection is. With $L = 4$ on a $32\times36$ unit the levels are
$(4,5),\,(8,9),\,(16,18),\,(32,36)$ — 1,532 texture parameters plus 4,608 mixture parameters,
against 1,152 for the single tensor.

### 1.4 Why the simplex constraint, specifically

Three reasons, in increasing order of importance.

**(a) The box constraint is preserved for free.** Because the weights are non-negative and sum to
one, (2) is a *convex* combination, so

$$u_l \in [-0.5,\, 0.5]\;\; \forall l \quad \Longrightarrow \quad \mathrm{unit} \in [-0.5,\, 0.5]$$

The existing L∞ projection can therefore act on each level independently and needs no analogue on
the mixture. Verified adversarially (levels pinned at $\pm0.5$, logits drawn at $\sigma = 3$): the assembled
unit lands in exactly $[-0.5000,\, 0.5000]$.

**(b) Softmax makes it unconstrained.** The constraint in (1) holds by construction, so no
projection or renormalization step enters the optimization loop.

**(c) It makes the levels compete rather than superpose.** This is the substantive reason. An
unconstrained multi-scale sum $\mathrm{unit} = \sum_l \operatorname{up}(u_l)$ is not a structural
change at all — the upsampling operators are linear and share a codomain, so that sum spans
exactly the same set of boards as a single $32\times36$ tensor. It is a reparameterization, not a
richer model. With $\sum_l A_l[p] = 1$, weight given to the coarse level at pixel $p$ is weight
*taken from* the fine level. The optimizer is forced to make an allocation decision per pixel rather than simply adding
another additive term.

**An honest limit on this claim:** the mixture does not expand what can be represented either.
Any board reachable by (2) is reachable by a single $32\times36$ tensor. What changes is the
*parameterization geometry* — which solutions are easy to reach, and how each frame's gradient is
distributed — not the reachable set. The argument for it is therefore an optimization argument,
made next, not an expressiveness argument.

### 1.5 Why per-pixel rather than one weight per level

A global weight per level would be $L$ numbers. ABA makes the same choice we do — spatially varying
weights — because their blur is spatially variant. Ours is per-pixel because the frames disagree
*spatially*: a far frame needs coarse structure across the whole tile, while a near frame may want
fine detail in some regions and flat areas in others. A single scalar per level would force one
compromise for the entire tile, which is the hand-set hyperparameter the design exists to remove.

### 1.6 What this does to the gradients — the actual reason

Differentiating (2), the gradient reaching a level-`l` coordinate `q` is

**(4)**
$$\frac{\partial \mathcal{L}}{\partial u_l[q]}
\;=\; \sum_{p \,:\; \varphi_l(p) = q} A_l[p] \cdot
\frac{\partial \mathcal{L}}{\partial\, \mathrm{unit}[p]}$$

For a level with block size $b_l = 32/h_l$, the sum in (4) runs over $b_l^2$ unit pixels. **A coarse
level's gradient is therefore a box-filtered — that is, low-pass — version of the unit gradient,
while the finest level receives it unfiltered.** The pyramid performs an implicit frequency
decomposition of every frame's gradient, at no cost.

This is what connects the construction to the measured problem.
[`frame_equalization.md`](frame_equalization.md) and
[`patch_scale_design.md`](patch_scale_design.md) established that the 37
frames make near-orthogonal demands (mean pairwise cosine 0.008) on a single 1,152-parameter
tile, and that far frames lose their high-frequency content to minification —
at 15 m a $32\times36$ unit renders to roughly $12\times13$ px. A far frame's gradient is therefore
*intrinsically* low-frequency, and a near frame's is not. Under (4) they route to different levels
automatically: the far frames' demand accumulates on the coarse coordinates, the near frames' on
the fine ones, and they stop competing for the same parameters. No curriculum, no per-frame
weighting, no hand-chosen split.

The mixture logits close the loop. With $A$ from (1),

**(5)**
$$\frac{\partial \mathcal{L}}{\partial m_l[p]}
\;=\; \frac{1}{\tau}\, A_l[p]
\Big( u_l\!\left[\varphi_l(p)\right] - \mathrm{unit}[p] \Big)
\frac{\partial \mathcal{L}}{\partial\, \mathrm{unit}[p]}$$

Both were verified against autograd: (4) matches exactly, (5) to $1.3\times10^{-7}$. Equation (5)
reads directly: level $l$ gains weight at pixel $p$ exactly when its own value sits on the
side of the current blend that the loss wants to move toward, scaled by how much weight it already
holds. Levels that are already pulling the right way are promoted; levels that disagree with the
blend are demoted. The allocation in 1.4(c) is thus decided by measured agreement with the
objective, not by a prior.

### 1.7 What was not adopted

**JAMANet / one-step prediction (their §3.3).** ABA needs it because it attacks a real-time
tracker online and must re-solve $\mathcal{W}_t,\, \mathcal{A}_t$ every frame; OP-ABA at 10 iterations drops SiamRPN++
from 70 to 6.8 FPS. Our patch is a single fixed physical object optimized offline. There is
nothing to amortize.

**The naturalness loss (their Eq. 6),**

$$\mathcal{L}_{\text{natural}} = \sum_{i=1}^{N} \big\lVert \mathcal{A}^i_t - \mathcal{A}^i_{\text{norm}} \big\rVert_2$$

This pulls the parameters toward a baseline that is *benign by construction* — their Norm-Blur control causes a
1.2 drop. Transposed to our problem, the corresponding baseline is the binarized board, and
[`patch_scale_design.md` §9-11](patch_scale_design.md) measure that board at
**−0.02 to +0.12 suppression across $u_{px}$ 13–45** — likewise benign, and
that is precisely the failure. Adding an L2 pull toward it is structurally the same move as the
entropy penalty in [`patch_scale_design.md` §11](patch_scale_design.md), which has already been shown to drive the attack to 0.040–0.070. The analogy
transfers; the desirability does not.

**Their offset parameterization** ($\mathcal{A}_t = \mathcal{A}_{\mathrm{norm}} + \mathcal{A}_{\mathrm{off}}$)
is adopted only in the trivial sense that zero logits give the uniform mixture $A_l = 1/L$, so a run begins at an unbiased blend. We do
not regularize toward it, for the reason just given.

---

## 2. Implementation status *(complete, not yet run)*

All code is in place and verified. Two invariants were established by test rather than assumed:

- **Bit-identical initialization.** Zero textures plus zero mixture logits give a uniform softmax
  and an assembled unit identical to the historical single tensor. Any divergence between a
  single-scale and multi-scale run is the parameterization, not the initialization.
- **The L∞ box constraint survives for free.** A convex combination of levels in `[−0.5, 0.5]` is
  itself in `[−0.5, 0.5]` — verified adversarially with levels pinned at ±0.5 and random logits.
  Clamping acts per level; the mixture logits need no projection.

| item | detail |
|---|---|
| `src/utils/assemble.py` | `DPABoard` gains `levels`, `mix_temp`, `init_noise`, `init_seed`; all default to historical behaviour |
| `src/opt_video_case_multiscale.py` | new entry point, 77 insertions / 5 deletions from the original; the baseline script is untouched and remains bit-reproducible |
| parameterization | `n_levels=4` on a (32,36) unit → `[(4,5), (8,9), (16,18), (32,36)]`, **6,140** free parameters vs 1,152. Levels are *derived* from `unit_size` so a resolution sweep carries its pyramid |
| equalization | unaffected — the mixture sits below `opt_board`, where the per-frame gradient cut is taken |

`init_noise` was added for a specific reason: with the historical all-zeros init every pixel sits
exactly on the binarization threshold, `sign(0) = +1`, and the first straight-through forward pass
is a uniformly white tile. Seeded noise breaks that tie explicitly (white fraction 1.000 → 0.505).

---

## 3. Planned evaluation

Following ABA's own ablation design (their Table 4 isolates `W` and `A` separately against a
"Norm-Blur" control), three arms on DeepPruner, **n = 3 seeds each** per the operating rule in
[`reproducibility_calibration.md`](reproducibility_calibration.md):

| arm | purpose |
|---|---|
| coarse levels only, fixed uniform mixture | does coarse structure alone help? |
| fine level only | ≡ the current single-scale baseline (their "Norm-Blur" control) |
| learned mixture | the proposed method |

The control matters: it separates the benefit of a *learned* mixture from the benefit of merely
having more parameters. Decision rule fixed in advance — the mixture wins only if its 3-run band
clears the control's. Given a 16 % run-to-run spread on mean suppression, that requires roughly a
20 % improvement to be detectable; anything smaller will not be claimed.

Level selection waits on the resolution sweep (see
[`patch_scale_design.md` §13](patch_scale_design.md)), which tells us which scales actually
carry effect on this scene rather than guessing four.
