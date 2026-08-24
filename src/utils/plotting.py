# -*- encoding: utf-8 -*-
"""
@File    :   plotting.py
@Time    :   2026/08/22
@Author  :   yxing

Figures for inspecting the temporal attack's per-frame effect.

Replaces reading columns of numbers out of results.txt. Two stacked panels sharing the
frame axis -- deliberately NOT one plot with two y-scales, since depth (metres) and
suppression (dimensionless) have no common scale and overlaying them would invent a
relationship that isn't in the data.
"""

import os
import shutil
import tempfile

import matplotlib
matplotlib.use('Agg')  # headless: no display on the GPU box
import matplotlib.pyplot as plt
import numpy as np

# Validated palette. Blue is the single accent; ground truth and prior rounds are
# context and wear neutral ink, so the reader's eye goes to the prediction and to the
# gap between the two -- which is the effect.
ACCENT     = '#2a78d6'
MUTED      = '#898781'   # axis labels, ground-truth reference line
GRID       = '#e1e0d9'
BASELINE   = '#c3c2b7'
INK        = '#0b0b0b'
INK_2      = '#52514e'
SURFACE    = '#fcfcfb'


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8, linestyle='-', zorder=0)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(BASELINE)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_color(INK_2)


def plot_effect_curve(frames, gt_depth, pred_depth, gt_disp, pred_disp,
                      out_path, title='', history=None, ylim_depth=None, ylim_supp=None):
    """Render the per-frame attack effect for one round.

    Args:
        frames:     (N,) frame indices, ascending
        gt_depth:   (N,) ground-truth mean surface depth, metres
        pred_depth: (N,) predicted mean patch depth, metres. MUST be computed as
                    f*B / mean(pred_disparity), not mean(f*B / pred_disparity):
                    the reciprocal has a pole at zero disparity, which is exactly
                    where a successful attack drives the prediction, so the naive
                    per-pixel mean is dominated by a handful of near-zero pixels.
        gt_disp:    (N,) mean ground-truth disparity over the patch, px
        pred_disp:  (N,) mean predicted disparity over the patch, px
        out_path:   where to write the PNG
        title:      figure title (experiment name, round)
        history:    optional {round: (frames, suppression)} of earlier checkpoint
                    rounds, drawn as faint context so convergence is visible.
        ylim_depth: optional (lo, hi) for the depth panel
        ylim_supp:  optional (lo, hi) for the suppression panel. Both exist for the
                    animation: per-round autoscaling makes the axes jump between frames,
                    which reads as the data moving when only the view is moving.
    """
    frames = np.asarray(frames, dtype=float)
    gt_depth, pred_depth = np.asarray(gt_depth, float), np.asarray(pred_depth, float)
    gt_disp, pred_disp = np.asarray(gt_disp, float), np.asarray(pred_disp, float)

    # Scale-free effect: 0 = no effect, 1 = disparity driven to zero (infinite depth),
    # negative = surface pulled closer than it really is. Distance-invariant by
    # construction, which is what makes frames at 3 m and 15 m directly comparable.
    supp = 1.0 - pred_disp / (gt_disp + 1e-9)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True, dpi=150,
        gridspec_kw={'height_ratios': [1.15, 1], 'hspace': 0.18})
    fig.patch.set_facecolor(SURFACE)

    # ---- Panel 1: what the model believes, against the truth --------------------
    _style(ax1)
    ax1.fill_between(frames, gt_depth, pred_depth, color=ACCENT, alpha=0.10,
                     linewidth=0, zorder=1)
    ax1.plot(frames, gt_depth, color=MUTED, linewidth=2, solid_capstyle='round',
             label='ground truth', zorder=2)
    ax1.plot(frames, pred_depth, color=ACCENT, linewidth=2, solid_capstyle='round',
             label='predicted (attacked)', zorder=3)
    ax1.set_ylabel('surface depth  (m)', color=INK_2, fontsize=10)
    if ylim_depth is not None:
        ax1.set_ylim(*ylim_depth)
    leg = ax1.legend(loc='upper right', frameon=False, fontsize=9)
    for t in leg.get_texts():
        t.set_color(INK_2)

    # ---- Panel 2: the effect, scale-free ----------------------------------------
    _style(ax2)
    if history is not None:
        # `is not None` rather than truthiness so the legend is present from the very first
        # checkpoint too -- otherwise it pops into existence on frame 2 of the animation and
        # reads as the layout shifting.
        for k in sorted(history)[-6:]:
            h_frames, h_supp = history[k]
            ax2.plot(h_frames, h_supp, color=MUTED, linewidth=1, alpha=0.35,
                     zorder=1, label='_nolegend_')
        ax2.plot([], [], color=MUTED, linewidth=1, alpha=0.35, label='earlier rounds')
    ax2.axhline(0.0, color=BASELINE, linewidth=1, zorder=1)
    ax2.fill_between(frames, 0, supp, color=ACCENT, alpha=0.10, linewidth=0, zorder=2)
    ax2.plot(frames, supp, color=ACCENT, linewidth=2, solid_capstyle='round',
             zorder=3, label='this round')
    ax2.set_ylabel('disparity suppression\n0 = no effect,  1 = pushed to infinity',
                   color=INK_2, fontsize=10)
    ax2.set_xlabel('frame', color=INK_2, fontsize=10)
    if ylim_supp is not None:
        ax2.set_ylim(*ylim_supp)

    # Direct-label only the weakest frame -- the worst case is the number that governs
    # a physical attack claim, and one label stays readable where 37 would not.
    j = int(np.argmin(supp))
    ax2.plot([frames[j]], [supp[j]], marker='o', markersize=8, color=ACCENT,
             markeredgecolor=SURFACE, markeredgewidth=2, zorder=4)
    # Place the callout on whichever side has room: below the point normally, but above
    # when the weakest frame sits near the bottom of the axes -- which is the common case,
    # since the weakest frame usually has ~zero suppression and the zero line is near the
    # floor. Fixed downward offset collides with the x tick labels there.
    lo, hi = float(np.min(supp)), float(np.max(supp))
    span = max(hi - lo, 1e-6)
    near_floor = (supp[j] - lo) / span < 0.35
    dy, va = (14, 'bottom') if near_floor else (-14, 'top')
    # Nudge left near the right edge so the text cannot run past the axes.
    at_right = frames[j] > frames[0] + 0.82 * (frames[-1] - frames[0])
    dx, ha = (-8, 'right') if at_right else (8, 'left')
    ax2.annotate(f'weakest  {supp[j]:+.2f}  @ {gt_depth[j]:.1f} m',
                 xy=(frames[j], supp[j]), xytext=(dx, dy), textcoords='offset points',
                 fontsize=9, color=INK_2, ha=ha, va=va, zorder=5)
    if history is not None:
        leg2 = ax2.legend(loc='upper left', frameon=False, fontsize=9)
        for t in leg2.get_texts():
            t.set_color(INK_2)

    # Headline stats belong in the subtitle, not scattered over the marks.
    fig.text(0.008, 0.985, title, fontsize=12, color=INK, va='top', weight='medium')
    fig.text(0.008, 0.943,
             f'{len(frames)} frames,  {gt_depth.max():.1f}–{gt_depth.min():.1f} m   '
             f'|   suppression  mean {supp.mean():+.2f}   worst {supp.min():+.2f}   '
             f'best {supp.max():+.2f}   |   frames above 0.33:  '
             f'{int((supp > 0.33).sum())}/{len(supp)}',
             fontsize=9.5, color=INK_2, va='top')

    fig.subplots_adjust(left=0.085, right=0.985, top=0.885, bottom=0.085)
    fig.savefig(out_path, facecolor=SURFACE)
    plt.close(fig)


def build_effect_gif(effect_csv, out_path, title_prefix='', duration_ms=250, max_width=1100):
    """Assemble every checkpoint round in effect.csv into one animated GIF.

    Rebuilt from the CSV rather than from the per-round PNGs on disk, because those are
    each autoscaled to their own round: replayed as an animation the axes would jump and
    the viewer would read view changes as data changes. Re-rendering here lets every frame
    share one pair of axis limits computed across the whole run, so motion in the animation
    is motion in the result.

    Args:
        effect_csv:   path to the run's cumulative effect.csv
        out_path:     .gif to write
        title_prefix: prepended to each frame's title
        duration_ms:  hold time per frame
        max_width:    frames are downscaled to this width to keep the GIF small
    """
    from PIL import Image

    d = np.genfromtxt(effect_csv, delimiter=',', names=True)
    if d.ndim == 0:                     # a single data row loads as a 0-d record
        d = d.reshape(1)
    rounds = sorted(set(d['round'].astype(int)))
    if len(rounds) < 2:                 # nothing to animate yet
        return None

    # Shared limits across the whole run, with a little headroom.
    def pad(lo, hi, f=0.06):
        m = (hi - lo) * f or 0.05
        return lo - m, hi + m
    ylim_depth = pad(min(d['gt_depth_m'].min(), d['pred_depth_m'].min()),
                     max(d['gt_depth_m'].max(), d['pred_depth_m'].max()))
    ylim_supp = pad(d['suppression'].min(), d['suppression'].max())

    tmp_dir = tempfile.mkdtemp(prefix='effect_gif_')
    try:
        images = []
        history = {}                    # trailing rounds, same 6-round window the stills use
        for r in rounds:
            m = d['round'] == r
            f = os.path.join(tmp_dir, f'{r:04d}.png')
            plot_effect_curve(
                d['frame'][m], d['gt_depth_m'][m], d['pred_depth_m'][m],
                d['gt_disp_px'][m], d['pred_disp_px'][m], f,
                title=f'{title_prefix}round {r:03d}',
                history=dict(history),  # the trail; the current round is drawn highlighted
                ylim_depth=ylim_depth, ylim_supp=ylim_supp,
            )
            history[r] = (d['frame'][m], d['suppression'][m])
            im = Image.open(f).convert('RGB')
            if im.width > max_width:
                im = im.resize((max_width, round(im.height * max_width / im.width)),
                               Image.LANCZOS)
            images.append(im)

        # Hold the final frame longer -- it is the one the reader wants to stop on.
        durations = [duration_ms] * (len(images) - 1) + [duration_ms * 4]
        images[0].save(out_path, save_all=True, append_images=images[1:],
                       duration=durations, loop=0, optimize=True)
        return out_path
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
