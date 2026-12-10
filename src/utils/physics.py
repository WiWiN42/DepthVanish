# -*- encoding: utf-8 -*-
"""
@File    :   physics.py
@Time    :   2026/12/10
@Author  :   yxing

Physical-imaging post-processing shared by the E1-E3 probes and (later) the training fork.

WHY THIS FILE EXISTS
    deploy.py models projective geometry.  A PRINTED patch has three further properties that
    decide whether a digitally optimized board survives the physical world, and that the
    point-sampled renderer does not model by itself: how many tones the print can represent,
    what illumination reaches the camera, and (for the training fork in E4) how the board is
    mounted.  They are kept here, outside deploy.py, so that

      * the probes can apply them without touching method code (experiments/README.md: probes
        do not modify src/), and
      * the E4 training fork and physical_eval.py use the SAME definitions, so a number read in
        evaluation means the same thing as in training.

CONVENTIONS
    A board / patch tensor is (3, H, W) float32 in [0, 1] -- render_patch_torch's convention.
    Every function here is a no-op at its default arguments, so an unset caller reproduces the
    historical render exactly (E3 acceptance test S1).

    Scope decision for E1-E3 (docs/faithful_forward.md): the probes use quantize/expose and
    the renderer's sensor_psf; pose jitter and motion blur are defined here but are only wired
    in E4's training fork.  The E3 self-check therefore does not claim they are evaluated.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F


def quantize_board(board: torch.Tensor, levels: int = 0, ste: bool = False) -> torch.Tensor:
    """Snap the board to `levels` evenly spaced tones in [0, 1] (levels <= 1 is off).

    `levels` counts the tones INCLUDING the two extremes, e.g. levels=2 is a one-bit print and
    levels=3 adds one mid tone.  `ste=True` keeps the straight-through gradient; the probes run
    under no_grad and leave it False, the E4 training fork passes True.

    The identity is returned unchanged at levels <= 1 (same object, not a copy), which is what
    keeps the default render bit-identical.
    """
    if levels is None or int(levels) <= 1:
        return board
    lv = int(levels) - 1
    q = torch.round(board.clamp(0.0, 1.0) * lv) / lv
    if ste:
        return board + (q - board).detach()
    return q


def expose(board: torch.Tensor, gain: float = 1.0, offset: float = 0.0) -> torch.Tensor:
    """Global illumination change of the printed patch: scene light, exposure, white balance.

    Applied in board space (equivalent to a uniform radiance change of the print). No-op at
    gain=1, offset=0.
    """
    if float(gain) == 1.0 and float(offset) == 0.0:
        return board
    return (board * float(gain) + float(offset)).clamp(0.0, 1.0)


def apply_print_conditions(board: torch.Tensor, levels: int = 0, gain: float = 1.0,
                           offset: float = 0.0, ste: bool = False) -> torch.Tensor:
    """Print tone quantization followed by illumination. No-op at the defaults."""
    return expose(quantize_board(board, levels, ste=ste), gain, offset)


def rotation_matrix(deg_x: float = 0.0, deg_y: float = 0.0) -> np.ndarray:
    """(3, 3) rotation about the camera X axis, then the Y axis, in degrees.

    Matches the two axes the published paper rotated the physical patch about (Fig. 3), so the
    same numbers can be compared across the two works.
    """
    rx, ry = math.radians(float(deg_x)), math.radians(float(deg_y))
    Rx = np.array([[1.0, 0.0, 0.0],
                   [0.0, math.cos(rx), -math.sin(rx)],
                   [0.0, math.sin(rx), math.cos(rx)]], dtype=np.float64)
    Ry = np.array([[math.cos(ry), 0.0, math.sin(ry)],
                   [0.0, 1.0, 0.0],
                   [-math.sin(ry), 0.0, math.cos(ry)]], dtype=np.float64)
    return Ry @ Rx


def rotate_corners_about_centroid(points: np.ndarray, deg_x: float = 0.0,
                                  deg_y: float = 0.0) -> np.ndarray:
    """Rotate (N, 3) camera-space points about their own centroid.

    Used to model a mounting error of the printed board: the patch stays on the same surface
    but its plane is tilted by a few degrees relative to the fitted one.  Returns a new array;
    exactly the input when both angles are 0.
    """
    pts = np.asarray(points, dtype=np.float64)
    if float(deg_x) == 0.0 and float(deg_y) == 0.0:
        return pts.copy()
    c = pts.mean(axis=0, keepdims=True)
    return (pts - c) @ rotation_matrix(deg_x, deg_y).T + c


def motion_blur_patch(img: torch.Tensor, mask: torch.Tensor,
                      length_px: float = 0.0, angle_deg: float = 0.0) -> torch.Tensor:
    """Directional exposure smear of the rendered patch region only.

    img:  (3, H, W) rendered frame; mask: (H, W) bool-ish tensor of the deployed patch.
    length_px: smear length in FRAME pixels (0 = identity); angle_deg: direction, 0 = +x.

    The background is composited back outside `mask`, so the blur does not leak.  This is an
    approximation: a real exposure smear integrates the scene radiance along the camera path,
    not a post-hoc box kernel, and it is used only by the E4 training fork's EOT.
    """
    if length_px is None or float(length_px) <= 0.0:
        return img
    L = max(1, int(round(float(length_px))))
    n = 2 * L + 1
    k = torch.zeros((1, 1, n, n), dtype=img.dtype, device=img.device)
    ang = math.radians(float(angle_deg))
    for t in np.linspace(-1.0, 1.0, n):
        x = int(round(L + t * math.cos(ang) * L))
        y = int(round(L + t * math.sin(ang) * L))
        x = min(max(x, 0), n - 1)
        y = min(max(y, 0), n - 1)
        k[0, 0, y, x] = 1.0
    k = k / k.sum()
    pad = L
    blurred = F.conv2d(F.pad(img.unsqueeze(0), (pad, pad, pad, pad), mode="replicate"),
                       k.repeat(3, 1, 1, 1), groups=3).squeeze(0)
    m = mask.to(img.dtype).unsqueeze(0).clamp(0.0, 1.0)
    return img * (1.0 - m) + blurred * m
