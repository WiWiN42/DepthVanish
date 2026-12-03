# -*- encoding: utf-8 -*-
"""
Random physical-imaging perturbations for the renderer ("expectation over transformations").

A board is optimized against one fixed set of frames, so each frame always samples it at the
same sub-pixel phase and with the same (zero) blur. With enough free parameters the optimizer
can tune the board to those exact samples -- content that exists in the digital render but that
a real camera, with its own blur and an unknown pose, would not reproduce. Drawing a fresh
blur and sub-pixel shift for every frame, every round, makes that tuning useless: the only
content that keeps paying off is content that works across the whole range.

See docs/bandwidth_cap_design.md §5 for how this relates to capping the texel pitch.
"""

from collections import namedtuple

import numpy as np


FrameDraw = namedtuple('FrameDraw', ['psf_left', 'psf_right', 'dx_left', 'dx_right', 'dy'])


class EOTSampler:
    def __init__(self, psf_range=(0.0, 0.0), shift_px=0.0, seed=0):
        """
        Args:
            psf_range: (lo, hi) of the sensor-PSF Gaussian sigma, in FRAME pixels, drawn
                uniformly and independently for each view -- the two cameras of a rig are not
                identical. (0.0, 0.0) disables the blur.
            shift_px: half-width of the uniform sub-pixel translation, in frame pixels. 0.0
                disables it. Must stay <= 0.5 for render_patch_torch's 2 px canvas margin to
                hold with room to spare.
            seed: seed of this sampler's PRIVATE generator. numpy's global RNG is deliberately
                not used: prepare_deployment() draws from it (surface-point choice, RANSAC), and
                exp.deterministic pins that geometry with np.random.seed(0). Sharing the stream
                would make the geometry depend on how many perturbations were drawn.
        """
        lo, hi = float(psf_range[0]), float(psf_range[1])
        assert 0.0 <= lo <= hi, f"psf_range must satisfy 0 <= lo <= hi, got {psf_range}"
        assert 0.0 <= float(shift_px) <= 0.5, f"shift_px must be in [0, 0.5], got {shift_px}"
        self.psf_range = (lo, hi)
        self.shift_px = float(shift_px)
        self._rng = np.random.default_rng(int(seed))

    def draw(self) -> FrameDraw:
        """One frame's perturbation.

        The horizontal shift is drawn per view: a small left/right calibration or timing error
        is real, and at tens of pixels of disparity a sub-pixel change is harmless. The
        vertical shift is SHARED by both views. A vertical offset between the two views breaks
        the epipolar alignment every stereo network assumes, which would be a different (and
        much more destructive) failure than the one being modelled.
        """
        lo, hi = self.psf_range
        s = self.shift_px
        psf_l, psf_r = self._rng.uniform(lo, hi, size=2) if hi > 0 else (0.0, 0.0)
        dx_l, dx_r = self._rng.uniform(-s, s, size=2) if s > 0 else (0.0, 0.0)
        dy = self._rng.uniform(-s, s) if s > 0 else 0.0
        return FrameDraw(float(psf_l), float(psf_r), float(dx_l), float(dx_r), float(dy))
