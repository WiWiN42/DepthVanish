"""Printability proxies for an optimized unit (docs/far_range_experiments/05_batch2_transfer_matrix.md s0).

The project's working belief is that a clear, low-frequency-dominated texture survives a real
camera better than a fine one. No physical criterion exists yet, so these are PROXIES, reported
with every board and never used as a loss: they say what kind of board it is, not whether it
would survive printing.
"""
import numpy as np


def board_proxies(unit: np.ndarray) -> dict:
    """`unit`: (h, w) or (C, h, w), values in [-0.5, 0.5] (the optimizer's own range).

    hf_share    fraction of the (mean-removed) power at radial frequency above half of the
                unit's Nyquist frequency. Frequencies are normalized so 1.0 = Nyquist of the
                unit's own pixel grid; radius is taken over both axes, so the corner of the
                spectrum reaches sqrt(2). A nearest-upsampled coarse grid (leaf_size) has the
                power of its block edges here, so even an 8x9 grid is not exactly 0.
    tone_share  fraction of values with |value| > 0.25, i.e. close to the two extremes: how
                clear and high-contrast the board is.
    std         standard deviation of the unit's values.
    """
    u = np.asarray(unit, dtype=np.float64)
    if u.ndim == 3:
        u = u.mean(axis=0)
    assert u.ndim == 2, f"expected (h, w) or (C, h, w), got {np.shape(unit)}"
    h, w = u.shape
    spec = np.abs(np.fft.fft2(u - u.mean())) ** 2
    fy = np.fft.fftfreq(h)[:, None] / 0.5       # cycles/pixel over Nyquist (0.5)
    fx = np.fft.fftfreq(w)[None, :] / 0.5
    radius = np.sqrt(fy ** 2 + fx ** 2)
    total = float(spec.sum())
    return dict(hf_share=float(spec[radius > 0.5].sum() / total) if total > 0 else 0.0,
                tone_share=float((np.abs(u) > 0.25).mean()),
                std=float(u.std()))
