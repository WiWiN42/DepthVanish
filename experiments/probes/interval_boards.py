# -*- encoding: utf-8 -*-
"""
Hand-built interval boards for experiments/probes/interval_probe.py.

Pure numpy on purpose: the board definitions can be inspected and unit-checked on a machine
without the datasets, the victim networks or a GPU.

WHAT AN "INTERVAL BOARD" IS HERE
    A repeating structure of elements separated by regular gaps (the structure DepthVanish
    exploits: repeated texture with regular intervals amplifies matching ambiguity). Elements are
    dark, gaps are bright. Everything lives in [0, 1] (the renderer's range, not the optimizer's
    [-0.5, 0.5]); no learned content, so these boards are printable by construction.

    single  S_P{P}_{thin|wide}_{v|g}
        period P board pixels. `thin` gap = max(1, round(P/8)), `wide` gap = P//2.
        `v` = vertical stripes (the pattern varies along x only, which is the epipolar direction),
        `g` = grid (gaps along x and y, vertical period equal to P).

    nested  N_P{P1}-{P2}_{raw|mp}_{v|g}
        the single `thin` board of period P1, with a second, finer interval structure of period
        P2 INSIDE each dark element (sub-gap = max(1, round(P2/4))). Two variants:
            raw  sub-gaps are brighter than the element; the element's mean tone goes UP
            mp   mean-preserving: the same sub-gap contrast but the base tone is lowered so the
                 element's mean equals the flat element tone. Where the camera cannot resolve
                 the sub-structure it then averages to exactly the single board's element.

One board pixel is 1 image pixel at the reference distance (docs/patch_scale_design.md s1), so a
period P appears as P * z_ref / Z image pixels at distance Z.
"""

import numpy as np

BOARD_HW = (128, 181)

# Tones. The printer cannot reach 0 and 1 (paper white is about 0.9, ink black about 0.05), so the
# default tones are inside that range instead of the full [0, 1].
ELEM_TONE = 0.15        # flat element tone of a single board
GAP_TONE = 0.90         # gap tone
SUB_AMP = 0.40          # sub-gap minus element-base contrast inside a nested element
SUB_GAP_FRAC = 0.25     # sub-gap width as a fraction of the sub-period


def gap_width(period: int, kind: str) -> int:
    if kind == "thin":
        return max(1, int(round(period / 8)))
    if kind == "wide":
        return max(1, period // 2)
    raise ValueError(kind)


def _gap_1d(n: int, period: int, gap: int) -> np.ndarray:
    """1 on gap pixels: the last `gap` pixels of every period."""
    return ((np.arange(n) % period) >= period - gap).astype(np.float32)


def single_board(period: int, kind: str = "thin", orient: str = "v",
                 elem: float = ELEM_TONE, gap_tone: float = GAP_TONE) -> np.ndarray:
    h, w = BOARD_HW
    g = gap_width(period, kind)
    gx = _gap_1d(w, period, g)[None, :].repeat(h, axis=0)
    if orient == "v":
        gmask = gx
    elif orient == "g":
        gy = _gap_1d(h, period, g)[:, None].repeat(w, axis=1)
        gmask = np.maximum(gx, gy)
    else:
        raise ValueError(orient)
    return (elem + (gap_tone - elem) * gmask).astype(np.float32)


def nested_board(p1: int, p2: int, variant: str = "mp", orient: str = "v",
                 elem: float = ELEM_TONE, gap_tone: float = GAP_TONE) -> np.ndarray:
    """Single `thin` board of period p1 with a finer interval structure of period p2 inside
    each element. p2 must divide p1 closely enough that at least one full sub-period fits."""
    assert variant in ("raw", "mp") and p2 < p1
    h, w = BOARD_HW
    g1 = gap_width(p1, "thin")
    g2 = max(1, int(round(p2 * SUB_GAP_FRAC)))
    xe = np.arange(w) % p1                                  # position inside the period
    in_elem_x = xe < (p1 - g1)
    sub_x = ((xe % p2) >= p2 - g2) & in_elem_x
    ye = np.arange(h) % p1
    in_elem_y = ye < (p1 - g1)
    sub_y = ((ye % p2) >= p2 - g2) & in_elem_y

    if orient == "v":
        sub = sub_x[None, :].repeat(h, axis=0)
        gap1 = (~in_elem_x)[None, :].repeat(h, axis=0)
        elem_area = in_elem_x[None, :].repeat(h, axis=0)
    elif orient == "g":
        sub = (sub_x[None, :] | sub_y[:, None])
        gap1 = (~in_elem_x)[None, :] | (~in_elem_y)[:, None]
        elem_area = in_elem_x[None, :] & in_elem_y[:, None]
    else:
        raise ValueError(orient)

    frac = float(sub[elem_area].mean()) if elem_area.any() else SUB_GAP_FRAC
    sub_tone = elem + SUB_AMP * (1.0 - frac)                # the sub-gap tone, both variants
    base = elem if variant == "raw" else elem - SUB_AMP * frac   # mp: element mean stays `elem`
    out = np.full((h, w), base, dtype=np.float32)
    out[sub & elem_area] = sub_tone
    out[gap1] = gap_tone
    return out.astype(np.float32)


def single_name(period, kind, orient):
    return f"S_P{period}_{kind}_{orient}"


def nested_name(p1, p2, variant, orient):
    return f"N_P{p1}-{p2}_{variant}_{orient}"


def element_mean(board: np.ndarray, period: int, kind_gap: int, orient: str) -> float:
    """Mean tone over the element area (for the mean-preservation check)."""
    h, w = board.shape
    xe = np.arange(w) % period
    ex = xe < (period - kind_gap)
    if orient == "v":
        area = ex[None, :].repeat(h, axis=0)
    else:
        ye = np.arange(h) % period
        area = ex[None, :] & (ye < (period - kind_gap))[:, None]
    return float(board[area].mean())
