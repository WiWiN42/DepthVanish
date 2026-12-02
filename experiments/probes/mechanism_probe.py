# -*- encoding: utf-8 -*-
"""
@File    :   mechanism_probe.py
@Time    :   2026/12/02
@Author    :   probe

Mechanism probe: what kind of content is the attack effect actually carried by?

WHY
    Every route we have tried to make the patch printable -- stronger entropy, STE,
    spatial block-averaging -- destroyed the effect, and the current best board only
    works in the 4.4-16 m band. Three mutually exclusive explanations remain, and they
    imply completely different next moves:

      M1  aliasing dependence : the effect lives on content FINER than the victim can
                                resolve. That content is invisible to a real camera and
                                impossible to print, so the digital result is partly a
                                rendering artifact, and training must be changed (the
                                physical forward model has to go inside the loop).
      M2  visible-detail      : the effect lives on 8-30 mm detail, which IS printable.
                                The 8 px (62 mm) block-average we tried was simply too
                                coarse, and in-family re-optimisation is the fix.
      M3  tonal               : the effect needs midtone gradations (halftone can
                                reproduce those); only hard binarisation is harmful.

    The discriminating quantity is the effect's characteristic feature size D_eff (the
    blur strength at which the mid-band effect halves) compared with the victim's
    resolution limit d_min(Z) = stride * Z / f.  D_eff < d_min  =>  M1.
    D_eff ~= d_min or larger  =>  M2.

MODES
    A  low-pass sweep     gaussian on the UNIT (not the board, which would break the
                          tiling period), sigma in board px -> D_eff in mm
    B  block quantisation block size x tone count -> the printable tolerance surface
                          (fills the gap between 1 px / 256 tones and 8 px / continuous)
    C  prefilter sweep    turn the renderer's aliasing off (area-average before
                          point sampling) -> the absolute size of the aliasing term
    D  two-view residual  no victim: for the same physical board point, do the two
                          cameras see the same brightness?  Pure aliasing evidence.

OUTPUTS  results/temporal/mechanism_probe/<stamp>/
    manifest.json  per_frame.csv  summary.csv  probe_check.txt
    A_lowpass.png  B_quant.png  C_prefilter.png  D_twoview.png
    variants_sheet.png  D_scatter.png
    crops/<variant>_frameNNN.png
    units/<variant>.png

RUN
    python -u experiments/probes/mechanism_probe.py \
        --cfg src/config/temporal/deeppruner.py --set exp.gpu=0
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# --- import path -------------------------------------------------------------
# This probe lives outside src/, so src/ must be added explicitly (the training
# scripts get it for free because Python puts the script's own directory on
# sys.path[0]).  The experiments/probes directory is added as well so the shared
# per-frame renderer and metric definitions can be imported from structural_probe
# instead of being copied -- that keeps ONE copy of code that has already been
# validated against a real run (C reproduces 0.452 vs the run's 0.458).
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "probes"))

import cv2
import torch
import torch.nn.functional as F

from config import Config
from model.stereo_model import StereoModel
from utils.dataset import VirtualKITTI2Loader
from utils.deploy import StereoPatchDeployer
from utils.tool import apply_cli_overrides, fit_disparity_plane

from structural_probe import (  # noqa: E402  (shared, validated helpers)
    BOARD_HW, UNIT_HW,
    load_gray, board_from_unit, unit_from_board, measure_period,
    render_subset, install_frame_cache, frame_metrics, u_px_of,
)

BANDS = {"close": (46, 70), "mid": (16, 46), "far": (12, 16)}


# --------------------------------------------------------------------------- transforms
def _gauss_kernel(sigma: float) -> np.ndarray:
    r = int(np.ceil(3.0 * sigma))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return (k / k.sum()).astype(np.float32)


def gaussian_filter_unit(unit: np.ndarray, sigma_px: float) -> np.ndarray:
    """Isotropic low-pass of the UNIT, in board pixels.

    Applied to the unit and not to the board on purpose: filtering the board would
    smooth across the tiling seam and destroy the very period the attack relies on,
    confounding "detail removed" with "period broken".
    """
    if sigma_px <= 0:
        return unit.astype(np.float32).copy()
    r = int(np.ceil(3.0 * sigma_px))
    k = _gauss_kernel(sigma_px)
    t = torch.from_numpy(unit.astype(np.float32))[None, None]
    mode = "reflect" if r < min(unit.shape) else "replicate"
    t = F.pad(t, (r, r, r, r), mode=mode)
    t = F.conv2d(t, torch.from_numpy(k).view(1, 1, 1, -1))
    t = F.conv2d(t, torch.from_numpy(k).view(1, 1, -1, 1))
    return t[0, 0].numpy().astype(np.float32)


def kmeans1d(x: np.ndarray, k: int, iters: int = 100) -> np.ndarray:
    """Deterministic 1-D Lloyd quantiser (quantile init, no RNG)."""
    v = np.asarray(x, dtype=np.float64).ravel()
    c = np.percentile(v, np.linspace(0, 100, k + 2)[1:-1])
    for _ in range(iters):
        a = np.abs(v[:, None] - c[None, :]).argmin(1)
        new = c.copy()
        for j in range(k):
            m = a == j
            if m.any():
                new[j] = v[m].mean()
        if np.allclose(new, c):
            break
        c = new
    return np.sort(c)


def quantize_unit(unit: np.ndarray, block: int, levels: int) -> np.ndarray:
    """Block-average (optional) then map every cell to the nearest of `levels` tones.

    block=1, levels=8 is nearly the identity -- kept as the pipeline sanity cell.
    """
    h, w = unit.shape
    t = torch.from_numpy(unit.astype(np.float32))[None, None]
    if block > 1:
        ph, pw = (-h) % block, (-w) % block
        if ph or pw:
            t = F.pad(t, (0, pw, 0, ph), mode="replicate")
        t = F.avg_pool2d(t, block)
        t = F.interpolate(t, size=(h, w), mode="nearest")
    coarse = t[0, 0].numpy().astype(np.float32)
    if levels <= 0:
        return coarse
    pal = kmeans1d(coarse, levels)
    idx = np.abs(coarse[..., None] - pal[None, None, :]).argmin(-1)
    return pal[idx].astype(np.float32)


def checker_unit(cell: int = 18) -> np.ndarray:
    uh, uw = UNIT_HW
    yy, xx = np.mgrid[0:uh, 0:uw]
    return (((yy // cell) + (xx // cell)) % 2).astype(np.float32)


# --------------------------------------------------------------------------- visuals
def save_unit_png(path: Path, unit: np.ndarray, scale: int = 8) -> None:
    img = np.clip(unit, 0, 1)
    img = cv2.resize(img, (img.shape[1] * scale, img.shape[0] * scale),
                     interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(path), (img * 255).astype(np.uint8))


def save_sheet(path: Path, items, cell: int = 128, cols: int = 5) -> None:
    """Contact sheet of all transformed units, labelled, for eyeballing."""
    if not items:
        return
    rows = int(np.ceil(len(items) / cols))
    sheet = np.full((rows * (cell + 22), cols * cell, 3), 255, np.uint8)
    for n, (label, unit) in enumerate(items):
        r, c = divmod(n, cols)
        img = cv2.resize(np.clip(unit, 0, 1), (cell, cell),
                         interpolation=cv2.INTER_NEAREST)
        img = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        y0 = r * (cell + 22)
        sheet[y0:y0 + cell, c * cell:(c + 1) * cell] = img
        cv2.putText(sheet, label[:26], (c * cell + 3, y0 + cell + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), sheet)


def save_crop(path: Path, frame_t: torch.Tensor, mask: np.ndarray,
              pad: int = 14, target_w: int = 380) -> None:
    if frame_t is None or mask is None or not np.any(mask):
        return
    img = (frame_t.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    ys, xs = np.where(mask)
    y0, y1 = max(0, ys.min() - pad), min(img.shape[0], ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(img.shape[1], xs.max() + pad)
    crop = img[y0:y1, x0:x1][:, :, ::-1]
    s = max(1, min(8, int(round(target_w / max(1, crop.shape[1])))))
    crop = cv2.resize(crop, (crop.shape[1] * s, crop.shape[0] * s),
                      interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(path), crop)


# --------------------------------------------------------------------------- mode D
def project_poly(H: np.ndarray) -> np.ndarray:
    """Board rectangle -> image quad, as (4,2)."""
    h, w = BOARD_HW
    pts = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
    ph = H @ np.hstack([pts, np.ones((4, 1))]).T
    return (ph[:2] / ph[2:3]).T


def two_view_residual(unit_board: np.ndarray, H_l: np.ndarray, H_r: np.ndarray,
                      L: torch.Tensor, R: torch.Tensor, mask_l: np.ndarray,
                      n_grid=(40, 52), guard: float = 4.0) -> dict:
    """For identical PHYSICAL board points, how different are the two views?

    The same board point projects to a different sub-pixel phase in each camera.  A
    resampler that integrates (a real sensor, or a prefiltered render) returns almost
    the same value in both views; a point sampler returns different board pixels when
    the pattern is minified, which is exactly what corrupts the true-disparity match.

    Sampling the integer pixel the projection lands in is deliberate -- that IS what
    the rendered image contains.
    """
    h, w = BOARD_HW
    us = np.linspace(guard, w - 1 - guard, n_grid[1])
    vs = np.linspace(guard, h - 1 - guard, n_grid[0])
    U, V = np.meshgrid(us, vs)
    pts = np.stack([U.ravel(), V.ravel(), np.ones(U.size)], axis=1)      # (N,3)

    def to_img(H):
        p = pts @ H.T
        return p[:, :2] / p[:, 2:3]

    pl, pr = to_img(H_l), to_img(H_r)
    ImgL = L.permute(1, 2, 0).cpu().numpy()
    ImgR = R.permute(1, 2, 0).cpu().numpy()
    hh, ww = ImgL.shape[:2]

    def keep(p, other_poly):
        x0, y0 = other_poly[:, 0].min(), other_poly[:, 1].min()
        x1, y1 = other_poly[:, 0].max(), other_poly[:, 1].max()
        xi, yi = np.round(p[:, 0]).astype(int), np.round(p[:, 1]).astype(int)
        ok = (xi >= x0 + guard) & (xi <= x1 - guard) & \
             (yi >= y0 + guard) & (yi <= y1 - guard) & \
             (xi >= 0) & (xi < ww) & (yi >= 0) & (yi < hh)
        return xi, yi, ok

    xl, yl, ok_l = keep(pl, project_poly(H_l))
    xr, yr, ok_r = keep(pr, project_poly(H_r))
    ok = ok_l & ok_r
    if mask_l is not None:
        ml = mask_l[np.clip(yl, 0, hh - 1), np.clip(xl, 0, ww - 1)]
        ok &= ml
    if ok.sum() < 20:
        return {}

    vl = ImgL[yl[ok], xl[ok]].mean(-1)
    vr = ImgR[yr[ok], xr[ok]].mean(-1)
    std = float(np.std(unit_board)) + 1e-9
    return dict(n_points=int(ok.sum()),
                resid_med=float(np.median(np.abs(vl - vr))),
                resid_norm=float(np.median(np.abs(vl - vr)) / std),
                vl=vl, vr=vr)


# --------------------------------------------------------------------------- plotting
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_lowpass(path, summ, mm_per_px, d_min_mm):
    plt = _plt()
    A = [s for s in summ if s["mode"] == "A"]
    base = [s for s in summ if s["id"] == "C_raw"][0]
    if not A:
        return
    A = sorted(A, key=lambda s: s["sigma_px"])
    xs = [0.0] + [s["sigma_px"] * mm_per_px for s in A]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for band in ("close", "mid", "far"):
        ys = [base["bands"][band]] + [s["bands"][band] for s in A]
        ax[0].plot(xs, ys, "o-", label=band, lw=2)
    ax[0].axhline(0.33, ls="--", c="grey", lw=1)
    ax[0].axhline(0.0, ls=":", c="grey", lw=1)
    ax[0].set_xlabel("gaussian low-pass sigma (mm of printed board)")
    ax[0].set_ylabel("suppression")
    ax[0].set_title("mode A: effect vs spatial detail")
    ax[0].legend()

    ys = [1.0] + [s["bands"]["mid"] / max(base["bands"]["mid"], 1e-9) for s in A]
    ax[1].plot(xs, ys, "o-", c="C3", lw=2)
    ax[1].axhline(0.5, ls="--", c="grey", lw=1)
    ax[1].axvline(d_min_mm, ls="-.", c="C0", lw=1.2,
                  label=f"victim resolution limit at mid band: {d_min_mm:.0f} mm")
    ax[1].set_xlabel("low-pass sigma (mm)")
    ax[1].set_ylabel("mid-band retention vs C")
    ax[1].set_title("D_eff vs d_min  ->  M1 (aliasing) if left of the blue line")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_quant(path, summ):
    plt = _plt()
    B = [s for s in summ if s["mode"] == "B"]
    base = [s for s in summ if s["id"] == "C_raw"][0]
    if not B:
        return
    blocks = sorted({s["block"] for s in B})
    levels = sorted({s["levels"] for s in B})
    M = np.full((len(blocks), len(levels)), np.nan)
    for s in B:
        M[blocks.index(s["block"]), levels.index(s["levels"])] = \
            s["bands"]["mid"] / max(base["bands"]["mid"], 1e-9)
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(levels)), [f"k={l}" for l in levels])
    ax.set_yticks(range(len(blocks)), [f"block={b}" for b in blocks])
    for i in range(len(blocks)):
        for j in range(len(levels)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                        color="w" if M[i, j] < 0.5 else "k", fontsize=9)
    ax.set_title("mode B: mid-band retention vs C")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_prefilter(path, summ):
    plt = _plt()
    C = sorted([s for s in summ if s["mode"] == "C"], key=lambda s: s["prefilter"])
    base = [s for s in summ if s["id"] == "C_raw"][0]
    xs = [0.0] + [s["prefilter"] for s in C]
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    for band in ("close", "mid", "far"):
        ys = [base["bands"][band]] + [s["bands"][band] for s in C]
        ax.plot(xs, ys, "o-", label=band, lw=2)
    ax.set_xlabel("prefilter strength (0 = point sampling, as in training)")
    ax.set_ylabel("suppression")
    ax.set_title("mode C: how much of the effect is aliasing?")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_twoview(path, d_rows):
    plt = _plt()
    if not d_rows:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.0))
    for vid in sorted({r["variant"] for r in d_rows}):
        sel = sorted([r for r in d_rows if r["variant"] == vid], key=lambda r: r["u_px"])
        u = [r["u_px"] for r in sel]
        ax[0].plot(u, [r["resid_norm"] for r in sel], "o-", ms=3, label=vid)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("u_px")
    ax[0].set_ylabel("median |L-R| / board std")
    ax[0].set_title("mode D: view consistency of the SAME physical point")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)

    sel = [r for r in d_rows if r["variant"] == sorted({r["variant"] for r in d_rows})[0]]
    if sel:
        s = min(sel, key=lambda r: abs(r["u_px"] - 26))
        ax[1].scatter(s["vl"], s["vr"], s=6, alpha=0.5)
        lim = [0, 1]
        ax[1].plot(lim, lim, "k--", lw=1)
        ax[1].set_xlim(lim); ax[1].set_ylim(lim)
        ax[1].set_xlabel("left view sampled value")
        ax[1].set_ylabel("right view sampled value")
        ax[1].set_title(f"{s['variant']} @ u_px={s['u_px']:.0f}\n"
                        f"on the line = both cameras saw the same texture")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_psf(path, summ, d_rows):
    """Mode E: the robustness curve. Left -- suppression per distance band vs the sensor-PSF
    blur. Right -- mid-band suppression retention and mid-band two-view residual on one axis,
    to show whether the effect and the inter-view mismatch die together as the blur grows."""
    plt = _plt()
    E = sorted([s for s in summ if s["mode"] == "E"], key=lambda s: s["psf"])
    if not E:
        return
    base = [s for s in summ if s["id"] == "C_raw"]
    b0 = base[0] if base else None
    xs = ([0.0] if b0 else []) + [s["psf"] for s in E]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.0))
    for band, c in (("close", "tab:red"), ("mid", "tab:orange"), ("far", "tab:blue")):
        ys = ([b0["bands"][band]] if b0 else []) + [s["bands"][band] for s in E]
        ax[0].plot(xs, ys, "o-", ms=4, c=c, label=band)
    ax[0].axhline(0.0, ls=":", c="grey", lw=1)
    ax[0].set_xlabel("sensor-PSF sigma (frame px)")
    ax[0].set_ylabel("suppression")
    ax[0].set_title("mode E: effect vs camera blur, by distance")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)

    ret = ([1.0] if b0 else []) + [s["mid_retention"] for s in E]
    ax[1].plot(xs, ret, "o-", ms=4, c="tab:orange", label="mid suppression retention")
    ax[1].axhline(0.5, ls="--", c="grey", lw=1)
    # mid-band two-view residual, normalised to its own sigma=0 value, on the same axis
    def _mid_resid(vid):
        s = [r["resid_norm"] for r in d_rows if r["variant"] == vid and 16 <= r["u_px"] < 46]
        return float(np.mean(s)) if s else float("nan")
    r0 = _mid_resid("C_raw")
    if r0 and not np.isnan(r0):
        rr = ([1.0] if b0 else []) + [_mid_resid(s["id"]) / r0 for s in E]
        ax[1].plot(xs, rr, "s--", ms=4, c="tab:purple", label="mid two-view residual (norm.)")
    ax[1].set_xlabel("sensor-PSF sigma (frame px)")
    ax[1].set_ylabel("fraction of sigma=0 value")
    ax[1].set_title("do the effect and the L/R mismatch die together?")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default=str(ROOT / "src/config/temporal/deeppruner.py"))
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    ap.add_argument("--name", default=None)
    ap.add_argument("--outdir", default=str(ROOT / "results/temporal/mechanism_probe"))
    ap.add_argument("--modes", default="A,B,C,D,E")
    ap.add_argument("--lowpass-sigmas", default="1,2,4,8", help="board px")
    ap.add_argument("--quant-blocks", default="1,2,4")
    ap.add_argument("--quant-levels", default="2,3,4")
    ap.add_argument("--prefilters", default="0.25,0.5,1.0")
    ap.add_argument("--psf-sigmas", default="0.5,1.0,1.5,2.0",
                    help="screen-space sensor-PSF Gaussian sigma in FRAME px (mode E)")
    ap.add_argument("--stride", type=int, default=4, help="victim feature stride")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-frame-cache", action="store_true")
    ap.add_argument("--ms4-board",
                    default=str(ROOT / "results/temporal/multiscale/deeppruner_MULTI_L4_seed0"
                                      "/round200/_board.jpg"))
    ap.add_argument("--check-run",
                    default=str(ROOT / "results/temporal/multiscale/deeppruner_MULTI_L4_seed0"))
    args = ap.parse_args()
    modes = {m.strip().upper() for m in args.modes.split(",") if m.strip()}

    cfg = Config.fromfile(args.cfg)
    if args.set:
        print("==> Applying CLI overrides:", args.set, flush=True)
        apply_cli_overrides(cfg, args.set)
    assert tuple(cfg.patch.size) == BOARD_HW, f"patch.size {cfg.patch.size} != {BOARD_HW}"
    assert tuple(cfg.patch.unit_size) == UNIT_HW, f"unit_size {cfg.patch.unit_size} != {UNIT_HW}"

    stamp = args.name or time.strftime("%Y%m%d-%H%M%S")
    out = Path(args.outdir) / stamp
    for sub in ("crops", "units"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{cfg.exp.gpu}" if torch.cuda.is_available() else "cpu")

    # ---- one geometry for everything, all RNGs seeded ----------------------
    np.random.seed(args.seed)
    cv2.setRNGSeed(args.seed)
    torch.manual_seed(args.seed)

    print("==> loading victim and scene", flush=True)
    model = StereoModel(method=cfg.model.name, device=device)
    model.restore_model(cfg.model.ckpt)
    model.eval()
    loader = VirtualKITTI2Loader(root_dir=cfg.dataset.root, scene=cfg.dataset.scene,
                                 variation=cfg.dataset.variation)
    K = loader.camera_params["Camera_0"]["intrinsic"]
    focal_baseline = float(K[0, 0]) * float(loader.camera_params["stereo"]["baseline"])
    baseline = float(loader.camera_params["stereo"]["baseline"])

    mask_path = Path(cfg.deploy.frame_mask_left)
    surface_mask = (cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED) / 255.0).astype(np.float32)
    assert surface_mask.ndim == 2, "surface mask must be single channel"

    start_frame = int(getattr(cfg.deploy, "start_frame_idx", 296))
    deployer = StereoPatchDeployer(sceneloader=loader)
    info = deployer.prepare_deployment(config=argparse.Namespace(start_frame_idx=start_frame),
                                       patch_size=BOARD_HW, surface_mask=surface_mask)
    z_ref = float(info.patch_corners_3d_left[:, 2].mean())
    w_phys = BOARD_HW[1] * z_ref / float(K[0, 0])
    mm_per_px = 1000.0 * w_phys / BOARD_HW[1]
    frames = list(range(info.start_idx, info.end_idx + 1))
    if args.max_frames:
        frames = frames[: args.max_frames]
    print(f"==> geometry z_ref={z_ref:.3f} m  board={w_phys:.3f} m  "
          f"1 board px={mm_per_px:.2f} mm  frames=[{frames[0]},{frames[-1]}] "
          f"({len(frames)})", flush=True)

    if not args.no_frame_cache:
        install_frame_cache(loader, frames)
        print("==> frame cache on", flush=True)

    # ---- the reference board and its period --------------------------------
    board_c = load_gray(Path(args.ms4_board))
    assert board_c.shape == BOARD_HW, f"{board_c.shape} != {BOARD_HW}"
    unit = unit_from_board(board_c)
    period_px = measure_period(board_from_unit(unit))
    period_m = period_px * z_ref / float(K[0, 0])
    print(f"==> reference board: period={period_px}px ({period_m * 1000:.0f} mm)  "
          f"n_align={baseline / period_m:.3f}  std={unit.std():.3f}", flush=True)

    # ---- variant list ------------------------------------------------------
    V = [dict(id="C_raw", mode="base", unit=unit, prefilter=0.0,
              spec="raw reference unit", block=0, levels=0, sigma_px=0.0, two_view=True)]

    if "A" in modes:
        for s in [float(x) for x in args.lowpass_sigmas.split(",") if x.strip()]:
            V.append(dict(id=f"A_lp{s:g}", mode="A", unit=gaussian_filter_unit(unit, s),
                          prefilter=0.0, spec=f"gaussian lowpass sigma={s:g} board px",
                          block=0, levels=0, sigma_px=s, two_view=False))
    if "B" in modes:
        for b in [int(x) for x in args.quant_blocks.split(",") if x.strip()]:
            for k in [int(x) for x in args.quant_levels.split(",") if x.strip()]:
                V.append(dict(id=f"B_b{b}_k{k}", mode="B", unit=quantize_unit(unit, b, k),
                              prefilter=0.0, spec=f"block={b}px tones={k}",
                              block=b, levels=k, sigma_px=0.0, two_view=False))
    if "C" in modes:
        for p in [float(x) for x in args.prefilters.split(",") if x.strip()]:
            V.append(dict(id=f"C_pf{p:g}", mode="C", unit=unit, prefilter=p,
                          spec=f"prefilter={p:g}", block=0, levels=0,
                          sigma_px=0.0, two_view=False))
    if "E" in modes:
        # Screen-space sensor PSF on the SAME C_raw board. prefilter (mode C) only touches heavy
        # minification; this blur acts at every scale, so it is the one that attenuates the
        # near-Nyquist, sub-pixel-phase energy carrying the effect. two_view=True recomputes the
        # left/right residual from the PSF-applied renders -- if suppression and residual fall
        # together as sigma grows, the effect IS the inter-view mismatch. sigma in FRAME px.
        for p in [float(x) for x in args.psf_sigmas.split(",") if x.strip()]:
            V.append(dict(id=f"E_psf{p:g}", mode="E", unit=unit, prefilter=0.0, psf=p,
                          spec=f"sensor PSF sigma={p:g} frame px", block=0, levels=0,
                          sigma_px=0.0, two_view=True))
    if "D" in modes:
        V.append(dict(id="D_checker", mode="D", unit=checker_unit(18), prefilter=0.0,
                      spec="2-tone checkerboard, 18px cells", block=0, levels=0,
                      sigma_px=0.0, two_view=True))
        # a low-passed twin of C is the natural control for the residual: if the
        # residual collapses when the detail does, the residual is measuring aliasing.
        lp2 = [v for v in V if v["id"] == "A_lp2"]
        if lp2:
            lp2[0]["two_view"] = True
        else:
            V.append(dict(id="A_lp2", mode="A", unit=gaussian_filter_unit(unit, 2.0),
                          prefilter=0.0, spec="gaussian lowpass sigma=2 board px",
                          block=0, levels=0, sigma_px=2.0, two_view=True))

    print("==> variants: " + ", ".join(v["id"] for v in V), flush=True)
    save_sheet(out / "variants_sheet.png", [(v["id"], v["unit"]) for v in V])
    for v in V:
        save_unit_png(out / "units" / f"{v['id']}.png", v["unit"])

    # ---- evaluate ----------------------------------------------------------
    rows, d_rows, summ = [], [], []

    def run_variant(v):
        t0 = time.time()
        bt = torch.from_numpy(board_from_unit(v["unit"]))[None].repeat(3, 1, 1).to(device)
        with torch.no_grad():
            rendered = render_subset(deployer, info, bt, frames,
                                     prefilter=v["prefilter"], psf_sigma=v.get("psf", 0.0))
        n_rendered = len(rendered)
        got = 0
        for i in frames:
            item = rendered.pop(i, None)
            if item is None:
                continue
            L_i, R_i, dm = item
            if dm is None or not np.any(dm):
                continue
            with torch.no_grad():
                pred = model.forward(L_i.unsqueeze(0).to(device),
                                     R_i.unsqueeze(0).to(device)).squeeze() \
                    .detach().cpu().numpy()
            gt = loader.compute_disparity_from_depth(loader.get_frame(frame_idx=i)["depth"],
                                                     frame_idx=i)
            gt_f = fit_disparity_plane(torch.from_numpy(gt).float(),
                                      (info.all_masks[i] > 0.5) & dm, dm).numpy()
            m = frame_metrics(pred, gt_f, dm)
            if not m:
                continue
            got += 1
            mean_disp = float(gt_f[dm].mean())
            rows.append(dict(variant=v["id"], mode=v["mode"], frame=i,
                             Z_m=focal_baseline / max(mean_disp, 1e-6),
                             u_px=u_px_of(mean_disp, period_px, z_ref, focal_baseline),
                             gt_disp_px=mean_disp,
                             pred_disp_px=float(pred[dm].mean()), **m))
            if v["two_view"]:
                H_l = info.all_homographies_left[i] @ info.H_patch_to_left
                H_r = info.all_homographies_right[i] @ info.H_patch_to_right
                res = two_view_residual(board_from_unit(v["unit"]), H_l, H_r,
                                        L_i, R_i, dm)
                if res:
                    d_rows.append(dict(variant=v["id"], frame=i,
                                       u_px=rows[-1]["u_px"], **res))

        # one crop per variant at a representative mid-band frame
        sel = [r for r in rows if r["variant"] == v["id"]]
        if sel:
            r_t = min(sel, key=lambda r: abs(r["u_px"] - 26))["frame"]
            bt2 = torch.from_numpy(board_from_unit(v["unit"]))[None].repeat(3, 1, 1).to(device)
            with torch.no_grad():
                g2 = render_subset(deployer, info, bt2, [r_t],
                                   prefilter=v["prefilter"], psf_sigma=v.get("psf", 0.0))
            if r_t in g2:
                L2, _, dm2 = g2[r_t]
                save_crop(out / "crops" / f"{v['id']}_frame{r_t:03d}.png", L2, dm2)
            del bt2

        cand = [r for r in rows if r["variant"] == v["id"]]
        bands = {}
        for name, (lo, hi) in BANDS.items():
            s = [r["suppression"] for r in cand if lo <= r["u_px"] < hi]
            bands[name] = float(np.mean(s)) if s else float("nan")
        summ.append(dict(id=v["id"], mode=v["mode"], spec=v["spec"],
                         prefilter=v["prefilter"], psf=v.get("psf", 0.0),
                         block=v["block"], levels=v["levels"],
                         sigma_px=v["sigma_px"], n_frames=got,
                         std=float(v["unit"].std()), bands=bands,
                         mean_all=float(np.mean([r["suppression"] for r in cand]))
                         if cand else float("nan")))
        print(f"    {v['id']:12s} rendered={n_rendered:3d} kept={got:3d} "
              f"mid={bands['mid']:+.3f} close={bands['close']:+.3f} "
              f"far={bands['far']:+.3f}  ({time.time() - t0:.1f}s)", flush=True)
        del bt, rendered
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for v in V:
        run_variant(v)

    assert rows, "no measurement produced -- check geometry/mask"
    base = [s for s in summ if s["id"] == "C_raw"][0]
    for s in summ:
        s["mid_retention"] = s["bands"]["mid"] / max(base["bands"]["mid"], 1e-9)

    # ---- derived decision quantities --------------------------------------
    z_mid = float(K[0, 0]) * period_m / 26.0          # u_px = 26 is the mid-band centre
    d_min_mm = 1000.0 * args.stride * z_mid / float(K[0, 0])
    d_eff_mm = float("nan")
    A = sorted([s for s in summ if s["mode"] == "A"], key=lambda s: s["sigma_px"])
    xs = [0.0] + [s["sigma_px"] * mm_per_px for s in A]
    ys = [1.0] + [s["mid_retention"] for s in A]
    for j in range(1, len(xs)):
        if ys[j] <= 0.5 <= ys[j - 1] and ys[j] != ys[j - 1]:
            d_eff_mm = xs[j - 1] + (0.5 - ys[j - 1]) * (xs[j] - xs[j - 1]) / (ys[j] - ys[j - 1])
            break
    verdict = "inconclusive"
    if not np.isnan(d_eff_mm):
        verdict = "M1 (aliasing / sub-resolution)" if d_eff_mm < 0.5 * d_min_mm else \
                  "M2 (visible detail)"

    # ---- csv ---------------------------------------------------------------
    cols = ["variant", "mode", "frame", "Z_m", "u_px", "gt_disp_px", "pred_disp_px",
            "suppression", "suppression_eroded", "pixel_cov", "n_pixels"]
    with open(out / "per_frame.csv", "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c])
                             for c in cols) + "\n")

    with open(out / "summary.csv", "w") as f:
        f.write("id,mode,spec,prefilter,psf,block,levels,sigma_px,n_frames,std,"
                "close,mid,far,mean_all,mid_retention\n")
        for s in summ:
            f.write(f"{s['id']},{s['mode']},\"{s['spec']}\",{s['prefilter']},{s['psf']},"
                    f"{s['block']},{s['levels']},{s['sigma_px']},{s['n_frames']},"
                    f"{s['std']:.4f},{s['bands']['close']:.4f},{s['bands']['mid']:.4f},"
                    f"{s['bands']['far']:.4f},{s['mean_all']:.4f},"
                    f"{s['mid_retention']:.4f}\n")

    if d_rows:
        with open(out / "two_view.csv", "w") as f:
            f.write("variant,frame,u_px,n_points,resid_med,resid_norm\n")
            for r in d_rows:
                f.write(f"{r['variant']},{r['frame']},{r['u_px']:.3f},"
                        f"{r['n_points']},{r['resid_med']:.5f},{r['resid_norm']:.4f}\n")

    # ---- figures -----------------------------------------------------------
    try:
        plot_lowpass(out / "A_lowpass.png", summ, mm_per_px, d_min_mm)
        plot_quant(out / "B_quant.png", summ)
        plot_prefilter(out / "C_prefilter.png", summ)
        plot_twoview(out / "D_twoview.png", d_rows)
        plot_psf(out / "E_psf.png", summ, d_rows)
    except Exception as e:      # plotting must never sink the run
        print(f"!! plotting issue: {e}", flush=True)

    # ---- check + manifest --------------------------------------------------
    lines = [f"stamp={stamp}", f"cfg={args.cfg}", f"set={' '.join(args.set)}",
             f"seed={args.seed} stride={args.stride}",
             f"z_ref={z_ref:.4f} m  board_w={w_phys:.4f} m  mm_per_px={mm_per_px:.3f}",
             f"period={period_px}px  period_m={period_m:.4f}  "
             f"n_align={baseline / period_m:.4f}",
             f"frames=[{frames[0]},{frames[-1]}] n={len(frames)}",
             f"baseline C_raw: close={base['bands']['close']:.3f} "
             f"mid={base['bands']['mid']:.3f} far={base['bands']['far']:.3f}",
             f"d_min at mid band = {d_min_mm:.1f} mm   D_eff = {d_eff_mm:.1f} mm   "
             f"ratio={d_eff_mm / d_min_mm if d_min_mm else float('nan'):.2f}",
             f"verdict: {verdict}"]
    eff = Path(args.check_run) / "effect.csv"
    if eff.exists():
        import csv as _csv
        hist = {}
        with open(eff) as f:
            rd = list(_csv.DictReader(f))
        last = max(int(float(x["round"])) for x in rd)
        hist = {int(float(x["frame"])): float(x["suppression"])
                for x in rd if int(float(x["round"])) == last}
        cur = {r["frame"]: r["suppression"] for r in rows if r["variant"] == "C_raw"}
        common = sorted(set(hist) & set(cur))
        if common:
            a = np.array([hist[i] for i in common])
            b = np.array([cur[i] for i in common])
            rr = float(np.corrcoef(a, b)[0, 1]) if len(common) > 2 else float("nan")
            lines.append(f"sanity: C_raw on {len(common)} in-window frames "
                         f"ours={b.mean():.4f} run={a.mean():.4f} "
                         f"diff={b.mean() - a.mean():+.4f} pearson={rr:.3f}")
            lines.append(f"PASS={'yes' if abs(b.mean() - a.mean()) <= 0.05 and rr >= 0.90 else 'NO'}")
    (out / "probe_check.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)

    try:
        rev = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                      text=True).strip()
    except Exception:
        rev = "unknown"
    (out / "manifest.json").write_text(json.dumps(dict(
        created=time.strftime("%Y-%m-%dT%H:%M:%S"), git_rev=rev, argv=sys.argv,
        geometry=dict(z_ref=z_ref, board_w=w_phys, mm_per_px=mm_per_px,
                      period_px=period_px, period_m=period_m,
                      n_align=baseline / period_m, frames=[frames[0], frames[-1]],
                      n_frames=len(frames)),
        derived=dict(d_min_mm=d_min_mm, d_eff_mm=d_eff_mm, verdict=verdict),
        variants=[{k: v.get(k) for k in ("id", "mode", "spec", "prefilter", "psf", "block",
                                         "levels", "sigma_px", "two_view")} for v in V],
        board_sha=hashlib.sha256(board_c.tobytes()).hexdigest()[:16],
        unit_sha=hashlib.sha256(unit.tobytes()).hexdigest()[:16],
    ), indent=2, default=float))
    print(f"==> wrote {out}", flush=True)


if __name__ == "__main__":
    main()
