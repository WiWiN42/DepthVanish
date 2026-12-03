# -*- encoding: utf-8 -*-
"""
@File    :   structural_probe.py
@Time    :   2026/12/01
@Author    :   probe

Structural probe: can a coarse / printable pattern carry the attack in the video
deployment geometry?

WHY
    The temporal optimisation converges to high-frequency speckle.  That speckle
    (a) cannot be printed and (b) is exactly what minification destroys at
    10-15 m, which is where the attack dies.  Before redesigning anything we need
    to know whether large-scale structure is viable *in this geometry at all*.
    This script answers that with forward passes only: no optimisation, no
    gradients, nothing under src/ is modified.

WHAT
    Four fixed boards are rendered into the SAME deployment geometry -- one
    prepare_deployment() call, fixed seeds, identical physical footprint -- and
    evaluated on the full visible frame range (frames 178-306, 113 m -> 3.1 m).

    A    the paper's own patch, assets/patches/aanet.jpg (182x129 -> 181x128).
         This is the pattern that was physically printed and shown to work, so
         it is the positive control for "printable".
    B1   the coarse component of the CURRENT board: the MS4 board's unit
         averaged into 4x5 blocks, re-tiled.  Isolates large-scale structure at
         the same footprint and the same tiling period.
    B2   B1 with the contrast stretched to [0,1].  B1 vs B2 separates "coarse"
         from "low contrast" -- without B2 a null result on B1 cannot be
         attributed to either.
    C    the MS4 board itself (control).  Its 37-frame subset doubles as the
         harness sanity check against the run's own effect.csv.
    D    optional (--with-checkerboard): a 2-tone checkerboard at the same
         tiling period.  No learned content at all -- the extreme "trivially
         printable" case.

    NOTE on why B1 is rebuilt from _board.jpg rather than read from
    _level0_4x5.jpg: save_perturb() drops a leading dimension of size 4 ("discard
    alpha"), so the saved coarse-level image for a (1,4,5) level is truncated to
    3x5.  The artifact is unusable; averaging the board is both correct and
    better defined ("the coarse component of what was actually deployed").

OUTPUTS  results/temporal/structural_probe/<stamp>/
    manifest.json  probe_per_frame.csv  probe_binned.csv
    probe_curve.png  probe_boards.png  probe_crops/  probe_check.txt

RUN (from the repository root, so the config's absolute paths apply)
    python experiments/probes/structural_probe.py \
        --cfg src/config/temporal/deeppruner.py \
        --set exp.gpu=0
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
# This file lives in experiments/probes/, i.e. outside src/.  The training
# scripts can say `from utils.assemble import ...` only because Python puts the
# *script's own directory* on sys.path[0]; a probe outside src/ does not get that
# for free, so src/ is added explicitly here.  Keep this above the src imports.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import cv2
import torch
import torch.nn.functional as F

from config import Config
from model.stereo_model import StereoModel
from utils.dataset import VirtualKITTI2Loader
from utils.deploy import StereoPatchDeployer
from utils.tool import apply_cli_overrides, fit_disparity_plane

# Geometry constants of the reference cell (must match patch.size=(128,181) and
# unit_size=(32,36) in the config).  Asserted against the config below.
BOARD_HW = (128, 181)
UNIT_HW = (32, 36)
TILES = (4, 5)                     # rows, cols
BINS = [0, 4, 8, 12, 16, 20, 26, 34, 46, 70, 10**9]


# ----------------------------------------------------------------------------- boards
def load_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    assert img is not None, f"cannot read {path}"
    return img.astype(np.float32) / 255.0


def board_from_unit(unit: np.ndarray) -> np.ndarray:
    """Tile one unit into the board, padding the remainder with mid-grey (0.5).

    The pad value matches DPABoard.assemble_opt_board(), which pads with 0 in
    [-0.5,0.5] space -- i.e. 0.5 after preprocess().  Replicating the pad exactly
    keeps every group's board bit-comparable in the padding region.
    """
    board = np.tile(unit, TILES)
    out = np.full(BOARD_HW, 0.5, dtype=np.float32)
    out[: board.shape[0], : board.shape[1]] = board
    return out


def unit_from_board(board: np.ndarray) -> np.ndarray:
    """Average the 4x5 tiles back into a single unit.

    Averaging also cancels most of the JPEG noise in _board.jpg, so the recovered
    unit is a slightly cleaner estimate than the top-left tile alone.
    """
    th, tw = TILES
    uh, uw = UNIT_HW
    blocks = board[: th * uh, : tw * uw].reshape(th, uh, tw, uw)
    return blocks.mean(axis=(0, 2)).astype(np.float32)


def stretch01(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return ((x - lo) / max(hi - lo, 1e-6)).astype(np.float32)


def coarse_unit(unit: np.ndarray, blocks=(4, 5)) -> np.ndarray:
    """Block-average the unit to `blocks` and upsample back with nearest.

    This is the large-scale component of what was deployed: blocks of 8x7.2 px on
    a 32x36 unit, i.e. 62x55 mm of printed board at 7.71 mm/px.
    """
    t = torch.from_numpy(unit).float()[None, None]
    t = F.adaptive_avg_pool2d(t, blocks)
    t = F.interpolate(t, size=UNIT_HW, mode="nearest")
    return t[0, 0].numpy().astype(np.float32)


def measure_period(board: np.ndarray, lo: int = 8, hi: int = 80) -> int:
    """Empirical horizontal repeat period, from the autocorrelation of the column profile.

    The period is what the attack's geometry actually depends on (it is the
    quantity in u_px = period * z_ref / Z), so it is measured rather than
    assumed: the paper's own patch is 182 px wide with its own element/gutter
    layout, while the reference cell tiles 5 elements across 181 px, and those
    two periods are not the same number.  Falls back to W // 5 when no clear
    peak exists.
    """
    prof = board.mean(axis=0).astype(np.float64)
    x = prof - prof.mean()
    if not np.any(x):
        return board.shape[1] // TILES[1]
    ac = np.correlate(x, x, "full")[len(x) - 1:]
    ac /= ac[0] + 1e-12
    best, bestv = None, 0.30
    for lag in range(lo, min(hi, len(ac) - 1)):
        if ac[lag] > ac[lag - 1] and ac[lag] >= ac[lag + 1] and ac[lag] > bestv:
            best, bestv = lag, ac[lag]
    return int(best) if best else board.shape[1] // TILES[1]


def checker_unit(cell: int = 18) -> np.ndarray:
    """2-tone checkerboard whose repeat period equals the unit width (36 px)."""
    uh, uw = UNIT_HW
    yy, xx = np.mgrid[0:uh, 0:uw]
    return (((yy // cell) + (xx // cell)) % 2).astype(np.float32)


def build_boards(args) -> dict:
    """Return {group: (board HxW float32, note)}."""
    boards, notes = {}, {}

    # --- A: the paper's patch ------------------------------------------------
    paper = ROOT / "assets/patches/aanet.jpg"
    assert paper.exists(), f"missing {paper}"
    a = cv2.resize(load_gray(paper), (BOARD_HW[1], BOARD_HW[0]),
                   interpolation=cv2.INTER_AREA)
    boards["A"], notes["A"] = a, f"paper patch {paper.name} resized to {BOARD_HW}"

    # --- C: the current best board -------------------------------------------
    ms4 = Path(args.ms4_board)
    assert ms4.exists(), f"missing {ms4}"
    c = load_gray(ms4)
    assert c.shape == BOARD_HW, f"{ms4} is {c.shape}, expected {BOARD_HW}"
    boards["C"], notes["C"] = c, f"MS4 round200 board {ms4}"

    # --- B1 / B2: coarse component, as-is and contrast-stretched -------------
    u = unit_from_board(c)
    u_coarse = coarse_unit(u)
    boards["B1"], notes["B1"] = board_from_unit(u_coarse), \
        "MS4 unit -> 4x5 block average -> nearest up (coarse only)"
    boards["B2"], notes["B2"] = board_from_unit(stretch01(u_coarse)), \
        "B1 with contrast stretched to [0,1]"

    # --- D: optional trivially-printable control -----------------------------
    if args.with_checkerboard:
        boards["D"], notes["D"] = board_from_unit(checker_unit(18)), \
            "2-tone checkerboard, 18 px cells, period = unit width"

    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    if args.with_checkerboard and "D" not in groups:
        groups.append("D")
    missing = [g for g in groups if g not in boards]
    assert not missing, f"unknown groups {missing}; available {sorted(boards)}"
    return {g: (boards[g], notes[g]) for g in groups}


# ----------------------------------------------------------------------------- metrics
def u_px_of(mean_disp: float, period_px: float, z_ref: float, focal_baseline: float) -> float:
    """Apparent width of one tiling period in image pixels.

    u_px = period_px * z_ref / Z  and  Z = focal_baseline / mean_disp, so the
    depth never needs to be materialised here.  Same definition as effect.csv.
    """
    return period_px * z_ref * mean_disp / max(focal_baseline, 1e-9)


def bin_label(u: float) -> str:
    for i in range(len(BINS) - 1):
        if BINS[i] <= u < BINS[i + 1]:
            return f"[{BINS[i]},{BINS[i + 1]})"
    return f"[{BINS[-1]},inf)"


def frame_metrics(pred: np.ndarray, gt_f: np.ndarray, mask: np.ndarray) -> dict:
    """suppression / eroded suppression / pixel coverage on one frame."""
    p, g = pred[mask], gt_f[mask]
    keep = np.isfinite(p) & np.isfinite(g) & (g > 0)
    if keep.sum() == 0:
        return {}
    p, g = p[keep], g[keep]
    supp = 1.0 - float(p.mean() / (g.mean() + 1e-9))

    er = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), 1).astype(bool)
    if not er.any():
        er = mask
    pe, ge = pred[er], gt_f[er]
    ke = np.isfinite(pe) & np.isfinite(ge) & (ge > 0)
    supp_er = (1.0 - float(pe[ke].mean() / (ge[ke].mean() + 1e-9))) if ke.any() else float("nan")

    cov = float((p < 0.3 * g).mean())     # pixels genuinely pushed toward zero
    return dict(suppression=supp, suppression_eroded=supp_er,
                pixel_cov=cov, n_pixels=int(keep.sum()))


def render_subset(deployer, info, patch_img, frame_ids, prefilter: float = 0.0,
                  psf_sigma: float = 0.0, eot=None) -> dict:
    """Per-frame body of StereoPatchDeployer.render_patch_stereo(), for `frame_ids` only.

    WHY THIS EXISTS: render_patch_stereo() always loops over every frame of the clip
    (339 here), and each iteration calls get_stereo_pair() -> get_frame() twice, and each
    get_frame() decodes four files (rgb + depth + two flow maps).  A probe that needs 129
    frames and renders four boards therefore pays ~8x the IO for nothing -- minutes of
    wall-clock.  The per-frame logic below is copied verbatim from render_patch_stereo();
    the C-group sanity check against the run's own effect.csv is what guards against a
    transcription error.

    `eot` (a utils.eot.EOTSampler, default None) draws a fresh blur and sub-pixel shift per
    frame and view exactly as render_patch_stereo(eot=...) does, overriding `psf_sigma`.
    None keeps every existing caller unchanged.

    Returns {frame: (left_tensor, right_tensor, deploy_mask)}.
    """
    dl = deployer.dataloader
    ones = np.ones((4, 1), dtype=np.float64)
    c_l = np.hstack([info.patch_corners_3d_left, ones])
    c_r = np.hstack([info.patch_corners_3d_right, ones])
    T_ref_l = dl.get_frame_extrinsic(info.ref_frame_idx, camera_id=0)
    T_ref_r = dl.get_frame_extrinsic(info.ref_frame_idx, camera_id=1)

    out = {}
    for i in frame_ids:
        if not info.all_visibility[i]:
            continue
        st = dl.get_stereo_pair(frame_idx=i)
        if st["left"]["depth"] is None or st["right"]["depth"] is None:
            continue

        T_l = dl.get_frame_extrinsic(i, camera_id=0)
        T_r = dl.get_frame_extrinsic(i, camera_id=1)
        c_l_i = info.patch_corners_3d_left
        c_r_i = info.patch_corners_3d_right
        if T_l is not None and T_ref_l is not None:
            c_l_i = ((T_l @ np.linalg.inv(T_ref_l)) @ c_l.T).T[:, :3]
        if T_r is not None and T_ref_r is not None:
            c_r_i = ((T_r @ np.linalg.inv(T_ref_r)) @ c_r.T).T[:, :3]

        if eot is not None:
            _d = eot.draw()
            psf_l, psf_r = _d.psf_left, _d.psf_right
            shift_l, shift_r = (_d.dx_left, _d.dy), (_d.dx_right, _d.dy)
        else:
            psf_l = psf_r = psf_sigma
            shift_l = shift_r = (0.0, 0.0)

        L, dm = deployer.render_patch_torch(
            st["left"]["rgb"], st["left"]["depth"], patch_img,
            info.all_homographies_left[i] @ info.H_patch_to_left, c_l_i,
            prefilter=prefilter, psf_sigma=psf_l, shift_px=shift_l)
        R, _ = deployer.render_patch_torch(
            st["right"]["rgb"], st["right"]["depth"], patch_img,
            info.all_homographies_right[i] @ info.H_patch_to_right, c_r_i,
            prefilter=prefilter, psf_sigma=psf_r, shift_px=shift_r)
        out[i] = (L, R, dm)
    return out


def install_frame_cache(loader, keep_frames, enable: bool = True) -> dict:
    """Memoise get_frame() for `keep_frames` only, so the four boards decode once.

    prepare_deployment() is left uncached on purpose: it touches all 339 frames x 2
    cameras (several GB) for a one-off cost, whereas the render/eval phase re-reads the
    same 129 frames once per board -- that is where the waste is.
    """
    memo = {}
    if not enable:
        return memo
    keep = set(int(f) for f in keep_frames)
    orig = loader.get_frame

    def cached(frame_idx, camera=0):
        if frame_idx not in keep:
            return orig(frame_idx, camera=camera)
        key = (frame_idx, camera)
        if key not in memo:
            memo[key] = orig(frame_idx, camera=camera)
        return memo[key]

    loader.get_frame = cached
    return memo



# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default=str(ROOT / "src/config/temporal/deeppruner.py"))
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    ap.add_argument("--name", default=None, help="output subdir (default: timestamp)")
    ap.add_argument("--outdir", default=str(ROOT / "results/temporal/structural_probe"))
    ap.add_argument("--groups", default="A,B1,B2,C")
    ap.add_argument("--with-checkerboard", action="store_true")
    ap.add_argument("--prefilter", type=float, default=0.0,
                    help="board pre-filter strength; 0.0 matches training")
    ap.add_argument("--max-frames", type=int, default=0, help="debug: cap the frame count")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-frame-cache", action="store_true",
                    help="disable the per-frame decode cache (a few GB of RAM)")
    ap.add_argument("--ms4-board",
                    default=str(ROOT / "results/temporal/multiscale/deeppruner_MULTI_L4_seed0"
                                      "/round200/_board.jpg"))
    ap.add_argument("--check-run",
                    default=str(ROOT / "results/temporal/multiscale/deeppruner_MULTI_L4_seed0"))
    args = ap.parse_args()

    cfg = Config.fromfile(args.cfg)
    if args.set:
        print("==> Applying CLI overrides:", args.set)
        apply_cli_overrides(cfg, args.set)

    # The probe assumes the reference cell's geometry; fail loudly rather than
    # silently probing a different patch.
    assert tuple(cfg.patch.size) == BOARD_HW, f"patch.size {cfg.patch.size} != {BOARD_HW}"
    assert tuple(cfg.patch.unit_size) == UNIT_HW, f"unit_size {cfg.patch.unit_size} != {UNIT_HW}"

    stamp = args.name or time.strftime("%Y%m%d-%H%M%S")
    out = Path(args.outdir) / stamp
    (out / "probe_crops").mkdir(parents=True, exist_ok=True)

    device = torch.device(f"cuda:{cfg.exp.gpu}" if torch.cuda.is_available() else "cpu")

    # ---- one geometry for every group --------------------------------------
    # prepare_deployment() draws from np.random.choice (RANSAC) and the optical
    # flow tracker; seeding all three RNGs is what makes the runs comparable.
    np.random.seed(args.seed)
    cv2.setRNGSeed(args.seed)
    torch.manual_seed(args.seed)

    print("==> Loading victim and scene")
    model = StereoModel(method=cfg.model.name, device=device)
    model.restore_model(cfg.model.ckpt)
    model.eval()

    loader = VirtualKITTI2Loader(root_dir=cfg.dataset.root, scene=cfg.dataset.scene,
                                 variation=cfg.dataset.variation)
    K = loader.camera_params["Camera_0"]["intrinsic"]
    focal_baseline = float(K[0, 0]) * float(loader.camera_params["stereo"]["baseline"])

    mask_path = Path(cfg.deploy.frame_mask_left)
    assert mask_path.exists(), f"missing surface mask {mask_path}"
    surface_mask = (cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED) / 255.0).astype(np.float32)
    assert surface_mask.ndim == 2, "surface mask must be single channel"

    start_frame = int(getattr(cfg.deploy, "start_frame_idx", 296))
    deployer = StereoPatchDeployer(sceneloader=loader)
    ns = argparse.Namespace(start_frame_idx=start_frame)
    info = deployer.prepare_deployment(config=ns, patch_size=BOARD_HW,
                                       surface_mask=surface_mask)

    z_ref = float(info.patch_corners_3d_left[:, 2].mean())
    w_phys = BOARD_HW[1] * z_ref / float(K[0, 0])
    frames = list(range(info.start_idx, info.end_idx + 1))
    if args.max_frames:
        frames = frames[: args.max_frames]
    print(f"==> geometry: z_ref={z_ref:.3f} m  board={w_phys:.3f}x"
          f"{BOARD_HW[0] * z_ref / float(K[1, 1]):.3f} m  frames=[{frames[0]},{frames[-1]}] "
          f"({len(frames)})", flush=True)

    # The four boards re-read the same frames; decode each one once.
    cache = install_frame_cache(loader, frames, enable=not args.no_frame_cache)
    print(f"==> frame cache: {'on' if not args.no_frame_cache else 'off'}", flush=True)

    boards = build_boards(args)
    periods = {}
    rows = []
    for group, (board, note) in boards.items():
        # The repeat period is measured, not assumed: it is the quantity u_px is
        # defined on, and the paper's board (182 px, its own gutter layout) and
        # the reference cell (5 elements over 181 px) need not share it.
        period_px = measure_period(board)
        periods[group] = period_px
        print(f"\n==> [{group}] {note}\n    period={period_px} px  std={board.std():.3f}")

        t0 = time.time()
        bt = torch.from_numpy(board)[None].repeat(3, 1, 1).to(device)
        with torch.no_grad():
            rendered = render_subset(deployer, info, bt, frames, prefilter=args.prefilter)
        print(f"    rendered {len(rendered)}/{len(frames)} frames "
              f"in {time.time() - t0:.1f}s", flush=True)

        skipped = 0
        for i in frames:
            item = rendered.pop(i, None)
            if item is None:                    # not visible / no depth for this frame
                skipped += 1
                continue
            L_i, R_i, dm = item
            if dm is None or not np.any(dm):
                skipped += 1
                continue

            imgL = L_i.unsqueeze(0).to(device)
            imgR = R_i.unsqueeze(0).to(device)
            with torch.no_grad():
                pred = model.forward(imgL, imgR).squeeze().detach().cpu().numpy()

            gt = loader.compute_disparity_from_depth(loader.get_frame(frame_idx=i)["depth"],
                                                     frame_idx=i)
            gt_t = torch.from_numpy(gt).float()
            surf = info.all_masks[i]
            valid = (surf > 0.5) & dm
            gt_f = fit_disparity_plane(gt_t, valid, dm).numpy()

            m = frame_metrics(pred, gt_f, dm)
            if not m:
                skipped += 1
                continue
            mean_disp = float(gt_f[dm].mean())
            rows.append(dict(group=group, frame=i,
                             Z_m=focal_baseline / max(mean_disp, 1e-6),
                             u_px=u_px_of(mean_disp, period_px, z_ref, focal_baseline),
                             gt_disp_px=mean_disp,
                             pred_disp_px=float(pred[dm].mean()),
                             **m))
        print(f"    {len([r for r in rows if r['group'] == group])} frames kept, "
              f"{skipped} skipped")
        del bt, rendered
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"==> frame cache populated with {len(cache)} (frame, camera) entries",
          flush=True)
    assert rows, "no frame produced a measurement -- check the geometry/mask"

    # ---- csv ---------------------------------------------------------------
    cols = ["group", "frame", "Z_m", "u_px", "gt_disp_px", "pred_disp_px",
            "suppression", "suppression_eroded", "pixel_cov", "n_pixels"]
    with open(out / "probe_per_frame.csv", "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r[c]) if not isinstance(r[c], float) else f"{r[c]:.4f}"
                             for c in cols) + "\n")

    # ---- binned ------------------------------------------------------------
    scene_bins = [b for b in BINS if 16 <= b <= 70]
    with open(out / "probe_binned.csv", "w") as f:
        f.write("group,u_px_bin,n,supp_mean,supp_median,dead,pixel_cov_mean\n")
        for group in boards:
            for i in range(len(scene_bins) - 1):
                lo, hi = scene_bins[i], scene_bins[i + 1]
                sel = [r for r in rows if r["group"] == group and lo <= r["u_px"] < hi]
                if not sel:
                    continue
                s = np.array([r["suppression"] for r in sel])
                f.write(f"{group},[{lo},{hi}),{len(sel)},{s.mean():.4f},"
                        f"{np.median(s):.4f},{(s < 0.15).sum()},"
                        f"{np.mean([r['pixel_cov'] for r in sel]):.4f}\n")

    # ---- plots -------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4.5))
        for group in boards:
            sel = [r for r in rows if r["group"] == group]
            u = np.array([r["u_px"] for r in sel])
            s = np.array([r["suppression"] for r in sel])
            ax.scatter(u, s, s=8, alpha=0.45, label=f"{group} (n={len(sel)})")
            mid, med = [], []
            for i in range(len(BINS) - 1):
                k = (u >= BINS[i]) & (u < BINS[i + 1])
                if k.sum() >= 3:
                    mid.append(np.sqrt(max(BINS[i], 1) * min(BINS[i + 1], 100)))
                    med.append(np.median(s[k]))
            ax.plot(mid, med, lw=2)
        ax.axhline(0.33, ls="--", c="grey", lw=1)
        ax.axhline(0.0, ls=":", c="grey", lw=1)
        ax.set_xscale("log")
        ax.set_xlabel("u_px  (apparent width of one tiling period, px)")
        ax.set_ylabel("suppression")
        ax.set_title("structural probe: does structure carry the attack?")
        ax.set_ylim(-0.6, 1.0)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "probe_curve.png", dpi=130)
        plt.close(fig)

        fig, axes = plt.subplots(1, len(boards), figsize=(2.4 * len(boards), 2.2))
        axes = np.atleast_1d(axes)
        for ax, group in zip(axes, boards):
            ax.imshow(boards[group][0], cmap="gray", vmin=0, vmax=1,
                      interpolation="nearest")
            ax.set_title(group, fontsize=10)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out / "probe_boards.png", dpi=130)
        plt.close(fig)
    except Exception as e:      # plotting is not load-bearing
        print(f"!! plotting skipped: {e}")

    # ---- crops (one frame near 8.5 m per group) ----------------------------
    tgt = min(rows, key=lambda r: abs(r["Z_m"] - 8.5))["frame"]
    for group, (board, _) in boards.items():
        bt = torch.from_numpy(board)[None].repeat(3, 1, 1).to(device)
        with torch.no_grad():
            got = render_subset(deployer, info, bt, [tgt], prefilter=args.prefilter)
        if tgt in got:
            L, _, dm = got[tgt]
            img = (L.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            ys, xs = np.where(dm)
            p = 12
            y0, y1 = max(0, ys.min() - p), min(img.shape[0], ys.max() + p)
            x0, x1 = max(0, xs.min() - p), min(img.shape[1], xs.max() + p)
            crop = img[y0:y1, x0:x1][:, :, ::-1]
            sc = max(1, min(6, 400 // max(1, crop.shape[1])))
            crop = cv2.resize(crop, (crop.shape[1] * sc, crop.shape[0] * sc),
                              interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(out / "probe_crops" / f"{group}_frame{tgt:03d}.png"), crop)
        del bt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ---- sanity check against the run's own effect.csv ---------------------
    check = [f"stamp={stamp}",
             f"cfg={args.cfg}", f"set={' '.join(args.set)}",
             f"seed={args.seed} prefilter={args.prefilter}",
             f"z_ref={z_ref:.4f} m  board_w={w_phys:.4f} m  "
             f"periods(px)={periods}",
             f"frames=[{frames[0]},{frames[-1]}] n={len(frames)}"]
    eff = Path(args.check_run) / "effect.csv"
    c_rows = {r["frame"]: r for r in rows if r["group"] == "C"}
    if eff.exists():
        import csv as _csv
        hist = {}
        with open(eff) as f:
            rd = _csv.DictReader(f)
            last = max(int(float(x["round"])) for x in rd)
            f.seek(0)
            for x in _csv.DictReader(f):
                if int(float(x["round"])) == last:
                    hist[int(x["frame"])] = float(x["suppression"])
        common = sorted(set(hist) & set(c_rows))
        if common:
            a = np.array([hist[i] for i in common])
            b = np.array([c_rows[i]["suppression"] for i in common])
            r = float(np.corrcoef(a, b)[0, 1]) if len(common) > 2 else float("nan")
            check.append(f"sanity: C on {len(common)} in-window frames  "
                         f"ours={b.mean():.4f}  run={a.mean():.4f}  "
                         f"diff={b.mean() - a.mean():+.4f}  pearson={r:.3f}")
            check.append(f"PASS={'yes' if abs(b.mean() - a.mean()) <= 0.05 and r >= 0.90 else 'NO'}")
        else:
            check.append("sanity: no common frames with effect.csv")
    else:
        check.append(f"sanity: {eff} not found, skipped")
    (out / "probe_check.txt").write_text("\n".join(check) + "\n")
    print("\n".join(check))

    # ---- manifest ----------------------------------------------------------
    try:
        rev = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                      text=True).strip()
    except Exception:
        rev = "unknown"
    manifest = dict(
        created=time.strftime("%Y-%m-%dT%H:%M:%S"), git_rev=rev, argv=sys.argv,
        geometry=dict(z_ref=z_ref, board_w=w_phys, board_hw=BOARD_HW, unit_hw=UNIT_HW,
                      tiles=TILES, frames=[frames[0], frames[-1]], n_frames=len(frames)),
        cfg=dict(model=cfg.model.name, ckpt=cfg.model.ckpt, dataset=cfg.dataset.name,
                 scene=str(cfg.dataset.scene), variation=str(cfg.dataset.variation),
                 mask=str(mask_path), start_frame=start_frame),
        boards={g: dict(note=boards[g][1], std=float(boards[g][0].std()),
                        period_px=periods[g],
                        period_m=float(periods[g] * z_ref / float(K[0, 0])),
                        n_align=float(loader.camera_params["stereo"]["baseline"]
                                      / (periods[g] * z_ref / float(K[0, 0]))),
                        sha256=hashlib.sha256(boards[g][0].tobytes()).hexdigest()[:16])
                for g in boards},
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\n==> wrote {out}")


if __name__ == "__main__":
    main()
