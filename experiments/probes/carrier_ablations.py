# -*- encoding: utf-8 -*-
"""
@File    :   carrier_ablations.py
@Time    :   2026/12/06
@Author    :   probe

Carrier ablation: which part of a trained board carries its mid- and far-range effect?

WHY
    interval_probe / interval_scan showed that hand-built interval structures (flat or textured
    elements, any period, any number of repeats, single or nested) have NO effect beyond about 5 m,
    while the trained boards work out to 12-14 m. Their effect is therefore carried by something the
    naive boards do not have. Here a trained board is taken apart: pieces of its tile are flattened,
    kept alone, quantized, scaled or shuffled, and the board is re-scored at a fixed far, middle and
    near frame group. Forward passes only; nothing under src/ is modified.

WHAT  (every variant is built from the board's 32x36 unit, tiled 4x5 like the training board)
    base             the unmodified board (checked against the run's own effect.csv)
    zones            top / mid / bot thirds of the unit rows and left / mid / right thirds of the
                     columns, each flattened to its mean, one zone at a time
    marginals        rowmean (each row replaced by its mean: horizontal bands only), colmean
                     (vertical strips only), sep (row + column profiles), resid (what is left when
                     the profiles are removed)
    lowpass / median gaussian blur sigma 2 and 4 board px; 7x7 median (removes structures narrower
                     than about 4 px, i.e. thin lines), all circular so tiling stays seamless
    quantize         2 tones and 3 tones (tone means of the bins)
    contrast / invert  contrast x0.5 and x0.75 around the unit mean; tone inversion
    tile jitter      every tile circularly shifted by its own random offset along x (same content,
                     the regular repeat is broken)
    scramble_diff    every tile phase-scrambled independently (same spectrum, different content)
    scramble_same    one phase-scrambled unit repeated (same spectrum, layout destroyed, periodic)
    footprint        keep nx x ny tiles (nx in 1,2,3,5; ny in 1,2,4), centred, the rest of the board
                     grey; the metric is taken over the kept part only (as in interval_scan)

    Scored at three fixed frame groups, 3 consecutive frames averaged each (one frame can flip
    between runs on an unchanged board): far 275-277 (~11-12 m), mid 289-291 (~7 m),
    near 302-304 (~4 m).

OUTPUTS  results/temporal/carrier_ablations/<stamp>/
    per_frame.csv  summary.csv  consistency.txt  check.txt  manifest.json  variants.png  ablation.png

RUN (from the repository root)
    python -u experiments/probes/carrier_ablations.py --cfg src/config/temporal/deeppruner.py \
        --set exp.gpu=1 --name ablate1 \
        --board FAR1=results/temporal/transfer/deeppruner_FAR_seed1/round300 \
        --board FAR0=results/temporal/transfer/deeppruner_FAR_seed0/round300 \
        --board FAR2=results/temporal/transfer/deeppruner_FAR_seed2/round300 \
        --board ALL0=results/temporal/transfer/deeppruner_ALL_seed0/round300
"""

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "probes"))

import cv2
import torch

from config import Config
from model.stereo_model import StereoModel
from utils.dataset import VirtualKITTI2Loader
from utils.deploy import StereoPatchDeployer
from utils.tool import apply_cli_overrides, fit_disparity_plane

from structural_probe import (  # noqa: E402
    BOARD_HW, UNIT_HW, TILES, board_from_unit, render_subset, install_frame_cache, frame_metrics,
)

COVERAGE_THRESHOLD = 0.3
GREY = 0.5


# ----------------------------------------------------------------------------- unit transforms
def _wrap_pad(a: np.ndarray, k: int) -> np.ndarray:
    return np.pad(a, ((k, k), (k, k)), mode="wrap")


def _circ_gauss(u: np.ndarray, sigma: float) -> np.ndarray:
    k = int(4 * sigma) + 1
    p = _wrap_pad(u, k).astype(np.float32)
    b = cv2.GaussianBlur(p, (0, 0), sigma)
    return b[k:-k, k:-k]


def _circ_median(u: np.ndarray, size: int) -> np.ndarray:
    k = size
    p = (np.clip(_wrap_pad(u, k), 0, 1) * 255).astype(np.uint8)
    m = cv2.medianBlur(p, size).astype(np.float32) / 255.0
    return m[k:-k, k:-k]


def _zone(u: np.ndarray, axis: str, which: int) -> np.ndarray:
    out = u.copy()
    h, w = u.shape
    if axis == "row":
        e = np.linspace(0, h, 4).astype(int)
        out[e[which]:e[which + 1], :] = u[e[which]:e[which + 1], :].mean()
    else:
        e = np.linspace(0, w, 4).astype(int)
        out[:, e[which]:e[which + 1]] = u[:, e[which]:e[which + 1]].mean()
    return out


def _marginals(u: np.ndarray):
    g = float(u.mean())
    row = u.mean(axis=1, keepdims=True) - g          # (h,1)
    col = u.mean(axis=0, keepdims=True) - g          # (1,w)
    return g, row, col


def _quantize(u: np.ndarray, k: int) -> np.ndarray:
    edges = np.quantile(u, np.linspace(0, 1, k + 1)[1:-1])
    idx = np.digitize(u, edges)
    out = np.zeros_like(u)
    for j in range(k):
        sel = idx == j
        if sel.any():
            out[sel] = u[sel].mean()
    return out


def _phase_scramble(u: np.ndarray, rng) -> np.ndarray:
    """Same amplitude spectrum, random phases; mean and std restored, clipped to [0, 1]."""
    f = np.fft.fft2(u - u.mean())
    ph = np.angle(np.fft.fft2(rng.standard_normal(u.shape)))
    g = np.real(np.fft.ifft2(np.abs(f) * np.exp(1j * ph)))
    g = (g - g.mean()) / (g.std() + 1e-9) * u.std() + u.mean()
    return np.clip(g, 0, 1).astype(np.float32)


def board_from_tiles(tiles) -> np.ndarray:
    """tiles: nested list [ty][tx] of units; same padding rule as board_from_unit."""
    rows = [np.concatenate(r, axis=1) for r in tiles]
    board = np.concatenate(rows, axis=0)
    out = np.full(BOARD_HW, GREY, dtype=np.float32)
    out[: board.shape[0], : board.shape[1]] = board
    return out


def unit_variants(u: np.ndarray, seed: int = 0) -> dict:
    """{name: board} for every unit-level variant. `u` in [0, 1], shape UNIT_HW."""
    rng = np.random.default_rng(seed)
    g, row, col = _marginals(u)
    h, w = u.shape
    V = {"base": board_from_unit(u)}
    for k, nm in enumerate(("top", "mid", "bot")):
        V[f"flat_{nm}"] = board_from_unit(_zone(u, "row", k))
    for k, nm in enumerate(("left", "mid", "right")):
        V[f"flat_col_{nm}"] = board_from_unit(_zone(u, "col", k))
    V["rowmean"] = board_from_unit(np.clip(g + np.repeat(row, w, axis=1), 0, 1))
    V["colmean"] = board_from_unit(np.clip(g + np.repeat(col, h, axis=0), 0, 1))
    V["sep"] = board_from_unit(np.clip(g + row + col, 0, 1))
    V["resid"] = board_from_unit(np.clip(u - row - col, 0, 1))
    V["lowpass_s2"] = board_from_unit(_circ_gauss(u, 2.0))
    V["lowpass_s4"] = board_from_unit(_circ_gauss(u, 4.0))
    V["median7"] = board_from_unit(_circ_median(u, 7))
    V["quant2"] = board_from_unit(_quantize(u, 2))
    V["quant3"] = board_from_unit(_quantize(u, 3))
    V["contrast_x0.5"] = board_from_unit(np.clip(g + 0.5 * (u - g), 0, 1))
    V["contrast_x0.75"] = board_from_unit(np.clip(g + 0.75 * (u - g), 0, 1))
    V["invert"] = board_from_unit(1.0 - u)
    ty, tx = TILES
    V["tile_jitter"] = board_from_tiles(
        [[np.roll(u, int(rng.integers(0, w)), axis=1) for _ in range(tx)] for _ in range(ty)])
    V["scramble_diff"] = board_from_tiles(
        [[_phase_scramble(u, rng) for _ in range(tx)] for _ in range(ty)])
    V["scramble_same"] = board_from_unit(_phase_scramble(u, rng))
    return V


def footprint_variants(u: np.ndarray, nxs=(1, 2, 3, 5), nys=(1, 2, 4)) -> dict:
    """{name: (board, active)}: keep nx x ny tiles, centred, the rest of the board grey."""
    full = board_from_unit(u)
    H, W = BOARD_HW
    uh, uw = UNIT_HW
    out = {}
    for ny in nys:
        for nx in nxs:
            if (ny, nx) == TILES:
                continue
            hh, ww = ny * uh, nx * uw
            y0, x0 = (H - hh) // 2, (W - ww) // 2
            b = np.full(BOARD_HW, GREY, dtype=np.float32)
            a = np.zeros(BOARD_HW, dtype=np.float32)
            b[y0:y0 + hh, x0:x0 + ww] = full[:hh, :ww]
            a[y0:y0 + hh, x0:x0 + ww] = 1.0
            out[f"foot_{nx}x{ny}"] = (b, a)
    return out


# ----------------------------------------------------------------------------- run helpers
def load_unit(round_dir: Path):
    npy = round_dir / "_unit.npy"
    assert npy.exists(), f"{npy} missing (needs a run of opt_video_case_eot.py)"
    u = np.load(npy).astype(np.float32)
    u = u.reshape(-1, *u.shape[-2:]).mean(axis=0)
    assert u.shape == UNIT_HW, f"{npy}: {u.shape} != {UNIT_HW}"
    return u + 0.5


def parse_groups(spec: str):
    out = {}
    for item in spec.split(","):
        lab, _, rng_ = item.strip().partition(":")
        a, _, b = rng_.partition("-")
        out[lab] = (int(a), int(b or a))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default=str(ROOT / "src/config/temporal/deeppruner.py"))
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    ap.add_argument("--board", action="append", default=[], metavar="LABEL=ROUND_DIR")
    ap.add_argument("--name", default=None)
    ap.add_argument("--outdir", default=str(ROOT / "results/temporal/carrier_ablations"))
    ap.add_argument("--frames", default="far:275-277,mid:289-291,near:302-304")
    ap.add_argument("--only", default="", help="comma list of variant names to keep (plus base)")
    ap.add_argument("--no-footprint", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-frame-cache", action="store_true")
    args = ap.parse_args()
    assert args.board, "give at least one --board LABEL=ROUND_DIR"

    boards = []
    for item in args.board:
        label, _, path = item.partition("=")
        assert label and path, f"--board expects LABEL=ROUND_DIR, got {item!r}"
        boards.append(dict(label=label, path=Path(path), unit=load_unit(Path(path))))
    groups = parse_groups(args.frames)

    cfg = Config.fromfile(args.cfg)
    if args.set:
        print("==> Applying CLI overrides:", args.set, flush=True)
        apply_cli_overrides(cfg, args.set)
    assert tuple(cfg.patch.size) == BOARD_HW and tuple(cfg.patch.unit_size) == UNIT_HW

    stamp = args.name or time.strftime("%Y%m%d-%H%M%S")
    out = Path(args.outdir) / stamp
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{cfg.exp.gpu}" if torch.cuda.is_available() else "cpu")
    np.random.seed(args.seed); cv2.setRNGSeed(args.seed); torch.manual_seed(args.seed)

    print("==> loading victim and scene", flush=True)
    model = StereoModel(method=cfg.model.name, device=device)
    model.restore_model(cfg.model.ckpt)
    model.eval()
    loader = VirtualKITTI2Loader(root_dir=cfg.dataset.root, scene=cfg.dataset.scene,
                                 variation=cfg.dataset.variation)
    K = loader.camera_params["Camera_0"]["intrinsic"]
    focal_baseline = float(K[0, 0]) * float(loader.camera_params["stereo"]["baseline"])
    surface_mask = (cv2.imread(str(Path(cfg.deploy.frame_mask_left)), cv2.IMREAD_UNCHANGED) / 255.0
                    ).astype(np.float32)
    deployer = StereoPatchDeployer(sceneloader=loader)
    info = deployer.prepare_deployment(
        config=argparse.Namespace(start_frame_idx=int(getattr(cfg.deploy, "start_frame_idx", 296))),
        patch_size=BOARD_HW, surface_mask=surface_mask)
    z_ref = float(info.patch_corners_3d_left[:, 2].mean())
    frames = sorted({f for a, b in groups.values() for f in range(a, b + 1)})
    group_of = {f: lab for lab, (a, b) in groups.items() for f in range(a, b + 1)}
    print(f"==> geometry z_ref={z_ref:.3f} m  groups {groups}", flush=True)
    install_frame_cache(loader, frames, enable=not args.no_frame_cache)

    def score(board, active=None):
        bt = torch.from_numpy(board)[None].repeat(3, 1, 1).to(device)
        with torch.no_grad():
            rendered = render_subset(deployer, info, bt, frames)
        arender = None
        if active is not None:
            at = torch.from_numpy(active)[None].repeat(3, 1, 1).to(device)
            with torch.no_grad():
                arender = render_subset(deployer, info, at, frames)
        res = {}
        for i in frames:
            item = rendered.pop(i, None)
            if item is None:
                continue
            L_i, R_i, dm = item
            if dm is None or not np.any(dm):
                continue
            mask = dm
            if arender is not None:
                a_item = arender.pop(i, None)
                if a_item is None:
                    continue
                mask = dm & (a_item[0][0].detach().cpu().numpy() > 0.5)
                if mask.sum() < 20:
                    continue
            with torch.no_grad():
                pred = model.forward(L_i.unsqueeze(0).to(device),
                                     R_i.unsqueeze(0).to(device)).squeeze().detach().cpu().numpy()
            gt = loader.compute_disparity_from_depth(loader.get_frame(frame_idx=i)["depth"], frame_idx=i)
            gt_f = fit_disparity_plane(torch.from_numpy(gt).float(),
                                       (info.all_masks[i] > 0.5) & dm, dm).numpy()
            m = frame_metrics(pred, gt_f, mask)
            if m:
                res[i] = dict(supp=m["suppression"], n_pix=m["n_pixels"],
                              Z=focal_baseline / max(float(gt_f[mask].mean()), 1e-6))
        del bt, rendered
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return res

    keep = [x.strip() for x in args.only.split(",") if x.strip()]
    rows, shown = [], {}
    t_all = time.time()
    for b in boards:
        V = {k: (v, None) for k, v in unit_variants(b["unit"], args.seed).items()}
        if not args.no_footprint:
            V.update(footprint_variants(b["unit"]))
        if keep:
            V = {k: v for k, v in V.items() if k == "base" or k in keep}
        shown[b["label"]] = {k: v[0] for k, v in V.items()}
        for name, (board, active) in V.items():
            res = score(board, active)
            for i, r in res.items():
                rows.append(dict(board=b["label"], variant=name, group=group_of[i], frame=i,
                                 Z_m=r["Z"], active_px=r["n_pix"], suppression=r["supp"]))
            g = {lab: np.mean([r["supp"] for i, r in res.items() if group_of[i] == lab] or [np.nan])
                 for lab in groups}
            print(f"    {b['label']:<6s} {name:<16s} " + "  ".join(f"{lab}={g[lab]:+.2f}" for lab in groups)
                  + f"  ({time.time() - t_all:.0f}s)", flush=True)

    # ---- outputs -----------------------------------------------------------------------
    cols = ["board", "variant", "group", "frame", "Z_m", "active_px", "suppression"]
    with open(out / "per_frame.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for r in rows:
            w.writerow([f"{r[c]:.4f}" if isinstance(r[c], float) else r[c] for c in cols])

    summ = {}
    for r in rows:
        summ.setdefault((r["board"], r["variant"], r["group"]), []).append(r["suppression"])
    base = {(bd, g): np.mean(v) for (bd, vn, g), v in summ.items() if vn == "base"}
    srows = []
    for (bd, vn, g), v in summ.items():
        m = float(np.mean(v)); b0 = base.get((bd, g), float("nan"))
        srows.append(dict(board=bd, variant=vn, group=g, n_frames=len(v), mean=m,
                          delta_vs_base=m - b0, retention=(m / b0 if b0 and b0 > 0.05 else float("nan"))))
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(list(srows[0]))
        for r in srows:
            w.writerow([f"{r[k]:.4f}" if isinstance(r[k], float) else r[k] for k in r])

    # consistency across the trained boards: mean delta and how many boards lose >= 0.2
    variants = []
    for r in srows:
        if r["variant"] not in variants:
            variants.append(r["variant"])
    labs = list(groups)
    lines = [f"boards: {[b['label'] for b in boards]}  groups: {groups}",
             "variant            " + "  ".join(f"{g:>22s}" for g in labs),
             "                   " + "  ".join(f"{'mean  d>=0.2lost/n':>22s}" for _ in labs)]
    for vn in variants:
        cells = []
        for g in labs:
            ds = [r["delta_vs_base"] for r in srows if r["variant"] == vn and r["group"] == g]
            ms = [r["mean"] for r in srows if r["variant"] == vn and r["group"] == g]
            cells.append(f"{np.mean(ms):+.2f} {sum(d <= -0.2 for d in ds)}/{len(ds)}".rjust(22))
        lines.append(vn.ljust(19) + "  ".join(cells))
    (out / "consistency.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))

    # check: the unmodified board against the run's own effect.csv at the same frames
    check = [f"stamp={stamp} cfg={args.cfg} set={' '.join(args.set)} seed={args.seed}"]
    for b in boards:
        mrd = re.search(r"round(\d+)", b["path"].name)
        eff = b["path"].parent / "effect.csv"
        mine = {r["frame"]: r["suppression"] for r in rows if r["board"] == b["label"] and r["variant"] == "base"}
        hist = {}
        if mrd and eff.exists():
            with open(eff) as f:
                for x in csv.DictReader(f):
                    if int(float(x["round"])) == int(mrd.group(1)):
                        hist[int(x["frame"])] = float(x["suppression"])
        common = sorted(set(mine) & set(hist))
        if len(common) >= 3:
            a = np.array([hist[i] for i in common]); c = np.array([mine[i] for i in common])
            ok = abs(c.mean() - a.mean()) <= 0.10
            check.append(f"{b['label']}: base on {len(common)} frames ours {c.mean():.3f} vs run {a.mean():.3f} "
                         f"(diff {c.mean() - a.mean():+.3f}) -> {'PASS' if ok else 'CHECK'}")
        else:
            check.append(f"{b['label']}: no effect.csv to compare against")
    (out / "check.txt").write_text("\n".join(check) + "\n")
    print("\n" + "\n".join(check))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        first = boards[0]["label"]
        names = list(shown[first])
        n = len(names); cn = 8; rn = (n + cn - 1) // cn
        fig, ax = plt.subplots(rn, cn, figsize=(1.9 * cn, 1.5 * rn), squeeze=False)
        for a, nm in zip(ax.ravel(), names):
            a.imshow(shown[first][nm], cmap="gray", vmin=0, vmax=1); a.set_title(nm, fontsize=6); a.axis("off")
        for a in ax.ravel()[n:]:
            a.axis("off")
        fig.tight_layout(); fig.savefig(out / "variants.png", dpi=110); plt.close(fig)

        fig, ax = plt.subplots(1, len(labs), figsize=(4.6 * len(labs), 0.28 * len(variants) + 1.2), squeeze=False)
        for a, g in zip(ax[0], labs):
            ms = [[r["mean"] for r in srows if r["variant"] == vn and r["group"] == g] for vn in variants]
            a.barh(range(len(variants)), [np.mean(m) for m in ms],
                   xerr=[[np.mean(m) - min(m) for m in ms], [max(m) - np.mean(m) for m in ms]], capsize=2)
            a.axvline(COVERAGE_THRESHOLD, ls="--", c="grey", lw=1)
            a.set_yticks(range(len(variants)), variants, fontsize=6); a.invert_yaxis()
            a.set_title(f"{g} (mean over boards, bar = min..max)", fontsize=8)
        fig.tight_layout(); fig.savefig(out / "ablation.png", dpi=130); plt.close(fig)
    except Exception as e:
        print(f"!! plotting skipped: {e}")

    try:
        rev = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        rev = "unknown"
    (out / "manifest.json").write_text(json.dumps(dict(
        created=time.strftime("%Y-%m-%dT%H:%M:%S"), git_rev=rev, argv=sys.argv, z_ref=z_ref, groups=groups,
        boards=[dict(label=b["label"], path=str(b["path"]),
                     sha256=hashlib.sha256(b["unit"].tobytes()).hexdigest()[:16], std=float(b["unit"].std()))
                for b in boards]), indent=2))
    print(f"\n==> wrote {out}")


if __name__ == "__main__":
    main()
