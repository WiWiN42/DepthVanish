# -*- encoding: utf-8 -*-
"""
@File    :   robustness_probe.py
@Time    :   2026/12/03
@Author    :   probe

Robustness probe: how much of a board's effect survives a camera it was not trained against?

WHY
    A board is optimized on one fixed set of frames, so the training score says nothing about
    whether the effect would survive a real camera, which blurs slightly and sits at a slightly
    different sub-pixel position every time. docs/bandwidth_cap_design.md argues that boards
    which lean on detail finer than the camera can resolve lose most of their effect under
    exactly those two perturbations. This probe measures it, for any number of boards, under
    the SAME imaging conditions, so boards from different training runs can be compared.

WHAT IT DOES
    For every board it renders the deployment window (the frames a training run optimizes over)
    under a fixed list of imaging conditions and scores each render with the three criteria
    the project judges a board by:

        coverage       fraction of frames whose suppression is >= 0.3 (the attack "works")
        std            spread of suppression across frames (how uneven it is)
        adjacent_diff  mean |difference| of suppression between neighbouring frames
        mean           average suppression over the frames

    suppression = 1 - mean(predicted disparity) / mean(true disparity), inside the patch.

CONDITIONS (all in image pixels)
    clean               no perturbation: the digital render, same as a training run's effect.csv
    shift<S>            random sub-pixel shift of +/-S (default 0.5), no blur
    psf<P>+shift<S>     blur of sigma P (default 0.5 and 1.0) plus the same shift
    Every perturbed condition is repeated for --draws independent random draws (default 4) with
    seeds that differ from any training seed, and reported as mean and spread over the draws.

BOARD INPUT
    --board LABEL=ROUND_DIR   a run's checkpoint folder, e.g. .../round300. If it holds
    _unit.npy (runs from opt_video_case_eot.py) the exact values are used. Otherwise it falls back
    to _board.jpg, which is 8-bit and lossy; the label then carries a note in the outputs.

OUTPUTS  results/temporal/robustness_probe/<stamp>/
    per_frame.csv   summary.csv   check.txt   manifest.json   curves.png

RUN
    python -u experiments/probes/robustness_probe.py \
        --cfg src/config/temporal/deeppruner.py --set exp.gpu=0 \
        --board MULTI_L4=results/temporal/multiscale/deeppruner_MULTI_L4_seed0/round200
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

# src/ and this directory must be added by hand: the training scripts get src/ for free (Python
# puts the script's own directory on sys.path[0]), a probe in experiments/ does not.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "probes"))

import cv2
import torch

from config import Config
from model.stereo_model import StereoModel
from utils.dataset import VirtualKITTI2Loader
from utils.deploy import StereoPatchDeployer
from utils.eot import EOTSampler
from utils.tool import apply_cli_overrides, fit_disparity_plane

from structural_probe import (  # noqa: E402  (shared helpers, validated against real runs)
    BOARD_HW, UNIT_HW,
    load_gray, board_from_unit, unit_from_board,
    render_subset, install_frame_cache, frame_metrics, u_px_of,
)

COVERAGE_THRESHOLD = 0.3


def load_unit(round_dir: Path):
    """Return (unit in [0, 1], description of where it came from)."""
    npy = round_dir / "_unit.npy"
    if npy.exists():
        u = np.load(npy).astype(np.float32)
        u = u.reshape(-1, *u.shape[-2:]).mean(axis=0)      # (C, h, w) -> (h, w)
        assert u.shape == UNIT_HW, f"{npy}: unit {u.shape} != {UNIT_HW}"
        return u + 0.5, "_unit.npy (exact)"
    jpg = round_dir / "_board.jpg"
    assert jpg.exists(), f"neither _unit.npy nor _board.jpg in {round_dir}"
    return unit_from_board(load_gray(jpg)), "_board.jpg (8-bit, lossy)"


def criteria(supp: np.ndarray) -> dict:
    """The three judging criteria plus the mean, for one render of the window.
    `supp` must be in clip order so that neighbours in the array are neighbouring frames."""
    return dict(mean=float(supp.mean()),
                coverage=float((supp >= COVERAGE_THRESHOLD).mean()),
                std=float(supp.std()),
                adjacent_diff=float(np.abs(np.diff(supp)).mean()) if len(supp) > 1 else 0.0,
                min=float(supp.min()))


def deploy_window(loader, info, max_distance: float):
    """Same rule as the training scripts: from the first frame whose mean surface depth is
    below max_distance to the last visible frame."""
    for idx in range(info.start_idx, info.end_idx + 1):
        depth = loader.get_frame(frame_idx=idx)["depth"]
        d = depth[info.all_masks[idx] > 0.5]
        d = d[~np.isnan(d) & (d > 0)]
        if len(d) and d.mean() < max_distance:
            return list(range(idx, info.end_idx + 1))
    raise ValueError("no frame closer than max_distance")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default=str(ROOT / "src/config/temporal/deeppruner.py"))
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    ap.add_argument("--board", action="append", default=[], metavar="LABEL=ROUND_DIR",
                    help="repeatable; ROUND_DIR is a run's roundNNN folder")
    ap.add_argument("--name", default=None)
    ap.add_argument("--outdir", default=str(ROOT / "results/temporal/robustness_probe"))
    ap.add_argument("--psf-sigmas", default="0.5,1.0",
                    help="camera blur sigmas (image px) for the perturbed conditions")
    ap.add_argument("--shift-px", type=float, default=0.5,
                    help="half-width of the random sub-pixel shift (image px)")
    ap.add_argument("--draws", type=int, default=4,
                    help="independent random draws per perturbed condition")
    ap.add_argument("--eot-seed", type=int, default=1000,
                    help="first draw seed; kept far from the training default (0)")
    ap.add_argument("--seed", type=int, default=0, help="geometry seed (numpy/cv2/torch)")
    ap.add_argument("--no-frame-cache", action="store_true")
    args = ap.parse_args()
    assert args.board, "give at least one --board LABEL=ROUND_DIR"

    boards = []
    for item in args.board:
        label, _, path = item.partition("=")
        assert label and path, f"--board expects LABEL=ROUND_DIR, got {item!r}"
        unit, source = load_unit(Path(path))
        boards.append(dict(label=label, path=Path(path), unit=unit, source=source))

    cfg = Config.fromfile(args.cfg)
    if args.set:
        print("==> Applying CLI overrides:", args.set, flush=True)
        apply_cli_overrides(cfg, args.set)
    assert tuple(cfg.patch.size) == BOARD_HW, f"patch.size {cfg.patch.size} != {BOARD_HW}"
    assert tuple(cfg.patch.unit_size) == UNIT_HW, f"unit_size {cfg.patch.unit_size} != {UNIT_HW}"

    stamp = args.name or time.strftime("%Y%m%d-%H%M%S")
    out = Path(args.outdir) / stamp
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{cfg.exp.gpu}" if torch.cuda.is_available() else "cpu")

    # One geometry for every board and condition. prepare_deployment() draws from numpy and
    # OpenCV (surface-point choice, RANSAC); seeding them is what makes boards comparable.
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

    mask_path = Path(cfg.deploy.frame_mask_left)
    surface_mask = (cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED) / 255.0).astype(np.float32)
    assert surface_mask.ndim == 2, "surface mask must be single channel"

    start_frame = int(getattr(cfg.deploy, "start_frame_idx", 296))
    deployer = StereoPatchDeployer(sceneloader=loader)
    info = deployer.prepare_deployment(config=argparse.Namespace(start_frame_idx=start_frame),
                                       patch_size=BOARD_HW, surface_mask=surface_mask)
    z_ref = float(info.patch_corners_3d_left[:, 2].mean())

    max_distance = float(cfg.deploy.max_distance) if "max_distance" in cfg.deploy else 15.0
    if "min_u_px" in cfg.deploy and cfg.deploy.min_u_px:
        max_distance = UNIT_HW[1] * z_ref / float(cfg.deploy.min_u_px)
    frames = deploy_window(loader, info, max_distance)
    print(f"==> geometry z_ref={z_ref:.3f} m  window=[{frames[0]},{frames[-1]}] "
          f"({len(frames)} frames, closer than {max_distance:.1f} m)", flush=True)
    if not args.no_frame_cache:
        install_frame_cache(loader, frames)

    # ---- imaging conditions -------------------------------------------------
    conds = [dict(name="clean", psf=None, shift=0.0, draws=1),
             dict(name=f"shift{args.shift_px:g}", psf=(0.0, 0.0), shift=args.shift_px,
                  draws=args.draws)]
    for s in [float(x) for x in args.psf_sigmas.split(",") if x.strip()]:
        conds.append(dict(name=f"psf{s:g}+shift{args.shift_px:g}", psf=(s, s),
                          shift=args.shift_px, draws=args.draws))
    print("==> conditions: " + ", ".join(f"{c['name']} x{c['draws']}" for c in conds), flush=True)

    per_frame, per_draw = [], []     # per_draw: one row per (board, condition, draw)

    def render_and_score(b, cond, draw):
        t0 = time.time()
        sampler = None if cond["psf"] is None else EOTSampler(
            psf_range=cond["psf"], shift_px=cond["shift"], seed=args.eot_seed + draw)
        bt = torch.from_numpy(board_from_unit(b["unit"]))[None].repeat(3, 1, 1).to(device)
        with torch.no_grad():
            rendered = render_subset(deployer, info, bt, frames, eot=sampler)
        supp, rows = [], []
        for i in frames:
            item = rendered.pop(i, None)
            if item is None:
                continue
            L_i, R_i, dm = item
            if dm is None or not np.any(dm):
                continue
            with torch.no_grad():
                pred = model.forward(L_i.unsqueeze(0).to(device),
                                     R_i.unsqueeze(0).to(device)).squeeze().detach().cpu().numpy()
            gt = loader.compute_disparity_from_depth(loader.get_frame(frame_idx=i)["depth"],
                                                     frame_idx=i)
            gt_f = fit_disparity_plane(torch.from_numpy(gt).float(),
                                       (info.all_masks[i] > 0.5) & dm, dm).numpy()
            m = frame_metrics(pred, gt_f, dm)
            if not m:
                continue
            mean_disp = float(gt_f[dm].mean())
            supp.append(m["suppression"])
            rows.append(dict(board=b["label"], condition=cond["name"], draw=draw, frame=i,
                             Z_m=focal_baseline / max(mean_disp, 1e-6),
                             u_px=u_px_of(mean_disp, UNIT_HW[1], z_ref, focal_baseline),
                             gt_disp_px=mean_disp, pred_disp_px=float(pred[dm].mean()),
                             suppression=m["suppression"]))
        del bt, rendered
        if device.type == "cuda":
            torch.cuda.empty_cache()
        assert supp, "no frame produced a measurement -- check the geometry and mask"
        c = criteria(np.array(supp))
        per_frame.extend(rows)
        per_draw.append(dict(board=b["label"], condition=cond["name"], draw=draw,
                             n_frames=len(supp), **c))
        print(f"    {b['label']:>22s}  {cond['name']:<16s} draw {draw}  "
              f"mean={c['mean']:+.3f} coverage={c['coverage']:.2f} std={c['std']:.3f} "
              f"adj={c['adjacent_diff']:.3f}  ({time.time() - t0:.1f}s)", flush=True)

    for b in boards:
        print(f"\n==> board {b['label']}  [{b['source']}]", flush=True)
        for cond in conds:
            for d in range(cond["draws"]):
                render_and_score(b, cond, d)

    # ---- summary: mean and spread over the draws -----------------------------
    keys = ["mean", "coverage", "std", "adjacent_diff", "min"]
    summary = []
    for b in boards:
        clean = [r for r in per_draw if r["board"] == b["label"] and r["condition"] == "clean"][0]
        for cond in conds:
            sel = [r for r in per_draw if r["board"] == b["label"] and r["condition"] == cond["name"]]
            row = dict(board=b["label"], source=b["source"], condition=cond["name"], draws=len(sel))
            for k in keys:
                v = np.array([r[k] for r in sel])
                row[k] = float(v.mean())
                row[k + "_sd"] = float(v.std()) if len(v) > 1 else 0.0
            # retention: how much of the clean average effect is left under this condition
            row["retention"] = row["mean"] / clean["mean"] if abs(clean["mean"]) > 1e-9 else float("nan")
            summary.append(row)

    with open(out / "per_frame.csv", "w") as f:
        cols = ["board", "condition", "draw", "frame", "Z_m", "u_px", "gt_disp_px",
                "pred_disp_px", "suppression"]
        f.write(",".join(cols) + "\n")
        for r in per_frame:
            f.write(",".join(f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c])
                             for c in cols) + "\n")
    with open(out / "summary.csv", "w") as f:
        cols = ["board", "source", "condition", "draws"] + \
               [x for k in keys for x in (k, k + "_sd")] + ["retention"]
        f.write(",".join(cols) + "\n")
        for r in summary:
            f.write(",".join(f"{r[c]:.4f}" if isinstance(r[c], float) else
                             (f'"{r[c]}"' if c == "source" else str(r[c])) for c in cols) + "\n")

    # ---- check: the clean render must reproduce the training run's own effect.csv ----
    # Only meaningful for runs trained WITHOUT perturbation; with EOT on, effect.csv holds the
    # perturbed renders and the two are not expected to agree.
    check = [f"stamp={stamp}", f"cfg={args.cfg}", f"set={' '.join(args.set)}",
             f"window=[{frames[0]},{frames[-1]}] n={len(frames)} seed={args.seed}",
             f"conditions: " + "; ".join(f"{c['name']} x{c['draws']}" for c in conds), ""]
    for b in boards:
        m = re.search(r"round(\d+)", b["path"].name)
        eff = b["path"].parent / "effect.csv"
        clean = [r for r in per_frame if r["board"] == b["label"] and r["condition"] == "clean"]
        if not (m and eff.exists() and clean):
            check.append(f"{b['label']}: no effect.csv to compare against")
            continue
        rnd = int(m.group(1))
        hist = {}
        with open(eff) as f:
            for x in csv.DictReader(f):
                if int(float(x["round"])) == rnd:
                    hist[int(x["frame"])] = float(x["suppression"])
        mine = {r["frame"]: r["suppression"] for r in clean}
        common = sorted(set(hist) & set(mine))
        if len(common) < 3:
            check.append(f"{b['label']}: only {len(common)} frames in common with effect.csv")
            continue
        a = np.array([hist[i] for i in common])
        c = np.array([mine[i] for i in common])
        r = float(np.corrcoef(a, c)[0, 1])
        ok = abs(c.mean() - a.mean()) <= 0.05 and r >= 0.90
        check.append(f"{b['label']}: clean mean {c.mean():.3f} vs run {a.mean():.3f} "
                     f"(diff {c.mean() - a.mean():+.3f}), pearson {r:.3f} over {len(common)} frames "
                     f"-> {'PASS' if ok else 'CHECK'}  [{b['source']}]")
    (out / "check.txt").write_text("\n".join(check) + "\n")
    print("\n" + "\n".join(check))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(boards)
        cols_n = min(n, 3)
        fig, axes = plt.subplots((n + cols_n - 1) // cols_n, cols_n,
                                 figsize=(5.2 * cols_n, 3.6 * ((n + cols_n - 1) // cols_n)),
                                 squeeze=False)
        for ax, b in zip(axes.ravel(), boards):
            for cond in conds:
                sel = [r for r in per_frame if r["board"] == b["label"] and r["condition"] == cond["name"]]
                by = {}
                for r in sel:
                    by.setdefault(r["frame"], []).append((r["u_px"], r["suppression"]))
                fr = sorted(by)
                ax.plot([np.mean([v[0] for v in by[i]]) for i in fr],
                        [np.mean([v[1] for v in by[i]]) for i in fr],
                        lw=1.6, label=cond["name"])
            ax.axhline(COVERAGE_THRESHOLD, ls="--", c="grey", lw=1)
            ax.set_xscale("log")
            ax.set_title(b["label"], fontsize=10)
            ax.set_xlabel("u_px (tile width in image px; farther -> left)")
            ax.set_ylabel("suppression")
            ax.legend(fontsize=7)
        for ax in axes.ravel()[n:]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out / "curves.png", dpi=130)
        plt.close(fig)
    except Exception as e:      # plotting is not load-bearing
        print(f"!! plotting skipped: {e}")

    try:
        rev = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        rev = "unknown"
    manifest = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), git_rev=rev, argv=sys.argv,
                    window=[frames[0], frames[-1]], n_frames=len(frames), z_ref=z_ref,
                    max_distance=max_distance, coverage_threshold=COVERAGE_THRESHOLD,
                    conditions=conds, eot_seed=args.eot_seed, geometry_seed=args.seed,
                    boards=[dict(label=b["label"], path=str(b["path"]), source=b["source"],
                                 sha256=hashlib.sha256(b["unit"].tobytes()).hexdigest()[:16],
                                 std=float(b["unit"].std())) for b in boards])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\n==> wrote {out}")


if __name__ == "__main__":
    main()
