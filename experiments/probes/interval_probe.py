# -*- encoding: utf-8 -*-
"""
@File    :   interval_probe.py
@Time    :   2026/12/06
@Author    :   probe

Interval probe: does a hand-built (not optimized) interval structure work at the far, middle and
near end of the window, and can a NESTED interval structure (large intervals for the far end, finer
ones inside them for the near end) cover all three?

WHY
    DepthVanish started from naive intervals and optimized afterwards. The same order is used here:
    first find out, with no training, which interval structures the victim responds to at which
    distance; only then decide what the optimization has to find. structural_probe already showed
    that single-scale naive structures (period 36) are effective only in narrow bands of u_px
    (docs/far_range_experiments/06_reframing_and_progress.md s1, SETUP of structural_probe). This
    probe varies the period and builds nested versions. Forward passes only; nothing under src/ is
    modified.

WHAT
    Boards come from interval_boards.py (single: S_P{P}_{thin|wide}_{v|g}; nested:
    N_P{P1}-{P2}_{raw|mp}_{v|g}). All are rendered into ONE deployment geometry (one
    prepare_deployment call, fixed seeds) on the full visible range (frames 178-306), scored by
    suppression, and read three ways:
      1. by set on the project window (frames 270-306: far <= 285, mid <= 300, near beyond) --
         coverage (fraction of frames with suppression >= 0.3) and mean;
      2. against the IMAGE period p_img = P * z_ref / Z (the apparent width of one period), to test
         whether the curves of different periods collapse onto one band;
      3. against the distance Z.

OUTPUTS  results/temporal/interval_probe/<stamp>/
    per_frame.csv  summary_sets.csv  summary_by_image_period.csv  summary_by_Z.csv
    collapse.txt  check.txt  manifest.json  boards.png  curves.png

RUN (from the repository root)
    python -u experiments/probes/interval_probe.py --cfg src/config/temporal/deeppruner.py \
        --set exp.gpu=0 --name step1 --family single --with-ref-c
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

import interval_boards as IB
from structural_probe import (  # noqa: E402  (shared helpers, validated against real runs)
    BOARD_HW, UNIT_HW, load_gray, render_subset, install_frame_cache, frame_metrics, u_px_of,
)

COVERAGE_THRESHOLD = 0.3
WINDOW = (270, 306)            # the project window (3.1-14.5 m)
SET_CUTS = (285, 300)          # far <= 285 < mid <= 300 < near (as in docs/far_range_experiments/05)
P_BINS = [0, 8, 12, 16, 20, 26, 34, 46, 70, 110, 10 ** 9]
Z_BINS = [0, 3, 5, 7, 9, 11, 13, 15, 20, 40, 10 ** 9]


def set_of(frame: int):
    if not (WINDOW[0] <= frame <= WINDOW[1]):
        return None
    return "far" if frame <= SET_CUTS[0] else ("mid" if frame <= SET_CUTS[1] else "near")


def bin_of(v: float, edges) -> str:
    for i in range(len(edges) - 1):
        if edges[i] <= v < edges[i + 1]:
            hi = "inf" if edges[i + 1] >= 10 ** 8 else f"{edges[i + 1]}"
            return f"[{edges[i]},{hi})"
    return "n/a"


def build_boards(args):
    """{name: dict(board, period, family, kind, orient, variant, p2)}; period = the COARSE period
    (the one the image-period axis is defined on)."""
    out = {}
    periods = [int(x) for x in args.periods.split(",") if x.strip()]
    kinds = [x for x in args.kinds.split(",") if x.strip()]
    orients = [x for x in args.orients.split(",") if x.strip()]
    if args.family in ("single", "both"):
        for p in periods:
            for k in kinds:
                for o in orients:
                    n = IB.single_name(p, k, o)
                    out[n] = dict(board=IB.single_board(p, k, o), period=p, family="single",
                                  kind=k, orient=o, variant="", p2=0)
    if args.family == "textured":
        # elements carry a repeated texture (interval_boards.textured_board); `lo` = texture scales
        # with the period, `fx` = fixed fine texture
        for p in periods:
            for k in kinds:
                for o in orients:
                    for tx in [x for x in args.textures.split(",") if x.strip()]:
                        n = IB.textured_name(p, k, o, tx)
                        out[n] = dict(board=IB.textured_board(p, k, o, tx), period=p,
                                      family="textured", kind=k, orient=o, variant=tx, p2=0)
    if args.family in ("nested", "both"):
        for pair in [x for x in args.nested_pairs.split(",") if x.strip()]:
            p1, p2 = (int(v) for v in pair.split(":"))
            for var in [x for x in args.variants.split(",") if x.strip()]:
                for o in orients:
                    n = IB.nested_name(p1, p2, var, o)
                    out[n] = dict(board=IB.nested_board(p1, p2, var, o), period=p1, family="nested",
                                  kind="thin", orient=o, variant=var, p2=p2)
    if args.only:
        keep = [x.strip() for x in args.only.split(",") if x.strip()]
        missing = [k for k in keep if k not in out]
        assert not missing, f"--only names not built: {missing}; built: {sorted(out)}"
        out = {k: out[k] for k in keep}
    if args.with_ref_c:
        c = load_gray(Path(args.ms4_board))
        assert c.shape == BOARD_HW, f"{args.ms4_board} is {c.shape}"
        out["C_ref"] = dict(board=c, period=36, family="ref", kind="", orient="", variant="", p2=0)
    assert out, "no boards selected"
    return out


def summarize_sets(rows, boards, psfs):
    res = []
    for b in boards:
        for psf in psfs:
            sel = [r for r in rows if r["board"] == b and r["psf"] == psf and set_of(r["frame"])]
            if not sel:
                continue
            row = dict(board=b, psf=psf, n=len(sel))
            allv = np.array([r["suppression"] for r in sel])
            row.update(all_mean=allv.mean(), all_cov=(allv >= COVERAGE_THRESHOLD).mean())
            for s in ("far", "mid", "near"):
                v = np.array([r["suppression"] for r in sel if set_of(r["frame"]) == s])
                row[f"{s}_n"] = len(v)
                row[f"{s}_mean"] = float(v.mean()) if len(v) else float("nan")
                row[f"{s}_cov"] = float((v >= COVERAGE_THRESHOLD).mean()) if len(v) else float("nan")
            res.append(row)
    return res


def summarize_bins(rows, boards, psfs, key, edges):
    res = []
    for b in boards:
        for psf in psfs:
            sel = [r for r in rows if r["board"] == b and r["psf"] == psf]
            labels = sorted({bin_of(r[key], edges) for r in sel},
                            key=lambda s: float(s[1:].split(",")[0]))
            for lab in labels:
                v = np.array([r["suppression"] for r in sel if bin_of(r[key], edges) == lab])
                res.append(dict(board=b, psf=psf, bin=lab, n=len(v), mean=float(v.mean()),
                                median=float(np.median(v)),
                                cov=float((v >= COVERAGE_THRESHOLD).mean())))
    return res


def collapse_report(binned, meta, psf):
    """For single boards of the same (kind, orient): do the curves of different periods agree on
    the image-period axis? Mean |difference| of the bin means over the bins (12..70 image px) where
    both have >= 3 frames; a pair 'collapses' if that is <= 0.10 over >= 3 shared bins."""
    lines = []
    sel = [r for r in binned if r["psf"] == psf and meta[r["board"]]["family"] == "single"]
    by = {}
    for r in sel:
        by.setdefault(r["board"], {})[r["bin"]] = r
    groups = {}
    for b, m in meta.items():
        if m["family"] == "single":
            groups.setdefault((m["kind"], m["orient"]), []).append(b)
    tot = ok = 0
    for key, names in sorted(groups.items()):
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, c = names[i], names[j]
                shared = [lab for lab in by.get(a, {}) if lab in by.get(c, {})
                          and by[a][lab]["n"] >= 3 and by[c][lab]["n"] >= 3
                          and 12 <= float(lab[1:].split(",")[0]) < 70]
                if len(shared) < 3:
                    lines.append(f"{key} {a} vs {c}: only {len(shared)} shared bins (not scored)")
                    continue
                d = float(np.mean([abs(by[a][lab]["mean"] - by[c][lab]["mean"]) for lab in shared]))
                tot += 1
                ok += d <= 0.10
                lines.append(f"{key} {a} vs {c}: mean |diff| {d:.3f} over {len(shared)} bins "
                             f"-> {'collapse' if d <= 0.10 else 'no collapse'}")
    lines.append(f"pairs scored {tot}, collapsing {ok}" + (f" ({ok / tot:.0%})" if tot else ""))
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default=str(ROOT / "src/config/temporal/deeppruner.py"))
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    ap.add_argument("--name", default=None)
    ap.add_argument("--outdir", default=str(ROOT / "results/temporal/interval_probe"))
    ap.add_argument("--family", default="single", choices=["single", "nested", "both", "textured"])
    ap.add_argument("--periods", default="9,12,18,24,36,60")
    ap.add_argument("--kinds", default="thin,wide")
    ap.add_argument("--orients", default="v,g")
    ap.add_argument("--textures", default="lo,fx", help="textured family: lo (scales with period), fx (fixed fine)")
    ap.add_argument("--nested-pairs", default="36:18,36:12,60:18,36:9")
    ap.add_argument("--variants", default="raw,mp")
    ap.add_argument("--only", default="", help="comma list of board names to keep")
    ap.add_argument("--psf-sigmas", default="0",
                    help="screen-space blur sigmas (image px) to render each board under; 0 = none")
    ap.add_argument("--with-ref-c", action="store_true",
                    help="also score the MS4 board (harness check against its own effect.csv)")
    ap.add_argument("--ms4-board", default=str(ROOT / "results/temporal/multiscale/"
                                               "deeppruner_MULTI_L4_seed0/round200/_board.jpg"))
    ap.add_argument("--check-run", default=str(ROOT / "results/temporal/multiscale/"
                                               "deeppruner_MULTI_L4_seed0"))
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-frame-cache", action="store_true")
    args = ap.parse_args()

    cfg = Config.fromfile(args.cfg)
    if args.set:
        print("==> Applying CLI overrides:", args.set, flush=True)
        apply_cli_overrides(cfg, args.set)
    assert tuple(cfg.patch.size) == BOARD_HW, f"patch.size {cfg.patch.size} != {BOARD_HW}"

    boards = build_boards(args)
    psfs = [float(x) for x in args.psf_sigmas.split(",") if x.strip()]
    stamp = args.name or time.strftime("%Y%m%d-%H%M%S")
    out = Path(args.outdir) / stamp
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{cfg.exp.gpu}" if torch.cuda.is_available() else "cpu")

    # One geometry for every board (prepare_deployment draws from numpy and OpenCV).
    np.random.seed(args.seed)
    cv2.setRNGSeed(args.seed)
    torch.manual_seed(args.seed)

    print(f"==> {len(boards)} boards x {len(psfs)} blur setting(s); loading victim and scene", flush=True)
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
    frames = list(range(info.start_idx, info.end_idx + 1))
    if args.max_frames:
        frames = frames[: args.max_frames]
    print(f"==> geometry z_ref={z_ref:.3f} m  frames=[{frames[0]},{frames[-1]}] ({len(frames)})", flush=True)
    install_frame_cache(loader, frames, enable=not args.no_frame_cache)

    rows = []
    for name, meta in boards.items():
        for psf in psfs:
            t0 = time.time()
            bt = torch.from_numpy(meta["board"])[None].repeat(3, 1, 1).to(device)
            with torch.no_grad():
                rendered = render_subset(deployer, info, bt, frames, psf_sigma=psf)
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
                                         R_i.unsqueeze(0).to(device)).squeeze().detach().cpu().numpy()
                gt = loader.compute_disparity_from_depth(loader.get_frame(frame_idx=i)["depth"],
                                                         frame_idx=i)
                gt_f = fit_disparity_plane(torch.from_numpy(gt).float(),
                                           (info.all_masks[i] > 0.5) & dm, dm).numpy()
                m = frame_metrics(pred, gt_f, dm)
                if not m:
                    continue
                md = float(gt_f[dm].mean())
                rows.append(dict(board=name, psf=psf, frame=i, Z_m=focal_baseline / max(md, 1e-6),
                                 p_img=u_px_of(md, meta["period"], z_ref, focal_baseline),
                                 gt_disp_px=md, pred_disp_px=float(pred[dm].mean()),
                                 suppression=m["suppression"],
                                 suppression_eroded=m["suppression_eroded"],
                                 pixel_cov=m["pixel_cov"]))
                got += 1
            del bt, rendered
            if device.type == "cuda":
                torch.cuda.empty_cache()
            w = [r["suppression"] for r in rows if r["board"] == name and r["psf"] == psf
                 and set_of(r["frame"])]
            print(f"    {name:<22s} psf={psf:g}  frames={got}  window mean="
                  f"{(np.mean(w) if w else float('nan')):+.3f}  ({time.time() - t0:.1f}s)", flush=True)

    # ---- outputs ----------------------------------------------------------------
    cols = ["board", "psf", "frame", "Z_m", "p_img", "gt_disp_px", "pred_disp_px", "suppression",
            "suppression_eroded", "pixel_cov"]
    with open(out / "per_frame.csv", "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + "\n")

    def dump(path, recs):
        # csv.writer, not ",".join: the bin labels look like "[8,12)" and contain a comma, which
        # shifted every column of the first run's summary_by_*.csv (read back by hand then).
        if not recs:
            return
        keys = list(recs[0])
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(keys)
            for r in recs:
                w.writerow([f"{r[k]:.4f}" if isinstance(r[k], float) else r[k] for k in keys])

    sets = summarize_sets(rows, list(boards), psfs)
    by_p = summarize_bins(rows, list(boards), psfs, "p_img", P_BINS)
    by_z = summarize_bins(rows, list(boards), psfs, "Z_m", Z_BINS)
    dump(out / "summary_sets.csv", sets)
    dump(out / "summary_by_image_period.csv", by_p)
    dump(out / "summary_by_Z.csv", by_z)

    collapse = collapse_report(by_p, boards, psfs[0]) if args.family != "nested" else ["(no single boards)"]
    (out / "collapse.txt").write_text("\n".join(collapse) + "\n")

    # harness check: the reference board's window frames against the run's own effect.csv
    check = [f"stamp={stamp} cfg={args.cfg} set={' '.join(args.set)} seed={args.seed}",
             f"frames=[{frames[0]},{frames[-1]}] n={len(frames)} z_ref={z_ref:.4f}"]
    if args.with_ref_c:
        eff = Path(args.check_run) / "effect.csv"
        mine = {r["frame"]: r["suppression"] for r in rows
                if r["board"] == "C_ref" and r["psf"] == psfs[0] and set_of(r["frame"])}
        hist = {}
        if eff.exists():
            with open(eff) as f:
                for x in csv.DictReader(f):
                    if int(float(x["round"])) == 200:
                        hist[int(x["frame"])] = float(x["suppression"])
        common = sorted(set(mine) & set(hist))
        if len(common) >= 3:
            a = np.array([hist[i] for i in common]); c = np.array([mine[i] for i in common])
            r_ = float(np.corrcoef(a, c)[0, 1])
            ok = abs(c.mean() - a.mean()) <= 0.05 and r_ >= 0.90
            check.append(f"C_ref on {len(common)} window frames: ours {c.mean():.4f} vs run {a.mean():.4f} "
                         f"pearson {r_:.3f} -> {'PASS' if ok else 'CHECK'}")
        else:
            check.append("C_ref: no effect.csv to compare against")
    (out / "check.txt").write_text("\n".join(check) + "\n")
    print("\n" + "\n".join(check))
    print("\n".join(collapse[-1:]))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = list(boards)
        n = len(names); cn = min(6, n); rn = (n + cn - 1) // cn
        fig, ax = plt.subplots(rn, cn, figsize=(2.2 * cn, 1.7 * rn), squeeze=False)
        for a, nm in zip(ax.ravel(), names):
            a.imshow(boards[nm]["board"], cmap="gray", vmin=0, vmax=1)
            a.set_title(nm, fontsize=6); a.axis("off")
        for a in ax.ravel()[n:]:
            a.axis("off")
        fig.tight_layout(); fig.savefig(out / "boards.png", dpi=110); plt.close(fig)

        singles = [b for b in names if boards[b]["family"] in ("single", "textured")]
        combos = sorted({(boards[b]["kind"], boards[b]["orient"]) for b in singles})
        if combos:
            fig, ax = plt.subplots(1, len(combos), figsize=(4.4 * len(combos), 3.4), squeeze=False)
            for a, (k, o) in zip(ax[0], combos):
                for b in singles:
                    if boards[b]["kind"] != k or boards[b]["orient"] != o:
                        continue
                    pts = sorted((r["p_img"], r["suppression"]) for r in rows
                                 if r["board"] == b and r["psf"] == psfs[0])
                    a.plot([p[0] for p in pts], [p[1] for p in pts], lw=1.2,
                           label=f"P={boards[b]['period']} {boards[b]['variant']}".strip())
                a.axhline(COVERAGE_THRESHOLD, ls="--", c="grey", lw=1)
                a.set_xscale("log"); a.set_xlim(4, 150); a.set_ylim(-0.2, 1.0)
                a.set_title(f"{k}, {o}", fontsize=9)
                a.set_xlabel("image period p_img (px)"); a.set_ylabel("suppression"); a.legend(fontsize=6)
            fig.tight_layout(); fig.savefig(out / "curves.png", dpi=130); plt.close(fig)
    except Exception as e:      # plotting is not load-bearing
        print(f"!! plotting skipped: {e}")

    try:
        rev = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        rev = "unknown"
    (out / "manifest.json").write_text(json.dumps(dict(
        created=time.strftime("%Y-%m-%dT%H:%M:%S"), git_rev=rev, argv=sys.argv, z_ref=z_ref,
        frames=[frames[0], frames[-1]], window=WINDOW, set_cuts=SET_CUTS, psfs=psfs,
        tones=dict(elem=IB.ELEM_TONE, gap=IB.GAP_TONE, sub_amp=IB.SUB_AMP, sub_gap_frac=IB.SUB_GAP_FRAC),
        boards={k: dict(period=v["period"], family=v["family"], kind=v["kind"], orient=v["orient"],
                        variant=v["variant"], p2=v["p2"],
                        sha256=hashlib.sha256(v["board"].tobytes()).hexdigest()[:16])
                for k, v in boards.items()}), indent=2))
    print(f"\n==> wrote {out}")


if __name__ == "__main__":
    main()
