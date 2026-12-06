# -*- encoding: utf-8 -*-
"""
@File    :   interval_scan.py
@Time    :   2026/12/06
@Author    :   probe

Fixed-frame scan: at a far, a middle and a near frame, how does the effect of an interval board
depend on the period, on the NUMBER OF REPEATS, and on whether the elements are flat or textured?

WHY
    interval_probe step 1 swept the period on the whole trajectory, where the distance, the
    apparent period, the patch size in pixels and the number of repeats all change together. Every
    flat-element board switched on at the same distance (3.3-4.8 m) whatever its period, so the
    trajectory cannot say whether the number of repeats, the period or the missing element texture
    is what matters. Here the frame (hence the distance, disparity and background) is FIXED and only
    the board changes.

WHAT
    For each fixed frame group (default: 3 consecutive frames at far 275-277, middle 289-291, near
    302-304, averaged, because one frame can flip between runs on an unchanged board), for each
    period P, each number of repeats n (the structure is kept for n periods, centred, the rest of
    the board is uniform grey; n = all keeps the whole board) and each element type (flat or
    textured), render the board and measure suppression over the STRUCTURED part only: the
    structured region is found by rendering a second board that is 1 inside it and 0 outside and
    reading where the rendered patch is bright.

    The grey fill makes the 'patch' smaller in effect but is not a smaller physical patch (the
    mask still covers the whole board); it is a diagnostic of the repeat count, not a design.

OUTPUTS  results/temporal/interval_scan/<stamp>/
    per_frame.csv  summary.csv  check.txt  manifest.json  scan.png

RUN (from the repository root)
    python -u experiments/probes/interval_scan.py --cfg src/config/temporal/deeppruner.py \
        --set exp.gpu=1 --name scan1
"""

import argparse
import csv
import hashlib
import json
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
from structural_probe import (  # noqa: E402
    BOARD_HW, render_subset, install_frame_cache, frame_metrics, u_px_of,
)

COVERAGE_THRESHOLD = 0.3
GROUPS = {"far": (275, 277), "mid": (289, 291), "near": (302, 304)}


def parse_frames(spec: str):
    out = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        lab, _, rng = item.partition(":")
        a, _, b = rng.partition("-")
        out[lab] = (int(a), int(b or a))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default=str(ROOT / "src/config/temporal/deeppruner.py"))
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    ap.add_argument("--name", default=None)
    ap.add_argument("--outdir", default=str(ROOT / "results/temporal/interval_scan"))
    ap.add_argument("--frames", default="far:275-277,mid:289-291,near:302-304",
                    help="label:first-last, comma separated; frames of a group are averaged")
    ap.add_argument("--periods", default="12,18,24,36,60")
    ap.add_argument("--repeats", default="1,2,3,5,all")
    ap.add_argument("--kind", default="thin")
    ap.add_argument("--orients", default="v")
    ap.add_argument("--tex", default="lo", help="texture type of the textured elements: lo | fx")
    ap.add_argument("--elements", default="flat,tex")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-frame-cache", action="store_true")
    args = ap.parse_args()

    groups = parse_frames(args.frames)
    periods = [int(x) for x in args.periods.split(",") if x.strip()]
    repeats = [None if x.strip() == "all" else int(x) for x in args.repeats.split(",") if x.strip()]
    orients = [x for x in args.orients.split(",") if x.strip()]
    elements = [x for x in args.elements.split(",") if x.strip()]

    cfg = Config.fromfile(args.cfg)
    if args.set:
        print("==> Applying CLI overrides:", args.set, flush=True)
        apply_cli_overrides(cfg, args.set)
    assert tuple(cfg.patch.size) == BOARD_HW

    stamp = args.name or time.strftime("%Y%m%d-%H%M%S")
    out = Path(args.outdir) / stamp
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{cfg.exp.gpu}" if torch.cuda.is_available() else "cpu")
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
    surface_mask = (cv2.imread(str(Path(cfg.deploy.frame_mask_left)), cv2.IMREAD_UNCHANGED) / 255.0
                    ).astype(np.float32)
    deployer = StereoPatchDeployer(sceneloader=loader)
    info = deployer.prepare_deployment(
        config=argparse.Namespace(start_frame_idx=int(getattr(cfg.deploy, "start_frame_idx", 296))),
        patch_size=BOARD_HW, surface_mask=surface_mask)
    z_ref = float(info.patch_corners_3d_left[:, 2].mean())
    frames = sorted({f for a, b in groups.values() for f in range(a, b + 1)})
    print(f"==> geometry z_ref={z_ref:.3f} m  scan frames {groups}", flush=True)
    install_frame_cache(loader, frames, enable=not args.no_frame_cache)
    group_of = {f: lab for lab, (a, b) in groups.items() for f in range(a, b + 1)}

    def score(board, active):
        """{frame: dict} for one board; the metric mask is the structured part of the patch."""
        bt = torch.from_numpy(board)[None].repeat(3, 1, 1).to(device)
        with torch.no_grad():
            rendered = render_subset(deployer, info, bt, frames)
        if active is not None and not np.all(active == 1.0):
            at = torch.from_numpy(active)[None].repeat(3, 1, 1).to(device)
            with torch.no_grad():
                arender = render_subset(deployer, info, at, frames)
        else:
            arender = None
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
                # inside the patch mask the rendered pixel IS the board value (alpha-composited
                # over the frame), so the structured region is where the active board rendered bright
                bright = (a_item[0][0].detach().cpu().numpy() > 0.5)
                mask = dm & bright
                if mask.sum() < 20:
                    continue
            with torch.no_grad():
                pred = model.forward(L_i.unsqueeze(0).to(device),
                                     R_i.unsqueeze(0).to(device)).squeeze().detach().cpu().numpy()
            gt = loader.compute_disparity_from_depth(loader.get_frame(frame_idx=i)["depth"], frame_idx=i)
            gt_f = fit_disparity_plane(torch.from_numpy(gt).float(),
                                       (info.all_masks[i] > 0.5) & dm, dm).numpy()
            m = frame_metrics(pred, gt_f, mask)
            if not m:
                continue
            md = float(gt_f[mask].mean())
            res[i] = dict(supp=m["suppression"], pixel_cov=m["pixel_cov"], n_pix=m["n_pixels"],
                          Z=focal_baseline / max(md, 1e-6), disp=md)
        del bt, rendered
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return res

    rows = []
    t_all = time.time()
    for el in elements:
        textured = (el == "tex")
        for orient in orients:
            for P in periods:
                for n in repeats:
                    board, active = IB.repeat_board(P, n, args.kind, orient, textured, args.tex, args.seed)
                    name = IB.repeat_name(P, n, args.kind, orient, textured, args.tex)
                    res = score(board, active)
                    for i, r in res.items():
                        rows.append(dict(board=name, element=el, orient=orient, period=P,
                                         n_rep=("all" if n is None else n), group=group_of[i], frame=i,
                                         Z_m=r["Z"], disp_px=r["disp"], p_img=P * z_ref / r["Z"],
                                         active_px=r["n_pix"], suppression=r["supp"],
                                         pixel_cov=r["pixel_cov"]))
                    g = {lab: np.mean([r["supp"] for i, r in res.items() if group_of[i] == lab] or [np.nan])
                         for lab in groups}
                    print(f"    {name:<34s} " + "  ".join(f"{lab}={g[lab]:+.2f}" for lab in groups)
                          + f"  ({time.time() - t_all:.0f}s)", flush=True)

    # ---- outputs ---------------------------------------------------------------------------
    cols = ["board", "element", "orient", "period", "n_rep", "group", "frame", "Z_m", "disp_px",
            "p_img", "active_px", "suppression", "pixel_cov"]
    with open(out / "per_frame.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([f"{r[c]:.4f}" if isinstance(r[c], float) else r[c] for c in cols])

    summ = []
    keys = sorted({(r["element"], r["orient"], r["period"], str(r["n_rep"]), r["group"]) for r in rows},
                  key=lambda k: (k[0], k[1], k[2], 99 if k[3] == "all" else int(k[3]), k[4]))
    for el, o, P, n, grp in keys:
        v = [r for r in rows if (r["element"], r["orient"], r["period"], str(r["n_rep"]), r["group"])
             == (el, o, P, n, grp)]
        s = np.array([r["suppression"] for r in v])
        summ.append(dict(element=el, orient=o, period=P, n_rep=n, group=grp, n_frames=len(v),
                         Z_m=float(np.mean([r["Z_m"] for r in v])),
                         p_img=float(np.mean([r["p_img"] for r in v])),
                         active_px=float(np.mean([r["active_px"] for r in v])),
                         mean=float(s.mean()), cov=float((s >= COVERAGE_THRESHOLD).mean())))
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(summ[0]))
        for r in summ:
            w.writerow([f"{r[k]:.4f}" if isinstance(r[k], float) else r[k] for k in r])

    (out / "check.txt").write_text(
        f"stamp={stamp} cfg={args.cfg} set={' '.join(args.set)} seed={args.seed}\n"
        f"groups={groups} periods={periods} repeats={repeats} elements={elements} tex={args.tex} "
        f"orients={orients}\nz_ref={z_ref:.4f}\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        labs = list(groups)
        fig, ax = plt.subplots(len(elements), len(labs), figsize=(3.6 * len(labs), 3.0 * len(elements)),
                               squeeze=False)
        nlab = ["all" if n is None else str(n) for n in repeats]
        for ri, el in enumerate(elements):
            for ci, lab in enumerate(labs):
                M = np.full((len(periods), len(nlab)), np.nan)
                for pi, P in enumerate(periods):
                    for ni, n in enumerate(nlab):
                        v = [r["mean"] for r in summ if r["element"] == el and r["period"] == P
                             and r["n_rep"] == n and r["group"] == lab and r["orient"] == orients[0]]
                        if v:
                            M[pi, ni] = v[0]
                im = ax[ri][ci].imshow(M, vmin=-0.1, vmax=0.8, cmap="viridis", aspect="auto")
                ax[ri][ci].set_xticks(range(len(nlab)), nlab)
                ax[ri][ci].set_yticks(range(len(periods)), [str(p) for p in periods])
                ax[ri][ci].set_title(f"{el}, {lab}", fontsize=9)
                ax[ri][ci].set_xlabel("repeats n"); ax[ri][ci].set_ylabel("period P (board px)")
                for pi in range(len(periods)):
                    for ni in range(len(nlab)):
                        if not np.isnan(M[pi, ni]):
                            ax[ri][ci].text(ni, pi, f"{M[pi, ni]:.2f}", ha="center", va="center",
                                            fontsize=6, color="w")
        fig.tight_layout(); fig.savefig(out / "scan.png", dpi=130); plt.close(fig)
    except Exception as e:
        print(f"!! plotting skipped: {e}")

    try:
        rev = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        rev = "unknown"
    (out / "manifest.json").write_text(json.dumps(dict(
        created=time.strftime("%Y-%m-%dT%H:%M:%S"), git_rev=rev, argv=sys.argv, z_ref=z_ref,
        groups=groups, periods=periods, repeats=[("all" if n is None else n) for n in repeats],
        elements=elements, tex=args.tex, orients=orients, grey_fill=IB.GREY_FILL), indent=2))
    print(f"\n==> wrote {out}")


if __name__ == "__main__":
    main()
