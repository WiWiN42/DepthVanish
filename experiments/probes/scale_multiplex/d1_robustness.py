# -*- encoding: utf-8 -*-
"""
@File    :   d1_robustness.py
@Time    :   2026/12/12
@Author  :   probe

D1 fragility suite (reporting only) -- how much of the digital far effect survives a small
imaging perturbation?

WHY
    D0 showed that the far-range effect lives at the camera-resolution edge (4 board px cells
    ~ 1.5 image px at 15 m). The D1 training runs are digital only; their clean area4 numbers
    can be close between arms in a way that hides a large difference in robustness. This probe
    re-renders each arm's final board under a small, fixed perturbation suite and reports the
    retention relative to the clean area4 render. It is NOT a gate and NOT used for training:
    it only breaks ties between arms whose clean coverage is within 0.05, and it tells P0 what
    the camera/optics chain is expected to cost.

CONDITIONS (all with area_samples=4)
    clean            no perturbation (reference)
    psf<s>           sensor PSF sigma = s frame px (0.3, 0.6)
    shift_x<d>       fixed sub-pixel shift (d, 0) frame px (e.g. 0.25, -0.25)
    shift_y<d>       fixed sub-pixel shift (0, d) frame px
The shifts are applied to both views (render_patch_torch(shift_px=...)); they stand in for the
sub-pixel sampling-phase change as the camera moves.

OUTPUT  results/temporal/scale_multiplex/D1_robustness/<stamp>/
    per_frame.csv  summary.csv  retention.csv  retention.png  check.txt  manifest.json

RUN  (GPU box, repository root)
    CUDA_VISIBLE_DEVICES=<free> python experiments/probes/scale_multiplex/d1_robustness.py \
        --cfg-run results/temporal/scale_multiplex/D1/d1_N5_k1 --frames 270 306
    # or: --runs A1=results/.../d1_N5_k1:300 A3=results/.../d1_N4_k1:300
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]   # experiments/probes/scale_multiplex/ -> repo root
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from lib import (BOARD_HW, UNIT_HW, board_from_unit, build_scene, git_rev, load_cfg,  # noqa: E402
                 score_board, sha256_array, summarise, window_frames, write_manifest,
                 write_rows)

FAR_WIN = (270, 285)
MID_WIN = (286, 300)
NEAR_WIN = (301, 306)
DEFAULT_CONDITIONS = "clean,psf0.3,psf0.6,shift_x0.25,shift_x-0.25,shift_y0.25,shift_y-0.25"


def frame_band(frame: int) -> str:
    f = int(frame)
    if FAR_WIN[0] <= f <= FAR_WIN[1]:
        return "far"
    if MID_WIN[0] <= f <= MID_WIN[1]:
        return "mid"
    if NEAR_WIN[0] <= f <= NEAR_WIN[1]:
        return "near"
    return "other"


def parse_conditions(spec: str):
    out = []
    for tok in [t.strip() for t in spec.split(",") if t.strip()]:
        t = tok.lower()
        if t == "clean":
            out.append(dict(cond="clean", psf=None, shift_px=(0.0, 0.0)))
        elif t.startswith("psf"):
            s = float(t[3:])
            out.append(dict(cond=f"psf{s:g}", psf=s, shift_px=(0.0, 0.0)))
        elif t.startswith("shift_x"):
            d = float(t[len("shift_x"):])
            out.append(dict(cond=f"shift_x{d:+g}", psf=None, shift_px=(d, 0.0)))
        elif t.startswith("shift_y"):
            d = float(t[len("shift_y"):])
            out.append(dict(cond=f"shift_y{d:+g}", psf=None, shift_px=(0.0, d)))
        else:
            raise ValueError(f"unknown condition token: {tok}")
    assert any(c["cond"] == "clean" for c in out), "the suite needs a 'clean' reference condition"
    return out


def parse_run(spec: str):
    label, rest = spec.split("=", 1)
    run_dir, rnd = rest.rsplit(":", 1)
    run_path = Path(run_dir) if Path(run_dir).is_absolute() else ROOT / run_dir
    return label, run_path, int(rnd)


def discover_runs(d1_dir: Path):
    runs = []
    for d in sorted(d1_dir.glob("d1_*")):
        if not d.is_dir() or not (d / "effect.csv").exists():
            continue
        rounds = []
        try:
            with open(d / "effect.csv") as f:
                rounds = sorted({int(float(r["round"])) for r in csv.DictReader(f)})
        except Exception:
            continue
        if rounds:
            runs.append((d.name, d, rounds[-1]))
    return runs


def load_unit_any(run_dir: Path, rnd: int) -> np.ndarray:
    """Load the checkpoint's unit and infer its shape from the file.

    Do NOT infer the shape from the archived config: every run archives its config under the
    same basename (`deeppruner.py`), and Config.fromfile imports it as a module, so a second
    load in the same process returns the first cached module (this was the A1 (32,36) vs
    (32,45) assertion in the first D1_robustness attempt). The unit file is the ground truth.
    """
    d = run_dir / f"round{rnd:03d}"
    npy = d / "_unit.npy"
    if npy.exists():
        u = np.load(npy)
        u = u.mean(axis=0) if u.ndim == 3 else u
        assert u.ndim == 2, f"{npy} has shape {u.shape}, expected a 2-D unit"
        return u.astype(np.float32)
    jpg = d / "_unit.jpg"
    assert jpg.exists(), f"neither _unit.npy nor _unit.jpg in {d}"
    img = cv2.imread(str(jpg), cv2.IMREAD_GRAYSCALE)
    assert img is not None and img.ndim == 2, f"bad unit image {jpg}"
    return (img.astype(np.float32) / 255.0 - 0.5)


def board_for_run(unit: np.ndarray) -> torch.Tensor:
    tiles = (BOARD_HW[0] // unit.shape[0], BOARD_HW[1] // unit.shape[1])
    return board_from_unit(unit, tiles=tiles, board_hw=BOARD_HW)


def build_summary(rows, keys=("band",)):
    return summarise(rows, keys=keys)


def get_metric(summary, cond, band, key, subject=None):
    for x in summary:
        if x["cond"] != cond or x["band"] != band:
            continue
        if subject is not None and x["subject"] != subject:
            continue
        return x[key]
    return float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg-run", default=None,
                    help="first D1 run dir (archived config provides the victim/dataset settings)")
    ap.add_argument("--runs", nargs="*", default=None,
                    help="LABEL=RUN_DIR:ROUND; default: every d1_* under the D1 results dir")
    ap.add_argument("--d1-dir", default=str(ROOT / "results/temporal/scale_multiplex/D1"))
    ap.add_argument("--conditions", default=DEFAULT_CONDITIONS)
    ap.add_argument("--frames", type=int, nargs=2, default=[270, 306])
    ap.add_argument("--area-samples", type=int, default=4)
    ap.add_argument("--outdir", default=str(ROOT / "results/temporal/scale_multiplex/D1_robustness"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--skip-plot", action="store_true")
    args = ap.parse_args()

    if args.area_samples < 2:
        ap.error("the fragility suite must run with --area-samples >= 2 (faithful forward)")
    conditions = parse_conditions(args.conditions)

    specs = args.runs if args.runs else None
    if specs:
        runs = [parse_run(s) for s in specs]
    else:
        runs = discover_runs(Path(args.d1_dir))
        if not runs:
            ap.error(f"no finished d1_* runs under {args.d1_dir}; pass --runs")
    first_dir = Path(args.cfg_run) if args.cfg_run else runs[0][1]
    if not first_dir.is_absolute():
        first_dir = ROOT / first_dir
    cfg_path = first_dir / "deeppruner.py"
    if not cfg_path.exists():
        ap.error(f"missing archived config {cfg_path}")
    stamp = args.name or time.strftime("%Y%m%d-%H%M%S")
    out = Path(args.outdir) / stamp
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_cfg(cfg_path, [])
    device = torch.device(f"cuda:{cfg.exp.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"==> victim={cfg.model.name} device={device}; archived config {cfg_path}")
    scene = build_scene(cfg, seed=0, device=device)
    info = scene.deployment(patch_scale=1.0, patch_size=tuple(cfg.patch.size))
    frames = window_frames(scene, info, args.frames[0], args.frames[1])
    scene.install_frame_cache(frames)
    z_ref = float(info.patch_corners_3d_left[:, 2].mean())
    print(f"==> z_ref={z_ref:.4f} m frames=[{frames[0]},{frames[-1]}] n={len(frames)} "
          f"area_samples={args.area_samples}")
    print(f"==> runs: {[(r[0], r[2]) for r in runs]}")
    print(f"==> conditions: {[c['cond'] for c in conditions]}")

    per_frame, summary = [], []
    for label, run_dir, rnd in runs:
        unit = load_unit_any(run_dir, rnd)
        unit_hw = tuple(int(v) for v in unit.shape)
        board = board_for_run(unit)
        meta = dict(kind="full", value=None, unit_w_px=int(unit_hw[1]),
                    tiles=[BOARD_HW[0] // unit_hw[0], BOARD_HW[1] // unit_hw[1]],
                    unit_sha256=sha256_array(unit))
        print(f"\n==> subject {label}  {run_dir}  round={rnd}  unit={unit_hw}")
        for cond in conditions:
            rows = score_board(scene, info, board, frames, meta,
                               dict(area_samples=args.area_samples, psf=cond["psf"],
                                    shift_px=cond["shift_px"]))
            if len(rows) < 10:
                print(f"!! {label} {cond['cond']}: only {len(rows)} frames scored -- skipped")
                continue
            for r in rows:
                r.update(subject=label, cond=cond["cond"], psf=cond["psf"],
                         shift_px=cond["shift_px"], band=frame_band(r["frame"]))
            per_frame.extend(rows)
            for sm in build_summary(rows, keys=("band",)):
                summary.append(dict(subject=label, cond=cond["cond"], **sm))
            print(f"    {cond['cond']:>12s}  "
                  f"far_cov={get_metric(summary, cond['cond'], 'far', 'cover', subject=label):.2f}  "
                  f"far_mean={get_metric(summary, cond['cond'], 'far', 'supp_mean', subject=label):+.3f}")

    assert per_frame, "no condition produced a measurement"

    # retention = condition / clean, per subject and band
    retention = []
    for label, _, _ in runs:
        for cond in [c["cond"] for c in conditions]:
            if cond == "clean":
                continue
            for band in ("far", "mid", "near"):
                cc = get_metric(summary, "clean", "far", "cover", subject=label)
                mc = get_metric(summary, "clean", "far", "supp_mean", subject=label)
                cv = get_metric(summary, cond, "far", "cover", subject=label)
                mv = get_metric(summary, cond, "far", "supp_mean", subject=label)
                retention.append(dict(subject=label, cond=cond, band=band,
                                      cover_clean=cc, cover= cv,
                                      cover_ratio=float(cv / cc) if cc else float("nan"),
                                      mean_clean=mc, mean=mv,
                                      mean_ratio=float(mv / mc) if mc else float("nan")))

    check = [
        f"stamp={stamp}", f"git={git_rev()}", f"z_ref={z_ref:.4f}",
        f"frames=[{frames[0]},{frames[-1]}] n={len(frames)}",
        f"area_samples={args.area_samples}",
        f"subjects={[(r[0], r[2]) for r in runs]}",
        f"conditions={[c['cond'] for c in conditions]}",
        "",
        "# far retention relative to clean (reporting only; no gate)",
    ]
    for label, _, _ in runs:
        clean_far = next(x for x in summary if x["subject"] == label and x["cond"] == "clean"
                         and x["band"] == "far")
        check.append(f"[{label}] clean far: mean={clean_far['supp_mean']:+.3f} "
                     f"cover@0.3={clean_far['cover']:.2f} cover@0.5={clean_far['cover_2x']:.2f}")
        rows = sorted([r for r in retention if r["subject"] == label and r["band"] == "far"],
                      key=lambda r: -r["cover_ratio"])
        for r in rows:
            check.append(f"  {r['cond']:>14s} far cover={r['cover']:.2f} "
                         f"ret={r['cover_ratio']:.2f}  mean ret={r['mean_ratio']:.2f}")
        mid = next(x for x in summary if x["subject"] == label and x["cond"] == "clean"
                   and x["band"] == "mid")
        near = next(x for x in summary if x["subject"] == label and x["cond"] == "clean"
                    and x["band"] == "near")
        check.append(f"  clean mid cover@0.3={mid['cover']:.2f}; "
                     f"clean near cover@0.3={near['cover']:.2f}")
    best = {}
    for label, _, _ in runs:
        rows = [r for r in retention if r["subject"] == label and r["band"] == "far"]
        if rows:
            best[label] = max(rows, key=lambda r: r["cover_ratio"])
    check.append("")
    check.append("# tie-breaker reading (report only): best far-retention condition per subject")
    for label, r in best.items():
        check.append(f"  {label}: {r['cond']} far cover retention {r['cover_ratio']:.2f} "
                     f"(clean cover {r['cover_clean']:.2f})")
    check += ["", "notes:",
              "- this is a reporting suite, not a gate; it does not change any D1 decision.",
              "- shifts are fixed per condition and applied to both views; they stand in for the",
              "  sub-pixel sampling-phase change as the camera moves, not for a full capture model.",
              "- use it only to break ties between arms whose clean far coverage differs by <0.05."]
    (out / "check.txt").write_text("\n".join(check) + "\n")
    print("\n".join(check[:18]))

    pf_cols = ["subject", "cond", "psf", "shift_px", "frame", "band", "u_px", "Z_m",
               "suppression", "k_eff", "b_over_w", "depth_ratio", "pixel_cov", "n_pixels"]
    write_rows(out / "per_frame.csv", pf_cols, per_frame)
    write_rows(out / "summary.csv",
               ["subject", "cond", "band", "n", "supp_mean", "supp_median", "supp_std",
                "supp_min", "cover", "cover_2x", "k_mean", "u_px_mean"], summary)
    write_rows(out / "retention.csv",
               ["subject", "cond", "band", "cover_clean", "cover", "cover_ratio",
                "mean_clean", "mean", "mean_ratio"], retention)

    if not args.skip_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            labels = [r[0] for r in runs]
            cond_names = [c["cond"] for c in conditions if c["cond"] != "clean"]
            fig, ax = plt.subplots(figsize=(max(7, 1.6 * len(cond_names) + 2), 4.2))
            width = 0.8 / max(1, len(cond_names))
            import numpy as _np
            for j, cond in enumerate(cond_names):
                vals = []
                for label in labels:
                    rr = [x for x in retention if x["subject"] == label and x["cond"] == cond
                          and x["band"] == "far"]
                    vals.append(rr[0]["cover_ratio"] if rr else _np.nan)
                ax.bar(_np.arange(len(labels)) + j * width - 0.4 + width / 2, vals, width,
                       label=cond)
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels)
            ax.set_ylabel("far coverage retention vs clean")
            ax.set_title(f"D1 fragility suite (area_samples={args.area_samples})")
            ax.legend(fontsize=7, ncol=2)
            fig.tight_layout()
            fig.savefig(out / "retention.png", dpi=130)
            plt.close(fig)
        except Exception as e:
            print(f"!! plotting skipped: {e}")

    write_manifest(out, dict(
        probe="d1_robustness", outdir=str(out),
        runs=[(label, str(run_dir), rnd) for label, run_dir, rnd in runs],
        conditions=[c["cond"] for c in conditions], area_samples=args.area_samples,
        z_ref=z_ref, frames=[frames[0], frames[-1]], cfg_run=str(cfg_path)))
    print(f"\n==> wrote {out}")


if __name__ == "__main__":
    main()
