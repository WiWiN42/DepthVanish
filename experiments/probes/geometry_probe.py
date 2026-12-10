# -*- encoding: utf-8 -*-
"""
@File    :   geometry_probe.py
@Time    :   2026/12/10
@Author  :   probe

E2.1 -- does suppression follow the geometric law s = k * w/B, and does it flip sign when the
tile is wider than the stereo baseline?

WHY
    For a periodic patch the victim can lock onto a neighbouring period. If it shifts by k
    periods, the predicted disparity moves by k*u_px and, because u_px / d_gt = w/B at every
    distance, suppression = k * w / B with w the tile (unit) physical width and B the stereo
    baseline.  The relation is analytic for the CONSEQUENCE of a mistaken match; whether the
    victim is pushed (k) is not.  This probe changes only the geometry and reads the consequence:

      A  scale the print: w -> s*w, footprint -> s*footprint, texture unchanged.  Tests the
         law at a fixed texture; suppression should track w/B while the recovered k stays O(1).
      B  retile at a fixed print: N = 2..6 tiles, so w = W/N while the footprint is constant.
         N=2 makes w > B (w/B = 1.31): the first neighbour period is then at a NEGATIVE
         disparity, i.e. the "overestimate depth" direction has no valid match, so suppression
         should collapse to ~0.  This sign test is the sharpest falsification the model has.
      C  scale the print and retile together, N = 5*s, so w stays constant and only the
         footprint changes.  Isolates the footprint contribution (H2) from the period.

    Subjects come from board_roster's selection.json (default) or explicit specs.  The probe is
    forward-only and does not train; whether the same trend survives under area-integrated /
    PSF rendering is read by re-running with --area-samples 4 (E2 s6) and by physical_eval.

OUTPUT  results/temporal/geometry_probe/<stamp>/
    per_frame.csv  summary.csv  law.txt  check.txt  manifest.json  (law.png optional)

RUN  (GPU box, repository root)
    python experiments/probes/geometry_probe.py --cfg src/config/temporal/deeppruner.py \
        --set exp.gpu=0 --selection results/temporal/board_roster/<stamp>/selection.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from lib import (band_of, board_for_condition, build_scene, clarity_metrics, leaf_restrict,
                 load_cfg, load_unit, score_board, summarise, window_frames, write_manifest,
                 write_rows, git_rev)  # noqa: E402

DEFAULT_SCALES = "0.8,1.0,1.2,1.4,1.6"
DEFAULT_NS = "2,3,4,5,6"
DEFAULT_PAIRS = "0.6:3,0.8:4,1.0:5,1.2:6,1.4:7"


def parse_subject(spec: str):
    """LABEL=RUN_DIR:ROUND[:leaf=HxW] -> (label, run_dir, round, leaf)."""
    label, rest = spec.split("=", 1)
    parts = rest.split(":")
    run_dir, rnd = parts[0], int(parts[1])
    leaf = None
    for p in parts[2:]:
        if p.startswith("leaf="):
            h, w = p[5:].lower().split("x")
            leaf = (int(h), int(w))
    return label, Path(run_dir) if Path(run_dir).is_absolute() else ROOT / run_dir, rnd, leaf


def subjects_from_selection(path: Path):
    data = json.loads(path.read_text())
    out = []
    for s in data["selected"]:
        run_dir = s.get("run_dir") or s["run_dir"]
        leaf = None
        if s.get("leaf") not in (None, "full", "none"):
            h, w = str(s["leaf"]).lower().split("x")
            leaf = (int(h), int(w))
        out.append((s["label"], Path(run_dir), int(s["round"]), leaf))
    return out


def parse_pairs(s: str):
    pairs = []
    for item in s.split(","):
        if not item.strip():
            continue
        sc, n = item.split(":")
        pairs.append((float(sc), int(n)))
    return pairs


def fit_through_origin(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) < 2 or np.sum(x * x) == 0:
        return float("nan"), float("nan")
    a = float(np.sum(x * y) / np.sum(x * x))
    ss_res = float(np.sum((y - a * x) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return a, (1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default=str(ROOT / "src/config/temporal/deeppruner.py"))
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    ap.add_argument("--subjects", nargs="*", default=None,
                    help="LABEL=RUN_DIR:ROUND[:leaf=HxW]; default reads --selection")
    ap.add_argument("--selection", default=None,
                    help="board_roster selection.json (used when --subjects is not given)")
    ap.add_argument("--manip", default="A,B,C")
    ap.add_argument("--scales", default=DEFAULT_SCALES, help="A: print-scale multipliers")
    ap.add_argument("--Ns", default=DEFAULT_NS, help="B: tiling counts at fixed print")
    ap.add_argument("--pairs", default=DEFAULT_PAIRS, help="C: scale:N pairs with w constant")
    ap.add_argument("--area-samples", type=int, default=1,
                    help="1 = historical point sampling; 4 = area integration (E2 s6)")
    ap.add_argument("--frames", type=int, nargs=2, default=[270, 306])
    ap.add_argument("--outdir", default=str(ROOT / "results/temporal/geometry_probe"))
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    if args.subjects:
        subjects = [parse_subject(s) for s in args.subjects]
    elif args.selection:
        subjects = subjects_from_selection(Path(args.selection))
    else:
        ap.error("give --subjects or --selection (run board_roster first)")
    manips = [m.strip().upper() for m in args.manip.split(",") if m.strip()]
    scales = [float(s) for s in args.scales.split(",") if s.strip()]
    Ns = [int(n) for n in args.Ns.split(",") if n.strip()]
    pairs = parse_pairs(args.pairs)

    stamp = args.name or time.strftime("%Y%m%d-%H%M%S")
    out = Path(args.outdir) / stamp
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_cfg(args.cfg, args.set)
    device = torch.device(f"cuda:{cfg.exp.gpu}" if torch.cuda.is_available() else "cpu")
    scene = build_scene(cfg, seed=0, device=device)

    # Deployments are cached per print scale; a scale changes only the corners/homographies, so
    # the same fitted plane and tracked masks are reused (prepare_deployment is deterministic
    # under the re-seeded RNG, see lib.Scene.deployment).
    needed_scales = sorted({1.0} | (set(scales) if "A" in manips else set())
                           | ({p[0] for p in pairs} if "C" in manips else set()))
    print(f"==> preparing {len(needed_scales)} deployments at scales {needed_scales} "
          f"(one optical-flow tracking pass each)")
    deployments = {s: scene.deployment(patch_scale=s) for s in needed_scales}
    info0 = deployments[1.0]
    frames = window_frames(scene, info0, args.frames[0], args.frames[1])
    scene.install_frame_cache(frames)
    z_ref = float(info0.patch_corners_3d_left[:, 2].mean())
    print(f"==> z_ref={z_ref:.3f} m frames=[{frames[0]},{frames[-1]}] n={len(frames)} "
          f"area_samples={args.area_samples}")

    per_frame, summary, law_lines = [], [], ["# E2.1 law reading", f"# area_samples={args.area_samples}"]
    cond_meta = {}   # (subject, cond) -> dict for law.txt

    for label, run_dir, rnd, leaf in subjects:
        unit = load_unit(run_dir, rnd)
        unit_used = leaf_restrict(unit, leaf) if leaf else unit
        clarity = clarity_metrics(unit_used, z_ref)
        print(f"\n==> subject {label}  round={rnd} leaf={leaf}  "
              f"struct@far={clarity['struct_px_far']:.2f}px std={clarity['std']:.3f}")
        conditions = []
        if "A" in manips:
            conditions += [("A", f"A_s{s:g}", s, None) for s in scales]
        if "B" in manips:
            conditions += [("B", f"B_N{n}", 1.0, n) for n in Ns]
        if "C" in manips:
            conditions += [("C", f"C_s{s:g}_N{n}", s, n) for s, n in pairs]

        for manip, cond, s, n in conditions:
            if manip == "A":
                board, meta = board_for_condition(unit_used, "full")
            else:                                   # B and C retile at a fixed print
                board, meta = board_for_condition(unit_used, "retile", n)
            meta = dict(meta)
            meta["unit_w_px"] = int(round(meta["unit_w_px"] * s))   # ref-frame unit width
            rows = score_board(scene, deployments[s], board, frames, meta,
                               dict(area_samples=args.area_samples))
            if len(rows) < 5:
                print(f"!! {label} {cond}: only {len(rows)} frames scored, skipped")
                continue
            for r in rows:
                r.update(subject=label, manip=manip, cond=cond, scale=s,
                         N=(n if n is not None else -1), band=band_of(r["u_px"]),
                         w_over_B=1.0 / max(r["b_over_w"], 1e-9))
                per_frame.append(r)
            for sm in summarise(rows, keys=("band",)):
                summary.append(dict(subject=label, manip=manip, cond=cond, scale=s,
                                    N=(n if n is not None else -1), band=sm["band"],
                                    n=sm["n"], supp_mean=sm["supp_mean"],
                                    coverage=sm["cover"], k_mean=sm["k_mean"],
                                    w_over_B=float(np.mean(
                                        [1.0 / max(r["b_over_w"], 1e-9) for r in rows
                                         if band_of(r["u_px"]) == sm["band"]]))))
            cond_meta[(label, cond)] = dict(manip=manip, scale=s, N=n,
                                            w_over_B=float(np.mean(
                                                [1.0 / max(r["b_over_w"], 1e-9) for r in rows])))

    assert per_frame, "no condition produced a measurement"

    # ---------------------------------------------------------------- law reading
    subj_labels = sorted({r["subject"] for r in per_frame})
    for label in subj_labels:
        law_lines.append(f"\n## subject {label}")
        a_rows = [r for r in summary if r["subject"] == label and r["manip"] == "A"]
        for band in ("far", "mid"):
            pts = [(r["w_over_B"], r["supp_mean"]) for r in a_rows if r["band"] == band]
            if len(pts) >= 2:
                x, y = zip(*pts)
                slope, r2 = fit_through_origin(x, y)
                law_lines.append(
                    f"A[{band}] through-origin slope={slope:.3f} R2={r2:.3f}  "
                    + " ".join(f"(w/B={xx:.3f},s={yy:.3f})" for xx, yy in pts))
        b_rows = [r for r in summary if r["subject"] == label and r["manip"] == "B"]
        for band in ("far", "mid"):
            pts = [(r["w_over_B"], r["supp_mean"]) for r in b_rows if r["band"] == band]
            if pts:
                law_lines.append(f"B[{band}] " + " ".join(
                    f"(w/B={xx:.3f},s={yy:.3f})" for xx, yy in pts))
                sign_pts = [yy for xx, yy in pts if xx > 1.0]
                law_lines.append(f"B[{band}] sign test: w/B>1 -> s={sign_pts} "
                                 f"(model predicts <=~0.1)")
        c_rows = [r for r in summary if r["subject"] == label and r["manip"] == "C"]
        if c_rows:
            wbs = sorted({round(r["w_over_B"], 3) for r in c_rows})
            law_lines.append(f"C: w/B values {wbs} (should be constant by construction)")

    # ---------------------------------------------------------------- sanity
    check = [f"stamp={stamp}", f"git={git_rev()}", f"z_ref={z_ref:.4f}",
             f"subjects={[s[0] for s in subjects]} manips={manips}",
             f"area_samples={args.area_samples} frames=[{frames[0]},{frames[-1]}]"]
    label0, run_dir0, rnd0, _ = subjects[0]
    anchor = next((r for r in summary if r["subject"] == label0 and r["manip"] == "A"
                   and abs(r["scale"] - 1.0) < 1e-9), None)
    if args.area_samples != 1:
        check.append("sanity skipped: --area-samples > 1 renders a different forward than the "
                     "point-sampled effect.csv it would be compared with")
    elif anchor is not None and (run_dir0 / "effect.csv").exists():
        import csv as _csv
        last_round = max(int(float(x["round"]))
                         for x in _csv.DictReader(open(run_dir0 / "effect.csv")))
        hist = {}
        with open(run_dir0 / "effect.csv") as f:
            for x in _csv.DictReader(f):
                if int(float(x["round"])) == last_round:
                    hist[int(float(x["frame"]))] = float(x["suppression"])
        ours = {r["frame"]: r["suppression"] for r in per_frame
                if r["subject"] == label0 and r["cond"] == "A_s1"}
        common = sorted(set(hist) & set(ours))
        if common:
            a = np.array([hist[i] for i in common])
            b = np.array([ours[i] for i in common])
            rr = float(np.corrcoef(a, b)[0, 1]) if len(common) > 2 else float("nan")
            ok = abs(b.mean() - a.mean()) <= 0.05 and rr >= 0.90
            check.append(f"sanity[{label0}/A_s1] n={len(common)} ours={b.mean():.4f} "
                         f"run={a.mean():.4f} diff={b.mean() - a.mean():+.4f} "
                         f"pearson={rr:.3f} PASS={'yes' if ok else 'NO'}")
    (out / "check.txt").write_text("\n".join(check + [""] + law_lines) + "\n")
    print("\n".join(check))
    print("\n".join(law_lines[-6:]))

    # ---------------------------------------------------------------- csv + manifest
    cols = ["subject", "manip", "cond", "scale", "N", "frame", "u_px", "band", "suppression",
            "k_eff", "w_over_B", "depth_ratio", "pixel_cov", "n_pixels"]
    write_rows(out / "per_frame.csv", cols, per_frame)
    write_rows(out / "summary.csv",
               ["subject", "manip", "cond", "scale", "N", "band", "n", "supp_mean",
                "coverage", "k_mean", "w_over_B"], summary)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for label in subj_labels:
            for band, mk in (("far", "o"), ("mid", "s")):
                sel = [r for r in summary if r["subject"] == label and r["manip"] in ("A", "B")
                       and r["band"] == band]
                ax.scatter([r["w_over_B"] for r in sel], [r["supp_mean"] for r in sel],
                           marker=mk, s=28, label=f"{label} {band}")
        xs = np.linspace(0, max(1.4, max(r["w_over_B"] for r in summary) * 1.05), 50)
        ax.plot(xs, np.clip(xs, 0, 1), "k--", lw=1, label="s = k*w/B (k=1)")
        ax.axvline(1.0, ls=":", c="grey", lw=1)
        ax.set_xlabel("w / B (tile physical width over stereo baseline)")
        ax.set_ylabel("suppression")
        ax.set_title("E2.1 geometry probe: A (scale) and B (retile)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "law.png", dpi=130)
        plt.close(fig)
    except Exception as e:
        print(f"!! plotting skipped: {e}")
    write_manifest(out, dict(probe="geometry_probe", outdir=str(out),
                             subjects=[(s[0], str(s[1]), s[2], s[3]) for s in subjects],
                             manips=manips, scales=scales, Ns=Ns, pairs=pairs,
                             area_samples=args.area_samples, z_ref=z_ref,
                             frames=[frames[0], frames[-1]],
                             cfg=dict(model=cfg.model.name, ckpt=cfg.model.ckpt,
                                      scene=str(cfg.dataset.scene),
                                      variation=str(cfg.dataset.variation))))
    print(f"\n==> wrote {out}")


if __name__ == "__main__":
    main()
