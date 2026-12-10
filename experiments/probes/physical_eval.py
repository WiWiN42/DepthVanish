# -*- encoding: utf-8 -*-
"""
@File    :   physical_eval.py
@Time    :   2026/12/10
@Author  :   probe

E3 -- score a board list under the clean/area/PSF/quantization condition matrix.

WHY
    Every number in the suppression era was measured on the point-sampled renderer. The carrier
    and mechanism probes found that the far-end effect leans on sub-resolution content, so the
    same boards must be read under a forward model closer to a real camera before any claim
    about a physically realizable patch is made. This probe is that readout: one deployment, a
    fixed list of boards, four presets, per-frame suppression plus the normalised ambiguity
    order k and the depth ratio.

PRESETS (see physical_eval.SETUP.md; all are no-ops relative to the historical render except
where listed)
    clean_digital     area_samples=1 (point sampling, the archived convention)
    area              area_samples=4 (pixel-footprint integration only)
    physical_sim      area 4 + PSF sigma U(0.3,0.8) per view per frame + 3-tone print +
                      illumination gain U(0.95,1.05) and offset U(-0.03,0.03) per frame
    physical_strict   area 4 + PSF U(0.7,1.1) + 2-tone print + gain U(0.9,1.1) + offset U(-0.05,0.05)

    Pose jitter and motion blur are NOT in these presets. They are defined in
    src/utils/physics.py and belong to the E4 training fork's EOT; adding them here would mix
    "what does the current board survive" (this probe) with "what can training fix" (E4). This
    scope decision is recorded in docs/faithful_forward.md and physical_eval.SETUP.md.

OUTPUT  results/temporal/physical_eval/<stamp>/
    clarity.csv  per_frame.csv  summary.csv  check.txt  manifest.json

RUN  (GPU box, repository root)
    python experiments/probes/physical_eval.py --cfg src/config/temporal/deeppruner.py \
        --set exp.gpu=0 --boards FAR1=results/temporal/transfer/deeppruner_FAR_seed1:300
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

PRESETS = dict(
    clean_digital=dict(area_samples=1),
    area=dict(area_samples=4),
    physical_sim=dict(area_samples=4, psf=(0.3, 0.8), quant_levels=3,
                      gain=(0.95, 1.05), offset=(-0.03, 0.03)),
    physical_strict=dict(area_samples=4, psf=(0.7, 1.1), quant_levels=2,
                         gain=(0.9, 1.1), offset=(-0.05, 0.05)),
)
PHYSICAL = {"physical_sim", "physical_strict"}


def parse_board(spec: str):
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


def boards_from_selection(path: Path):
    out = []
    for s in json.loads(path.read_text())["selected"]:
        leaf = None
        if s.get("leaf") not in (None, "full", "none"):
            h, w = str(s["leaf"]).lower().split("x")
            leaf = (int(h), int(w))
        out.append((s["label"], Path(s["run_dir"]), int(s["round"]), leaf))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default=str(ROOT / "src/config/temporal/deeppruner.py"))
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    ap.add_argument("--boards", nargs="*", default=None)
    ap.add_argument("--selection", default=None,
                    help="board_roster selection.json; used when --boards is not given")
    ap.add_argument("--presets", default="clean_digital,area,physical_sim,physical_strict")
    ap.add_argument("--draws", type=int, default=3,
                    help="independent draws of the physical presets (clean/area need 1)")
    ap.add_argument("--frames", type=int, nargs=2, default=[270, 306])
    ap.add_argument("--outdir", default=str(ROOT / "results/temporal/physical_eval"))
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    if args.boards:
        boards = [parse_board(s) for s in args.boards]
    elif args.selection:
        boards = boards_from_selection(Path(args.selection))
    else:
        ap.error("give --boards or --selection")
    preset_names = [p.strip() for p in args.presets.split(",") if p.strip()]
    unknown = [p for p in preset_names if p not in PRESETS]
    assert not unknown, f"unknown presets {unknown}; available {sorted(PRESETS)}"

    stamp = args.name or time.strftime("%Y%m%d-%H%M%S")
    out = Path(args.outdir) / stamp
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_cfg(args.cfg, args.set)
    device = torch.device(f"cuda:{cfg.exp.gpu}" if torch.cuda.is_available() else "cpu")
    scene = build_scene(cfg, seed=0, device=device)
    info = scene.deployment(patch_scale=1.0)
    frames = window_frames(scene, info, args.frames[0], args.frames[1])
    scene.install_frame_cache(frames)
    z_ref = float(info.patch_corners_3d_left[:, 2].mean())
    print(f"==> z_ref={z_ref:.3f} m frames=[{frames[0]},{frames[-1]}] n={len(frames)}")

    clarity_rows, per_frame, summary = [], [], []
    for label, run_dir, rnd, leaf in boards:
        unit = load_unit(run_dir, rnd)
        unit_used = leaf_restrict(unit, leaf) if leaf else unit
        board, meta = board_for_condition(unit_used, "full")
        cl = clarity_metrics(unit_used, z_ref)
        clarity_rows.append(dict(label=label, run=str(run_dir), round=rnd,
                                 leaf=("full" if leaf is None else f"{leaf[0]}x{leaf[1]}"),
                                 unit_sha=meta["unit_sha256"][:16], **cl))
        print(f"\n==> {label} round={rnd} leaf={leaf} std={cl['std']:.3f} "
              f"struct@far={cl['struct_px_far']:.2f}px tone={cl['tone_share']:.2f}")
        for preset in preset_names:
            ndraw = args.draws if preset in PHYSICAL else 1
            for draw in range(ndraw):
                cond = dict(PRESETS[preset])
                cond["draw_seed"] = 1000 * draw + 31
                rows = score_board(scene, info, board, frames, meta, cond)
                for r in rows:
                    r.update(label=label, preset=preset, draw=draw,
                             band=band_of(r["u_px"]))
                    per_frame.append(r)
                for sm in summarise(rows, keys=("band",)):
                    w_over_B = float(np.mean([1.0 / max(r["b_over_w"], 1e-9) for r in rows
                                              if band_of(r["u_px"]) == sm["band"]]))
                    summary.append(dict(label=label, preset=preset, draw=draw,
                                        band=sm["band"], n=sm["n"],
                                        supp_mean=sm["supp_mean"], coverage=sm["cover"],
                                        cover_2x=sm["cover_2x"], k_mean=sm["k_mean"],
                                        w_over_B=w_over_B))
                if preset == "clean_digital" and args.draws > 0:
                    pass

    assert per_frame, "no frame scored"

    write_rows(out / "clarity.csv",
               ["label", "run", "round", "leaf", "unit_sha", "std", "tone_share",
                "bright_frac", "flat_frac", "edge", "struct_board_px", "struct_px_far",
                "struct_p90_far"], clarity_rows)
    write_rows(out / "per_frame.csv",
               ["label", "preset", "draw", "frame", "u_px", "band", "suppression", "k_eff",
                "w_over_B", "depth_ratio", "pixel_cov", "n_pixels"], per_frame)
    write_rows(out / "summary.csv",
               ["label", "preset", "draw", "band", "n", "supp_mean", "coverage", "cover_2x",
                "k_mean", "w_over_B"], summary)

    # ---- compact reading: per label per preset, the far band over draws -------------------
    lines = [f"stamp={stamp}", f"git={git_rev()}", f"z_ref={z_ref:.4f}",
             f"frames=[{frames[0]},{frames[-1]}] presets={preset_names} draws={args.draws}",
             "# far band (u_px<24), mean over draws:"]
    for label, _, _, _ in boards:
        for preset in preset_names:
            sel = [r for r in summary if r["label"] == label and r["preset"] == preset
                   and r["band"] == "far"]
            if sel:
                lines.append(f"{label:28s} {preset:16s} far supp="
                             f"{np.mean([r['supp_mean'] for r in sel]):+.3f} "
                             f"cover={np.mean([r['coverage'] for r in sel]):.2f} "
                             f"cover>=2x={np.mean([r['cover_2x'] for r in sel]):.2f} "
                             f"k={np.mean([r['k_mean'] for r in sel]):.2f}")
    # ---- sanity: clean preset must reproduce the run's own effect.csv ----------------------
    label0, run_dir0, rnd0, _ = boards[0]
    if (run_dir0 / "effect.csv").exists() and "clean_digital" in preset_names:
        import csv as _csv
        last_round = max(int(float(x["round"]))
                         for x in _csv.DictReader(open(run_dir0 / "effect.csv")))
        hist = {}
        with open(run_dir0 / "effect.csv") as f:
            for x in _csv.DictReader(f):
                if int(float(x["round"])) == last_round:
                    hist[int(float(x["frame"]))] = float(x["suppression"])
        ours = {r["frame"]: r["suppression"] for r in per_frame
                if r["label"] == label0 and r["preset"] == "clean_digital"}
        common = sorted(set(hist) & set(ours))
        if common:
            a = np.array([hist[i] for i in common])
            b = np.array([ours[i] for i in common])
            rr = float(np.corrcoef(a, b)[0, 1]) if len(common) > 2 else float("nan")
            ok = abs(b.mean() - a.mean()) <= 0.05 and rr >= 0.90
            lines.append(f"sanity[{label0}/clean_digital]: n={len(common)} "
                         f"ours={b.mean():.4f} run={a.mean():.4f} "
                         f"diff={b.mean() - a.mean():+.4f} pearson={rr:.3f} "
                         f"PASS={'yes' if ok else 'NO'}")
    (out / "check.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-12:]))

    write_manifest(out, dict(probe="physical_eval", outdir=str(out),
                             boards=[(b[0], str(b[1]), b[2], b[3]) for b in boards],
                             presets={p: PRESETS[p] for p in preset_names},
                             draws=args.draws, z_ref=z_ref,
                             frames=[frames[0], frames[-1]],
                             cfg=dict(model=cfg.model.name, ckpt=cfg.model.ckpt,
                                      scene=str(cfg.dataset.scene),
                                      variation=str(cfg.dataset.variation))))
    print(f"\n==> wrote {out}")


if __name__ == "__main__":
    main()
