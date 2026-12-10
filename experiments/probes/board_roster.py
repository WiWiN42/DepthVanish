# -*- encoding: utf-8 -*-
"""
@File    :   board_roster.py
@Time    :   2026/12/10
@Author  :   probe

E2.0 -- board roster: which checkpoints / printable grids carry far effect AND stay physically
clear enough to be worth a geometry test?

WHY
    The geometry probe (E2.1) needs a strong-effect board as its instrument: if the board's far
    suppression is at the noise floor, the law "suppression = k * w/B" cannot be measured.  But
    the user's own reading of the saved checkpoints is that the digital optimum drifts to a near
    black, low-contrast board with thin lines -- not the clear, printable texture the paper's
    physical patch has.  Measured on the archived units (analysis on 2026-12-10): FAR_seed1
    std 0.371 -> 0.195 and median bright-run width 12 -> 4 board px between rounds 10 and 300,
    while far coverage rises 0 -> 0.75; the 4 board px = 1.54 frame px at 14.5 m, below the
    2 frame px physical floor.  This probe therefore measures BOTH axes before choosing:

      effect      clean digital suppression on the 37 deployed frames (point sampling)
      clarity     board-space std / bright area / median bright-run width, converted to frame px
                  at 14.5 m
      retention   the same boards under the physical preset (area 4x4 + PSF + 3-tone quant)

    Candidates are the current population (FAR_seed1, CAP8x9_seed1) at several checkpoints and
    the Aug-2026 DeepPruner equalization run, whose EARLY rounds the user inspected by eye and
    found closest to the paper's texture.  Each candidate is also evaluated at several leaf
    grids: a leaf-restricted board is exactly the "clear but coarse" variant and is what E4 can
    train, so the roster yields the clarity-vs-effect frontier rather than one board.

SELECTION (fixed in board_roster.SETUP.md before the run)
    1. keep cands with far supp_mean >= 0.15
    2. take the 2 highest far supp_mean (strong instruments)
    3. take the 2 largest struct_px_far among the rest (clearest instruments)
    4. take the best equalization-run candidate among the rest, if any (the user's request)
    5. dedupe, cap at --select-max
    Selected specs are written as selection.json so geometry_probe can consume them directly.

OUTPUT  results/temporal/board_roster/<stamp>/
    candidates.csv  clean_per_frame.csv  selection.json  physical_per_frame.csv
    physical_summary.csv  check.txt  manifest.json  roster.png (optional)

RUN  (GPU box, from the repository root)
    python experiments/probes/board_roster.py --cfg src/config/temporal/deeppruner.py \
        --set exp.gpu=0
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from lib import (board_for_condition, build_scene, clarity_metrics, load_cfg, load_unit,
                 score_board, summarise, window_frames, write_manifest, write_rows,
                 band_of, git_rev)  # noqa: E402

DEFAULT_CANDIDATES = [
    "FAR1=results/temporal/transfer/deeppruner_FAR_seed1:70,150,300",
    "CAP81=results/temporal/bandwidth/deeppruner_CAP8x9_seed1:150,300",
    "EQDP=results/temporal/distance/deeppruner_vkitti2_scene18_clone_frame296_id5_EQUALIZED:"
    "20,40,60,100,200",
]
DEFAULT_LEAFS = "full,8x9,6x7,4x5"

# Physical preset used for the retention read (see board_roster.SETUP.md s4).
PHYSICAL = dict(area_samples=4, psf=(0.3, 0.8), quant_levels=3,
                gain=(0.95, 1.05), offset=(-0.03, 0.03))

CAND_COLS = ["label", "run", "round", "leaf", "kind", "value", "band", "n",
             "supp_mean", "coverage", "k_mean", "w_over_B",
             "std", "tone_share", "bright_frac", "flat_frac", "edge",
             "struct_board_px", "struct_px_far", "struct_p90_far"]
FRAME_COLS = ["label", "run", "round", "leaf", "frame", "u_px", "band", "suppression",
              "k_eff", "depth_ratio", "pixel_cov", "n_pixels"]


def parse_candidate(spec: str):
    """LABEL=RUN_DIR:ROUND[,ROUND...] -> (label, Path, [rounds])."""
    label, rest = spec.split("=", 1)
    run_dir, rounds = rest.rsplit(":", 1)
    rd = Path(run_dir) if Path(run_dir).is_absolute() else ROOT / run_dir
    return label, rd, [int(x) for x in rounds.split(",") if x.strip()]


def value_label(value):
    """'full' or 'HxW' -- no comma, so the CSV stays parseable without quoting games."""
    if value is None:
        return "full"
    return f"{value[0]}x{value[1]}"


def leaf_spec(name: str):
    """'full' -> ('full', None); '8x9' -> ('leaf', (8, 9))."""
    if name.strip().lower() in ("full", "none", ""):
        return "full", None
    h, w = name.lower().split("x")
    return "leaf", (int(h), int(w))


def summarise_by_band(rows):
    out = []
    for r in summarise(rows, keys=("band",)):
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default=str(ROOT / "src/config/temporal/deeppruner.py"))
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    ap.add_argument("--candidates", nargs="+", default=DEFAULT_CANDIDATES)
    ap.add_argument("--leafs", default=DEFAULT_LEAFS)
    ap.add_argument("--frames", type=int, nargs=2, default=[270, 306],
                    help="deployed-frame range to score (default 270 306, the training window)")
    ap.add_argument("--physical-draws", type=int, default=1,
                    help="independent draws of the physical preset per selected board")
    ap.add_argument("--select-max", type=int, default=8)
    ap.add_argument("--no-frame-cache", action="store_true")
    ap.add_argument("--outdir", default=str(ROOT / "results/temporal/board_roster"))
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    stamp = args.name or time.strftime("%Y%m%d-%H%M%S")
    out = Path(args.outdir) / stamp
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_cfg(args.cfg, args.set)
    device = torch.device(f"cuda:{cfg.exp.gpu}" if torch.cuda.is_available() else "cpu")
    scene = build_scene(cfg, seed=0, device=device)
    info = scene.deployment(patch_scale=1.0)
    frames = window_frames(scene, info, args.frames[0], args.frames[1])
    scene.install_frame_cache(frames, enable=not args.no_frame_cache)
    z_ref = float(info.patch_corners_3d_left[:, 2].mean())
    print(f"==> z_ref={z_ref:.3f} m  frames=[{frames[0]},{frames[-1]}] n={len(frames)}")

    # ---------------------------------------------------------------- candidates
    cand_rows, clean_frames, boards = [], [], {}
    skipped = []
    leaf_names = [x.strip() for x in args.leafs.split(",") if x.strip()]
    for spec in args.candidates:
        label_run, run_dir, rounds = parse_candidate(spec)
        for rnd in rounds:
            try:
                unit = load_unit(run_dir, rnd)
            except Exception as e:
                print(f"!! {label_run} round {rnd}: {e}")
                skipped.append(f"{label_run} r{rnd}: {e}")
                continue
            for leaf_name in leaf_names:
                kind, value = leaf_spec(leaf_name)
                try:
                    board, meta = board_for_condition(unit, kind, value)
                except Exception as e:
                    print(f"!! {label_run} r{rnd} {leaf_name}: {e}")
                    skipped.append(f"{label_run} r{rnd} {leaf_name}: {e}")
                    continue
                label = f"{label_run}_r{rnd}_{leaf_name}"
                clarity = clarity_metrics(meta["unit"], z_ref, z_far=14.5)
                rows = score_board(scene, info, board, frames, meta, dict(area_samples=1))
                if len(rows) < 5:
                    print(f"!! {label}: only {len(rows)} frames scored, skipped")
                    skipped.append(f"{label}: only {len(rows)} frames scored")
                    continue
                for r in rows:
                    r.update(label=label, run=label_run, round=rnd, leaf=leaf_name)
                    r["band"] = band_of(r["u_px"])
                    clean_frames.append(r)
                for s in summarise_by_band(rows):
                    w_over_B = float(np.mean([1.0 / max(r["b_over_w"], 1e-9)
                                              for r in rows if band_of(r["u_px"]) == s["band"]]))
                    cand_rows.append(dict(label=label, run=label_run, round=rnd,
                                          leaf=leaf_name, kind=kind,
                                          value=value_label(value),
                                          band=s["band"], n=s["n"],
                                          supp_mean=s["supp_mean"], coverage=s["cover"],
                                          k_mean=s["k_mean"], w_over_B=w_over_B, **clarity))
                boards[label] = dict(board=board, meta=meta, run=label_run, run_dir=run_dir,
                                     round=rnd, leaf=leaf_name, kind=kind,
                                     value=value_label(value),
                                     clarity=clarity)
                print(f"    {label:36s} far_mean={ [c for c in cand_rows if c['label']==label and c['band']=='far'][0]['supp_mean']:.3f}  "
                      f"struct@far={clarity['struct_px_far']:.2f}px")
        del run_dir

    assert cand_rows, "no candidate could be scored -- check --candidates"
    write_rows(out / "candidates.csv", CAND_COLS, cand_rows)
    write_rows(out / "clean_per_frame.csv", FRAME_COLS, clean_frames)

    # ---------------------------------------------------------------- selection
    # Rules frozen in board_roster.SETUP.md s5.  Everything below is a deterministic function of
    # the numbers above; it does not look at the physical-retention read (that is reported, not
    # used for selection -- otherwise the roster would be selected on the evaluation metric).
    far = {c["label"]: c for c in cand_rows if c["band"] == "far"}
    passing = [c for c in far.values() if c["supp_mean"] >= 0.15]
    strongest = sorted(passing, key=lambda c: -c["supp_mean"])
    clearest = sorted(passing, key=lambda c: -c["struct_px_far"])
    eq_passing = [c for c in passing if c["run"].startswith("EQ")]
    picks, seen = [], set()

    def take(cands, k):
        for c in cands:
            if len(picks) >= args.select_max or k <= 0:
                return
            # Dedupe by the board itself, not by the label: a run trained with leaf_size=8x9
            # has an "full" unit that is already piecewise constant on the 8x9 grid, so its
            # "full" and "8x9" candidates are the same board. Without this the first selection
            # spent its slots on exact duplicates (observed 2026-12-10).
            key = boards[c["label"]]["meta"]["unit_sha256"]
            if key in seen:
                continue
            seen.add(key)
            picks.append(c)
            k -= 1

    take(strongest, 2)
    take(clearest, 2)
    take(sorted(eq_passing, key=lambda c: -c["supp_mean"]), 1)
    if not picks:                      # nothing passes the effect floor: still report the best
        take(strongest, min(3, args.select_max))
    print(f"\n==> selection ({len(picks)} boards):")
    for c in picks:
        print(f"    {c['label']:36s} far={c['supp_mean']:.3f} struct@far={c['struct_px_far']:.2f}")

    selected = [dict(label=c["label"], run=c["run"], run_dir=str(boards[c["label"]]["run_dir"]),
                     round=int(c["round"]), leaf=c["leaf"], kind=c["kind"],
                     value=c["value"], far_supp_mean=float(c["supp_mean"]),
                     struct_px_far=float(c["struct_px_far"]))
                for c in picks]
    (out / "selection.json").write_text(json.dumps(
        dict(rule="board_roster.SETUP.md s5 (effect floor 0.15; 2 strongest + 2 clearest + 1 "
                  "equalization-run + dedupe)",
             selected=selected), indent=2))

    # ---------------------------------------------------------------- physical retention
    phys_frames, phys_rows = [], []
    for c in selected:
        b = boards[c["label"]]
        for draw in range(max(1, args.physical_draws)):
            cond = dict(PHYSICAL)
            cond["draw_seed"] = 1000 * draw + 17
            rows = score_board(scene, info, b["board"], frames, b["meta"], cond)
            for r in rows:
                r.update(label=c["label"], run=c["run"], round=c["round"], leaf=c["leaf"],
                         draw=draw, band=band_of(r["u_px"]))
                phys_frames.append(r)
            for s in summarise_by_band(rows):
                phys_rows.append(dict(label=c["label"], run=c["run"], round=c["round"],
                                      leaf=c["leaf"], draw=draw, band=s["band"],
                                      n=s["n"], supp_mean=s["supp_mean"],
                                      coverage=s["cover"], k_mean=s["k_mean"]))
    write_rows(out / "physical_per_frame.csv",
               FRAME_COLS[:1] + ["run", "round", "leaf", "draw"] + FRAME_COLS[4:], phys_frames)
    write_rows(out / "physical_summary.csv",
               ["label", "run", "round", "leaf", "draw", "band", "n", "supp_mean",
                "coverage", "k_mean"], phys_rows)

    # ---------------------------------------------------------------- sanity check
    # The raw board of a run must reproduce that run's own effect.csv once re-rendered by this
    # harness; the same check every probe uses to guard against a transcription error.
    check = [f"stamp={stamp}", f"git={git_rev()}", f"z_ref={z_ref:.4f}",
             f"frames=[{frames[0]},{frames[-1]}] n={len(frames)}",
             f"candidates={len(far)} passing={len(passing)} selected={len(selected)}"]
    if skipped:
        check.append(f"skipped candidates ({len(skipped)}):")
        check.extend(f"  {s}" for s in skipped)
    def _last_round(run_dir):
        return max(int(float(r["round"])) for r in csv.DictReader(open(run_dir / "effect.csv")))

    # Compare against effect.csv only for the checkpoint effect.csv holds (its last round).
    # The first run compared the r70 board with the r300 file and reported a false FAIL.
    anchor = next((c for c in cand_rows if c["band"] == "far" and c["leaf"] == "full"
                   and (boards[c["label"]]["run_dir"] / "effect.csv").exists()
                   and int(c["round"]) == _last_round(boards[c["label"]]["run_dir"])), None)
    if anchor is not None:
        run_dir = boards[anchor["label"]]["run_dir"]
        last_round = _last_round(run_dir)
        hist = {}
        with open(run_dir / "effect.csv") as f:
            for r in csv.DictReader(f):
                if int(float(r["round"])) == last_round:
                    hist[int(float(r["frame"]))] = float(r["suppression"])
        ours = {r["frame"]: r["suppression"] for r in clean_frames
                if r["label"] == anchor["label"]}
        common = sorted(set(hist) & set(ours))
        if common:
            a = np.array([hist[i] for i in common])
            b = np.array([ours[i] for i in common])
            r = float(np.corrcoef(a, b)[0, 1]) if len(common) > 2 else float("nan")
            ok = abs(b.mean() - a.mean()) <= 0.05 and r >= 0.90
            check.append(f"sanity[{anchor['label']}]: n={len(common)} ours={b.mean():.4f} "
                         f"run={a.mean():.4f} diff={b.mean() - a.mean():+.4f} pearson={r:.3f} "
                         f"PASS={'yes' if ok else 'NO'}")
    (out / "check.txt").write_text("\n".join(check) + "\n")
    print("\n".join(check))

    # ---------------------------------------------------------------- optional plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for run in sorted({c["run"] for c in far.values()}):
            sel = [c for c in far.values() if c["run"] == run]
            ax.scatter([c["struct_px_far"] for c in sel], [c["supp_mean"] for c in sel],
                       s=22, label=run)
            for c in sel:
                ax.annotate(c["round"], (c["struct_px_far"], c["supp_mean"]),
                            fontsize=6, alpha=0.7)
        ax.axvline(2.0, ls="--", c="grey", lw=1)
        ax.set_xlabel("median bright-run width at 14.5 m (frame px); 2 px = physical floor")
        ax.set_ylabel("clean digital far suppression")
        ax.set_title("E2.0 roster: effect vs physical clarity")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "roster.png", dpi=130)
        plt.close(fig)
    except Exception as e:
        print(f"!! plotting skipped: {e}")

    write_manifest(out, dict(probe="board_roster", outdir=str(out),
                             cfg=dict(model=cfg.model.name, ckpt=cfg.model.ckpt,
                                      scene=str(cfg.dataset.scene),
                                      variation=str(cfg.dataset.variation),
                                      mask=str(cfg.deploy.frame_mask_left)),
                             candidates=args.candidates, leafs=leaf_names,
                             physical=PHYSICAL, selected=selected,
                             z_ref=z_ref, frames=[frames[0], frames[-1]]))
    print(f"\n==> wrote {out}\n    read candidates.csv (effect vs clarity) and selection.json.")


if __name__ == "__main__":
    main()
