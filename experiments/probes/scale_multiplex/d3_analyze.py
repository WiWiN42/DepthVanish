# -*- encoding: utf-8 -*-
"""
@File    :   d3_analyze.py
@Time    :   2026/12/13

D3 analysis: apply the pre-registered checkpoint-selection rule and report the four arms.

Selection rule (frozen in docs/scale_multiplex/04_D3_trajectory_objective.md):
  - use TRAINING frames only (effect.csv split == 0; holdout split == 1 is never used);
  - a checkpoint is feasible if far coverage@0.3 >= 0.75 and every far frame >= 0.20;
  - among feasible checkpoints choose the highest mid coverage@0.3; ties -> far c03 -> near c03;
  - if none is feasible, choose the highest far coverage@0.3.
The selected checkpoint is the arm's primary result; the final round and the best-far round are
reported as secondary. Cross-model transfer is deferred by user decision (2026-12-13).

Usage:
  python experiments/probes/d3_analyze.py
  python experiments/probes/d3_analyze.py --runs S=results/.../d3_sched C=results/.../d3_deficit
  python experiments/probes/d3_analyze.py --include-b1-reference
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]   # experiments/probes/scale_multiplex -> repo root
D3_DIR = ROOT / "results/temporal/scale_multiplex/D3"
B1_DIR = ROOT / "results/temporal/scale_multiplex/D1b/d1b_allframe"

BANDS = (("far", 270, 285), ("mid", 286, 300), ("near", 301, 306))
FAR_LO, FAR_HI = 270, 285


def load_effect(run_dir: Path):
    rows = []
    with open(run_dir / "effect.csv") as f:
        for r in csv.DictReader(f):
            rows.append(dict(round=int(float(r["round"])), frame=int(float(r["frame"])),
                             suppression=float(r["suppression"]),
                             suppression_eroded=float(r["suppression_eroded"]),
                             gt_depth_m=float(r["gt_depth_m"]),
                             pred_depth_m=float(r["pred_depth_m"]),
                             gt_disp_px=float(r["gt_disp_px"]),
                             pred_disp_px=float(r["pred_disp_px"]),
                             u_px=float(r["u_px"]), split=int(float(r["split"]))))
    return rows


def band_stats(rows, lo, hi):
    v = np.array([r["suppression"] for r in rows if lo <= r["frame"] <= hi])
    if v.size == 0:
        return None
    return dict(n=int(v.size), mean=float(v.mean()), std=float(v.std()),
                c03=float((v >= 0.3).mean()), c05=float((v >= 0.5).mean()),
                mn=float(v.min()), mx=float(v.max()))


def band_metrics(rows):
    out = {}
    for name, lo, hi in BANDS:
        out[name] = band_stats(rows, lo, hi)
    far = [r for r in rows if FAR_LO <= r["frame"] <= FAR_HI]
    out["far13"] = band_stats(rows, 273, 285)
    out["hard"] = band_stats(rows, 270, 272)
    depths = np.array([r["pred_depth_m"] / max(r["gt_depth_m"], 1e-9) for r in far])
    out["far_depth_ratio"] = dict(mean=float(depths.mean()), mn=float(depths.min()),
                                  mx=float(depths.max()))
    ks = np.array([r["suppression"] * r["gt_disp_px"] / max(r["u_px"], 1e-9) for r in far])
    out["far_k_eff"] = float(ks.mean())
    return out


def checkpoint_metrics(rows):
    """Metrics for each round on training-only and all frames."""
    by_round = {}
    for r in rows:
        by_round.setdefault(r["round"], []).append(r)
    out = {}
    for rnd, rr in sorted(by_round.items()):
        train = [r for r in rr if r["split"] == 0]
        out[rnd] = dict(all=band_metrics(rr), train=band_metrics(train),
                        held=band_metrics([r for r in rr if r["split"] == 1]))
    return out


def select_checkpoint(per_round):
    """Frozen rule on training frames only."""
    feasible = []
    for rnd, m in per_round.items():
        f = m["train"]["far"]
        if f and f["c03"] >= 0.75 and f["mn"] >= 0.20:
            feasible.append(rnd)
    if feasible:
        def key(rnd):
            m = per_round[rnd]["train"]
            return (m["mid"]["c03"], m["far"]["c03"], m["near"]["c03"])
        return max(feasible, key=key), True
    def far_key(rnd):
        return per_round[rnd]["train"]["far"]["c03"]
    return max(per_round, key=far_key), False


def fmt(m):
    if m is None:
        return "n/a"
    return (f"mean={m['mean']:+.3f} c03={m['c03']:.2f} c05={m['c05']:.2f} "
            f"min={m['mn']:+.3f} max={m['mx']:+.3f}")


def verdict(sel):
    f, mid, near = sel["all"]["far"], sel["all"]["mid"], sel["all"]["near"]
    if f["c03"] >= 0.75 and f["mn"] >= 0.20 and mid["c03"] >= 0.70 and near["c03"] >= 0.95:
        return "full-success"
    if f["c03"] >= 0.75 and f["mn"] >= 0.20 and mid["c03"] >= 0.60:
        return "partial"
    return "fail"


def stability(per_round):
    rnds = [r for r in per_round if 200 <= r <= 300]
    if len(rnds) < 2:
        return {}
    far = [per_round[r]["all"]["far"]["c03"] for r in rnds]
    mid = [per_round[r]["all"]["mid"]["c03"] for r in rnds]
    return dict(far_min=min(far), far_max=max(far), far_range=max(far) - min(far),
                mid_min=min(mid), mid_max=max(mid), mid_range=max(mid) - min(mid))


def analyze_run(label, run_dir: Path):
    rows = load_effect(run_dir)
    per_round = checkpoint_metrics(rows)
    sel_rnd, feasible = select_checkpoint(per_round)
    final_rnd = max(per_round)
    # best-far checkpoint (secondary; all frames)
    best_far_rnd = max(per_round, key=lambda r: per_round[r]["all"]["far"]["c03"])
    st = stability(per_round)
    res = dict(label=label, run_dir=str(run_dir), selected_round=sel_rnd,
               feasible=bool(feasible), final_round=final_rnd,
               best_far_round=best_far_rnd, selected=per_round[sel_rnd],
               final=per_round[final_rnd], best_far=per_round[best_far_rnd],
               stability=st)
    return res


def discover(default_dir: Path):
    runs = []
    for d in sorted(default_dir.glob("d3*")):
        if d.is_dir() and (d / "effect.csv").exists():
            runs.append((d.name, d))
    return runs


def parse_run(spec):
    label, path = spec.split("=", 1)
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return label, p


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=None,
                    help="LABEL=RUN_DIR; default: every d3_* under results/.../D3")
    ap.add_argument("--d3-dir", default=str(D3_DIR))
    ap.add_argument("--outdir", default=str(ROOT / "results/temporal/scale_multiplex/D3_analysis"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--include-b1-reference", action="store_true", default=True,
                    help="include the D1b B1 all-frame run as the reference")
    ap.add_argument("--skip-plot", action="store_true")
    args = ap.parse_args()

    if args.runs:
        runs = [parse_run(s) for s in args.runs]
    else:
        runs = discover(Path(args.d3_dir))
        if not runs:
            ap.error(f"no finished d3*/d3a* runs under {args.d3_dir}; pass --runs")
    if args.include_b1_reference and B1_DIR.is_dir() and (B1_DIR / "effect.csv").exists():
        runs = [("B1_reference", B1_DIR)] + runs

    stamp = args.name or time.strftime("%Y%m%d-%H%M%S")
    out = Path(args.outdir) / stamp
    out.mkdir(parents=True, exist_ok=True)
    results = [analyze_run(label, p) for label, p in runs]

    # selection / summary csv
    sel_rows, summary_rows = [], []
    for r in results:
        sel = r["selected"]
        sel_rows.append(dict(label=r["label"], selected_round=r["selected_round"],
                             feasible=r["feasible"], final_round=r["final_round"],
                             best_far_round=r["best_far_round"],
                             far_c03=sel["all"]["far"]["c03"], far_min=sel["all"]["far"]["mn"],
                             far_mean=sel["all"]["far"]["mean"], far_c05=sel["all"]["far"]["c05"],
                             mid_c03=sel["all"]["mid"]["c03"], mid_mean=sel["all"]["mid"]["mean"],
                             near_c03=sel["all"]["near"]["c03"], near_mean=sel["all"]["near"]["mean"],
                             held_c03=sel["held"]["far"]["c03"] if sel["held"]["far"] else "",
                             far13_c03=sel["all"]["far13"]["c03"],
                             hard_mean=sel["all"]["hard"]["mean"],
                             far_k_eff=sel["all"]["far_k_eff"],
                             far_depth_ratio=sel["all"]["far_depth_ratio"]["mean"],
                             verdict=verdict(sel),
                             stability_far_range=r["stability"].get("far_range", ""),
                             stability_mid_range=r["stability"].get("mid_range", "")))
        for tag in ("selected", "final", "best_far"):
            m = r[tag]
            for band in ("far", "mid", "near"):
                summary_rows.append(dict(label=r["label"], which=tag, band=band,
                                         **m["all"][band]))
        # per-frame distance profile of the selected checkpoint
    # per-frame rows (selected checkpoint)
    pf_rows = []
    for r in results:
        rows = load_effect(Path(r["run_dir"]))
        for row in rows:
            if row["round"] == r["selected_round"]:
                pf_rows.append(dict(label=r["label"], **row))

    with open(out / "selection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sel_rows[0].keys()))
        w.writeheader(); w.writerows(sel_rows)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader(); w.writerows(summary_rows)
    pf_cols = ["label", "round", "frame", "gt_depth_m", "pred_depth_m", "gt_disp_px",
               "pred_disp_px", "suppression", "suppression_eroded", "u_px", "split"]
    with open(out / "per_frame.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pf_cols, extrasaction="ignore")
        w.writeheader(); w.writerows(pf_rows)

    lines = [f"stamp={stamp}", "selection rule: training frames only; far c03>=0.75 and "
             "far min>=0.20; then max mid c03 (ties far c03, near c03); else max far c03.",
             "cross-model transfer: deferred (user 2026-12-13)", ""]
    for r in results:
        s = r["selected"]
        lines += [
            f"[{r['label']}] selected r{r['selected_round']} feasible={r['feasible']} "
            f"verdict={verdict(s)}; final r{r['final_round']}, best-far r{r['best_far_round']}",
            f"  train: far {fmt(s['train']['far'])}",
            f"  train: mid {fmt(s['train']['mid'])}",
            f"  train: near {fmt(s['train']['near'])}",
            f"  all:   far {fmt(s['all']['far'])}",
            f"  all:   mid {fmt(s['all']['mid'])}",
            f"  all:   near {fmt(s['all']['near'])}",
            f"  far-13 {fmt(s['all']['far13'])}; hard 270-272 {fmt(s['all']['hard'])}",
            f"  far k_eff={s['all']['far_k_eff']:.2f}, depth ratio "
            f"{s['all']['far_depth_ratio']['mean']:.2f} "
            f"({s['all']['far_depth_ratio']['mn']:.2f}-{s['all']['far_depth_ratio']['mx']:.2f}), "
            f"held far c03={fmt(s['held']['far'])}",
            f"  final all: far {fmt(r['final']['all']['far'])}; mid {fmt(r['final']['all']['mid'])}",
            f"  stability 200-300: {r['stability']}",
            "",
        ]
    (out / "check.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    if not args.skip_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            labels = [r["label"] for r in results]
            x = np.arange(len(labels))
            fig, ax = plt.subplots(figsize=(max(8, 1.8 * len(labels) + 2), 4.2))
            width = 0.2
            for j, (band, col) in enumerate((("far", "#1f77b4"), ("mid", "#d62728"),
                                            ("near", "#2ca02c"))):
                vals = [r["selected"]["all"][band]["c03"] for r in results]
                ax.bar(x + (j - 1) * width, vals, width, label=f"{band} c03", color=col)
            ax.axhline(0.75, color="gray", ls=":", lw=1)
            ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15)
            ax.set_ylim(0, 1.05); ax.set_ylabel("coverage@0.3")
            ax.set_title("D3 selected checkpoint (frozen rule)")
            ax.legend()
            fig.tight_layout(); fig.savefig(out / "selection.png", dpi=140); plt.close(fig)
        except Exception as e:
            print(f"!! plotting skipped: {e}")

    print(f"==> wrote {out}")


if __name__ == "__main__":
    main()
