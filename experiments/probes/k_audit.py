# -*- encoding: utf-8 -*-
"""
@File    :   k_audit.py
@Time    :   2026/12/10
@Author  :   probe

E1 -- offline audit of the ambiguity order k in the existing suppression-era runs.

WHY
    The far-range analysis (docs/faithful_forward.md and the discussion it records) reads a run's
    suppression as s = k * w/B: w/B is pure geometry (tile physical width over stereo baseline)
    and k is "how many tiling periods the victim was actually pushed by".  Before any new GPU
    experiment we can read k out of every archived effect.csv.  This probe is that reading: no
    model, no rendering, no training, CPU only.

WHAT IS READ, AND WHAT IT IS NOT
    k = (gt_disp - pred_disp) / u_px is algebraically identical to suppression * B/w (the
    repository already records it as shift_over_u, and docs/far_range_experiments/README.md
    notes shift_over_u = B/w * suppression).  It is therefore NOT an independent measurement of
    the mechanism: it is suppression normalised by the geometric ceiling.  E1 tests (a) whether
    that normalised quantity sits near 1 in the mid band, (b) how it falls with u_px, and (c)
    whether it is the same across tiling counts N in a single population.  The independent
    mechanism tests are the sign condition in geometry_probe (w > B) and, if needed, the
    per-pixel diagnostic D1.

BLOCKS
    A  current population (Dec 2026: eot runs, equalized, same GPU box) -- the k-vs-u_px shape.
    B  Sep 2026 population -- the ONLY place with N != 5 in the same population (the resolution
       group used unit_size=(16,18) -> N=10 and (64,90) -> N=2), so the cross-N comparison is
       made inside this block only.  Block A and B are never mixed: the baseline regression
       between the populations is unresolved (docs/baseline_regression/).
    P  optional extra runs (probes' reference boards) for a descriptive cross-check.

OUTPUT  results/temporal/k_audit/<stamp>/
    per_frame.csv  run_summary.csv  block_summary.csv  check.txt  manifest.json
    (k_vs_upx.png when matplotlib is available; plotting is not load-bearing)

RUN  (CPU; on the Mac copy the results are already synced)
    python experiments/probes/k_audit.py \
        --block-a results/temporal/transfer results/temporal/bandwidth \
        --block-b results/temporal/distance results/temporal/resolution \
        --outdir results/temporal/k_audit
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

# This probe is CPU-only on purpose: it must run on the Mac copy, where torch/cv2 are not
# installed.  It therefore does NOT import experiments/lib.py (which pulls in torch through the
# victim wrappers); the few helpers it needs are duplicated below and kept identical.
ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = ROOT

FAR_MAX_U_PX = 24.0
MID_MAX_U_PX = 46.0


def band_of(u_px: float) -> str:
    if u_px < FAR_MAX_U_PX:
        return "far"
    if u_px < MID_MAX_U_PX:
        return "mid"
    return "near"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def write_rows(path, cols, rows) -> None:
    with open(path, "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(f"{r[c]:.6g}" if isinstance(r.get(c), float) else str(r.get(c, ""))
                             for c in cols) + "\n")


def write_manifest(out_dir: Path, payload: dict) -> None:
    payload = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), git_rev=git_rev(),
                   argv=sys.argv, **payload)
    (out_dir / "manifest.json").write_text(json.dumps(payload, indent=2, default=str))

DEFAULTS = dict(
    block_a=["results/temporal/transfer", "results/temporal/bandwidth"],
    block_b=["results/temporal/distance", "results/temporal/resolution"],
)

# Distance to the fitted surface centroid at the reference frame, docs/patch_scale_design.md s2.
# Constant across every run of this cell (same scene, frame and mask), and only used to
# reconstruct u_px for the oldest effect.csv variant, which did not write a u_px column.
REF_CENTROID_DEPTH_M = 5.593
BOARD_W_PX = 181.0


def find_runs(paths):
    """Every run directory (a directory holding effect.csv) under the given paths."""
    runs = []
    for p in paths:
        p = Path(p) if Path(p).is_absolute() else REPO_ROOT / p
        if not p.exists():
            print(f"!! missing {p}, skipped", file=sys.stderr)
            continue
        if (p / "effect.csv").exists():
            runs.append(p)
        else:
            runs.extend(sorted(c for c in p.iterdir() if c.is_dir()
                               and (c / "effect.csv").exists()))
    # de-duplicate while keeping order
    seen, out = set(), []
    for r in runs:
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


def infer_run_name(run: Path) -> str:
    return run.name


def infer_n(run: Path):
    """Tiling count N from the archived config the run wrote (unit_size and patch size)."""
    for py in sorted(run.glob("*.py")):
        if py.name.startswith("opt_video_case"):      # the entry-script snapshot
            continue
        try:
            txt = py.read_text(errors="ignore")
        except Exception:
            continue
        m_unit = re.search(r"unit_size\s*=\s*\((\d+)\s*,\s*(\d+)\)", txt)
        m_size = re.search(r"\bsize\s*=\s*\((\d+)\s*,\s*(\d+)\)", txt)
        if m_unit and m_size:
            unit_w = int(m_unit.group(2))
            size_w = int(m_size.group(2))
            return int(round(size_w / unit_w)), py.name
    return None, None


def infer_script(run: Path) -> str:
    for py in sorted(run.glob("opt_video_case*.py")):
        return py.stem
    return "?"


def read_effect(run: Path, n_tiles):
    """Rows of effect.csv with the columns that matter, tolerant to the 7/9/11-column variants.

    The oldest runs (Aug 2026) wrote only 7 columns and no u_px; it is reconstructed from the
    mean depth as u_px = (board_w / N) * z_ref / Z, which is the same convention effect.csv uses
    (1 board px = 1 image px at z_ref).  n_tiles comes from the archived config.
    """
    path = run / "effect.csv"
    rows = []
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        cols = set(rd.fieldnames or [])
        need = {"round", "frame", "gt_disp_px", "pred_disp_px", "suppression"}
        if not need.issubset(cols):
            raise ValueError(f"{path}: missing columns {sorted(need - cols)}")
        has_shift = "shift_over_u" in cols
        has_split = "split" in cols
        has_u = "u_px" in cols
        has_z = "gt_depth_m" in cols
        if not has_u and not (has_z and n_tiles):
            raise ValueError(f"{path}: no u_px and cannot reconstruct it (gt_depth_m/N)")
        for r in rd:
            try:
                round_i = int(float(r["round"]))
                g = float(r["gt_disp_px"])
                p = float(r["pred_disp_px"])
                s = float(r["suppression"])
                if has_u:
                    u = float(r["u_px"])
                else:
                    z = float(r["gt_depth_m"])
                    u = (BOARD_W_PX / float(n_tiles)) * REF_CENTROID_DEPTH_M / max(z, 1e-6)
                if not np.isfinite(u) or u <= 0:
                    continue
            except (TypeError, ValueError):
                continue
            k = float(r["shift_over_u"]) if has_shift else (g - p) / max(u, 1e-9)
            rows.append(dict(round=round_i, frame=int(float(r["frame"])),
                             u_px=u, gt=g, pred=p, suppression=s, k=k,
                             split=int(float(r["split"])) if has_split and r["split"] not in
                             ("", "nan") else -1))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block-a", nargs="+", default=DEFAULTS["block_a"],
                    help="current-population run parents (k-vs-u_px shape)")
    ap.add_argument("--block-b", nargs="+", default=DEFAULTS["block_b"],
                    help="Sep-population run parents (cross-N test)")
    ap.add_argument("--extra", nargs="*", default=[],
                    help="optional additional run parents (block P, descriptive)")
    ap.add_argument("--outdir", default=str(REPO_ROOT / "results/temporal/k_audit"))
    ap.add_argument("--name", default=None, help="output subdir (default: timestamp)")
    args = ap.parse_args()

    stamp = args.name or time.strftime("%Y%m%d-%H%M%S")
    out = Path(args.outdir) / stamp
    out.mkdir(parents=True, exist_ok=True)

    blocks = {"A": args.block_a, "B": args.block_b, "P": args.extra}
    per_frame, run_rows, check_lines, inputs = [], [], [], {}
    for block, parents in blocks.items():
        if not parents:
            continue
        runs = find_runs(parents)
        print(f"==> block {block}: {len(runs)} runs")
        for run in runs:
            n, cfg_name = infer_n(run)
            try:
                eff = read_effect(run, n)
            except Exception as e:                       # a broken run must not kill the audit
                print(f"!! {run}: {e}")
                check_lines.append(f"SKIP {run.name}: {e}")
                continue
            rows = []
            for r in eff:
                band = band_of(r["u_px"])
                rows.append(dict(block=block, run=run.name, script=infer_script(run),
                                 N=(n if n is not None else -1), round=r["round"],
                                 frame=r["frame"], u_px=r["u_px"], band=band,
                                 suppression=r["suppression"], k_eff=r["k"],
                                 gt_disp_px=r["gt"], pred_disp_px=r["pred"],
                                 split=r["split"]))
            per_frame.extend(rows)
            last_round = max(r["round"] for r in rows)
            all_sel = [r for r in rows if r["round"] == last_round]
            working = int(np.mean([r["suppression"] for r in all_sel]) >= 0.25)
            for band in ("far", "mid", "near", "all"):
                sel = [r for r in rows if (band == "all" or r["band"] == band)
                       and r["round"] == last_round]
                if not sel:
                    continue
                s = np.array([r["suppression"] for r in sel])
                k = np.array([r["k_eff"] for r in sel])
                run_rows.append(dict(block=block, run=run.name, script=infer_script(run),
                                     N=(n if n is not None else -1), round=last_round,
                                     band=band, n=len(sel), supp_mean=float(s.mean()),
                                     coverage=float((s >= 0.3).mean()), working=working,
                                     k_mean=float(k.mean()), k_std=float(k.std()),
                                     k_median=float(np.median(k)),
                                     u_px_mean=float(np.mean([r["u_px"] for r in sel])),
                                     b_over_w=float(np.mean(
                                         [r["gt_disp_px"] / max(r["u_px"], 1e-9) for r in sel]))))
            try:
                key = str(run.relative_to(REPO_ROOT))
            except ValueError:
                key = str(run)
            inputs[key] = sha256_file(run / "effect.csv")[:16]
            check_lines.append(
                f"run {run.name}: n={len(eff)} last_round={last_round} "
                f"N={n if n is not None else 'UNKNOWN'} cfg={cfg_name}")

    assert per_frame, "no effect.csv could be read -- check --block-a/--block-b"

    # ---- consistency: k must equal suppression * B/w  (the identity E1 relies on) --------
    devs = []
    for r in per_frame:
        bw = r["gt_disp_px"] / max(r["u_px"], 1e-9)
        devs.append(abs(r["k_eff"] - r["suppression"] * bw))
    devs = np.asarray(devs)
    check_lines.append(f"identity max|k - s*B/w| = {devs.max():.3e}  "
                       f"PASS={'yes' if devs.max() < 5e-3 else 'NO'}")

    # ---- csv -----------------------------------------------------------------------------
    cols = ["block", "run", "script", "N", "round", "frame", "u_px", "band", "suppression",
            "k_eff", "gt_disp_px", "pred_disp_px", "split"]
    write_rows(out / "per_frame.csv", cols, per_frame)
    rcols = ["block", "run", "script", "N", "round", "band", "n", "supp_mean", "coverage",
             "working", "k_mean", "k_std", "k_median", "u_px_mean", "b_over_w"]
    write_rows(out / "run_summary.csv", rcols, run_rows)

    # ---- block x N x band summary --------------------------------------------------------
    summary = []
    for block in ("A", "B", "P"):
        for n in sorted({r["N"] for r in run_rows if r["block"] == block}):
            for band in ("far", "mid", "near"):
                sel = [r for r in run_rows if r["block"] == block and r["N"] == n
                       and r["band"] == band]
                if not sel:
                    continue
                work = [r for r in sel if r["working"] == 1]
                use = work if work else sel
                summary.append(dict(block=block, N=n, band=band, n_runs=len(sel),
                                    n_working=len(work),
                                    k_mean=float(np.mean([r["k_mean"] for r in use])),
                                    k_min=float(np.min([r["k_mean"] for r in use])),
                                    k_max=float(np.max([r["k_mean"] for r in use])),
                                    w_over_B=float(np.mean([1.0 / max(r["b_over_w"], 1e-9)
                                                           for r in use])),
                                    supp_mean=float(np.mean([r["supp_mean"] for r in use]))))
    write_rows(out / "block_summary.csv",
               ["block", "N", "band", "n_runs", "n_working", "k_mean", "k_min", "k_max",
                "w_over_B", "supp_mean"], summary)

    # ---- plot (not load-bearing) ---------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for block in ("A", "B"):
            for n in sorted({r["N"] for r in per_frame if r["block"] == block}):
                sel = [r for r in per_frame if r["block"] == block and r["N"] == n]
                if not sel:
                    continue
                u = np.array([r["u_px"] for r in sel])
                k = np.array([r["k_eff"] for r in sel])
                ax.scatter(u, k, s=3, alpha=0.20,
                           label=f"{block} N={n} (n={len(sel)})")
        ax.axhline(1.0, ls="--", c="grey", lw=1)
        ax.set_xscale("log")
        ax.set_xlabel("u_px  (one tiling period in image px)")
        ax.set_ylabel("k = shift_over_u = suppression * B/w")
        ax.set_ylim(-0.5, 3.0)
        ax.set_title("E1: ambiguity order read from archived effect.csv")
        ax.legend(fontsize=7, loc="upper right")
        fig.tight_layout()
        fig.savefig(out / "k_vs_upx.png", dpi=130)
        plt.close(fig)
    except Exception as e:
        print(f"!! plotting skipped: {e}")

    # ---- check + manifest ----------------------------------------------------------------
    (out / "check.txt").write_text("\n".join(check_lines) + "\n")
    print("\n".join(check_lines[-5:]))
    write_manifest(out, dict(probe="k_audit", outdir=str(out),
                             blocks={k: [str(x) for x in v] for k, v in blocks.items()},
                             inputs=inputs))

    print(f"\n==> wrote {out}")
    print("    block_summary.csv is the table to read: k_mean by (block, N, band).")


if __name__ == "__main__":
    main()
