#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""Bitwise control gate for the strict D3a objective screen (2026-12-25).

D3a compares four objective arms at constant lr=0.1 on the disclosed development
seeds 2024 and 4.  Before any arm may be interpreted, the strict control must
reproduce the archived strict seed-panel results:

  d3as_const_s2024          == strict_famous_seed_screen/d3fame_s2024
  d3as_const_s4             == strict_seed_screen/d3stscan_s4
  repro/d3as_const_s2024_rep == d3as_const_s2024

Every checkpoint's `_unit.npy` and the final `effect.csv` must be bitwise
identical.  If not, the run is not the same numerical path as the strict seed
panel and no objective difference can be attributed to the D3 arm.

Usage:
  python experiments/probes/scale_multiplex/d3a_control_gate.py
  python experiments/probes/scale_multiplex/d3a_control_gate.py \
      --save-dir results/temporal/scale_multiplex/D3a_strict \
      --archive-2024 results/temporal/scale_multiplex/strict_famous_seed_screen/d3fame_s2024 \
      --archive-s4 results/temporal/scale_multiplex/strict_seed_screen/d3stscan_s4
"""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SAVE = ROOT / "results/temporal/scale_multiplex/D3a_strict"
DEFAULT_A2024 = ROOT / "results/temporal/scale_multiplex/strict_famous_seed_screen/d3fame_s2024"
DEFAULT_S4 = ROOT / "results/temporal/scale_multiplex/strict_seed_screen/d3stscan_s4"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def units(run_dir):
    out = {}
    for p in run_dir.glob("round[0-9][0-9][0-9]"):
        q = p / "_unit.npy"
        if q.exists():
            out[int(p.name[5:])] = q
    return out


def compare_units(new_dir, ref_dir, out, label):
    a = units(new_dir)
    b = units(ref_dir)
    if not a:
        out.append((False, f"{label}: no round*/_unit.npy under {new_dir}"))
        return
    if not b:
        out.append((False, f"{label}: no round*/_unit.npy under {ref_dir}"))
        return
    missing = sorted(set(b) - set(a))
    extra = sorted(set(a) - set(b))
    if missing or extra:
        out.append((False, f"{label}: checkpoint-round set differs; missing={missing} extra={extra}"))
        return
    bad = []
    for rnd in sorted(a):
        x = np.load(a[rnd])
        y = np.load(b[rnd])
        if x.shape != y.shape or x.dtype != y.dtype or not np.array_equal(x, y):
            if x.shape == y.shape and np.issubdtype(x.dtype, np.number):
                diff = float(np.max(np.abs(x.astype(np.float64) - y.astype(np.float64))))
            else:
                diff = float("nan")
            bad.append((rnd, diff))
    if bad:
        detail = ", ".join("r%d max|d|=%.6g" % t for t in bad[:8])
        out.append((False, f"{label}: {len(bad)}/{len(a)} checkpoint units differ; first: {detail}"))
    else:
        main = a[300] if 300 in a else a[max(a)]
        out.append((True, f"{label}: {len(a)}/{len(a)} checkpoint _unit.npy arrays bitwise equal "
                         f"(last sha256={sha256(main)[:16]}...)"))


def compare_effect(new_dir, ref_dir, out, label):
    p = new_dir / "effect.csv"
    q = ref_dir / "effect.csv"
    if not p.exists() or not q.exists():
        out.append((False, f"{label}: missing effect.csv (new_exists={p.exists()}, ref_exists={q.exists()})"))
        return
    if sha256(p) == sha256(q):
        out.append((True, f"{label}: effect.csv byte-identical (sha256={sha256(p)[:16]}...)"))
        return
    import csv
    with open(p, newline="") as f:
        ra = list(csv.DictReader(f))
    with open(q, newline="") as f:
        rb = list(csv.DictReader(f))
    if len(ra) != len(rb):
        out.append((False, f"{label}: effect.csv row count differs ({len(ra)} vs {len(rb)})"))
        return
    for i, (x, y) in enumerate(zip(ra, rb)):
        if x != y:
            cols = [k for k in x if x.get(k) != y.get(k)]
            out.append((False, f"{label}: effect.csv differs at row {i + 1}, columns={cols[:6]}: "
                              f"{(x.get(cols[0]) if cols else '')} vs {(y.get(cols[0]) if cols else '')}"))
            return
    out.append((False, f"{label}: effect.csv byte hash differs but parsed rows are equal (formatting?)"))


def check_pair(new_dir, ref_dir, label, out):
    print(f"==> {label}")
    print(f"    new: {new_dir}")
    print(f"    ref: {ref_dir}")
    if not new_dir.is_dir():
        out.append((False, f"{label}: missing new run directory {new_dir}"))
        return
    if not ref_dir.is_dir():
        out.append((False, f"{label}: missing reference run directory {ref_dir}"))
        return
    compare_units(new_dir, ref_dir, out, label)
    compare_effect(new_dir, ref_dir, out, label)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save-dir", default=str(DEFAULT_SAVE))
    ap.add_argument("--archive-2024", default=str(DEFAULT_A2024))
    ap.add_argument("--archive-s4", default=str(DEFAULT_S4))
    args = ap.parse_args()

    save = Path(args.save_dir)
    new_2024 = save / "d3as_const_s2024"
    new_s4 = save / "d3as_const_s4"
    repeat = save / "repro" / "d3as_const_s2024_rep"
    out = []

    check_pair(new_2024, Path(args.archive_2024), "control seed2024 vs archived strict seed2024", out)
    check_pair(new_s4, Path(args.archive_s4), "control seed4 vs archived strict seed4", out)
    check_pair(repeat, new_2024, "repeat control seed2024 vs first control seed2024", out)

    print("\nCONTROL GATE DETAILS")
    ok = True
    for good, msg in out:
        print(("  [PASS] " if good else "  [FAIL] ") + msg)
        ok = ok and good
    print("CONTROL GATE: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
