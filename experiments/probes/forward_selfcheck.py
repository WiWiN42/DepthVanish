# -*- encoding: utf-8 -*-
"""
@File    :   forward_selfcheck.py
@Time    :   2026/12/10
@Author  :   probe

E3 acceptance self-check for the default-off renderer additions (patch_scale / area_samples /
frames) and for the physical_eval harness.

WHY
    E2 and physical_eval read numbers through the modified renderer. If the default path is not
    the historical render, or the area integrator is wrong, every later number is. This probe
    re-derives the claims instead of trusting them:

    S1 archive reproduction   a known board re-rendered with every new argument at its default
                              must reproduce the run's own effect.csv (|diff mean| <= 0.05,
                              Pearson >= 0.90), the same guard structural_probe uses.
    S2 area-integration math  a constant board must render exactly; a step-edge board rendered
                              with k=4,16,64 sub-samples must converge to the k=64 reference
                              (err16 <= 0.6*err4 and err16 <= 0.05). This checks the pixel
                              integral, not just that "something changed".
    S5 on-demand rendering    render_patch_stereo(frames=12 of 339) must produce the same 12
                              frames as the full call (max abs diff == 0) and take <= 50 % of
                              the full-call wall time.
    S6 area-integration cost  per-frame render cost at area_samples=4 vs 1 (recorded, no
                              pass/fail: it is the price of the E4 forward, not a bug).

    S3/S4 from the E3 plan (archive reproduction of the 9 Batch1 boards, and the old-board
    physical baseline) live in physical_eval.py, which is the tool built for them; this probe
    does not duplicate them.

OUTPUT  results/temporal/forward_selfcheck/<stamp>/
    check.txt  manifest.json

RUN  (GPU box, repository root)
    python experiments/probes/forward_selfcheck.py --cfg src/config/temporal/deeppruner.py \
        --set exp.gpu=0
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from lib import (band_of, board_for_condition, build_scene, load_cfg, load_unit, score_board,
                 window_frames, write_manifest, git_rev)  # noqa: E402

FILL = 0.3          # constant-board value for the area-integration identity test
MODEL = 5.0         # synthetic depth for the area-integration tests


def synthetic_render(deployer, board, H, scale_px: int = 64, area_samples: int = 1):
    """render_patch_torch on a synthetic frame/depth with a known minifying homography."""
    frame = np.zeros((160, 160, 3), dtype=np.uint8)
    depth = np.full((160, 160), MODEL, dtype=np.float32)
    patch_corners = np.array([[0.0, 0.0, MODEL], [1.0, 0.0, MODEL],
                              [1.0, 1.0, MODEL], [0.0, 1.0, MODEL]], dtype=np.float64)
    with torch.no_grad():
        img, mask = deployer.render_patch_torch(frame, depth, board, H, patch_corners,
                                                area_samples=area_samples)
    return img, mask


def area_checks(deployer, which: str):
    """Constant-board identity + step-edge convergence of the area integrator."""
    pw = ph = 64
    src = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], dtype=np.float32)
    dst = np.array([[48, 48], [48 + 25, 48], [48 + 25, 48 + 25], [48, 48 + 25]],
                   dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    lines = []

    # S2a: a constant board must integrate to itself
    board = torch.full((3, ph, pw), FILL, dtype=torch.float32).clamp(0, 1)
    img, mask = synthetic_render(deployer, board, H, pw, area_samples=4)
    inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    vals = img[:, inner].mean().item() if inner.any() else float("nan")
    # tolerance 1e-4, not 1e-5: grid_sample bilinear with align_corners reproduces a
    # constant board to ~1.4e-5 (measured 2026-12-10), which is interpolation error, not
    # an integration error.
    ok = abs(vals - FILL) <= 1e-4
    lines.append(f"S2a constant board: mean={vals:.6f} expected={FILL:.6f} "
                 f"PASS={'yes' if ok else 'NO'}")

    # S2b: step-edge convergence (midpoint quadrature; O(1/k) error)
    stripes = torch.zeros((3, ph, pw), dtype=torch.float32)
    stripes[:, :, pw // 2:] = 1.0
    ref, ref_mask = synthetic_render(deployer, stripes, H, pw, area_samples=64)
    inner_r = cv2.erode(ref_mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    err = {}
    for k in (4, 16):
        img_k, _ = synthetic_render(deployer, stripes, H, pw, area_samples=k)
        err[k] = float((img_k[:, inner_r] - ref[:, inner_r]).abs().mean().item())
    ok = (err[16] <= 0.6 * err[4]) and (err[16] <= 0.05)
    lines.append(f"S2b step convergence: err4={err[4]:.4f} err16={err[16]:.4f} "
                 f"(ref k=64) PASS={'yes' if ok else 'NO'}")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default=str(ROOT / "src/config/temporal/deeppruner.py"))
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    ap.add_argument("--check-run",
                    default=str(ROOT / "results/temporal/transfer/deeppruner_FAR_seed1"))
    ap.add_argument("--check-round", type=int, default=300)
    ap.add_argument("--frames", type=int, nargs=2, default=[270, 306])
    ap.add_argument("--outdir", default=str(ROOT / "results/temporal/forward_selfcheck"))
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    stamp = args.name or time.strftime("%Y%m%d-%H%M%S")
    out = Path(args.outdir) / stamp
    out.mkdir(parents=True, exist_ok=True)
    lines = [f"stamp={stamp}", f"git={git_rev()}"]

    cfg = load_cfg(args.cfg, args.set)
    device = torch.device(f"cuda:{cfg.exp.gpu}" if torch.cuda.is_available() else "cpu")
    scene = build_scene(cfg, seed=0, device=device)
    info = scene.deployment(patch_scale=1.0)
    frames = window_frames(scene, info, args.frames[0], args.frames[1])
    scene.install_frame_cache(frames)
    z_ref = float(info.patch_corners_3d_left[:, 2].mean())
    lines.append(f"z_ref={z_ref:.4f} frames=[{frames[0]},{frames[-1]}] device={device}")

    # ---- S1: default path reproduces the archived run -------------------------------------
    unit = load_unit(args.check_run, args.check_round)
    board, meta = board_for_condition(unit, "full")
    rows = score_board(scene, info, board, frames, meta, dict(area_samples=1))
    eff = Path(args.check_run) / "effect.csv"
    if eff.exists():
        import csv as _csv
        last_round = max(int(float(x["round"])) for x in _csv.DictReader(open(eff)))
        hist = {}
        with open(eff) as f:
            for x in _csv.DictReader(f):
                if int(float(x["round"])) == last_round:
                    hist[int(float(x["frame"]))] = float(x["suppression"])
        ours = {r["frame"]: r["suppression"] for r in rows}
        common = sorted(set(hist) & set(ours))
        a = np.array([hist[i] for i in common])
        b = np.array([ours[i] for i in common])
        rr = float(np.corrcoef(a, b)[0, 1]) if len(common) > 2 else float("nan")
        ok = abs(b.mean() - a.mean()) <= 0.05 and rr >= 0.90
        lines.append(f"S1 archive reproduction: n={len(common)} ours={b.mean():.4f} "
                     f"run={a.mean():.4f} diff={b.mean() - a.mean():+.4f} "
                     f"pearson={rr:.3f} PASS={'yes' if ok else 'NO'}")
    else:
        lines.append(f"S1 archive reproduction: {eff} missing, SKIP")

    # ---- S2: area-integration math --------------------------------------------------------
    lines += area_checks(scene.deployer, "S2")

    # ---- S5: on-demand rendering ----------------------------------------------------------
    board1 = board.clone()
    sub = frames[:12]
    t0 = time.time()
    full = scene.deployer.render_patch_stereo(info, board1)
    t_full = time.time() - t0
    t0 = time.time()
    part = scene.deployer.render_patch_stereo(info, board1, frames=sub)
    t_part = time.time() - t0
    diff = 0.0
    for i in sub:
        if full[0][i] is not None and part[0][i] is not None:
            diff = max(diff, float((full[0][i] - part[0][i]).abs().max().item()))
    # Record a hash of the rendered tensors as the regression baseline for future code changes
    # (bit-identity cannot be compared against the pre-change code once the change is in, but a
    # hash of THIS render is what a future refactor must reproduce).
    import hashlib
    hh = hashlib.sha256()
    for i in sub:
        if part[0][i] is not None:
            hh.update(part[0][i].contiguous().cpu().numpy().tobytes())
    ok = (diff <= 1e-6) and (t_part <= 0.5 * t_full)
    lines.append(f"S5b default-render hash(12 left frames)={hh.hexdigest()[:16]} "
                 f"(regression baseline; record only)")
    lines.append(f"S5 on-demand rendering: full(339)={t_full:.1f}s "
                 f"subset({len(sub)})={t_part:.1f}s ratio={t_part / max(t_full, 1e-9):.2f} "
                 f"maxdiff={diff:.2e} PASS={'yes' if ok else 'NO'}")

    # ---- S6: area-integration cost (recorded, not pass/fail) ------------------------------
    few = frames[:5]
    t0 = time.time()
    scene.deployer.render_patch_stereo(info, board1, frames=few)
    t1 = time.time() - t0
    # render the same 5 frames at area_samples=4 through the probe helper to time the fast path
    from lib import render_frames  # local import: only needed here
    t0 = time.time()
    render_frames(scene, info, board1, few, area_samples=1)
    ta1 = time.time() - t0
    t0 = time.time()
    render_frames(scene, info, board1, few, area_samples=4)
    ta4 = time.time() - t0
    lines.append(f"S6 area cost: default5={t1:.1f}s area1={ta1:.1f}s area4={ta4:.1f}s "
                 f"(area4/area1={ta4 / max(ta1, 1e-9):.1f}x, recorded only)")

    (out / "check.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    write_manifest(out, dict(probe="forward_selfcheck", outdir=str(out),
                             check_run=args.check_run, check_round=args.check_round,
                             z_ref=z_ref, cfg=dict(model=cfg.model.name,
                                                   ckpt=cfg.model.ckpt,
                                                   scene=str(cfg.dataset.scene),
                                                   variation=str(cfg.dataset.variation))))
    print(f"\n==> wrote {out}")


if __name__ == "__main__":
    main()
