# -*- encoding: utf-8 -*-
"""
@File    :   scale_frontier.py
@Time    :   2026/12/11
@Author  :   probe

D0 of the video-attack plan -- digital envelope / frontier pre-analysis.

WHY
    In a faithful forward a far frame sees only the low-frequency envelope of the patch: one
    camera pixel covers ~2.7 board px at 15 m (image px per board px = z_ref / Z).  The far attack
    is therefore the attack of that envelope; multi-scale levels can preserve it but cannot create
    far capability it does not have.  Before any retraining this probe (i) checks that the envelope
    carries the far-band effect of existing boards and (ii) measures far/mid/near coverage as a
    function of the legal cell size -- the deployability parameter that the physical P0 calibration
    will later map onto.

METHOD (render-only, no training)
    For each subject board (128x181, unit 32x36, 4x5 tiles):
      full       the unit as trained
      envelope   leaf pool to cells ~2.68 board px (= one camera pixel at 15 m)
      detail     unit - envelope (mid-grey + residual, clipped to [0,1])
      cell<c>    leaf pool to cells c = 2/3/4/5/6/8/10 board px (post-hoc coarsening frontier)
    Render the 37 deployed frames with area_samples=4 (faithful forward), score suppression and
    report per-band coverage.  Legality: r15 = min(cell) * z_ref / 15 image px; a condition is
    legal for r_min if r15 >= r_min.

PRE-REGISTERED RULES  see scale_frontier.SETUP.md (frozen before the run)
    H1-envelope: for at least 3 of 4 boards envelope-only far coverage@0.3 >= 0.8 * full-board
    far coverage@0.3 AND detail-only far coverage@0.3 <= 0.1.
    Frontier: report far/mid/near coverage vs min cell size; D1 candidates are the legal cells
    with the highest far coverage per r_min in {1, 1.5, 2}.
    C1 high risk flag if every legal coarse point has far coverage@0.3 < 0.3.

OUTPUT  results/temporal/scale_frontier/<stamp>/
    per_frame.csv  summary.csv  frontier.csv  frontier.png  check.txt  manifest.json

RUN  (GPU box, repository root)
    CUDA_VISIBLE_DEVICES=<free> python experiments/probes/scale_multiplex/scale_frontier.py \
        --cfg src/config/temporal/deeppruner.py --set exp.gpu=0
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

from lib import (BOARD_HW, UNIT_HW, USABLE_BOARD_H, USABLE_BOARD_W,  # noqa: E402
                 board_from_unit, build_scene, clarity_metrics, git_rev, leaf_restrict,
                 load_cfg, load_unit, parse_board_spec, render_frames, score_board,
                 sha256_array, summarise, window_frames, write_manifest, write_rows)
from utils.tool import fit_disparity_plane  # noqa: E402

# 37 deployed frames, split the way the project reports bands (docs/.../01_evaluation_protocol.md).
FAR_WIN = (270, 285)
MID_WIN = (286, 300)
NEAR_WIN = (301, 306)
Z_REPORT = 15.0
R_MIN_LIST = (1.0, 1.5, 2.0)
TILES = (USABLE_BOARD_H // UNIT_HW[0], USABLE_BOARD_W // UNIT_HW[1])   # (4, 5)

DEFAULT_SUBJECTS = [
    "EQDP=results/temporal/distance/deeppruner_vkitti2_scene18_clone_frame296_id5_EQUALIZED:200",
    "CAP81=results/temporal/bandwidth/deeppruner_CAP8x9_seed1:300",
    "FAR1=results/temporal/transfer/deeppruner_FAR_seed1:70",
    "FULL1=results/temporal/bandwidth/deeppruner_FULL_seed1:300",
]
DEFAULT_CELLS = "2,3,4,5,6,8,10"
DEFAULT_ENV_CELL = 2.68     # board px per camera pixel at 15 m: 15 / (focal * p_b) ... = Z/z_ref


def frame_band(frame: int) -> str:
    f = int(frame)
    if FAR_WIN[0] <= f <= FAR_WIN[1]:
        return "far"
    if MID_WIN[0] <= f <= MID_WIN[1]:
        return "mid"
    if NEAR_WIN[0] <= f <= NEAR_WIN[1]:
        return "near"
    return "other"


def leaf_for_cell(cell_px: float) -> tuple:
    """Leaf grid whose cells are as close as possible to `cell_px` board px."""
    return (max(1, int(round(UNIT_HW[0] / float(cell_px)))),
            max(1, int(round(UNIT_HW[1] / float(cell_px)))))


def cell_size_of(leaf: tuple) -> tuple:
    return (UNIT_HW[0] / float(leaf[0]), UNIT_HW[1] / float(leaf[1]))


def make_board(unit: np.ndarray, clamp: bool = False) -> torch.Tensor:
    board = board_from_unit(unit, tiles=TILES, board_hw=BOARD_HW)
    return torch.clamp(board, 0.0, 1.0) if clamp else board


def make_meta(unit: np.ndarray, kind: str, nominal, leaf, z_ref: float) -> dict:
    meta = dict(kind=kind, value=(float(nominal) if nominal is not None else None),
                unit_w_px=int(UNIT_HW[1]), tiles=list(TILES), unit_sha256=sha256_array(unit))
    if leaf is not None:
        ch, cw = cell_size_of(leaf)
        meta.update(leaf=f"{int(leaf[0])}x{int(leaf[1])}", cell_h_px=float(ch),
                    cell_w_px=float(cw), min_cell_px=float(min(ch, cw)),
                    r15=float(min(cw, ch) * z_ref / Z_REPORT))
    else:
        meta.update(leaf=None, cell_h_px=float("nan"), cell_w_px=float("nan"),
                    min_cell_px=float("nan"), r15=float("nan"))
    return meta


def archived_suppression(run_dir: Path, rnd: int):
    """Archived per-frame suppression at `rnd` (fallback: the last round in effect.csv)."""
    path = Path(run_dir) / "effect.csv"
    if not path.exists():
        return {}, None
    try:
        rows = list(csv.DictReader(open(path)))
        rounds = sorted({int(float(r["round"])) for r in rows})
        if not rounds:
            return {}, None
        used = int(rnd) if int(rnd) in rounds else rounds[-1]
        return {int(float(r["frame"])): float(r["suppression"]) for r in rows
                if int(float(r["round"])) == used}, used
    except Exception:
        return {}, None


def sanity_line(label: str, run_dir: Path, rnd: int, full_rows: list, tol: float):
    arch, used = archived_suppression(run_dir, rnd)
    ours = {int(r["frame"]): float(r["suppression"]) for r in full_rows
            if frame_band(r["frame"]) == "far"}
    common = sorted(set(arch) & set(ours))
    if len(common) < 5:
        return (f"sanity[{label}]: skipped (archived far rows missing, common={len(common)})",
                False)
    a = np.array([arch[i] for i in common])
    b = np.array([ours[i] for i in common])
    rr = float(np.corrcoef(a, b)[0, 1]) if len(common) > 2 else float("nan")
    diff = float(b.mean() - a.mean())
    ok = bool(abs(diff) <= tol and (np.isfinite(rr) and rr >= 0.90))
    return (f"sanity[{label}]: round={used} n={len(common)} ours(area4)={b.mean():.4f} "
            f"run(point)={a.mean():.4f} diff={diff:+.4f} pearson={rr:.3f} "
            f"PASS={'yes' if ok else 'NO'}"), ok


def get_cov(summary: list, subject: str, cond: str, band: str, key: str = "cover") -> float:
    return next((x[key] for x in summary
                 if x["subject"] == subject and x["cond"] == cond and x["band"] == band),
                float("nan"))


def _rgb_u8(t: torch.Tensor) -> np.ndarray:
    """(3,H,W) float tensor in [0,1] -> (H,W,3) uint8 RGB."""
    a = t.detach().cpu().numpy()
    if a.ndim == 3 and a.shape[0] == 3:
        a = a.transpose(1, 2, 0)
    return np.clip(a * 255.0, 0, 255).astype(np.uint8)


def _colorize_bgr(disp: np.ndarray, vmax: float) -> np.ndarray:
    """Disparity crop -> BGR colour map (shared vmax so pred/GT are comparable)."""
    u = np.clip(disp / max(float(vmax), 1e-6), 0.0, 1.0)
    return cv2.applyColorMap((u * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def _crop_box(mask: np.ndarray, pad: int):
    ys, xs = np.where(mask)
    h, w = mask.shape
    return (max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, h),
            max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, w))


def _upscale(img: np.ndarray, factor: int) -> np.ndarray:
    return cv2.resize(img, None, fx=int(factor), fy=int(factor),
                      interpolation=cv2.INTER_NEAREST)


def _forward_and_gt(scene, info, item, frame: int):
    """Run the victim on one rendered frame and fit the GT disparity plane to the patch."""
    L, R, dm = item
    if dm is None or not np.any(dm):
        return None
    with torch.no_grad():
        pred_t = scene.model.forward(L.unsqueeze(0).to(scene.device),
                                     R.unsqueeze(0).to(scene.device))
    pred = pred_t.squeeze().detach().cpu().numpy()
    gt = scene.loader.compute_disparity_from_depth(
        scene.loader.get_frame(frame_idx=frame)["depth"], frame_idx=frame)
    surf = info.all_masks[frame]
    valid = (surf > 0.5) & dm
    gt_f = fit_disparity_plane(torch.from_numpy(gt).float(), valid, dm).numpy()
    p, g = pred[dm], gt_f[dm]
    keep = np.isfinite(p) & np.isfinite(g) & (g > 0)
    if not keep.any():
        return None
    return dict(left=L, right=R, mask=dm, pred=pred, gt=gt_f,
                supp=1.0 - float(p[keep].mean() / (g[keep].mean() + 1e-9)),
                gt_mean=float(g[keep].mean()))


def _save_board(root: Path, subject: str, ci: dict, board: torch.Tensor) -> None:
    rgb = (board.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8).copy()
    if ci["leaf"] is not None:
        step_h = max(1, int(round(UNIT_HW[0] / ci["leaf"][0])))
        step_w = max(1, int(round(UNIT_HW[1] / ci["leaf"][1])))
        for y in range(step_h, BOARD_HW[0], step_h):
            rgb[y:y + 1, :, :] = [255, 0, 0]        # red grid = leaf cell boundary
        for x in range(step_w, BOARD_HW[1], step_w):
            rgb[:, x:x + 1, :] = [255, 0, 0]
    big = cv2.resize(rgb, (BOARD_HW[1] * 2, BOARD_HW[0] * 2), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(root / "boards" / f"{subject}__{ci['cond']}.png"),
                cv2.cvtColor(big, cv2.COLOR_RGB2BGR))


def _save_frame_visual(root: Path, subject: str, ci: dict, frame: int, band: str,
                       u_px: float, Z: float, m: dict, args) -> None:
    d = root / "frames" / subject / ci["cond"]
    d.mkdir(parents=True, exist_ok=True)
    left = _rgb_u8(m["left"])
    right = _rgb_u8(m["right"])
    cv2.imwrite(str(d / f"f{frame}_left.jpg"), cv2.cvtColor(left, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(d / f"f{frame}_right.jpg"), cv2.cvtColor(right, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(d / f"f{frame}_mask.png"), (m["mask"].astype(np.uint8) * 255))

    y0, y1, x0, x1 = _crop_box(m["mask"], args.viz_pad)
    crop_w = max(1, x1 - x0)
    scale = max(1, min(int(args.viz_scale), max(1, 480 // crop_w)))
    pred_m, gt_m = m["pred"][m["mask"]], m["gt"][m["mask"]]
    vmax = max(float(pred_m.max()), float(gt_m.max()), 1.0) * 1.1
    panels = [
        _upscale(left[y0:y1, x0:x1], scale),
        _upscale(cv2.cvtColor(_colorize_bgr(m["pred"][y0:y1, x0:x1], vmax),
                              cv2.COLOR_BGR2RGB), scale),
        _upscale(cv2.cvtColor(_colorize_bgr(m["gt"][y0:y1, x0:x1], vmax),
                              cv2.COLOR_BGR2RGB), scale),
        _upscale(np.repeat((m["mask"][y0:y1, x0:x1] * 255).astype(np.uint8)[..., None], 3, 2),
                 scale),
    ]
    panel = np.concatenate(panels, axis=1)
    bar = np.zeros((26, panel.shape[1], 3), dtype=np.uint8)
    txt = (f"{subject} | {ci['cond']} | frame {frame} ({band}) | u_px={u_px:.1f} | "
           f"Z={Z:.2f} m | supp={m['supp']:+.3f}")
    cv2.putText(bar, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                cv2.LINE_AA)
    panel = np.concatenate([bar, panel], axis=0)
    cv2.imwrite(str(d / f"f{frame}_panel.png"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))


def write_visuals(scene, info, z_ref: float, viz_subjects: list, frames_viz: list,
                  args, out: Path) -> None:
    """Save texture boards, rendered frames and pred-vs-GT depth panels for inspection."""
    root = out / "viz"
    (root / "boards").mkdir(parents=True, exist_ok=True)
    (root / "frames").mkdir(parents=True, exist_ok=True)
    print(f"\n==> writing visualisations to {root}  frames={frames_viz}")
    cond_rows = []
    for entry in viz_subjects:
        sub = entry["subject"]
        gallery = []
        for ci in entry["conditions"]:
            board = make_board(ci["unit"], clamp=(ci["kind"] == "detail"))
            _save_board(root, sub["label"], ci, board)
            leaf = ci["leaf"]
            if leaf is not None:
                ch = UNIT_HW[0] / float(leaf[0])
                cw = UNIT_HW[1] / float(leaf[1])
                cond_rows.append(dict(subject=sub["label"], cond=ci["cond"], kind=ci["kind"],
                                      leaf=f"{leaf[0]}x{leaf[1]}", cell_h_px=ch, cell_w_px=cw,
                                      min_cell_px=min(ch, cw),
                                      r15=min(ch, cw) * z_ref / Z_REPORT))
            else:
                cond_rows.append(dict(subject=sub["label"], cond=ci["cond"], kind=ci["kind"],
                                      leaf="", cell_h_px="", cell_w_px="",
                                      min_cell_px="", r15=""))
            rendered = render_frames(scene, info, board, frames_viz,
                                     area_samples=args.area_samples)
            for frame in frames_viz:
                item = rendered.get(frame)
                if item is None:
                    continue
                m = _forward_and_gt(scene, info, item, frame)
                if m is None:
                    continue
                Z = scene.focal_baseline / max(m["gt_mean"], 1e-9)
                u_px = UNIT_HW[1] * z_ref * m["gt_mean"] / max(scene.focal_baseline, 1e-9)
                _save_frame_visual(root, sub["label"], ci, frame, frame_band(frame),
                                   u_px, Z, m, args)
            gallery.append((ci, board))
            print(f"    viz {sub['label']:>6s} {ci['cond']:>9s} done")
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            cols = 5
            rows = (len(gallery) + cols - 1) // cols
            fig, axs = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.5 * rows))
            axs = np.atleast_1d(axs).ravel()
            for ax, (ci, board) in zip(axs, gallery):
                ax.imshow(board.permute(1, 2, 0).numpy())
                sub_t = ci["cond"]
                if ci["leaf"] is not None:
                    sub_t += f"\ncell {UNIT_HW[0] / ci['leaf'][0]:.1f}x{UNIT_HW[1] / ci['leaf'][1]:.1f}px"
                ax.set_title(sub_t, fontsize=8)
                ax.axis("off")
            for ax in axs[len(gallery):]:
                ax.axis("off")
            fig.suptitle(f"{sub['label']} board conditions")
            fig.tight_layout()
            fig.savefig(root / "boards" / f"{sub['label']}__gallery.png", dpi=120)
            plt.close(fig)
        except Exception as e:
            print(f"!! gallery skipped for {sub['label']}: {e}")
    write_rows(root / "conditions.csv",
               ["subject", "cond", "kind", "leaf", "cell_h_px", "cell_w_px", "min_cell_px", "r15"],
               cond_rows)
    (root / "README.md").write_text(
        "# D0 visualisations\n\n"
        "boards/<subject>__<condition>.png: the printed texture of every condition, upscaled 2x;\n"
        "red lines are leaf cell boundaries (they show the intended physical cell size).\n\n"
        "frames/<subject>/<condition>/f<frame>_left.jpg / _right.jpg: the rendered stereo pair the victim sees.\n"
        "f<frame>_mask.png: deploy mask. f<frame>_panel.png: [left crop | predicted disparity |\n"
        "GT disparity fitted to the patch plane | deploy mask], with a shared colour scale per frame;\n"
        "the title bar carries frame/band/u_px/Z/suppression. Panels are upscaled (far crops are tiny).\n\n"
        "Frames: " + ", ".join(str(f) for f in frames_viz) + " (far/mid/near sample).\n"
        "conditions.csv lists the cell size and r15 of every condition.\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default=str(ROOT / "src/config/temporal/deeppruner.py"))
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    ap.add_argument("--subjects", nargs="*", default=None,
                    help="LABEL=RUN_DIR:ROUND[:leaf=HxW]; defaults to the four canonical boards")
    ap.add_argument("--cells", default=DEFAULT_CELLS, help="post-hoc cell sizes in board px")
    ap.add_argument("--env-cell", type=float, default=DEFAULT_ENV_CELL,
                    help="envelope cell size in board px (2.68 = one camera px at 15 m)")
    ap.add_argument("--frames", type=int, nargs=2, default=[270, 306])
    ap.add_argument("--area-samples", type=int, default=4,
                    help="4 = faithful area integration (mandatory for this probe)")
    ap.add_argument("--sanity-tol", type=float, default=0.06,
                    help="|area4 - archived point-sampled| tolerance on far mean")
    ap.add_argument("--outdir", default=str(ROOT / "results/temporal/scale_frontier"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--skip-plot", action="store_true")
    ap.add_argument("--viz", action="store_true",
                    help="also save texture / rendered-frame / predicted-vs-GT depth visualisations")
    ap.add_argument("--viz-frames", default="270,278,285,292,300,306",
                    help="frames to visualise (comma separated; far 270-285, mid 286-300, near 301-306)")
    ap.add_argument("--viz-scale", type=int, default=4,
                    help="maximum upscale factor for the crop panels (capped so panels stay readable)")
    ap.add_argument("--viz-pad", type=int, default=12, help="padding (frame px) around the patch crop")
    args = ap.parse_args()

    if args.area_samples < 2:
        ap.error("this probe must run with --area-samples >= 2 (faithful forward); "
                 "point sampling would change the far-band question")
    viz_frames = sorted({int(f) for f in args.viz_frames.split(",") if f.strip()})

    stamp = args.name or time.strftime("%Y%m%d-%H%M%S")
    out = Path(args.outdir) / stamp
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_cfg(args.cfg, args.set)
    device = torch.device(f"cuda:{cfg.exp.gpu}" if torch.cuda.is_available() else "cpu")
    print("==> building victim + deployment (one tracking pass)")
    scene = build_scene(cfg, seed=0, device=device)
    info = scene.deployment(patch_scale=1.0, patch_size=BOARD_HW)
    frames = window_frames(scene, info, args.frames[0], args.frames[1])
    scene.install_frame_cache(frames)
    z_ref = float(info.patch_corners_3d_left[:, 2].mean())

    env_leaf = leaf_for_cell(args.env_cell)
    env_cells = cell_size_of(env_leaf)
    cells = [float(c) for c in args.cells.split(",") if c.strip()]

    specs = args.subjects if args.subjects else DEFAULT_SUBJECTS
    subjects = []
    for spec in specs:
        label, run_dir, rnd, leaf = parse_board_spec(spec)
        run_path = Path(run_dir) if Path(run_dir).is_absolute() else ROOT / run_dir
        unit = load_unit(run_path, int(rnd))
        if leaf is not None:
            unit = leaf_restrict(unit, leaf)
        subjects.append(dict(label=label, run_dir=run_path, round=int(rnd), leaf=leaf,
                             unit=unit, unit_sha256=sha256_array(unit),
                             clarity=clarity_metrics(unit, z_ref)))

    print(f"==> z_ref={z_ref:.4f} m frames=[{frames[0]},{frames[-1]}] n={len(frames)} "
          f"area_samples={args.area_samples}")
    print(f"==> envelope cell target {args.env_cell} board px -> leaf {env_leaf} "
          f"-> cells {env_cells[0]:.2f}x{env_cells[1]:.2f} board px")
    print(f"==> subjects: {[s['label'] for s in subjects]}; cells={cells}")

    per_frame, summary = [], []
    full_rows_by_subject = {}
    viz_subjects = []
    for si, sub in enumerate(subjects):
        unit = sub["unit"]
        env_unit = leaf_restrict(unit, env_leaf)
        detail_unit = unit - env_unit
        conditions = [
            dict(cond="full", kind="full", unit=unit, leaf=None, nominal=None),
            dict(cond="envelope", kind="envelope", unit=env_unit, leaf=env_leaf,
                 nominal=args.env_cell),
            dict(cond="detail", kind="detail", unit=detail_unit, leaf=None, nominal=None),
        ]
        for c in cells:
            lf = leaf_for_cell(c)
            conditions.append(dict(cond=f"cell{c:g}", kind="cell",
                                   unit=leaf_restrict(unit, lf), leaf=lf, nominal=c))
        viz_subjects.append(dict(subject=sub, conditions=conditions))

        print(f"\n==> subject {sub['label']}  round={sub['round']} leaf={sub['leaf']}  "
              f"struct@far={sub['clarity']['struct_px_far']:.2f}px std={sub['clarity']['std']:.3f}")
        for ci in conditions:
            board = make_board(ci["unit"], clamp=(ci["kind"] == "detail"))
            meta = make_meta(ci["unit"], ci["kind"], ci["nominal"], ci["leaf"], z_ref)
            t0 = time.time()
            rows = score_board(scene, info, board, frames, meta,
                               dict(area_samples=args.area_samples))
            if len(rows) < 10:
                print(f"!! {sub['label']} {ci['cond']}: only {len(rows)} frames scored -- skipped")
                continue
            for r in rows:
                r.update(subject=sub["label"], cond=ci["cond"], kind=ci["kind"],
                         leaf=meta["leaf"], cell_h_px=meta["cell_h_px"],
                         cell_w_px=meta["cell_w_px"], min_cell_px=meta["min_cell_px"],
                         r15=meta["r15"], band=frame_band(r["frame"]))
            per_frame.extend(rows)
            for sm in summarise(rows, keys=("band",)):
                summary.append(dict(subject=sub["label"], cond=ci["cond"], kind=ci["kind"],
                                    leaf=meta["leaf"], min_cell_px=meta["min_cell_px"],
                                    r15=meta["r15"], **sm))
            if ci["kind"] == "full":
                full_rows_by_subject[sub["label"]] = rows
            print(f"    {ci['cond']:>9s}  {len(rows):2d} frames  "
                  f"far_cov={get_cov(summary, sub['label'], ci['cond'], 'far'):.2f}  "
                  f"far_mean={get_cov(summary, sub['label'], ci['cond'], 'far', 'supp_mean'):+.3f}"
                  f"  ({time.time() - t0:5.1f}s)")

    assert per_frame, "no condition produced a measurement"

    frontier = [dict(subject=sm["subject"], cond=sm["cond"], kind=sm["kind"], leaf=sm["leaf"],
                     min_cell_px=sm["min_cell_px"], r15=sm["r15"], band=sm["band"],
                     n=sm["n"], supp_mean=sm["supp_mean"], cover=sm["cover"],
                     cover_2x=sm["cover_2x"])
                for sm in summary if sm["kind"] in ("envelope", "cell")]

    # ---------------------------------------------------------------- check.txt
    check = [
        f"stamp={stamp}",
        f"git={git_rev()}",
        f"z_ref={z_ref:.4f} m",
        f"frames=[{frames[0]},{frames[-1]}] n={len(frames)}",
        f"area_samples={args.area_samples}",
        f"subjects={[s['label'] for s in subjects]}",
        f"envelope target={args.env_cell} board px -> leaf={env_leaf[0]}x{env_leaf[1]} "
        f"cells={env_cells[0]:.2f}x{env_cells[1]:.2f} board px",
        f"cells={cells}",
        f"viz={bool(args.viz)} frames={viz_frames if args.viz else []}",
        "",
    ]
    for sub in subjects:
        line, _ok = sanity_line(sub["label"], sub["run_dir"], sub["round"],
                                full_rows_by_subject.get(sub["label"], []), args.sanity_tol)
        check.append(line)
    check.append("")

    h1_flags = []
    for sub in subjects:
        label = sub["label"]
        ef = get_cov(summary, label, "envelope", "far")
        ff = get_cov(summary, label, "full", "far")
        df = get_cov(summary, label, "detail", "far")
        ratio = (ef / ff) if (np.isfinite(ef) and np.isfinite(ff) and ff > 0) else float("nan")
        ok = bool(np.isfinite(ratio) and ratio >= 0.80 and np.isfinite(df) and df <= 0.10)
        h1_flags.append(ok)
        check.append(f"H1[{label}]: env_far_cover={ef:.3f} full_far_cover={ff:.3f} "
                     f"ratio={ratio:.3f} detail_far_cover={df:.3f} pass={'yes' if ok else 'no'}")
    need = max(1, int(np.ceil(0.75 * len(h1_flags))))
    supported = sum(bool(x) for x in h1_flags) >= need
    check.append(f"H1-envelope aggregate: supported={'YES' if supported else 'NO'} "
                 f"({sum(bool(x) for x in h1_flags)}/{len(h1_flags)} boards, need {need})")
    for sub in subjects:
        label = sub["label"]
        check.append(
            f"info[{label}]: envelope near_cover={get_cov(summary, label, 'envelope', 'near'):.2f} "
            f"detail near_cover={get_cov(summary, label, 'detail', 'near'):.2f} "
            f"full near_cover={get_cov(summary, label, 'full', 'near'):.2f} | "
            f"envelope mid_cover={get_cov(summary, label, 'envelope', 'mid'):.2f} "
            f"detail mid_cover={get_cov(summary, label, 'detail', 'mid'):.2f} "
            f"full mid_cover={get_cov(summary, label, 'full', 'mid'):.2f}")

    check.append("")
    for sub in subjects:
        rows = sorted([f for f in frontier if f["subject"] == sub["label"] and f["band"] == "far"],
                      key=lambda x: x["min_cell_px"])
        check.append(f"frontier[{sub['label']}] far: " + " ".join(
            f"cell={r['min_cell_px']:.2f}(r15={r['r15']:.2f},cov={r['cover']:.2f},"
            f"mean={r['supp_mean']:+.3f})" for r in rows))
    check.append("")

    for rmin in R_MIN_LIST:
        valid = [f for f in frontier if f["band"] == "far" and np.isfinite(f["r15"])
                 and f["r15"] >= rmin - 1e-9]
        by_cond = {}
        for f in valid:
            by_cond.setdefault(f["cond"], []).append(f["cover"])
        ranked = sorted(by_cond.items(), key=lambda kv: -float(np.mean(kv[1])))
        top = [(c, float(np.mean(v)), len(v)) for c, v in ranked[:3]]
        check.append(f"D1 candidates[r_min={rmin:g}] legal far cover@0.3 mean across subjects: "
                     + (" ".join(f"{c}={m:.3f}(n={n})" for c, m, n in top) if top else "none"))
        if top and top[0][1] < 0.3:
            check.append(f"  C1 high risk flag: best legal mean far cover@0.3 < 0.3 at "
                         f"r_min={rmin:g}")
    check += ["", "notes:",
              "- sanity compares the area4 render against the archived point-sampled effect.csv; "
              "a small negative diff is expected.",
              "- frontier is post-hoc coarsening of a trained fine solution: a lower-bound "
              "reference, not the retrained coarse-class ceiling (D1 answers that).",
              "- bands are frame windows: far 270-285, mid 286-300, near 301-306."]

    (out / "check.txt").write_text("\n".join(check) + "\n")
    print("\n".join(check[:14]))

    # ---------------------------------------------------------------- csv
    pf_cols = ["subject", "cond", "kind", "leaf", "cell_h_px", "cell_w_px", "min_cell_px",
               "r15", "frame", "band", "u_px", "Z_m", "suppression", "k_eff", "b_over_w",
               "depth_ratio", "pixel_cov", "n_pixels"]
    write_rows(out / "per_frame.csv", pf_cols, per_frame)
    sm_cols = ["subject", "cond", "kind", "leaf", "min_cell_px", "r15", "band", "n",
               "supp_mean", "supp_median", "supp_std", "supp_min", "cover", "cover_2x",
               "k_mean", "u_px_mean"]
    write_rows(out / "summary.csv", sm_cols, summary)
    fr_cols = ["subject", "cond", "kind", "leaf", "min_cell_px", "r15", "band", "n",
               "supp_mean", "cover", "cover_2x"]
    write_rows(out / "frontier.csv", fr_cols, frontier)

    # ---------------------------------------------------------------- plot
    if not args.skip_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(7.8, 4.8))
            for sub in subjects:
                for band, style in (("far", "o-"), ("near", "s--")):
                    rows = sorted([f for f in frontier if f["subject"] == sub["label"]
                                   and f["band"] == band], key=lambda x: x["min_cell_px"])
                    if rows:
                        ax.plot([r["min_cell_px"] for r in rows],
                                [r["cover"] for r in rows], style, ms=4, lw=1, alpha=0.85,
                                label=f"{sub['label']} {band} cover@0.3")
            for rmin, ls in ((1.0, ":"), (1.5, "-."), (2.0, "--")):
                cneed = rmin * Z_REPORT / z_ref
                ax.axvline(cneed, ls=ls, c="grey", lw=1)
                ax.text(cneed, 1.02, f"r_min={rmin:g}", rotation=90, fontsize=7,
                        va="bottom", ha="right")
            ax.set_xlabel("minimum cell size (board px)")
            ax.set_ylabel("coverage @ 0.3")
            ax.set_ylim(0.0, 1.06)
            ax.set_title(f"D0 envelope / frontier  (area_samples={args.area_samples})")
            ax.legend(fontsize=6.5, ncol=2)
            fig.tight_layout()
            fig.savefig(out / "frontier.png", dpi=130)
            plt.close(fig)
        except Exception as e:  # plotting is optional
            print(f"!! plotting skipped: {e}")

    if args.viz:
        try:
            write_visuals(scene, info, z_ref, viz_subjects, viz_frames, args, out)
        except Exception as e:  # visualisation must not lose the measurements
            print(f"!! visualisation failed: {e}")

    write_manifest(out, dict(
        # NOTE: lib.write_manifest already records created/git_rev/argv; passing argv here would
        # be a duplicate keyword (fixed 2026-12-11 after the first D0 run crashed at this line).
        probe="scale_frontier", outdir=str(out),
        viz=dict(enabled=bool(args.viz), frames=viz_frames if args.viz else [],
                 scale=args.viz_scale, pad=args.viz_pad),
        subjects=[(s["label"], str(s["run_dir"]), s["round"], s["leaf"], s["unit_sha256"])
                  for s in subjects],
        env_cell_target=args.env_cell, env_leaf=list(env_leaf), cells=cells,
        area_samples=args.area_samples, z_ref=z_ref, frames=[frames[0], frames[-1]],
        cfg=dict(model=cfg.model.name, ckpt=cfg.model.ckpt,
                 scene=str(cfg.dataset.scene), variation=str(cfg.dataset.variation))))
    print(f"\n==> wrote {out}")


if __name__ == "__main__":
    main()
