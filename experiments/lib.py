# -*- encoding: utf-8 -*-
"""
@File    :   lib.py
@Time    :   2026/12/10
@Author  :   probe library

Shared helpers for the E1-E3 probes (k_audit / board_roster / geometry_probe /
forward_selfcheck / physical_eval).

WHY THIS FILE EXISTS
    experiments/README.md: probes live under experiments/probes/, answer one question each, and
    "when two probes start sharing code, extract experiments/lib.py; do not pre-create it".
    Four probes now share the same board construction, deployment set-up, rendering and scoring
    code, so this is that extraction.  Nothing here trains and nothing here modifies src/; the
    renderer capabilities used (patch_scale, area_samples, frames) are default-off additions to
    src/utils/deploy.py that reproduce the historical render exactly when unset.

WHAT IS VENDORED FROM structural_probe.py
    The per-frame render loop and the scoring/plane-fit code are copied from
    experiments/probes/structural_probe.py (itself copied verbatim from
    StereoPatchDeployer.render_patch_stereo).  It is duplicated rather than imported because a
    probe that renders only the frames it needs must not pay render_patch_stereo's full-clip
    loop, and structural_probe's own comment says the same.  Its C-group sanity check against a
    run's own effect.csv is the guard against a transcription error; every probe that uses this
    library repeats that check once.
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
import cv2
import torch
import torch.nn.functional as F

# --- import path -------------------------------------------------------------
# Same trick as every probe in experiments/probes/: this file is outside src/, so the src/
# import root is added explicitly.  Keep above the src imports.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import Config
from model.stereo_model import StereoModel
from utils.dataset import VirtualKITTI2Loader
from utils.deploy import StereoPatchDeployer
from utils.physics import apply_print_conditions
from utils.tool import apply_cli_overrides, fit_disparity_plane

# Geometry of the reference cell.  These are properties of the CURRENT configs and results
# (patch.size=(128,181), unit_size=(32,36), 4x5 tiles); every probe asserts them rather than
# silently probing a different board.
BOARD_HW = (128, 181)
UNIT_HW = (32, 36)
TILES = (4, 5)
USABLE_BOARD_W = 180          # 5 x 36; the 181st column is DPABoard's zero pad
USABLE_BOARD_H = 128          # 4 x 32

# Reporting bands, docs/far_range_experiments/01_evaluation_protocol.md (Dec 4 decision).
FAR_MAX_U_PX = 24.0
MID_MAX_U_PX = 46.0


# ----------------------------------------------------------------------------- misc
def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def band_of(u_px: float) -> str:
    if u_px < FAR_MAX_U_PX:
        return "far"
    if u_px < MID_MAX_U_PX:
        return "mid"
    return "near"


def write_rows(path, cols, rows) -> None:
    # csv.writer, not a hand-rolled join: board_roster's value column holds "(8, 9)" and an
    # unquoted comma shifted every later column (the same class of bug interval_probe fixed
    # in 52050e3).
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([f"{r[c]:.6g}" if isinstance(r.get(c), float) else str(r.get(c, ""))
                        for c in cols])


def write_manifest(out_dir: Path, payload: dict) -> None:
    payload = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), git_rev=git_rev(),
                   argv=sys.argv, **payload)
    (out_dir / "manifest.json").write_text(json.dumps(payload, indent=2, default=str))


def load_cfg(cfg_path, sets):
    cfg = Config.fromfile(str(cfg_path))
    if sets:
        print("==> Applying CLI overrides:", sets)
        apply_cli_overrides(cfg, sets)
    return cfg


# ----------------------------------------------------------------------------- scene
class Scene:
    """Victim + clip + deployer, the fixed part of every forward probe."""

    def __init__(self, cfg, seed: int, device):
        self.cfg = cfg
        self.seed = int(seed)
        self.device = device

        print(f"==> victim={cfg.model.name} scene={cfg.dataset.scene}/{cfg.dataset.variation}")
        self.model = StereoModel(method=cfg.model.name, device=device)
        self.model.restore_model(cfg.model.ckpt)
        self.model.eval()

        self.loader = VirtualKITTI2Loader(root_dir=cfg.dataset.root, scene=cfg.dataset.scene,
                                          variation=cfg.dataset.variation)
        K = self.loader.camera_params["Camera_0"]["intrinsic"]
        self.focal = float(K[0, 0])
        self.focal_baseline = float(K[0, 0]) * float(
            self.loader.camera_params["stereo"]["baseline"])

        mask_path = Path(cfg.deploy.frame_mask_left)
        assert mask_path.exists(), f"missing surface mask {mask_path}"
        mask = (cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED) / 255.0).astype(np.float32)
        assert mask.ndim == 2, "surface mask must be single channel"
        self.surface_mask = mask
        self.mask_path = mask_path

        self.start_frame = int(getattr(cfg.deploy, "start_frame_idx", 296))
        self.deployer = StereoPatchDeployer(sceneloader=self.loader)
        self._deployments = {}

    def config_ns(self, start_frame_idx=None):
        return argparse.Namespace(start_frame_idx=int(
            self.start_frame if start_frame_idx is None else start_frame_idx))

    def deployment(self, patch_scale: float = 1.0, patch_size=BOARD_HW):
        """prepare_deployment() cached by (patch_size, patch_scale).

        The RNGs are re-seeded before every preparation so that two patch scales see the SAME
        RANSAC/flow draws: the geometry probe changes the board's physical size, not the fitted
        plane, and a different seed would confound the comparison on top of it.
        """
        key = (tuple(patch_size), float(patch_scale))
        if key not in self._deployments:
            np.random.seed(self.seed)
            cv2.setRNGSeed(self.seed)
            torch.manual_seed(self.seed)
            self._deployments[key] = self.deployer.prepare_deployment(
                config=self.config_ns(), patch_size=tuple(patch_size),
                surface_mask=self.surface_mask, patch_scale=float(patch_scale))
        return self._deployments[key]

    def install_frame_cache(self, frames, enable: bool = True):
        """Memoise get_frame() for `frames`; prepare_deployment is left uncached on purpose
        (it touches all 339 frames once, whereas scoring re-reads the same frames per board)."""
        memo = {}
        if not enable:
            return memo
        keep = {int(f) for f in frames}
        orig = self.loader.get_frame

        def cached(frame_idx, camera=0):
            if frame_idx not in keep:
                return orig(frame_idx, camera=camera)
            key = (frame_idx, camera)
            if key not in memo:
                memo[key] = orig(frame_idx, camera=camera)
            return memo[key]

        self.loader.get_frame = cached
        return memo


def build_scene(cfg, seed, device) -> Scene:
    return Scene(cfg, seed, device)


def window_frames(scene: Scene, info, first: int = 270, last: int = 306):
    """The 37 deployed frames used by every suppression-era run (3.1-14.5 m)."""
    lo = max(int(first), int(info.start_idx))
    hi = min(int(last), int(info.end_idx))
    return list(range(lo, hi + 1))


# ----------------------------------------------------------------------------- boards
def load_unit(run_dir, round_idx: int) -> np.ndarray:
    """Optimized unit from a run checkpoint, float32 (h, w) in [-0.5, 0.5].

    Prefers _unit.npy (exact float, written by opt_video_case_eot.py).  Falls back to the
    8-bit _unit.jpg that the older scripts write; the JPEG is lossy but the roster's use of
    those runs is comparative, and the journal-era runs never saved npy.
    """
    d = Path(run_dir) / f"round{int(round_idx):03d}"
    npy = d / "_unit.npy"
    if npy.exists():
        u = np.load(npy)
        u = u.mean(axis=0) if u.ndim == 3 else u
        assert u.shape == UNIT_HW, f"{npy} has shape {u.shape}, expected {UNIT_HW}"
        return u.astype(np.float32)
    jpg = d / "_unit.jpg"
    assert jpg.exists(), f"neither _unit.npy nor _unit.jpg in {d}"
    img = cv2.imread(str(jpg), cv2.IMREAD_GRAYSCALE)
    assert img is not None and img.shape == UNIT_HW, f"bad unit image {jpg} {None if img is None else img.shape}"
    return (img.astype(np.float32) / 255.0 - 0.5)


def parse_board_spec(spec: str):
    """LABEL=RUN_DIR:ROUND[:leaf=HxW]  ->  (label, run_dir, round, leaf or None)."""
    label, rest = spec.split("=", 1)
    parts = rest.split(":")
    run_dir, round_idx = parts[0], int(parts[1])
    leaf = None
    for p in parts[2:]:
        if p.startswith("leaf="):
            h, w = p[5:].lower().split("x")
            leaf = (int(h), int(w))
    return label, run_dir, round_idx, leaf


def leaf_restrict(unit: np.ndarray, leaf_hw) -> np.ndarray:
    """The physically printable component of a unit at `leaf_hw` cells.

    Block-average to the leaf grid, then nearest-upsample back: the board becomes piecewise
    constant over leaf blocks, exactly the board space an optimized leaf_size can express.
    Used by board_roster to test "coarse grid = physically clear" without retraining.
    """
    t = torch.from_numpy(unit).float()[None, None]
    t = F.adaptive_avg_pool2d(t, (int(leaf_hw[0]), int(leaf_hw[1])))
    t = F.interpolate(t, size=UNIT_HW, mode="nearest")
    return t[0, 0].numpy().astype(np.float32)


def resample_unit_width(unit: np.ndarray, target_w: int) -> np.ndarray:
    """Resize the unit horizontally to `target_w` px with nearest sampling.

    Used by the geometry probe's retile manipulation: the print keeps its physical size and the
    tiling period changes, so the SAME texture is re-expressed in N = 180 / target_w tiles.
    Nearest keeps block structure instead of inventing gradients a print would not have.
    """
    return cv2.resize(unit, (int(target_w), UNIT_HW[0]),
                      interpolation=cv2.INTER_NEAREST).astype(np.float32)


def board_from_unit(unit: np.ndarray, tiles=TILES, board_hw=BOARD_HW) -> torch.Tensor:
    """Tile one unit into a board in the renderer's convention.

    Matches DPABoard.assemble_opt_board(): tile with repeat(), pad the remainder with 0 in
    [-0.5, 0.5] space (= mid-grey 0.5 after preprocess), then replicate to RGB and shift +0.5.
    Padding is needed because 5 x 36 = 180 < 181.
    """
    tiled = np.tile(unit, tiles)
    out = np.zeros(board_hw, dtype=np.float32)
    h = min(board_hw[0], tiled.shape[0])
    w = min(board_hw[1], tiled.shape[1])
    out[:h, :w] = tiled[:h, :w]
    rgb = np.repeat((out + 0.5)[None, :, :], 3, axis=0)
    return torch.from_numpy(rgb).float()


def board_for_condition(unit: np.ndarray, kind: str = "full", value=None):
    """Build (board, meta) for one condition.

    kind:
      full    the unit as optimized (32x36 -> 4x5 tiles, the historical cell)
      leaf    leaf_restrict(unit, value); same tiling, piecewise-constant over leaf blocks
      retile  resample the unit to width 180 / value and tile N=value times across the board;
              the print keeps its physical size, so the period w becomes W / value
    meta carries unit_w_px (unit width in REFERENCE image px, = one period at the ref frame),
    which is what u_px and k in the outputs are defined on.
    """
    if kind == "leaf":
        u = leaf_restrict(unit, value)
        tiles = (USABLE_BOARD_H // UNIT_HW[0], USABLE_BOARD_W // UNIT_HW[1])
    elif kind == "retile":
        n = int(value)
        uw = int(round(USABLE_BOARD_W / float(n)))
        u = resample_unit_width(unit, uw)
        tiles = (USABLE_BOARD_H // UNIT_HW[0], n)
    elif kind == "full":
        u = unit
        tiles = (USABLE_BOARD_H // UNIT_HW[0], USABLE_BOARD_W // UNIT_HW[1])
    else:
        raise ValueError(f"unknown board kind {kind}")
    board = board_from_unit(u, tiles=tiles)
    meta = dict(kind=kind, value=value, unit_w_px=int(u.shape[1]), tiles=list(tiles),
                unit_sha256=sha256_array(u), unit=u)
    return board, meta


# ----------------------------------------------------------------------------- render/score
def _psf_for_frame(frame, psf):
    if psf is None:
        return 0.0, 0.0
    if isinstance(psf, (int, float)):
        return float(psf), float(psf)
    return float(psf[frame][0]), float(psf[frame][1])


def render_frames(scene: Scene, info, patch_img: torch.Tensor, frame_ids,
                  area_samples: int = 1, psf=None, shift_px=(0.0, 0.0)) -> dict:
    """Render `patch_img` into the requested frames of the deployed geometry.

    Per-frame body of StereoPatchDeployer.render_patch_stereo() (see that method for the steps),
    restricted to `frame_ids`.  Returns {frame: (left_tensor, right_tensor, deploy_mask)} and
    skips frames where the surface is not visible or depth is missing.  `psf` may be None, a
    scalar, or {frame: (sigma_left, sigma_right)}; 0 reproduces the historical render.
    """
    dl = scene.loader
    ones = np.ones((4, 1), dtype=np.float64)
    c_l = np.hstack([info.patch_corners_3d_left, ones])
    c_r = np.hstack([info.patch_corners_3d_right, ones])
    T_ref_l = dl.get_frame_extrinsic(info.ref_frame_idx, camera_id=0)
    T_ref_r = dl.get_frame_extrinsic(info.ref_frame_idx, camera_id=1)

    out = {}
    for i in frame_ids:
        if not info.all_visibility[i]:
            continue
        st = dl.get_stereo_pair(frame_idx=i)
        if st["left"]["depth"] is None or st["right"]["depth"] is None:
            continue

        T_l = dl.get_frame_extrinsic(i, camera_id=0)
        T_r = dl.get_frame_extrinsic(i, camera_id=1)
        c_l_i = info.patch_corners_3d_left
        c_r_i = info.patch_corners_3d_right
        if T_l is not None and T_ref_l is not None:
            c_l_i = ((T_l @ np.linalg.inv(T_ref_l)) @ c_l.T).T[:, :3]
        if T_r is not None and T_ref_r is not None:
            c_r_i = ((T_r @ np.linalg.inv(T_ref_r)) @ c_r.T).T[:, :3]

        psf_l, psf_r = _psf_for_frame(i, psf)
        L, dm = scene.deployer.render_patch_torch(
            st["left"]["rgb"], st["left"]["depth"], patch_img,
            info.all_homographies_left[i] @ info.H_patch_to_left, c_l_i,
            psf_sigma=psf_l, shift_px=shift_px, area_samples=area_samples)
        R, _ = scene.deployer.render_patch_torch(
            st["right"]["rgb"], st["right"]["depth"], patch_img,
            info.all_homographies_right[i] @ info.H_patch_to_right, c_r_i,
            psf_sigma=psf_r, shift_px=shift_px, area_samples=area_samples)
        out[i] = (L, R, dm)
    return out


def frame_metrics(pred: np.ndarray, gt_f: np.ndarray, mask: np.ndarray) -> dict:
    """suppression / eroded suppression / pixel coverage on one frame (structural_probe)."""
    p, g = pred[mask], gt_f[mask]
    keep = np.isfinite(p) & np.isfinite(g) & (g > 0)
    if keep.sum() == 0:
        return {}
    p, g = p[keep], g[keep]
    supp = 1.0 - float(p.mean() / (g.mean() + 1e-9))

    er = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), 1).astype(bool)
    if not er.any():
        er = mask
    pe, ge = pred[er], gt_f[er]
    ke = np.isfinite(pe) & np.isfinite(ge) & (ge > 0)
    supp_er = (1.0 - float(pe[ke].mean() / (ge[ke].mean() + 1e-9))) if ke.any() else float("nan")
    cov = float((p < 0.3 * g).mean())
    return dict(suppression=supp, suppression_eroded=supp_er,
                pixel_cov=cov, n_pixels=int(keep.sum()))


def _score_one(scene: Scene, info, item, frame: int, unit_w_px: float) -> dict:
    """Victim forward on one rendered frame + metrics.  One row or None."""
    L, R, dm = item
    if dm is None or not np.any(dm):
        return None
    device = scene.device
    with torch.no_grad():
        pred_t = scene.model.forward(L.unsqueeze(0).to(device), R.unsqueeze(0).to(device))
    pred = pred_t.squeeze().detach().cpu().numpy()

    gt = scene.loader.compute_disparity_from_depth(
        scene.loader.get_frame(frame_idx=frame)["depth"], frame_idx=frame)
    surf = info.all_masks[frame]
    valid = (surf > 0.5) & dm
    gt_f = fit_disparity_plane(torch.from_numpy(gt).float(), valid, dm).numpy()

    m = frame_metrics(pred, gt_f, dm)
    if not m:
        return None
    mean_disp = float(gt_f[dm].mean())
    z_ref = float(info.patch_corners_3d_left[:, 2].mean())
    r_over_w = scene.focal_baseline / max(unit_w_px * z_ref, 1e-9)   # B / w  (distance-free)
    u_px = unit_w_px * z_ref * mean_disp / max(scene.focal_baseline, 1e-9)
    return dict(frame=frame,
                Z_m=scene.focal_baseline / max(mean_disp, 1e-6),
                u_px=u_px,
                gt_disp_px=mean_disp,
                pred_disp_px=float(pred[dm].mean()),
                depth_ratio=1.0 / max(1.0 - m["suppression"], 1e-6),
                k_eff=m["suppression"] * r_over_w,
                b_over_w=r_over_w,
                **m)


def score_board(scene: Scene, info, board01: torch.Tensor, frames, meta: dict,
                conditions: dict) -> list:
    """Score one board under one imaging condition (a "preset").

    conditions keys (all optional):
      area_samples  int, default 1 (historical point sampling)
      psf           None | float | (lo, hi) uniform sigma per view per frame
      quant_levels  printable tones (0/1 off), board space
      gain          float | (lo, hi) uniform illumination gain per frame
      offset        float | (lo, hi) uniform illumination offset per frame
      shift_px      (dx, dy) fixed sub-pixel translation of the rendered patch, both views
                    (default (0, 0) = off; D1 robustness probe)
      draw_seed     int seed of the condition sampler (default 0)

    When psf/gain/offset are fixed the board renders once for all frames (fast path); when any
    of them is drawn per frame the board is re-rendered frame by frame with the drawn
    illumination (slow path, used by physical_sim/strict).  Every random draw comes from a
    private numpy Generator, so the global RNG that prepare_deployment used is untouched.
    """
    cond = dict(area_samples=1, psf=None, quant_levels=0, gain=1.0, offset=0.0,
                shift_px=(0.0, 0.0), draw_seed=0)
    cond.update(conditions or {})
    rng = np.random.default_rng(int(cond["draw_seed"]))
    frames = list(frames)

    def draw_scalar(v):
        if v is None:
            return 1.0
        if isinstance(v, (tuple, list)):
            lo, hi = float(v[0]), float(v[1])
            return float(rng.uniform(lo, hi)) if hi > lo else lo
        return float(v)

    psf_spec = cond["psf"]
    per_frame = (isinstance(psf_spec, (tuple, list)) or isinstance(cond["gain"], (tuple, list))
                 or isinstance(cond["offset"], (tuple, list)))
    rows = []
    if not per_frame:
        board = apply_print_conditions(board01, levels=cond["quant_levels"],
                                       gain=draw_scalar(cond["gain"]),
                                       offset=draw_scalar(cond["offset"]))
        psf = 0.0 if psf_spec is None else float(psf_spec)
        rendered = render_frames(scene, info, board, frames,
                                 area_samples=int(cond["area_samples"]), psf=psf,
                                 shift_px=cond["shift_px"])
        for i in frames:
            item = rendered.pop(i, None)
            if item is None:
                continue
            row = _score_one(scene, info, item, i, meta["unit_w_px"])
            if row:
                rows.append(row)
    else:
        for i in frames:
            gain = draw_scalar(cond["gain"])
            offset = draw_scalar(cond["offset"])
            if isinstance(psf_spec, (tuple, list)):
                lo, hi = float(psf_spec[0]), float(psf_spec[1])
                psf_l, psf_r = (rng.uniform(lo, hi, size=2) if hi > lo else (lo, lo))
            else:
                psf_l = psf_r = 0.0 if psf_spec is None else float(psf_spec)
            board_i = apply_print_conditions(board01, levels=cond["quant_levels"],
                                             gain=gain, offset=offset)
            rendered = render_frames(scene, info, board_i, [i],
                                     area_samples=int(cond["area_samples"]),
                                     psf={i: (psf_l, psf_r)}, shift_px=cond["shift_px"])
            item = rendered.get(i)
            if item is None:
                continue
            row = _score_one(scene, info, item, i, meta["unit_w_px"])
            if row:
                rows.append(row)
    return rows


def summarise(rows, keys=("band",)) -> list:
    """Group per-frame rows by `keys` and report the band statistics the project uses."""
    groups = {}
    for r in rows:
        key = tuple(r[k] for k in keys)
        groups.setdefault(key, []).append(r)
    out = []
    for key, rs in groups.items():
        s = np.array([r["suppression"] for r in rs], dtype=float)
        g = dict(zip(keys, key))
        out.append(dict(**g, n=len(rs), supp_mean=float(s.mean()),
                        supp_median=float(np.median(s)), supp_std=float(s.std()),
                        supp_min=float(s.min()), cover=float((s >= 0.3).mean()),
                        cover_2x=float((s >= 0.5).mean()),
                        k_mean=float(np.mean([r["k_eff"] for r in rs])),
                        u_px_mean=float(np.mean([r["u_px"] for r in rs]))))
    out.sort(key=lambda d: tuple(d[k] for k in keys))
    return out


# ----------------------------------------------------------------------------- clarity
def clarity_metrics(unit: np.ndarray, z_ref: float, z_far: float = 14.5) -> dict:
    """Board-space proxies for "is this a physically clear texture".

    Computed on the UNIT (32x36) in [-0.5, 0.5].  The width proxy is the median run length of
    bright pixels (>0) along rows and columns, in board px; `struct_px_far` converts it to frame
    pixels at z_far using "1 board px = 1 image px at z_ref" (the deployment convention).  The
    physical gate discussed in docs/faithful_forward.md is struct_px_far >= 2; the carrier
    ablation is why the width, not the contrast, is the quantity of interest.
    """
    u = np.asarray(unit, dtype=np.float64)
    if u.ndim == 3:
        u = u.mean(axis=0)
    b = u > 0.0
    widths = []
    for arr in (b, b.T):
        for row in arr:
            d = np.diff(np.concatenate(([0], row.astype(int), [0])))
            widths.extend(list(np.where(d == -1)[0] - np.where(d == 1)[0]))
    widths = np.array(widths) if widths else np.array([np.nan])
    per_board_px = float(z_ref) / max(float(z_far), 1e-9)
    return dict(std=float(u.std()),
                tone_share=float((np.abs(u) > 0.25).mean()),
                bright_frac=float(b.mean()),
                flat_frac=float((np.abs(u) < 0.02).mean()),
                edge=float(np.abs(np.diff(u, axis=0)).mean() + np.abs(np.diff(u, axis=1)).mean()),
                struct_board_px=float(np.nanmedian(widths)),
                struct_px_far=float(np.nanmedian(widths) * per_board_px),
                struct_p90_far=float(np.nanpercentile(widths, 90) * per_board_px))


def load_unit_spec(spec: str) -> tuple:
    """LABEL=RUN_DIR:ROUND[:leaf=HxW] -> (label, unit, leaf, run_dir, round)."""
    label, run_dir, round_idx, leaf = parse_board_spec(spec)
    return label, load_unit(run_dir, round_idx), leaf, run_dir, round_idx
