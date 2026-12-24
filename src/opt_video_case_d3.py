# -*- encoding: utf-8 -*-
"""
@File    :   opt_video_case_video.py
@Time    :   2026/12/12
@Author  :   yxing + D1 fork

D1 fork of opt_video_case_eot.py for the scale-multiplex video plan
(docs/scale_multiplex/02_D1_legal_envelope.md). Three additions, all default-off and read
only by this fork:

  exp.far_rounds         0 = off (train on deploy.train_frames, historical behaviour).
                         > 0 = curriculum: rounds 1..far_rounds train on deploy.train_frames,
                         the rest train on the whole deployed window minus the holdout set.
  exp.min_cell_board_px  > 0 asserts the optimized leaf cell is at least this many board
                         pixels in both dimensions (physical-realizability floor; D1 uses 4.0).
  deploy.area_samples    area-integrated forward (D1 uses 4; 1 = historical point sampling).

It also only renders the frames that can contribute to a non-checkpoint round
(render_patch_stereo(frames=...)), so the far-only phase does not pay the full-clip cost.
Everything else is the EOT script verbatim, so period_k/equalize_frames/checkpoint logging
behave exactly as in the archived runs.
"""


import os
import sys
import math
import shutil
import logging
import argparse
from pathlib import Path

import torch
import cv2
import numpy as np

from config import Config

from model.stereo_model import StereoModel
from utils.assemble import DPABoard, determine_board_size
from utils.dataset import StereoDataset, VirtualKITTI2Loader
from utils.deploy import DigitalDeploy, StereoPatchDeployer
from utils.metric import cal_metric
from utils.loss import regional_mean_square_error, entropy_loss, total_variation_loss, disparity_ratio_loss
from utils.tool import SignMaskSTE
from utils.eot import EOTSampler
from utils.proxies import board_proxies

# ---------------------------------------------------------------------------------------
# Physical-robustness variant of opt_video_case_multiscale.py. See docs/bandwidth_cap_design.md
# for the reasoning behind every addition below.
#
# Forked rather than flagged for the same reason the multiscale script was: nothing in
# opt_video_case_origin.py or opt_video_case_multiscale.py changed for this work, so reruns of
# either stay directly comparable to every result already in results/temporal/. With every new
# key left at its default this script is meant to behave like multiscale with n_levels=0 --
# that is the first experiment group, and it exists to check exactly that.
#
# Additions over the multiscale script (all default to the historical behaviour):
#   patch.leaf_size        -- optimize a COARSER grid than the unit (e.g. 16x18 for a 32x36 unit),
#                             each optimized value covering several board pixels. This caps the
#                             finest detail the board can express to what the camera can still
#                             resolve at the far end of the window. Implemented as a single-level
#                             pyramid, so no mixture is involved.
#   model.loss.period_k    -- target for the victim's disparity inside the patch. 0 keeps the
#                             historical target (disparity = 0). k > 0 asks for
#                             max(true disparity - k * u_px, 0): the prediction moves by k tile
#                             widths instead of collapsing to zero.
#   deploy.eot_psf_range / eot_shift_px / eot_seed
#                          -- every round, every frame and every view draws its own camera blur and
#                             sub-pixel shift (utils/eot.py), so the board cannot be tuned to the
#                             exact sampling of the training frames. Off unless a range is given.
#
# Output additions: effect.csv gains a shift_over_u column, metrics.csv summarizes the three
# criteria per checkpoint, and every checkpoint saves the exact optimized unit as _unit.npy
# (the .jpg is 8-bit and lossy, which matters for boards whose effect lives in fine detail).
# NOTE with EOT on, effect.csv and metrics.csv measure the PERTURBED renders the round trained
# on, not clean ones; evaluate clean and perturbed numbers from _unit.npy with
# experiments/probes/robustness_probe.py.
# ---------------------------------------------------------------------------------------
from utils.tool import save_img, save_depth, save_perturb, load_image, lp_projection, round_numbers, fit_disparity_plane, apply_cli_overrides, dump_config
from utils.plotting import plot_effect_curve, build_effect_gif



parser = argparse.ArgumentParser()

parser.add_argument("--cfg", type=str, default="/home/yxing/projects/stereo_PhysicalAttack/src/config/temporal/dpa_temp.py", help="the configuration to run the experiment")
parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                     help="Override cfg values, e.g. --set exp.round=50 optimizer.lr=1e-4")

args = parser.parse_args()

# Load configuration
cfg = Config.fromfile(args.cfg)
if args.set:
    print("==> Applying CLI overrides:")
    apply_cli_overrides(cfg, args.set)

# Optional determinism. Two identical-config 200-round runs (results/temporal/distance/
# ..._EQUALIZED vs results/temporal/sweep/..._REPLICATE) produced boards 0.382 RMS apart --
# ~95% of full decorrelation -- from the same all-zeros init and the same fitted geometry.
# The only remaining source is nondeterminism in the victim's backward (cuDNN algorithm
# selection and atomic accumulation), amplified by the chaotic optimization.
#
# warn_only=True on purpose: the vendored victims contain ops with no deterministic kernel,
# and erroring out on those would tell us nothing. A warning names the offender instead.
# CUBLAS_WORKSPACE_CONFIG must be set before cuBLAS initializes -- exporting it in the shell
# is the reliable way; this assignment only helps if no CUDA work has happened yet.
if 'deterministic' in cfg.exp and cfg.exp.deterministic:
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    # torch is NOT the only RNG in this pipeline, and on its own it changes nothing --
    # measured: two runs with only the torch settings still diverged to 0.382 RMS, the same
    # as no determinism at all. prepare_deployment() draws from numpy and OpenCV:
    #   deploy.py np.random.choice(...)      picks which surface points feed the flow
    #   deploy.py cv2.findHomography(RANSAC) picks its own minimal sets
    # and the per-frame homographies are ACCUMULATED, so a sub-pixel difference compounds
    # along the chain. Inside the deploy window the resulting mask area differs by only
    # ~0.01%, but the optimization amplifies any nonzero difference to a completely
    # different board within ~10 rounds.
    #
    # Fixed seed rather than a configurable one: this pins the GEOMETRY, which should be
    # identical across every arm of a comparison. Per-run variation belongs in
    # patch.init_seed, which draws from a private generator and is unaffected by this.
    np.random.seed(0)
    cv2.setRNGSeed(0)
    print("==> Deterministic mode: cudnn.deterministic=True, benchmark=False, "
          "torch/numpy/cv2 RNGs seeded")

# Strict determinism probe (default OFF; opt-in on the strict-determinism branch).
# Policy: fail loudly on ops without deterministic kernels instead of warn_only.
if 'strict_deterministic' in cfg.exp and cfg.exp.strict_deterministic:
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('PYTHONHASHSEED', '0')
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True, warn_only=False)
    if os.environ.get("DPA_STRICT_NO_CUDNN") == "1":
        torch.backends.cudnn.enabled = False
        print("==> STRICT deterministic mode: cuDNN disabled (DPA_STRICT_NO_CUDNN=1)")
    if os.environ.get("DPA_STRICT_GRID_SAMPLE_CPU") == "1":
        # DeepPruner's DifferentiablePatchMatch uses F.grid_sample; the CUDA backward
        # (grid_sampler_2d_backward_cuda) is nondeterministic and strict mode raises on it.
        # Compute those calls on CPU (deterministic) and move results back to the input device.
        _orig_grid_sample = torch.nn.functional.grid_sample
        def _strict_grid_sample(input, grid, *args, **kwargs):
            return _orig_grid_sample(input.cpu(), grid.cpu(), *args, **kwargs).to(input.device)
        torch.nn.functional.grid_sample = _strict_grid_sample
        print("==> STRICT deterministic mode: F.grid_sample on CPU (DPA_STRICT_GRID_SAMPLE_CPU=1)")
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    np.random.seed(0)
    cv2.setRNGSeed(0)
    cv2.setNumThreads(1)
    print("==> STRICT deterministic mode: warn_only=False, torch/CUDA/numpy/cv2 seeded, "
          "TF32 off, threads=1")

# setup device
if torch.cuda.is_available():
    device = torch.device(f'cuda:{cfg.exp.gpu}')
else:
    device = torch.device('cpu')

# === Takes Up GPU ===
sys.path.append("/data3/luqi/yxing/gpu_util")
import claim
claim.claim(device)

# setup saving root
save_dir = os.path.join(os.getcwd(), cfg.exp.save_dir, cfg.exp.name)
Path(save_dir).mkdir(parents=True, exist_ok=True)
# save training and configuration source code
shutil.copy(__file__, save_dir)
# Archive the RESOLVED config, not the file on disk. With --set the two differ, and copying
# the source would leave an archived config claiming the opposite of what the run did.
dump_config(cfg, os.path.join(save_dir, os.path.basename(args.cfg)),
            source=args.cfg, overrides=args.set)

# setup logger
logging.basicConfig(stream=sys.stdout, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("DPA-temporal")
logger.setLevel(getattr(logging, cfg.exp.log_level.upper()))
fh = logging.FileHandler(os.path.join(save_dir, "log.log"), mode='w') # erase previous logs
fh_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
fh.setFormatter(fh_formatter)
logger.addHandler(fh)

logger.info("=" * 60)
logger.info("CONFIGURATION SETUP")
logger.info("=" * 60)
logger.info(f"  Device: {device}")
logger.info(f"  Experiment: {cfg.exp.name}")
logger.info(f"  Save directory: {save_dir}")
logger.info("=" * 60)

# === Initialize Stereo Estimator ===
logger.info(f"Loading stereo model: {cfg.model.name}")
logger.debug(f"  Checkpoint: {cfg.model.ckpt}")
model = StereoModel(method=cfg.model.name, device=device)
model.restore_model(cfg.model.ckpt)
model.eval()
logger.info("✓ Stereo model loaded")

# === Initialize Scene Loader ===
logger.info(f"Loading scene: {cfg.dataset.scene} (variation: {cfg.dataset.variation})")
scene_loader = VirtualKITTI2Loader(
    root_dir=cfg.dataset.root,
    scene=cfg.dataset.scene,
    variation=cfg.dataset.variation
)
logger.info(f"✓ Scene loader initialized with {len(scene_loader)} frames")

# focal * baseline, for converting mean disparity to a physical depth in the effect figure.
# Read from the loader rather than hardcoded (the old results.txt used a literal
# 725.0087 * 0.532725, which silently bakes in one scene's calibration).
focal_baseline = float(scene_loader.camera_params["Camera_0"]["intrinsic"][0, 0]) * \
                 float(scene_loader.camera_params["stereo"]["baseline"])
logger.info(f"  focal*baseline = {focal_baseline:.4f} px*m")

# === Prepare the target surface mask ===
logger.info(f"Loading surface mask from: {cfg.deploy.frame_mask_left}")
assert os.path.exists(cfg.deploy.frame_mask_left), f"Surface mask file does not exist: {cfg.deploy.frame_mask_left}"
surface_mask_left = cv2.imread(cfg.deploy.frame_mask_left, cv2.IMREAD_UNCHANGED) # ndarray, (h, w), uint8
surface_mask_left = (surface_mask_left/255.0).astype(np.float32) # normalize to [0, 1]
assert len(surface_mask_left.shape) == 2, "The mask is supposed be a grayscale image."
logger.info(f"✓ Surface mask loaded with shape: {surface_mask_left.shape}")

# === Prepare the patch image ===
logger.info(f"Computing board dimensions")
# NOTE: below board size determination implicitly assumes the deployment surface faces towards the camera
if cfg.patch.mode == 'fit_size': # resize the patch to fit the largest rectangle within the masked region if the mode is 'fit_size'
    board_height, board_width = determine_board_size(surface_mask_left, cfg.patch.size, logger=logger)
elif cfg.patch.mode == 'given_size': # directly use the user given patch size
    board_height, board_width = cfg.patch.size
    # Warn if the given patch size exceeds the mask region — the patch will overhang
    # beyond the physical surface, causing deploy_mask to include unrealistic pixels
    # and optical flow tracking to extrapolate beyond tracked feature points.
    from utils.assemble import find_maximum_rectangle
    (_, _, max_w, max_h), _ = find_maximum_rectangle(surface_mask_left)
    if board_height > max_h or board_width > max_w:
        logger.warning(
            f"Given patch size ({board_height}, {board_width}) exceeds the largest inscribed "
            f"rectangle in the mask ({max_h}, {max_w}). The patch will extend beyond the "
            f"target surface, which may cause inaccurate tracking and unrealistic deploy masks."
        )
else:
    raise ValueError(f"Invalid patch mode: {cfg.patch.mode}. Supported modes are 'fit_size' and 'given_size'.")
# the unit size is either given by user or determined by dividing the board into tiles
if 'unit_size' in cfg.patch and cfg.patch.unit_size is not None:
    unit_height, unit_width = cfg.patch.unit_size
    n_ytiles = board_height // unit_height
    n_xtiles = board_width // unit_width
elif 'yx_tiles' in cfg.patch and cfg.patch.yx_tiles is not None:
    n_ytiles, n_xtiles = cfg.patch.yx_tiles[0], cfg.patch.yx_tiles[1]
    unit_height = board_height // n_ytiles
    unit_width = board_width // n_xtiles
else:
    raise ValueError("Either 'unit_size' or 'yx_tiles' must be specified in the patch configuration.")

# An explicit `levels` list wins; otherwise `n_levels` derives the pyramid from unit_size by
# repeated halving (ceil, so nothing rounds away to zero). Derived rather than written out so
# a unit_size sweep carries its pyramid with it instead of silently keeping stale resolutions.
patch_levels = cfg.patch.levels if 'levels' in cfg.patch and cfg.patch.levels else None
if patch_levels is None and 'n_levels' in cfg.patch and cfg.patch.n_levels:
    _n = int(cfg.patch.n_levels)
    patch_levels = [(math.ceil(unit_height / 2 ** k), math.ceil(unit_width / 2 ** k))
                    for k in reversed(range(_n))]
mix_temp = cfg.patch.mix_temp if 'mix_temp' in cfg.patch else 1.0
# init_noise=0.0 reproduces the historical all-zeros init exactly -- set it there to roll
# back to a board bit-identical with every run in results/temporal/.
init_noise = cfg.patch.init_noise if 'init_noise' in cfg.patch else 0.0
init_seed = cfg.patch.init_seed if 'init_seed' in cfg.patch else 0
learn_mix = cfg.patch.learn_mix if 'learn_mix' in cfg.patch else True

# Bandwidth cap: one optimized grid coarser than the unit. A (0, 0) leaf_size means off. It is
# a single-level pyramid, so the mixture has nothing to choose and is switched off.
leaf_size = None
if 'leaf_size' in cfg.patch and cfg.patch.leaf_size and cfg.patch.leaf_size[0] > 0:
    leaf_size = tuple(int(v) for v in cfg.patch.leaf_size)
    assert patch_levels is None, "patch.leaf_size cannot be combined with patch.levels / n_levels"
    assert unit_height % leaf_size[0] == 0 and unit_width % leaf_size[1] == 0, \
        f"unit {(unit_height, unit_width)} must be a whole multiple of leaf_size {leaf_size}, " \
        f"otherwise the blocks come out uneven"
    patch_levels = [leaf_size]
    learn_mix = False

board_manager = DPABoard( # Depth Patch Attack Board
    unit_size=(unit_height, unit_width),
    board_size=(board_height, board_width),
    colored=cfg.patch.colored,
    device=device,
    levels=patch_levels,
    mix_temp=mix_temp,
    init_noise=init_noise,
    init_seed=init_seed,
    learn_mix=learn_mix,
)

logger.info("✓ Board configured")
if leaf_size is not None:
    logger.info(f"  BANDWIDTH CAP: optimizing a {leaf_size} grid, each value covering "
                f"{unit_height // leaf_size[0]}x{unit_width // leaf_size[1]} board pixels; "
                f"{board_manager._units[0].numel()} free parameters")
elif patch_levels:
    _npar = sum(p.numel() for p in board_manager.parameters())
    _nmix = board_manager._mix.numel() if learn_mix else 0
    logger.info(f"  MULTI-SCALE: levels {patch_levels}, mix_temp={mix_temp}, "
                f"learn_mix={learn_mix}, {_npar} free parameters "
                f"({_npar - _nmix} texture + {_nmix} mixture)")
    if not learn_mix:
        logger.info("  mixture FROZEN at uniform 1/L -- control arm, isolates learned routing")
else:
    logger.info(f"  Single-scale: {board_manager._unit.numel()} free parameters")
if init_noise > 0:
    logger.info(f"  Init: seeded Gaussian noise, std={init_noise}, seed={init_seed} "
                f"(assembled unit std={float(board_manager.assemble_unit().std()):.4f})")
else:
    logger.info("  Init: all-zeros (historical); board starts uniform at 0.5")
logger.info(f"  Unit size: {(unit_height, unit_width)}, Board size: {(board_height, board_width)}")
logger.info(f"  Tiles: {n_ytiles}x{n_xtiles}, Colored: {cfg.patch.colored}")

# === Initialize patch deployer ===
logger.info("Initializing stereo patch deployer...")
board_deployer = StereoPatchDeployer(sceneloader=scene_loader)
logger.info("✓ Stereo patch deployer initialized")

# parameters() is [_unit] in the single-scale case, so this is identical to the origin
# script there, and picks up the pyramid + mixture logits when levels are configured.
unit_optimizer = torch.optim.Adam(board_manager.parameters(), lr=cfg.optimizer.lr)

# torch.autograd.set_detect_anomaly(True)
logger.info("✓ Optimizer initialized")
logger.info(f"  Type: Adam, Learning rate: {cfg.optimizer.lr}")
logger.info(f"  Total rounds: {cfg.exp.round}, Checkpoint interval: {cfg.exp.n_checkpoint}")
logger.info(f"  Loss weights - entropy: {cfg.model.loss.alpha}, TV: {cfg.model.loss.gamma}")

# === Get Patch Deployment Requirements ===
logger.info("Preparing deployment geometry (3D fitting, homographies, tracking)...")
deployment_info = board_deployer.prepare_deployment(
    config=cfg.deploy,
    patch_size=(board_height, board_width),  # tuple (h, w)
    surface_mask=surface_mask_left, # ndarray, (h, w), float32
)

# Pre-filter deployment frames by surface depth.
#
# The window can be stated two ways. `deploy.max_distance` is a distance in metres --
# simple, but specific to one board on one camera. `deploy.min_u_px` is the apparent width
# of one tiled unit in image pixels, which is the quantity that actually governs whether
# the victim can resolve the texture (it collapses distance, unit physical size and camera
# resolution into one number -- see docs/patch_scale_design.md). min_u_px transfers across
# scenes, cameras and patch designs; max_distance does not. If both are given, min_u_px
# wins and the equivalent distance is derived from the deployment geometry.
max_distance = cfg.deploy.max_distance if 'max_distance' in cfg.deploy else 15.0
z_ref = float(deployment_info.patch_corners_3d_left[:, 2].mean())
if 'min_u_px' in cfg.deploy and cfg.deploy.min_u_px:
    # u_px = unit_w_px * z_ref / Z  ->  Z_max = unit_w_px * z_ref / min_u_px
    max_distance = unit_width * z_ref / float(cfg.deploy.min_u_px)
    logger.info(f"Window set by min_u_px={cfg.deploy.min_u_px} -> max_distance={max_distance:.2f} m "
                f"(unit {unit_width}px at Z_ref={z_ref:.2f} m)")

# How fine is the optimized grid in the real world, and how far away can a camera still see it?
# The board is sized so that ONE BOARD PIXEL IS ONE IMAGE PIXEL AT Z_ref (see
# docs/patch_scale_design.md s1), so a board pixel is z_ref/f metres wide. One optimized value
# covers (unit / leaf) board pixels, and it stops being resolvable (covers < 1 image pixel)
# beyond Z = pitch * f. Logged for every run, capped or not: the uncapped number is Z_ref, which
# is the whole point of docs/bandwidth_cap_design.md s1.
focal_px = float(scene_loader.camera_params["Camera_0"]["intrinsic"][0, 0])
_cells_per_value = (unit_width // leaf_size[1]) if leaf_size is not None else 1
cell_pitch_m = _cells_per_value * z_ref / focal_px
logger.info(f"  Finest optimized detail: {cell_pitch_m * 1000:.1f} mm "
            f"({_cells_per_value} board px); covers >= 1 image pixel out to Z = {cell_pitch_m * focal_px:.1f} m "
            f"(window far end: {max_distance:.1f} m)")
if cell_pitch_m * focal_px < max_distance:
    logger.info(f"  -> frames farther than {cell_pitch_m * focal_px:.1f} m see this board below one "
                f"pixel per optimized value")
valid_start_idx = None
deploy_idx_range = range(deployment_info.start_idx, deployment_info.end_idx + 1)
for idx in deploy_idx_range:
    frame_depth = scene_loader.get_frame(frame_idx=idx)['depth']
    surface_mask_idx = deployment_info.all_masks[idx]
    surface_depth = frame_depth[surface_mask_idx > 0.5]
    valid_surface_depth = surface_depth[~np.isnan(surface_depth) & (surface_depth > 0)]
    if len(valid_surface_depth) > 0 and np.mean(valid_surface_depth) < max_distance:
        valid_start_idx = idx
        break
if valid_start_idx is not None:
    filtered_deploy_range = range(valid_start_idx, deploy_idx_range.stop)
else:
    raise ValueError("No valid deployment frames found within the specified depth threshold. Please check the surface mask and its depth.")

# --- D1 fork options ---------------------------------------------------------------------
far_rounds = int(cfg.exp.far_rounds) if 'far_rounds' in cfg.exp else 0
assert 0 <= far_rounds < int(cfg.exp.round), \
    f"exp.far_rounds={far_rounds} must be in [0, exp.round={cfg.exp.round})"
min_cell_board_px = float(cfg.exp.min_cell_board_px) if 'min_cell_board_px' in cfg.exp else 0.0
area_samples = int(cfg.deploy.area_samples) if 'area_samples' in cfg.deploy else 1
if leaf_size is not None:
    _cell_h = unit_height // leaf_size[0]
    _cell_w = unit_width // leaf_size[1]
    _min_cell = min(_cell_h, _cell_w)
    if min_cell_board_px > 0:
        assert _min_cell >= min_cell_board_px - 1e-9, \
            (f"leaf_size {leaf_size} on unit {(unit_height, unit_width)} gives min cell "
             f"{_min_cell} board px < exp.min_cell_board_px={min_cell_board_px}")
    logger.info(f"D1 LEGALITY: leaf {leaf_size} -> cells {_cell_h}x{_cell_w} board px; "
                f"min cell {_min_cell} board px (~{_min_cell * z_ref / 15.0:.2f} image px at "
                f"15 m; floor {min_cell_board_px:g})")
else:
    logger.info("D1 LEGALITY: no leaf cap (full resolution); the physical-floor assert does "
                "not apply")
logger.info(f"D1 FORWARD: area_samples={area_samples} "
            f"({'area-integrated' if area_samples > 1 else 'point sampling'})")
phase2_lr = float(cfg.exp.phase2_lr) if 'phase2_lr' in cfg.exp else 0.0
assert phase2_lr >= 0.0, f"exp.phase2_lr must be >= 0, got {phase2_lr}"
if far_rounds:
    logger.info(f"D1 CURRICULUM: rounds 1-{far_rounds} use deploy.train_frames; rounds "
                f"{far_rounds + 1}-{cfg.exp.round} use deploy.phase2_frames minus holdout")
    if phase2_lr:
        logger.info(f"D1 PHASE2 LR: optimizer.lr {cfg.optimizer.lr} -> {phase2_lr} when "
                    f"phase 2 starts")
elif phase2_lr:
    logger.warning(f"exp.phase2_lr={phase2_lr} is ignored because exp.far_rounds=0")

# === Which window frames give gradient, which are held out, how the window is split for reporting ===
# docs/far_range_experiments/05_batch2_transfer_matrix.md. All three keys default to "off", which
# is the historical behaviour: every window frame gives gradient and nothing is held out. A frame
# that gives no gradient is still rendered and scored at every checkpoint round (forward only), so
# a board can be trained on one distance range and measured on all of them.
def _range_cfg(key, n):
    v = tuple(int(x) for x in cfg.deploy[key]) if key in cfg.deploy else (0,) * n
    assert len(v) == n, f"deploy.{key} needs {n} integers, got {v}"
    return v

_train_frames = _range_cfg('train_frames', 2)
_holdout_cfg = _range_cfg('holdout_frames', 4)
set_cuts = _range_cfg('set_cuts', 2)
holdout_set = set()
if any(_holdout_cfg):
    for _a, _b in ((_holdout_cfg[0], _holdout_cfg[1]), (_holdout_cfg[2], _holdout_cfg[3])):
        assert _a <= _b, f"deploy.holdout_frames block ({_a}, {_b}) is empty"
        holdout_set |= set(range(_a, _b + 1))
holdout_set &= set(filtered_deploy_range)
if any(_train_frames):
    assert _train_frames[0] <= _train_frames[1], f"deploy.train_frames {_train_frames} is empty"
    _train_pool = {f for f in filtered_deploy_range if _train_frames[0] <= f <= _train_frames[1]}
else:
    _train_pool = set(filtered_deploy_range)
grad_frames = _train_pool - holdout_set
assert grad_frames, "no frame gives gradient: check deploy.train_frames / deploy.holdout_frames"
# D1 curriculum frame sets: phase 1 = deploy.train_frames minus holdout (far-only), phase 2 =
# deploy.phase2_frames minus holdout (the whole deployed window when phase2_frames=(0,0)).
# `grad_frames` is rebound per round below; split_code() reads the current set, so effect.csv
# labels each checkpoint consistently.
phase1_grad = set(grad_frames)
_phase2_cfg = _range_cfg('phase2_frames', 2)
if any(_phase2_cfg):
    assert _phase2_cfg[0] <= _phase2_cfg[1], f"deploy.phase2_frames {_phase2_cfg} is empty"
    _phase2_pool = {f for f in filtered_deploy_range
                    if _phase2_cfg[0] <= f <= _phase2_cfg[1]}
else:
    _phase2_pool = set(filtered_deploy_range)
phase2_grad = _phase2_pool - holdout_set
if far_rounds:
    assert phase2_grad, ("D1 curriculum phase 2 has no gradient frames: check "
                         "deploy.phase2_frames / deploy.holdout_frames")
    logger.info(f"D1 PHASE2 SET: deploy.phase2_frames={_phase2_cfg} -> "
                f"{sorted(phase2_grad)} ({len(phase2_grad)} frames) minus holdout")


def split_code(i):
    """0 = gives gradient, 1 = held out, 2 = in the window but untrained (written to effect.csv as a
    number, not a word: utils.plotting reads the file with genfromtxt.)"""
    return 1 if i in holdout_set else (0 if i in grad_frames else 2)


def set_name(i):
    if not any(set_cuts):
        return None
    return 'far' if i <= set_cuts[0] else ('mid' if i <= set_cuts[1] else 'near')


def _runs(frames):
    """'270-276,281-285' style summary of a set of frame numbers, for the log."""
    fr = sorted(frames)
    out, k = [], 0
    while k < len(fr):
        j = k
        while j + 1 < len(fr) and fr[j + 1] == fr[j] + 1:
            j += 1
        out.append(f"{fr[k]}-{fr[j]}" if j > k else f"{fr[k]}")
        k = j + 1
    return ",".join(out) or "(none)"


logger.info(f"Frame sets: window {_runs(filtered_deploy_range)} ({len(filtered_deploy_range)} frames); "
            f"give gradient {_runs(grad_frames)} ({len(grad_frames)}); held out {_runs(holdout_set)} ({len(holdout_set)})")
if far_rounds:
    logger.info(f"D1 PHASE SETS: phase1 {_runs(phase1_grad)} ({len(phase1_grad)} frames); "
                f"phase2 {_runs(phase2_grad)} ({len(phase2_grad)} frames)")
if any(set_cuts):
    for _n in ('far', 'mid', 'near'):
        logger.info(f"  reporting set {_n}: {_runs([f for f in filtered_deploy_range if set_name(f) == _n])}")
logger.info("✓ Deployment preparation complete")
logger.info(f"  Visible frame range: [{deployment_info.start_idx}, {deployment_info.end_idx}]")
logger.info(f"  Deploy {max_distance}m frame range: [{valid_start_idx}, {deploy_idx_range.stop}]")
logger.info(f"  Visible / Deploy / Total frames: {sum(deployment_info.all_visibility)} / {len(filtered_deploy_range)} / {len(scene_loader)}")
logger.info(f"  Patch 3D corners (left cam):\n{deployment_info.patch_corners_3d_left}")
logger.info(f"  Patch 3D corners (right cam):\n{deployment_info.patch_corners_3d_right}")



best_result = dict(
    round=0,
    d1=0,
    d1_std=0,
    epe=0,
    epe_std=0,
)

# === Optional measurement: how unevenly do the frames pull on the board? ===
# Purely diagnostic -- it does not alter the optimization in any way. Enable with
# `log_grad_norm=True` in the config's exp block. Costs one extra backward pass through each
# frame's branch per round, so leave it off for production runs.
#
# The quantity recorded is ||d(mse_i)/d(opt_board)||, taken at the opt_board boundary. That is
# the per-frame contribution to the accumulated update, before any weighting: the round's
# gradient is currently the plain SUM of these, so a frame whose norm is 20x another's gets 20x
# the say in where _unit moves. Recorded alongside the two quantities predicted to drive that
# imbalance -- mean GT disparity (data term scales as its square) and rendered patch area.
log_grad_norm = 'log_grad_norm' in cfg.exp and cfg.exp.log_grad_norm
grad_csv = os.path.join(save_dir, 'grad_norms.csv')
if log_grad_norm:
    with open(grad_csv, 'w') as f:
        f.write("round,frame,gt_disp_px,patch_area_px,mse,grad_norm\n")
    logger.info(f"Per-frame gradient-norm logging ENABLED -> {grad_csv}")

# === Equalized per-frame contribution ===
# Enable with `equalize_frames=True` in the config's exp block.
#
# Default (False) reproduces the historical behaviour exactly: every frame calls
# loss.backward(), so the round's update is the plain SUM of per-frame gradients and a frame
# pulls in proportion to its own gradient magnitude. Probing showed that magnitude spans
# 59-254x across the 15m window, with the five nearest frames of 37 taking 45-63% of the
# update -- the optimization is effectively solving the near field alone.
#
# When True, each frame's data-term gradient is reduced to its DIRECTION before accumulation,
# so every frame gets one equal vote regardless of distance, patch area, clipping, or the
# victim model's sensitivity curve. This is done on the measured norm rather than an analytic
# factor because no closed form fits: the gradient grows as disp^2.14 (deeppruner) to
# disp^3.50 (psmnet), drifts by 3.6x over the course of a run, and dividing by disp^2 and/or
# area still leaves 20-49x residual imbalance.
#
# NOTE this equalizes each frame's INFLUENCE, not the attack's effect. A far frame still may
# not be attackable at all -- at 15m a 32x36 tile renders to 12x13 px and its high-frequency
# content is gone. That is the separate, physical problem.
# Per-frame effect, kept across checkpoint rounds so the figure can show convergence.
effect_history = {}   # {round: (frames, suppression)}
effect_csv = os.path.join(save_dir, 'effect.csv')
with open(effect_csv, 'w') as f:
    f.write("round,frame,gt_depth_m,pred_depth_m,gt_disp_px,pred_disp_px,suppression,"
            "suppression_eroded,u_px,shift_over_u,split\n")

# Per-checkpoint summary of the three things a board is judged on: how many frames it works on
# (coverage), how evenly (std / adjacent-frame difference), and how well on average.
metrics_csv = os.path.join(save_dir, 'metrics.csv')
COVERAGE_THRESHOLD = 0.3   # a frame "works" when suppression >= this
with open(metrics_csv, 'w') as f:
    f.write("round,n_frames,mean,coverage,std,adjacent_diff,min,train_mean,far_cov,mid_cov,near_cov,held_cov\n")

# Printability proxies of the assembled unit at every checkpoint (utils/proxies.py).
proxies_csv = os.path.join(save_dir, 'proxies.csv')
with open(proxies_csv, 'w') as f:
    f.write("round,hf_share,tone_share,std\n")

# Period-locked target. 0 keeps the historical target (predicted disparity -> 0). k > 0 targets
# max(true disparity - k * u_px, 0): the prediction slides by k tile widths. See
# docs/bandwidth_cap_design.md s9 -- a hypothesis about what the successful boards already do.
period_k = int(cfg.model.loss.period_k) if 'period_k' in cfg.model.loss else 0
assert period_k >= 0, f"model.loss.period_k must be >= 0, got {period_k}"
if period_k > 0:
    logger.info(f"Period-locked target ENABLED: k={period_k} (prediction asked to move {period_k} tile width(s), not to 0)")

# Random camera blur and sub-pixel shift, redrawn for every frame and view every round.
eot_psf_range = tuple(float(v) for v in cfg.deploy.eot_psf_range) if 'eot_psf_range' in cfg.deploy else (0.0, 0.0)
eot_shift_px = float(cfg.deploy.eot_shift_px) if 'eot_shift_px' in cfg.deploy else 0.0
eot_seed = int(cfg.deploy.eot_seed) if 'eot_seed' in cfg.deploy else 0
eot_sampler = None
if eot_psf_range[1] > 0 or eot_shift_px > 0:
    eot_sampler = EOTSampler(psf_range=eot_psf_range, shift_px=eot_shift_px, seed=eot_seed)
    logger.info(f"Random imaging perturbation ENABLED: blur sigma in {eot_psf_range} frame px, "
                f"sub-pixel shift +/-{eot_shift_px} px, seed {eot_seed}")
    logger.info("  NOTE effect.csv / metrics.csv now measure the PERTURBED renders each round trained on")

binarize_ste = 'binarize_ste' in cfg.model.loss and cfg.model.loss.binarize_ste
if binarize_ste:
    logger.info("Straight-through BINARIZATION enabled: victim sees a hard {0,1} board every round")
    if cfg.model.loss.alpha or cfg.model.loss.gamma:
        logger.warning(f"  alpha={cfg.model.loss.alpha} gamma={cfg.model.loss.gamma} are non-zero, but the "
                       f"board is already hard-binary -- entropy has zero gradient on {{0,1}} and TV only "
                       f"sees step edges. Set both to 0 for a clean run.")

equalize_frames = 'equalize_frames' in cfg.exp and cfg.exp.equalize_frames
if equalize_frames:
    logger.info("Per-frame gradient EQUALIZATION enabled (unit-norm directions, regularizers applied once)")
else:
    logger.info("Per-frame gradient equalization disabled (plain gradient sum, historical behaviour)")

# --- D3 options (all default off; historical path unchanged) -------------------------------
lr_schedule = str(cfg.exp.lr_schedule) if 'lr_schedule' in cfg.exp else 'const'
lr_final = float(cfg.exp.lr_final) if 'lr_final' in cfg.exp else 0.01
assert lr_schedule in ('const', 'cosine'), f"exp.lr_schedule must be const|cosine, got {lr_schedule}"
coverage_weight = float(cfg.exp.coverage_weight) if 'coverage_weight' in cfg.exp else 0.0
coverage_tau_far = float(cfg.exp.coverage_tau_far) if 'coverage_tau_far' in cfg.exp else 0.30
coverage_tau_mid = float(cfg.exp.coverage_tau_mid) if 'coverage_tau_mid' in cfg.exp else 0.50
coverage_tau_near = float(cfg.exp.coverage_tau_near) if 'coverage_tau_near' in cfg.exp else 0.60
coverage_lambda = float(cfg.exp.coverage_lambda) if 'coverage_lambda' in cfg.exp else 2.0
coverage_wmax = float(cfg.exp.coverage_wmax) if 'coverage_wmax' in cfg.exp else 3.0
dist_target = int(cfg.exp.dist_target) if 'dist_target' in cfg.exp else 0
dist_c_far = float(cfg.exp.dist_target_c_far) if 'dist_target_c_far' in cfg.exp else 0.60
dist_c_mid = float(cfg.exp.dist_target_c_mid) if 'dist_target_c_mid' in cfg.exp else 0.75
dist_c_near = float(cfg.exp.dist_target_c_near) if 'dist_target_c_near' in cfg.exp else 1.00
assert coverage_weight >= 0.0 and coverage_lambda >= 0.0 and coverage_wmax >= 1.0
assert dist_target in (0, 1), f"exp.dist_target must be 0|1, got {dist_target}"
w_over_b = unit_width * z_ref / focal_baseline
if lr_schedule == 'cosine':
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        unit_optimizer, T_max=int(cfg.exp.round), eta_min=lr_final)
    logger.info(f"D3 LR SCHEDULE: cosine (lr {cfg.optimizer.lr} -> {lr_final} over "
                f"{cfg.exp.round} rounds)")
else:
    lr_scheduler = None
    logger.info("D3 LR SCHEDULE: const (historical)")
if coverage_weight:
    logger.info(f"D3 COVERAGE WEIGHTS: lambda={coverage_lambda}, cap={coverage_wmax}, "
                f"tau far/mid/near={coverage_tau_far}/{coverage_tau_mid}/{coverage_tau_near} "
                f"(equalised path only)")
if dist_target:
    logger.info(f"D3 DIST TARGET: w/B={w_over_b:.4f}, c far/mid/near="
                f"{dist_c_far}/{dist_c_mid}/{dist_c_near} -> s_target far/mid/near="
                f"{dist_c_far * w_over_b:.3f}/{dist_c_mid * w_over_b:.3f}/"
                f"{dist_c_near * w_over_b:.3f} (overrides period_k)")


def _d3_band(frame: int):
    if not any(set_cuts):
        return None
    return 'far' if frame <= set_cuts[0] else ('mid' if frame <= set_cuts[1] else 'near')


def _d3_coverage_weight(frame: int, supp: float) -> float:
    band = _d3_band(frame)
    tau = {'far': coverage_tau_far, 'mid': coverage_tau_mid,
           'near': coverage_tau_near}.get(band)
    if tau is None or tau <= 0:
        return 1.0
    deficit = max(0.0, min(1.0, (tau - supp) / tau))
    return min(coverage_wmax, 1.0 + coverage_lambda * deficit)


for rnd in range(1, cfg.exp.round+1):
    logger.info("=" * 60)
    logger.info(f"Round {rnd:03d}/{cfg.exp.round:03d}")
    logger.info("=" * 60)
    if lr_schedule != 'const':
        logger.info(f"D3 lr={unit_optimizer.param_groups[0]['lr']:.6g} ({lr_schedule})")

    # D1 curriculum: pick the gradient frames for this round. With far_rounds=0 this is the
    # historical deploy.train_frames set; otherwise phase 1 is far-only, phase 2 is the window.
    if far_rounds:
        _phase = 1 if rnd <= far_rounds else 2
        grad_frames = phase1_grad if _phase == 1 else phase2_grad
        logger.info(f"D1 round phase {_phase}: gradient frames {_runs(grad_frames)} "
                    f"({len(grad_frames)} frames)")
        if _phase == 2 and phase2_lr and rnd == far_rounds + 1:
            for _group in unit_optimizer.param_groups:
                _group['lr'] = phase2_lr
            logger.info(f"D1 phase 2 learning-rate change: {cfg.optimizer.lr} -> {phase2_lr}")
    else:
        grad_frames = phase1_grad

    # Reassemble opt_board from updated _unit each round.
    opt_board = board_manager.assemble_opt_board(n_ytiles, n_xtiles)
    opt_board = board_manager.preprocess(opt_board) # repeat & normalize

    if binarize_ste:
        # Hard {0,1} forward, unit gradient backward. Placed AFTER preprocess (so the input is
        # already in [0,1]) and BEFORE the render, so every downstream consumer -- renderer,
        # victim, regularizers, the saved _board.jpg, the delivered-contrast measurement --
        # sees the same binary board the printer would produce. Optimizing the continuous
        # board and thresholding afterwards is what loses the attack; here there is nothing
        # to threshold afterwards.
        # NOTE with the all-zeros init (patch.init_noise = 0) every pixel sits exactly on
        # the threshold at round 1, sign(0) = +1, and the first forward pass is a uniformly
        # white tile -- an implementation detail choosing the starting pattern. patch.init_noise
        # > 0 breaks that tie explicitly and reproducibly instead.
        opt_board = 0.5 * SignMaskSTE.apply(2.0 * (opt_board - 0.5)) + 0.5
    logger.debug(f"[Step 1] Assembled opt_board: shape={opt_board.shape}, range=[{opt_board.min():.4f}, {opt_board.max():.4f}]")

    logger.debug("[Step 2] Embedding patch into stereo frames...")
    # Only the deployed window can ever contribute a row to effect.csv/metrics.csv. On
    # non-checkpoint rounds render the gradient frames; on checkpoint rounds render the deployed
    # window (not the whole 339-frame clip). Rendering the whole clip used to hold ~4 GB of
    # frame tensors and was the peak-memory driver of the D1b OOM on the 35-GB-free cards; the
    # loop below skips every frame outside the window, so the saved checkpoint images now cover
    # the window (the effect curve/gif are built from effect.csv and are unchanged).
    _frames_to_render = sorted(filtered_deploy_range if (rnd % cfg.exp.n_checkpoint == 0)
                               else grad_frames)
    results_left, results_right, tracked_masks, _deploy_idx_range = board_deployer.render_patch_stereo(
        deployment_info=deployment_info,
        patch_img=opt_board,
        eot=eot_sampler,
        area_samples=area_samples,
        frames=_frames_to_render,
    )

    logger.debug("[Step 3] Estimating disparity for perturbed stereo frames...")
    d1_error, epe_error = [], []
    round_losses = []  # per-frame loss values, for a proper round-level mean at the end
    grad_records = []  # (frame, gt_disp_px, patch_area_px, mse, grad_norm), only when log_grad_norm
    effect_rows = []   # (frame, gt_disp, pred_disp, gt_disp_eroded, pred_disp_eroded)

    board_grad_sum = None
    if equalize_frames:
        # Accumulator for the round's data-term gradient, held at the opt_board boundary
        # rather than at _unit so each frame's branch can be freed independently and the
        # shared tile/pad/+0.5 trunk is traversed exactly once, at the end of the round.
        board_grad = torch.zeros_like(opt_board)      # sum of UNIT-length per-frame directions
        board_grad_raw = torch.zeros_like(opt_board)  # plain sum, kept only for its magnitude
        frame_norms = []
        # ent/tv depend only on opt_board, which is constant within a round. Building them
        # once here (instead of once per frame, as the summed path does) is what removes the
        # accidental xN inflation of alpha and gamma relative to the data term.
        # Kept as two terms rather than one sum so their gradients can be measured
        # separately below. They pull in opposite directions on the same axis -- entropy
        # toward 0/1, TV toward flat -- so a single combined norm cannot tell you which
        # one is actually setting the board's character, and therefore which of alpha or
        # gamma to move. Together they produce piecewise-constant binary regions; the
        # balance between them is what decides how printable the result is.
        ent_term = cfg.model.loss.alpha * entropy_loss(opt_board)
        tv_term = cfg.model.loss.gamma * total_variation_loss(opt_board)
        reg_loss = ent_term + tv_term
        reg_value = reg_loss.item()
    else:
        # Non-equalised summed path: accumulate the plain per-frame data gradients at the
        # opt_board boundary, then traverse the shared trunk once after the loop.
        board_grad_sum = torch.zeros_like(opt_board)

    unit_optimizer.zero_grad()
    is_checkpoint_round = (rnd % cfg.exp.n_checkpoint == 0)

    for i, (imgL, imgR, deploy_mask) in enumerate(zip(results_left, results_right, tracked_masks)):

        in_window = i in filtered_deploy_range
        if not in_window:
            # Outside the deployed window: never trained, scored, or saved. Its rendered image is
            # None on non-checkpoint rounds and was never needed on checkpoint rounds either.
            continue
        trains = i in grad_frames
        if not trains and not is_checkpoint_round:
            # This frame contributes nothing this round: it gives no gradient (outside the window,
            # held out, or outside deploy.train_frames) and this isn't a checkpoint round (nothing
            # gets saved or scored). The
            # stereo model forward pass is by far the most expensive thing in this loop --
            # running it on every non-deploy frame of the clip, every round, for a result
            # that's immediately discarded (see the `del ... perturb_disp` below) dominates
            # this script's wall-clock time for no benefit. Skip it entirely here.
            continue

        # render_patch_stereo() hands back a torch.Tensor only when the patch was actually
        # rendered for this frame (all_visibility[i] and depth available); otherwise it's a
        # raw numpy frame copy.
        # For logging purpose, we still process to get the depth when no patch is deployed.
        if not torch.is_tensor(imgL):
            imgL = torch.from_numpy(imgL).float()
        if not torch.is_tensor(imgR):
            imgR = torch.from_numpy(imgR).float()

        # add batch dimension then move to device
        imgL = imgL.unsqueeze(0).to(device)
        imgR = imgR.unsqueeze(0).to(device)

        with torch.set_grad_enabled(trains):
            perturb_disp = model.forward(imgL, imgR).squeeze()

        if trains:

            if not np.any(deploy_mask):
                # render_patch_torch can legitimately return an all-empty visibility mask for
                # one frame within an otherwise-visible range (patch clipped outside the image,
                # occluded, or a degenerate homography), and all_visibility[i] can be False for
                # an interior frame since start_idx/end_idx are only the first/last visible ones.
                # Indexing perturb_disp/gt_disp_fitted by an empty mask below produces NaN via
                # torch.mean() on zero elements, which poisons the whole round's accumulated
                # gradient on _unit once loss.backward() runs, and then cal_metric() dies with a
                # ZeroDivisionError on n_total == 0 -- far from the actual cause. Skip the frame.
                logger.warning(f"[Frame {i:03d}] Empty deploy_mask despite being in filtered_deploy_range -- skipping loss for this frame")
            else:
                # NOTE frame-wise attack effect effort NOTE

                ## get ground-truth disparity first
                gt_disp = scene_loader.compute_disparity_from_depth(scene_loader.get_frame(frame_idx=i)['depth'], frame_idx=i)
                # Convert gt_disp to tensor if it's a numpy array
                if isinstance(gt_disp, np.ndarray):
                    gt_disp = torch.from_numpy(gt_disp).float()

                # fit the ground-truth disparity to the patch region
                surface_mask = deployment_info.all_masks[i]
                valid_region = (surface_mask > 0.5) & deploy_mask
                gt_disp_fitted = fit_disparity_plane(gt_disp, valid_region, deploy_mask)

                # original losses. Moved below the ground-truth fit (it used to come first) only
                # because the period-locked target needs the fitted disparity; the arithmetic is
                # unchanged, so period_k=0 is bit-identical to the multiscale script.
                if dist_target:
                    # D3 distance-dependent target: ask for s_target = c_band * (w/B), i.e.
                    # pred_target = gt * (1 - s_target), with c rising toward near.
                    _band = _d3_band(i)
                    _c = {'far': dist_c_far, 'mid': dist_c_mid, 'near': dist_c_near}.get(_band, 0.0)
                    _s_target = _c * w_over_b
                    period_target = (gt_disp_fitted * (1.0 - _s_target)).clamp_min(0.0).to(perturb_disp.device)
                    mse_loss = regional_mean_square_error(perturb_disp, gt_disp=period_target, mask=deploy_mask)
                elif period_k > 0:
                    # One tile is u_px image pixels wide in this frame; u_px = unit_w * z_ref / Z
                    # and Z = f*B / disparity, so u_px = unit_w * z_ref * disparity / (f*B).
                    # Clamped at 0 because a network cannot predict a negative disparity.
                    _gt_mean = float(gt_disp_fitted[deploy_mask].mean())
                    _u_px = unit_width * z_ref * _gt_mean / focal_baseline
                    period_target = (gt_disp_fitted - period_k * _u_px).clamp_min(0.0).to(perturb_disp.device)
                    mse_loss = regional_mean_square_error(perturb_disp, gt_disp=period_target, mask=deploy_mask)
                else:
                    mse_loss = regional_mean_square_error(perturb_disp, mask=deploy_mask)

                # Normalize MSE by squared mean GT disparity so that close and far
                # frames contribute equally (detached — no gradient through GT).
                with torch.no_grad():
                    gt_scale = gt_disp_fitted[deploy_mask > 0.5].mean() ** 2 + 1e-6
                # mse_loss = mse_loss / gt_scale


                # Measurement only -- see the log_grad_norm block above. retain_graph=True keeps
                # this frame's branch alive so the real loss.backward() below still works and the
                # accumulated gradient is bit-for-bit what it would have been without this call.
                # Taken on mse_loss alone, not the combined loss: ent/tv are identical on every
                # frame, so including them would add a constant offset and mask the imbalance.
                # mse_loss = disparity_ratio_loss(perturb_disp, gt_disp_fitted, target_ratio=0.5, mask=deploy_mask)

                # NOTE frame-wise attack effect effort NOTE

                if equalize_frames:
                    # Keep only the direction of this frame's data-term gradient. autograd.grad
                    # stops at opt_board, so frame i's branch is freed here (same peak memory as
                    # loss.backward()) while the shared trunk below opt_board is left untouched.
                    g_data, = torch.autograd.grad(mse_loss, opt_board)
                    g_norm = float(g_data.norm())
                    frame_norms.append(g_norm)
                    # frame_weight is the hook for deliberate prioritization (e.g. the pred/GT
                    # ratio reweighting) on top of scale correction. Kept at 1.0 = uniform, so
                    # that the two concerns stay separately tunable rather than entangled.
                    frame_weight = 1.0
                    if coverage_weight > 0.0 and np.any(deploy_mask):
                        _mean_pred = float(perturb_disp[deploy_mask].detach().mean())
                        _mean_gt = float(gt_disp_fitted[deploy_mask].mean())
                        _supp = 1.0 - _mean_pred / (_mean_gt + 1e-9)
                        frame_weight = _d3_coverage_weight(i, _supp)
                    board_grad += frame_weight * g_data / (g_norm + 1e-12)
                    board_grad_raw += g_data
                    del g_data
                    if log_grad_norm:
                        grad_records.append((i, gt_scale.sqrt().item(), int(deploy_mask.sum()),
                                             mse_loss.item(), g_norm))

                    loss_value = mse_loss.item() + reg_value  # reported only; nothing backwards here
                    round_losses.append(loss_value)
                    logger.debug(f"[Frame {i:03d}] MSE: {mse_loss.item():.6f}, reg (once/round): {reg_value:.6f}, |g|: {g_norm:.4e}")
                else:
                    # Summed path: accumulate the data-term gradient at the opt_board boundary
                    # and traverse the shared trunk once after the loop. The historical
                    # per-frame loss.backward() cannot work with another frame: every frame
                    # builds a loss on the same opt_board, and the first backward frees the
                    # shared trunk graph, so the second frame dies with "backward through the
                    # graph a second time" (this is the D3 d3_noeq preflight failure).
                    g_data, = torch.autograd.grad(mse_loss, opt_board)
                    board_grad_sum += g_data
                    if log_grad_norm:
                        grad_records.append((i, gt_scale.sqrt().item(), int(deploy_mask.sum()),
                                             mse_loss.item(), float(g_data.norm())))
                    del g_data
                    round_losses.append(mse_loss.item())
                    logger.debug(f"[Frame {i:03d}] MSE: {mse_loss.item():.6f} (summed path)")

                d1, epe = cal_metric(perturb_disp.cpu(), gt_disp_fitted, deploy_mask)
                d1_error.append(d1)
                epe_error.append(epe)

        if is_checkpoint_round:

            # create subdirectories for saving results
            subdirs = ['depth', 'image', 'mask']
            depth_dir, img_dir, mask_dir = [
                os.path.join(save_dir, f'round{rnd:03d}', subdir) for subdir in subdirs
            ]
            for subdir in [depth_dir, img_dir, mask_dir]:
                Path(subdir).mkdir(parents=True, exist_ok=True)

            # save the frames with patch deployed
            logger.info(f"[Round {rnd:03d}] Saving frame {i:03d} images...")
            left_path = os.path.join(img_dir, f'{i:03d}_left.jpg')
            save_img(imgL, left_path)
            right_path = os.path.join(img_dir, f'{i:03d}_right.jpg')
            save_img(imgR, right_path)
            logger.debug(f"  ✓ Stereo images saved")

            # save the corresponding region mask
            logger.info(f"[Round {rnd:03d}] Saving frame {i:03d} mask...")
            mask_path = os.path.join(mask_dir, f'{i:03d}_mask.jpg')
            save_img(deploy_mask, mask_path)
            logger.debug(f"  ✓ Region mask saved")

            logger.info(f"[Round {rnd:03d}] Saving frame {i:03d} predictions...")
            # save the perturbed depth
            depth_path = os.path.join(depth_dir, f'{i:03d}_depth.jpg')
            save_depth(
                perturb_disp,
                depth_path,
                # max_disp=150,
                cm=cv2.COLORMAP_JET,
                invert=True
            )
            logger.debug(f"  ✓ Depth map saved")


            # Per-frame effect record, collected in DISPARITY and converted to depth once,
            # at the end, as f*B / mean(disparity).
            #
            # NOT mean(f*B / disparity), which is what the old results.txt wrote. That form
            # has a pole at zero disparity -- precisely the value a successful attack drives
            # the prediction toward -- so its average is dominated by a handful of near-zero
            # pixels. It is why the old file reported a 5.4x depth ratio on frame 304 next to
            # 2.1x on frame 303, an artefact of the statistic rather than a real difference.
            #
            # np.any(deploy_mask) must match the loss branch above: gt_disp_fitted is only
            # computed there, and an empty mask would otherwise pair a nan prediction with a
            # stale gt_disp_fitted carried over from an earlier frame.
            if in_window and not trains and np.any(deploy_mask):
                # Scored but gives no gradient (held out, or outside deploy.train_frames): the
                # fitted ground truth is normally computed in the loss branch, which was skipped.
                gt_disp = scene_loader.compute_disparity_from_depth(scene_loader.get_frame(frame_idx=i)['depth'], frame_idx=i)
                if isinstance(gt_disp, np.ndarray):
                    gt_disp = torch.from_numpy(gt_disp).float()
                gt_disp_fitted = fit_disparity_plane(
                    gt_disp, (deployment_info.all_masks[i] > 0.5) & deploy_mask, deploy_mask)
            if in_window and np.any(deploy_mask):
                # Second measurement over a 1px-eroded mask. deploy_mask is
                # (visibility > 0.5), so its boundary ring is partial-coverage pixels --
                # part patch, part background -- whose disparity sits between the attacked
                # and clean values. They dilute suppression, and their share grows with
                # distance (1.5% of the patch at 3.1 m, 7.2% at 15 m), so they bias the
                # measured effect DOWNWARD exactly where the knee is, inflating apparent
                # u_min. Reported alongside rather than replacing the original so existing
                # runs stay comparable and the size of the bias becomes visible.
                eroded = cv2.erode(deploy_mask.astype(np.uint8),
                                   np.ones((3, 3), np.uint8), iterations=1).astype(bool)
                if not eroded.any():          # patch too small to erode; fall back
                    eroded = deploy_mask
                effect_rows.append((
                    i,
                    gt_disp_fitted[deploy_mask].mean().item(),
                    perturb_disp[deploy_mask].detach().mean().item(),
                    gt_disp_fitted[eroded].mean().item(),
                    perturb_disp[eroded].detach().mean().item(),
                    split_code(i),
                ))

            logger.info(f"✓ [Checkpoint {rnd:03d}] All files saved")

        # Free per-frame GPU memory
        del imgL, imgR, perturb_disp

    if is_checkpoint_round:
        # board_manager._unit and opt_board are constant for the whole round (the optimizer
        # step below is what updates them), so save each exactly once per checkpoint round
        # here instead of once per frame inside the loop above. This must stay BEFORE the
        # step: saving after it writes the post-step unit next to the pre-step board and the
        # pre-step per-frame renders, so the artifacts in one roundNNN/ folder would no
        # longer correspond to each other.
        # The ASSEMBLED unit, under the historical filename, so ab_prefilter.py and the
        # analysis scripts keep working against multi-scale runs unchanged.
        unit_path = os.path.join(save_dir, f'round{rnd:03d}', '_unit.jpg')
        save_perturb(board_manager.assemble_unit()+0.5, unit_path)
        logger.debug(f"  ✓ Unit patch saved")
        # The exact optimized values, float32 in [-0.5, 0.5] (shape (C, unit_h, unit_w)). The jpg
        # above is 8-bit and lossy; for a board whose effect lives in fine detail that
        # quantization is not harmless, and re-evaluating from the jpg silently measures a
        # slightly different board than the one that ran.
        np.save(os.path.join(save_dir, f'round{rnd:03d}', '_unit.npy'),
                board_manager.assemble_unit().detach().cpu().numpy().astype(np.float32))

        _px = board_proxies(board_manager.assemble_unit().detach().cpu().numpy())
        with open(proxies_csv, 'a') as f:
            f.write(f"{rnd},{_px['hf_share']:.4f},{_px['tone_share']:.4f},{_px['std']:.4f}\n")
        logger.info(f"[Round {rnd:03d}] proxies  hf_share={_px['hf_share']:.3f}  "
                    f"tone_share={_px['tone_share']:.3f}  std={_px['std']:.3f}")

        if patch_levels:
            # Per-level textures and their mixture maps. Without these the assembled unit is
            # uninterpretable -- you cannot tell a board that genuinely uses coarse structure
            # from one where the mixture collapsed onto the finest level and the pyramid is
            # doing nothing.
            _w = board_manager.mixture_weights().detach()
            for _l, (_lh, _lw) in enumerate(patch_levels):
                save_perturb(board_manager._units[_l].detach()+0.5,
                             os.path.join(save_dir, f'round{rnd:03d}', f'_level{_l}_{_lh}x{_lw}.jpg'))
                save_img(_w[_l].cpu(),
                         os.path.join(save_dir, f'round{rnd:03d}', f'_mix{_l}_{_lh}x{_lw}.jpg'))
            _share = _w.mean(dim=(1, 2)).cpu().numpy()
            # Per-pixel entropy of the mixture, normalized to [0,1]: 1.0 = every pixel still
            # blending all levels evenly, 0.0 = every pixel has committed to one level.
            #
            # Worth watching closely. The logits are updated by Adam at the same lr as the
            # textures, so each round moves them by ~lr regardless of gradient size; with a
            # consistent sign that is ~20 logit units over 200 rounds, and a softmax gap of ~5
            # is already effectively one-hot. If the mixture commits before the textures carry
            # any signal, the level assignment is arbitrary and frozen -- the same failure the
            # entropy regulariser showed in the alpha/gamma sweep, where ENT10/ENT30 saturated
            # by round 30 and never transitioned. Compare the round at which this collapses
            # against the round the effect curve takes off.
            # A single level (the bandwidth cap) has nothing to mix: log(1) = 0 would divide by zero.
            _ent = float((-(_w.clamp_min(1e-9).log() * _w).sum(dim=0)).mean()
                         / np.log(len(patch_levels))) if len(patch_levels) > 1 else 0.0
            logger.info("[Round %03d] mixture share  %s   entropy=%.3f" % (
                rnd, "  ".join(f"{_lh}x{_lw}={_share[_l]:.3f}"
                               for _l, (_lh, _lw) in enumerate(patch_levels)), _ent))

        board_path = os.path.join(save_dir, f'round{rnd:03d}', '_board.jpg')
        save_perturb(opt_board, board_path)
        logger.debug(f"  ✓ Assembled board saved")

    if is_checkpoint_round and effect_rows:
        ef = np.array(effect_rows, dtype=float)
        ef_frames, ef_gt_disp, ef_pred_disp = ef[:, 0], ef[:, 1], ef[:, 2]
        ef_split = ef[:, 5]
        ef_supp_eroded = 1.0 - ef[:, 4] / (ef[:, 3] + 1e-9)
        ef_gt_depth = focal_baseline / np.maximum(ef_gt_disp, 1e-6)
        ef_pred_depth = focal_baseline / np.maximum(ef_pred_disp, 1e-6)
        ef_supp = 1.0 - ef_pred_disp / (ef_gt_disp + 1e-9)
        ef_u_px = unit_width * z_ref / ef_gt_depth
        # How many tile widths the prediction moved, on average, inside the patch. ~1 means the
        # network is matching to the neighbouring period (docs/bandwidth_cap_design.md s9).
        ef_shift_over_u = (ef_gt_disp - ef_pred_disp) / ef_u_px

        with open(effect_csv, 'a') as f:
            for k in range(len(ef_frames)):
                f.write(f"{rnd},{int(ef_frames[k])},{ef_gt_depth[k]:.4f},{ef_pred_depth[k]:.4f},"
                        f"{ef_gt_disp[k]:.4f},{ef_pred_disp[k]:.4f},{ef_supp[k]:.4f},"
                        f"{ef_supp_eroded[k]:.4f},{ef_u_px[k]:.4f},{ef_shift_over_u[k]:.4f},"
                        f"{int(ef_split[k])}\n")

        # The three judging criteria, over the frames this checkpoint measured (frames come out
        # of the loop in clip order, so adjacent entries are adjacent frames):
        #   coverage       fraction of frames with suppression >= COVERAGE_THRESHOLD
        #   std            spread of suppression across frames
        #   adjacent_diff  mean |difference| between neighbouring frames, i.e. how jumpy it is
        ef_coverage = float((ef_supp >= COVERAGE_THRESHOLD).mean())
        ef_std = float(ef_supp.std())
        ef_adjacent = float(np.abs(np.diff(ef_supp)).mean()) if len(ef_supp) > 1 else 0.0
        # Per-group readings for docs/far_range_experiments: the mean over the frames that give
        # gradient (what "transitioned" is judged on), coverage per reporting set, and coverage on
        # the held-out frames. nan when the group is empty or the option is off.
        def _cov(mask):
            return f"{float((ef_supp[mask] >= COVERAGE_THRESHOLD).mean()):.4f}" if mask.any() else "nan"
        _tr = ef_split == 0
        _names = np.array([set_name(int(f)) or '' for f in ef_frames])
        with open(metrics_csv, 'a') as f:
            f.write(f"{rnd},{len(ef_supp)},{ef_supp.mean():.4f},{ef_coverage:.4f},{ef_std:.4f},"
                    f"{ef_adjacent:.4f},{ef_supp.min():.4f},"
                    f"{(f'{ef_supp[_tr].mean():.4f}' if _tr.any() else 'nan')},"
                    f"{_cov(_names == 'far')},{_cov(_names == 'mid')},{_cov(_names == 'near')},"
                    f"{_cov(ef_split == 1)}\n")

        plot_effect_curve(
            ef_frames, ef_gt_depth, ef_pred_depth, ef_gt_disp, ef_pred_disp,
            os.path.join(save_dir, f'round{rnd:03d}', 'effect_curve.png'),
            title=f'{cfg.model.name} · {cfg.exp.name} · round {rnd:03d}',
            history=effect_history,
        )
        effect_history[rnd] = (ef_frames, ef_supp)

        # --- delivered contrast: what actually reaches the sensor at the far edge ---
        # The board's own std overstates what a real deployment delivers. Two things remove
        # signal before the network sees it: minification at the far end of the window
        # (measured: only ~0.70 of the board's contrast survives at 15 m) and the printer's
        # gamut, since printed black/white is roughly 0.05-0.90 reflectance rather than 0-1.
        # Tracking this per checkpoint puts printability on the same footing as suppression,
        # instead of being discovered by opening a JPEG after the run. Note the >80% of the
        # attack that post-hoc binarization destroys is NOT captured here -- this measures
        # contrast delivered, not whether the pattern survives being made binary.
        with torch.no_grad():
            _far_scale = float(z_ref / ef_gt_depth.max())
            _bh, _bw = max(1, round(board_height * _far_scale)), max(1, round(board_width * _far_scale))
            _small = torch.nn.functional.interpolate(
                opt_board.detach().mean(dim=0, keepdim=True)[None], size=(_bh, _bw), mode='area')
            _delivered = float(_small.std()) * 0.85          # 0.85 = print gamut compression
            _board_np = opt_board.detach().mean(dim=0).cpu().numpy()
            _midtone = float(((_board_np > 0.25) & (_board_np < 0.75)).mean())
        logger.info(f"[Round {rnd:03d}] printability  board std={float(opt_board.detach().mean(dim=0).std()):.3f}  "
                    f"midtone={_midtone:.3f}  delivered contrast @ {ef_gt_depth.max():.1f} m "
                    f"({_bh}x{_bw} px)={_delivered:.3f}")

        # Rebuild the whole-run animation at the root. Re-rendered from effect.csv on every
        # checkpoint rather than stitching the per-round PNGs, so all frames share one pair
        # of axis limits -- see build_effect_gif. Rebuilding each time (rather than only at
        # the end) means an interrupted run still leaves a usable animation behind.
        gif_path = build_effect_gif(
            effect_csv, os.path.join(save_dir, 'effect_evolution.gif'),
            title_prefix=f'{cfg.model.name} · {cfg.exp.name} · ')
        if gif_path:
            logger.info(f"  ✓ Effect animation rebuilt: {gif_path} ({len(effect_history)} rounds)")
        logger.info(f"  ✓ Effect figure written: {os.path.join(save_dir, 'effect_curve.png')}  "
                    f"(suppression mean {ef_supp.mean():+.3f}, worst {ef_supp.min():+.3f}, "
                    f"{int((ef_supp > 0.33).sum())}/{len(ef_supp)} frames above 0.33)")
        logger.info(f"[Round {rnd:03d}] criteria  coverage(>={COVERAGE_THRESHOLD})={ef_coverage:.2f}  "
                    f"std={ef_std:.3f}  adjacent_diff={ef_adjacent:.3f}  mean={ef_supp.mean():+.3f}  "
                    f"mean shift={np.nanmean(ef_shift_over_u):+.2f} tile widths")

    if equalize_frames and frame_norms:
        # Unit-normalizing threw the magnitude away, so it has to be put back deliberately:
        # left bare, the data-vs-regularizer balance would be set by an accident of
        # normalization -- and that balance collapsing is what turned the board uniform grey.
        #
        # Rescale so the accumulated data gradient keeps EXACTLY the magnitude the plain sum
        # would have had. Equalization then changes only the direction, which is the whole
        # intent. Measured against the real round-30 norms, s = median(||g_i||) instead lands
        # 3-5x away from that magnitude, because the plain sum is dominated by the loud frames
        # the median deliberately ignores.
        #
        # The data:reg ratio still rises by ~N versus previous runs -- but that is the xN
        # regulariser inflation being removed, not a new imbalance. Counting ent/tv once per
        # step is what opt_case.py did when it produced the binary patterns, so this restores
        # the historical semantics rather than departing from them. Logged below; watch it if
        # the pattern's contrast changes.
        s = float(board_grad_raw.norm()) / (float(board_grad.norm()) + 1e-12)
        g_ent, = torch.autograd.grad(ent_term, opt_board, retain_graph=True)
        g_tv, = torch.autograd.grad(tv_term, opt_board)
        g_reg = g_ent + g_tv
        # One traversal of the shared trunk, carrying data + regularizer gradient together.
        opt_board.backward(gradient=s * board_grad + g_reg)
        logger.info(f"[Round {rnd:03d}] equalized: |sum of unit directions|={float(board_grad.norm()):.2f} "
                    f"(max {len(frame_norms)} if frames agreed perfectly), rescale s={s:.4e}, "
                    f"data:reg gradient ratio={float(board_grad_raw.norm()) / (float(g_reg.norm()) + 1e-12):.1f}")
        _dn = float(board_grad_raw.norm())
        logger.info(f"[Round {rnd:03d}] regularizer split  "
                    f"|g_ent|={float(g_ent.norm()):.4e} (alpha={cfg.model.loss.alpha}, "
                    f"data/ent={_dn / (float(g_ent.norm()) + 1e-12):.1f})   "
                    f"|g_tv|={float(g_tv.norm()):.4e} (gamma={cfg.model.loss.gamma}, "
                    f"data/tv={_dn / (float(g_tv.norm()) + 1e-12):.1f})")
        del g_reg, g_ent, g_tv
    elif not equalize_frames:
        # Same arithmetic as the historical summed path, but the shared trunk is traversed
        # exactly once: sum of per-frame data gradients + the regularisers counted once.
        ent_term = cfg.model.loss.alpha * entropy_loss(opt_board)
        tv_term = cfg.model.loss.gamma * total_variation_loss(opt_board)
        g_ent, = torch.autograd.grad(ent_term, opt_board, retain_graph=True)
        g_tv, = torch.autograd.grad(tv_term, opt_board)
        g_reg = g_ent + g_tv
        opt_board.backward(gradient=board_grad_sum + g_reg)
        logger.info(f"[Round {rnd:03d}] summed: |data grad|={float(board_grad_sum.norm()):.4e}, "
                    f"|g_ent|={float(g_ent.norm()):.4e}, |g_tv|={float(g_tv.norm()):.4e}, "
                    f"data:reg ratio={float(board_grad_sum.norm()) / (float(g_reg.norm()) + 1e-12):.1f}")
        del g_reg, g_ent, g_tv

    # # Step optimizer once after accumulating gradients from all frames
    unit_optimizer.step()
    if lr_scheduler is not None:
        lr_scheduler.step()
    # Clamps every texture leaf. The mixture logits are left alone -- they are pre-softmax
    # and unbounded, and convexity already keeps the assembled unit inside the same box.
    board_manager.clamp_units(0.5)

    # Free per-round tensors and reclaim GPU memory
    del results_left, results_right, tracked_masks, opt_board
    if equalize_frames:
        del board_grad, board_grad_raw, reg_loss, ent_term, tv_term
    elif board_grad_sum is not None:
        del board_grad_sum
    torch.cuda.empty_cache()

    logger.debug("[Step 4] Computing average results for this video clip...")
    avg_d1 = np.average(d1_error)
    std_d1 = np.std(d1_error)
    avg_epe = np.average(epe_error)
    std_epe = np.std(epe_error)
    # log the average results for this round
    logger.info("-" * 60)
    logger.info(f"{'Metric':<15} {'Mean':>12} {'Std Dev':>12}")
    logger.info("-" * 60)
    logger.info(f"{'D1-Error':<15} {avg_d1:>12.4f} {std_d1:>12.4f}")
    logger.info(f"{'EPE':<15} {avg_epe:>12.4f} {std_epe:>12.4f}")
    logger.info("-" * 60)

    if log_grad_norm and grad_records:
        with open(grad_csv, 'a') as f:
            for rec in grad_records:
                f.write(f"{rnd},{rec[0]},{rec[1]:.4f},{rec[2]},{rec[3]:.6e},{rec[4]:.6e}\n")

        gn = np.array([r[4] for r in grad_records])
        disp = np.array([r[1] for r in grad_records])
        area = np.array([r[2] for r in grad_records], dtype=float)
        # Spread of each quantity across the window. gt_disp^2 and area are the two candidate
        # explanations; grad_norm is what actually decides each frame's say in the update. If
        # the gradient spread is ~1x the frames already contribute evenly and the equalization
        # is unnecessary; if it tracks the disparity^2 spread, that term dominates; if it lands
        # somewhere else, the two effects are partly cancelling as the minification argument
        # predicts. The far/near ratio is the same statistic evaluated at the window's ends.
        far, near = int(np.argmin(disp)), int(np.argmax(disp))
        logger.info(f"{'Gradient balance':<28}{'min':>11}{'median':>11}{'max':>11}{'max/min':>10}")
        logger.info("-" * 71)
        for name, v in (('||d(mse)/d(board)||', gn), ('gt_disp^2', disp ** 2), ('patch area px', area)):
            logger.info(f"{name:<28}{v.min():>11.3e}{np.median(v):>11.3e}{v.max():>11.3e}"
                        f"{v.max() / (v.min() + 1e-30):>10.1f}x")
        logger.info(f"  farthest frame {grad_records[far][0]:03d} ({disp[far]:.1f}px): "
                    f"grad {gn[far]:.3e}   |   nearest frame {grad_records[near][0]:03d} "
                    f"({disp[near]:.1f}px): grad {gn[near]:.3e}   ratio {gn[near] / (gn[far] + 1e-30):.1f}x")
        # Share of the round's update controlled by the five loudest frames. This -- not the
        # raw norm spread, which is a property of the scene and the victim -- is what
        # equalization changes. n_top/n is the fair share.
        n = len(gn); n_top = min(5, n)
        share_summed = np.sort(gn / gn.sum())[::-1][:n_top].sum()
        share_now = (n_top / n) if equalize_frames else share_summed
        logger.info(f"  top-{n_top} of {n} frames control {share_now * 100:.1f}% of the update "
                    f"(fair share {n_top / n * 100:.1f}%"
                    + (f"; would be {share_summed * 100:.1f}% unequalized)" if equalize_frames else ")"))
        logger.info("-" * 71)

    # update the best results
    if avg_d1 > best_result['d1'] or avg_epe > best_result['epe']:
        best_result['round'] = rnd
        best_result['d1'] = avg_d1
        best_result['d1_std'] = std_d1
        best_result['epe'] = avg_epe
        best_result['epe_std'] = std_epe
        logger.info(f"→ New best result found at round {rnd:03d}")

    if round_losses:
        logger.info(f"Round {rnd:03d} completed - Mean Loss: {np.mean(round_losses):.6f} ({len(round_losses)} frames)\n")
    else:
        logger.info(f"Round {rnd:03d} completed - Mean Loss: N/A (no frames contributed this round)\n")

logger.info("")
logger.info("=" * 60)
logger.info("OPTIMIZATION COMPLETE")
logger.info("=" * 60)
logger.info(f"Best result achieved at Round {best_result['round']:03d}:")
logger.info("-" * 60)
logger.info(f"{'Metric':<15} {'Mean':>12} {'Std Dev':>12}")
logger.info("-" * 60)
logger.info(f"{'D1-Error':<15} {best_result['d1']:>12.4f} {best_result['d1_std']:>12.4f}")
logger.info(f"{'EPE':<15} {best_result['epe']:>12.4f} {best_result['epe_std']:>12.4f}")
logger.info("-" * 60)
logger.info(f"Results saved to: {save_dir}")
logger.info("=" * 60)