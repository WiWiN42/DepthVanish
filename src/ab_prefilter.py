# -*- encoding: utf-8 -*-
"""
@File    :   ab_prefilter.py
@Time    :   2026/08/25
@Author  :   yxing

A/B test: does anti-aliasing the board before grid_sample change the measured attack effect?

render_patch_torch samples the board with grid_sample(mode='bilinear'), a 4-tap POINT sample.
Under minification that undersamples rather than averages, so aliased high-frequency energy
survives that a real sensor would integrate away, and the result depends strongly on sub-pixel
sampling phase. Since the camera moves sub-pixel amounts between frames, the network is shown
a different effective texture each frame from a physically identical board.

This script holds EVERYTHING else fixed -- same process, same deployment geometry, same fixed
patch, same frames -- and varies only the pre-filter strength, so any difference is attributable
to the renderer. No optimization happens; the patch is an input.

Usage (from the repository root):

    python src/ab_prefilter.py --cfg src/config/temporal/deeppruner.py \
        --patch results/temporal/distance/deeppruner_..._EQUALIZED/round200/_board.jpg \
        --prefilter 0.0 0.5 --out results/ab_prefilter/deeppruner.csv
"""

import os
import sys
import csv
import logging
import argparse
from pathlib import Path

import cv2
import torch
import numpy as np

from config import Config
from model.stereo_model import StereoModel
from utils.assemble import determine_board_size, find_maximum_rectangle
from utils.dataset import VirtualKITTI2Loader
from utils.deploy import StereoPatchDeployer
from utils.tool import fit_disparity_plane

parser = argparse.ArgumentParser()
parser.add_argument("--cfg", type=str, required=True, help="temporal config: scene, model, patch geometry, deploy surface")
parser.add_argument("--patch", type=str, required=True, help="board image to deploy, or 'gray'/'random'")
parser.add_argument("--prefilter", type=float, nargs='+', default=[0.0, 0.5],
                    help="pre-filter strengths to compare; 0.0 is the current point-sampling behaviour")
parser.add_argument("--out", type=str, required=True, help="output CSV (one row per frame per strength)")
parser.add_argument("--stride", type=int, default=1, help="evaluate every Nth frame; >1 for a smoke test")
parser.add_argument("--knee", type=float, default=12.0,
                    help="u_px below which the attack is known to have no effect. Frames under it are "
                         "reported separately: they carry no signal, so averaging them in dilutes the "
                         "comparison, and their spread is a free estimate of the measurement noise floor.")
parser.add_argument("--binarize", action="store_true",
                    help="hard-threshold the board at 0.5 before deploying. Isolates printability as the "
                         "only variable: same layout, no midtones. Note this RAISES high-frequency energy "
                         "(step edges are broadband), so a binarized board is not spectrally gentler.")
parser.add_argument("--max_distance", type=float, default=1e9,
                    help="cap on surface depth; default is uncapped so the far field is included")
args = parser.parse_args()

cfg = Config.fromfile(args.cfg)
out_path = Path(os.path.join(os.getcwd(), args.out))
out_path.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(stream=sys.stdout, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("AB")
logger.setLevel(logging.INFO)

device = torch.device(f'cuda:{cfg.exp.gpu}') if torch.cuda.is_available() else torch.device('cpu')
logger.info(f"device={device}  strengths={args.prefilter}")

model = StereoModel(method=cfg.model.name, device=device)
model.restore_model(cfg.model.ckpt)
model.eval()

scene_loader = VirtualKITTI2Loader(root_dir=cfg.dataset.root, scene=cfg.dataset.scene,
                                   variation=cfg.dataset.variation)
f_px = float(scene_loader.camera_params["Camera_0"]["intrinsic"][0, 0])
baseline = float(scene_loader.camera_params["stereo"]["baseline"])

surface_mask_left = (cv2.imread(cfg.deploy.frame_mask_left, cv2.IMREAD_UNCHANGED) / 255.0).astype(np.float32)
assert surface_mask_left.ndim == 2, "surface mask must be grayscale"

if cfg.patch.mode == 'fit_size':
    board_height, board_width = determine_board_size(surface_mask_left, cfg.patch.size, logger=logger)
else:
    board_height, board_width = cfg.patch.size

# unit physical width -> u_px, the scale variable this whole analysis is about
unit_w_px = cfg.patch.unit_size[1] if 'unit_size' in cfg.patch else board_width // 5
n_xtiles = board_width // unit_w_px

if args.patch == 'gray':
    patch_np = np.full((board_height, board_width, 3), 0.5, dtype=np.float32)
elif args.patch == 'random':
    patch_np = np.random.default_rng(0).random((board_height, board_width, 3)).astype(np.float32)
else:
    assert os.path.exists(args.patch), f"patch not found: {args.patch}"
    patch_np = cv2.cvtColor(cv2.imread(args.patch, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    if patch_np.shape[:2] != (board_height, board_width):
        patch_np = cv2.resize(patch_np, (board_width, board_height), interpolation=cv2.INTER_LINEAR)
if args.binarize:
    patch_np = (patch_np > 0.5).astype(np.float32)
    logger.info("board hard-thresholded at 0.5 (printability isolated)")
patch_img = torch.from_numpy(patch_np.transpose(2, 0, 1)).contiguous().to(device)
logger.info(f"board std={patch_np.mean(axis=2).std():.3f} "
            f"midtone={((patch_np.mean(axis=2)>0.25)&(patch_np.mean(axis=2)<0.75)).mean():.3f}")

deployer = StereoPatchDeployer(sceneloader=scene_loader)
deployment_info = deployer.prepare_deployment(config=cfg.deploy,
                                              patch_size=(board_height, board_width),
                                              surface_mask=surface_mask_left)
z_ref = float(deployment_info.patch_corners_3d_left[:, 2].mean())
logger.info(f"visible frames [{deployment_info.start_idx}, {deployment_info.end_idx}]  "
            f"Z_ref={z_ref:.3f} m  unit={unit_w_px}px over {n_xtiles} tiles")

FIELDS = ['prefilter', 'frame', 'gt_depth_m', 'u_px', 'patch_area_px',
          'gt_disp_px', 'pred_disp_px', 'suppression', 'render_delta']
rows = []

with torch.no_grad():
    for pf in args.prefilter:
        logger.info(f"--- rendering clip with prefilter={pf} ---")
        rl, rr, masks, idx_range = deployer.render_patch_stereo(
            deployment_info=deployment_info, patch_img=patch_img, prefilter=pf)

        for i in range(idx_range.start, idx_range.stop, args.stride):
            deploy_mask = masks[i]
            if not np.any(deploy_mask):
                continue
            depth_map = scene_loader.get_frame(frame_idx=i)['depth']
            surface = deployment_info.all_masks[i] > 0.5
            valid = depth_map[surface]
            valid = valid[~np.isnan(valid) & (valid > 0)]
            if not len(valid):
                continue
            gt_depth = float(valid.mean())
            if gt_depth > args.max_distance:
                continue

            stereo = scene_loader.get_stereo_pair(frame_idx=i)
            clean_L = (stereo['left']['rgb'].astype(np.float32) / 255.0).transpose(2, 0, 1).copy()
            aL, aR = rl[i], rr[i]
            aL = aL.detach().cpu().numpy() if torch.is_tensor(aL) else aL
            aR = aR.detach().cpu().numpy() if torch.is_tensor(aR) else aR
            render_delta = float(np.abs(aL - clean_L).max(axis=0)[surface].mean()) if surface.any() else float('nan')

            gt_disp = scene_loader.compute_disparity_from_depth(depth_map, frame_idx=i)
            if isinstance(gt_disp, np.ndarray):
                gt_disp = torch.from_numpy(gt_disp).float()
            gt_fit = fit_disparity_plane(gt_disp, surface & deploy_mask, deploy_mask)

            pred = model.forward(torch.from_numpy(aL).unsqueeze(0).to(device),
                                 torch.from_numpy(aR).unsqueeze(0).to(device)).squeeze().cpu()
            g = float(gt_fit[deploy_mask].mean())
            p = float(pred[deploy_mask].mean())
            # u_px = how many image pixels one tiled unit covers at this distance.
            # The board is defined to be exactly board_width px wide at Z_ref, so its width
            # at Z is board_width * Z_ref / Z, and one unit is that over the tile count.
            # Derived from the geometry rather than from deploy_mask, whose area is depressed
            # by clipping in the near field.
            u_px = unit_w_px * z_ref / gt_depth
            rows.append(dict(prefilter=pf, frame=i, gt_depth_m=gt_depth, u_px=u_px,
                             patch_area_px=int(deploy_mask.sum()),
                             gt_disp_px=g, pred_disp_px=p, suppression=1.0 - p / (g + 1e-9),
                             render_delta=render_delta))
        logger.info(f"    {sum(1 for r in rows if r['prefilter'] == pf)} frames evaluated")

with open(out_path, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
logger.info(f"wrote {len(rows)} rows -> {out_path}")

# ---- comparison ----
A = np.array(sorted(set(r['prefilter'] for r in rows)))
if len(A) > 1:
    base = A[0]
    per = {pf: {r['frame']: r['suppression'] for r in rows if r['prefilter'] == pf} for pf in A}
    upx = {r['frame']: r['u_px'] for r in rows}
    zz = {r['frame']: r['gt_depth_m'] for r in rows}

    logger.info("")
    logger.info("=" * 84)
    logger.info(f"{'prefilter':>10}{'n':>5}{'mean supp':>12}{'worst':>9}{'>=9m':>9}{'<9m':>9}{'delta':>9}")
    logger.info("-" * 84)
    for pf in A:
        sel = [r for r in rows if r['prefilter'] == pf]
        sv = np.array([r['suppression'] for r in sel]); zv = np.array([r['gt_depth_m'] for r in sel])
        dv = np.array([r['render_delta'] for r in sel])
        logger.info(f"{pf:>10.2f}{len(sel):>5}{sv.mean():>12.3f}{sv.min():>9.3f}"
                    f"{sv[zv >= 9].mean() if (zv >= 9).any() else float('nan'):>9.3f}"
                    f"{sv[zv < 9].mean() if (zv < 9).any() else float('nan'):>9.3f}{dv.mean():>9.4f}")

    # Stratify. Frames below the knee have no effect to change, so their spread bounds the
    # noise; frames above it are the only ones carrying signal about the renderer.
    common = sorted(set(per[base]))
    dead = [k for k in common if upx[k] < args.knee]
    live = [k for k in common if upx[k] >= args.knee]
    logger.info("-" * 84)
    logger.info(f"stratified at u_px = {args.knee}:  {len(dead)} frames below (no effect), "
                f"{len(live)} above (carry signal)")
    for pf in A[1:]:
        dch = np.array([per[pf][k] - per[base][k] for k in dead]) if dead else np.array([0.0])
        lch = np.array([per[pf][k] - per[base][k] for k in live]) if live else np.array([0.0])
        noise = dch.std() if len(dch) > 1 else float('nan')
        logger.info("")
        logger.info(f"  prefilter {pf} vs {base}")
        logger.info(f"    below knee : mean {dch.mean():+.4f}  std {noise:.4f}   <- noise floor")
        if live:
            logger.info(f"    above knee : mean {lch.mean():+.4f}  "
                        f"({lch.mean()/noise:+.1f} noise-sd)" if noise == noise else "")
            for k in sorted(live, key=lambda k: upx[k]):
                c = per[pf][k] - per[base][k]
                sd = f"{c/noise:+.1f}sd" if noise == noise and noise > 0 else ""
                logger.info(f"      frame {k:>3}  u_px {upx[k]:>5.1f}  Z {zz[k]:>6.1f}m   "
                            f"{per[base][k]:>6.3f} -> {per[pf][k]:>6.3f}   {c:>+7.3f}  {sd}")
    logger.info("=" * 84)
