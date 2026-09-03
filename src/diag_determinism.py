# -*- encoding: utf-8 -*-
"""Isolate the remaining source of run-to-run divergence.

Phase 0 established that seeding numpy+cv2 makes the deployment geometry bit-reproducible
(0/339 masks differ) while the optimized board still decorrelates completely. That leaves
torch, which use_deterministic_algorithms(warn_only=True) reports on but does not fix.

This runs the two candidate stages twice on identical inputs and compares. It needs no
dataset and no optimization -- seconds, not hours.

    python src/diag_determinism.py --cfg src/config/temporal/deeppruner.py
"""
import os, sys, argparse
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F
from config import Config
from model.stereo_model import StereoModel

parser = argparse.ArgumentParser()
parser.add_argument("--cfg", type=str, required=True)
parser.add_argument("--strict", action="store_true",
                    help="warn_only=False: raise on the first op lacking a deterministic kernel, "
                         "which names the offender instead of silently tolerating it")
parser.add_argument("--hw", type=int, nargs=2, default=[256, 512], help="probe image size")
args = parser.parse_args()

cfg = Config.fromfile(args.cfg)
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=not args.strict)
device = torch.device(f'cuda:{cfg.exp.gpu}' if torch.cuda.is_available() else 'cpu')
print(f"device={device}  strict={args.strict}  torch={torch.__version__}")

def twice(fn):
    """Run fn() twice from an identical RNG state; return (max_abs_diff, magnitude)."""
    outs = []
    for _ in range(2):
        torch.manual_seed(0)
        if device.type == 'cuda':
            torch.cuda.manual_seed_all(0)
        outs.append(fn().detach())
    d = (outs[0] - outs[1]).abs().max().item()
    return d, outs[0].abs().max().item()

H, W = args.hw
print("\n--- 1. grid_sample backward (the patch renderer's warp) ---")
def gs():
    src = torch.rand(1, 3, 128, 181, device=device, requires_grad=True)
    grid = (torch.rand(1, H, W, 2, device=device) * 2 - 1)
    out = F.grid_sample(src, grid, mode='bilinear', align_corners=False)
    g, = torch.autograd.grad(out.pow(2).sum(), src)
    return g
d, m = twice(gs)
print(f"    max|grad diff| = {d:.3e}   (grad magnitude {m:.3e})   "
      f"{'DETERMINISTIC' if d == 0 else 'NONDETERMINISTIC'}")

print(f"\n--- 2. {cfg.model.name} forward ---")
model = StereoModel(method=cfg.model.name, device=device)
model.restore_model(cfg.model.ckpt)
model.eval()
def fwd():
    l = torch.rand(1, 3, H, W, device=device) * 255
    r = torch.rand(1, 3, H, W, device=device) * 255
    with torch.no_grad():
        return model.forward(l, r).squeeze()
d, m = twice(fwd)
print(f"    max|disp diff| = {d:.3e}   (disp magnitude {m:.3e})   "
      f"{'DETERMINISTIC' if d == 0 else 'NONDETERMINISTIC'}")

print(f"\n--- 3. {cfg.model.name} backward (what the attack actually uses) ---")
def bwd():
    l = (torch.rand(1, 3, H, W, device=device) * 255).requires_grad_(True)
    r = torch.rand(1, 3, H, W, device=device) * 255
    disp = model.forward(l, r).squeeze()
    g, = torch.autograd.grad(disp.pow(2).mean(), l)
    return g
d, m = twice(bwd)
print(f"    max|grad diff| = {d:.3e}   (grad magnitude {m:.3e})   "
      f"{'DETERMINISTIC' if d == 0 else 'NONDETERMINISTIC'}")

# ---------------------------------------------------------------------------------------
# 4. Candidate replacement for the renderer's warp.
#
# grid_sample's backward scatters gradient from many output pixels into the same board pixel
# with atomicAdd, and float addition is not associative -- hence the nondeterminism. But our
# grid is CONSTANT: prepare_deployment() fixes the per-frame homography before optimization
# starts and never touches it again. A fixed bilinear warp is just a sparse linear map, so it
# can be built once and applied as a sparse matmul, whose backward is a second sparse matmul
# rather than a scatter.
#
# Tested here rather than assumed: the point is to find out whether the backward is actually
# deterministic AND whether it reproduces grid_sample to float precision.
# ---------------------------------------------------------------------------------------
def build_warp_matrix(grid, H_in, W_in):
    """Bilinear grid_sample (align_corners=False, padding_mode='zeros') as a sparse matrix."""
    Ho, Wo = grid.shape[1], grid.shape[2]
    x = ((grid[0, ..., 0] + 1) * W_in - 1) / 2
    y = ((grid[0, ..., 1] + 1) * H_in - 1) / 2
    x0, y0 = torch.floor(x), torch.floor(y)
    wx, wy = x - x0, y - y0
    rows, cols, vals = [], [], []
    out_idx = torch.arange(Ho * Wo, device=grid.device)
    for dy in (0, 1):
        for dx in (0, 1):
            xi, yi = x0 + dx, y0 + dy
            w = (wx if dx else 1 - wx) * (wy if dy else 1 - wy)
            inside = (xi >= 0) & (xi < W_in) & (yi >= 0) & (yi < H_in)   # padding_mode='zeros'
            xi_c = xi.clamp(0, W_in - 1).long()
            yi_c = yi.clamp(0, H_in - 1).long()
            rows.append(out_idx)
            cols.append((yi_c * W_in + xi_c).reshape(-1))
            vals.append((w * inside).reshape(-1))
    idx = torch.stack([torch.cat(rows), torch.cat(cols)])
    return torch.sparse_coo_tensor(idx, torch.cat(vals), (Ho * Wo, H_in * W_in)).coalesce()

print("\n--- 4. fixed-grid warp as a sparse matmul (candidate replacement) ---")
torch.manual_seed(0)
_grid = (torch.rand(1, H, W, 2, device=device) * 2 - 1)
_Wm = build_warp_matrix(_grid, 128, 181)

def sparse_warp():
    src = torch.rand(1, 3, 128, 181, device=device, requires_grad=True)
    out = torch.sparse.mm(_Wm, src[0].reshape(3, -1).t()).t().reshape(1, 3, H, W)
    g, = torch.autograd.grad(out.pow(2).sum(), src)
    return g
d, m = twice(sparse_warp)
print(f"    max|grad diff| = {d:.3e}   (grad magnitude {m:.3e})   "
      f"{'DETERMINISTIC' if d == 0 else 'NONDETERMINISTIC'}")

torch.manual_seed(0)
_src = torch.rand(1, 3, 128, 181, device=device)
_ref = F.grid_sample(_src, _grid, mode='bilinear', align_corners=False, padding_mode='zeros')
_alt = torch.sparse.mm(_Wm, _src[0].reshape(3, -1).t()).t().reshape(1, 3, H, W)
print(f"    agreement with grid_sample: max|diff| = {(_ref - _alt).abs().max().item():.3e} "
      f"(values up to {_ref.abs().max().item():.3f})")

print("\nReading the results:")
print("  Test 1 is KNOWN nondeterministic (grid_sampler_2d_backward_cuda has no deterministic")
print("  CUDA kernel in torch 2.5). Relative error is ~1e-7 -- float32 epsilon -- but the")
print("  optimization amplifies any nonzero difference to a different board within ~10 rounds.")
print("  Test 3 decides whether the victim ADDS a second, independent source. If it does,")
print("  fixing the renderer alone cannot buy determinism and ensembles are the only option.")
