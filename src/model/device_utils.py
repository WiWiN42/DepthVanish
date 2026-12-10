# -*- encoding: utf-8 -*-
"""
@File    :   device_utils.py
@Time    :   2026/12/10

Device resolution shared by the model wrappers.

WHY
    The wrappers take a `device` argument (the training scripts pass `torch.device("cuda:N")`),
    but two things used to leak work onto GPU 0:
      * several checkpoints were saved from GPU 0 and were re-loaded without `map_location`, so
        torch.load materialised the weights on cuda:0 before they were copied to the model;
      * a few vendored modules call bare `.cuda()` / torch.load(map_location='cuda') (PSMNet's
        cost volumes, AANet's pretrained loader). Those target the process's DEFAULT device,
        which is GPU 0 unless something pins it.
    Both leave a CUDA context (and a small allocator pool) on GPU 0 for the rest of the process,
    which nvidia-smi shows as a stray small process on a card the run is not using.

    `resolve_device` normalises the argument to a concrete torch.device and pins it with
    torch.cuda.set_device, so `map_location=self.device` in the wrappers and any vendored bare
    `.cuda()` land on the card the caller asked for. The vendored repos are git-ignored (patched
    in place), so the wrappers are the only place such a fix survives a checkout.
"""

import torch


def resolve_device(device):
    """Return a concrete torch.device and make it the current CUDA device.

    Accepts a torch.device or a string. A bare "cuda" (index None) resolves to the current
    device, and a CUDA device is pinned with torch.cuda.set_device so every implicit device
    pick in vendored code follows the caller. CPU devices pass through unchanged.
    """
    if isinstance(device, str):
        device = torch.device(device)
    if not isinstance(device, torch.device):
        raise TypeError("device must be a torch.device or a string, got {!r}".format(device))
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
    return device
