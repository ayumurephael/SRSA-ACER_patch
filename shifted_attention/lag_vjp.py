"""Guarded first-order VJP for the clipped relative-lag table."""
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version

import torch

TESTED_TRITON = "3.6.0"


@lru_cache(maxsize=1)
def _kernel():
    try:
        if version("triton") != TESTED_TRITON:
            return None
        from ._lag_triton import histogram
        return histogram
    except (PackageNotFoundError, ImportError, OSError):
        return None


@lru_cache(maxsize=16)
def backend_for(device):
    """Select the certified SM90 NVIDIA backend only; never initializes CUDA on CPU."""
    device = torch.device(device)
    if (device.type != "cuda" or str(torch.__version__).split("+")[0] != "2.10.0"
            or torch.version.cuda != "12.8" or not torch.cuda.is_available()):
        return "native"
    if torch.cuda.get_device_capability(device) != (9, 0):
        return "native"
    return "triton-3.6.0-sm90" if _kernel() is not None else "native"


class ReadLag(torch.autograd.Function):
    @staticmethod
    def forward(ctx, table, offset):
        ctx.save_for_backward(offset)
        ctx.bins = table.size(1)
        return table[:, offset]

    @staticmethod
    def backward(ctx, grad):
        (offset,) = ctx.saved_tensors
        build_graph = torch.is_grad_enabled()
        if build_graph or grad.device.type != "cuda":
            # create_graph=True: use the exact differentiable PyTorch indexing VJP.
            with torch.enable_grad():
                anchor = grad.new_zeros((grad.shape[0], ctx.bins), requires_grad=True)
                table_grad, = torch.autograd.grad(anchor[:, offset], anchor, grad, create_graph=build_graph)
        else:
            with torch.cuda.device(grad.device):
                table_grad = _kernel()(grad, offset, ctx.bins)
        return table_grad, None


def read_lag(table, offset):
    if (table.dtype != torch.float32 or not torch.is_grad_enabled() or not table.requires_grad
            or table.device.type != "cuda" or torch.are_deterministic_algorithms_enabled()
            or torch._C._are_functorch_transforms_active()
            or table.ndim != 2 or table.shape[1] != 17 or offset.ndim != 2
            or offset.dtype != torch.int64 or offset.device != table.device
            or not 0 < offset.shape[0] <= 256 or not 0 < offset.shape[1] <= 512
            or backend_for(table.device) == "native"):
        return table[:, offset]
    return ReadLag.apply(table, offset)
