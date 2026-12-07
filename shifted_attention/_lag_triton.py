"""SM90/FP32 bounded-bin index gradient, source audited against lag_reduction.py."""
import torch
import triton
import triton.language as tl


@triton.jit
def _histogram_rows(g, offsets, sums, q_size, keys,
                    bins:tl.constexpr, g_h, g_q, g_k, i_q, i_k, block:tl.constexpr):
    q=tl.program_id(0)
    head=tl.program_id(1)
    k=tl.arange(0,block)
    ids=tl.load(offsets+q*i_q+k*i_k,mask=k<keys,other=-1).to(tl.int32)
    v=tl.load(g+head*g_h+q*g_q+k*g_k,mask=k<keys,other=0).to(tl.float32)
    for b in tl.static_range(bins):
        value=tl.sum(tl.where(ids==b,v,0.),axis=0)
        tl.store(sums+(head*q_size+q)*bins+b,value)


def histogram(grad, offset, bins):
    heads, rows, keys = grad.shape
    partial = torch.empty((heads, rows, bins), dtype=torch.float32, device=grad.device)
    _histogram_rows[(rows, heads)](grad, offset, partial, rows, keys, bins, *grad.stride(),
                                  *offset.stride(), triton.next_power_of_2(keys))
    return partial.sum(1)
