"""Exact dual-axis ACER for SM80+. The largest score tile is one target patch
by all channels by a bounded strip of evidence times. No global score matrix.
"""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from ._acer_triton import _rn


@triton.jit
def _affinity(q, k, q_ok, v_ok, SCALE: tl.constexpr):
    a = tl.dot(q, tl.trans(k), input_precision="tf32") * SCALE
    legal = q_ok[:, None] & v_ok[None, :]
    masked = tl.where(legal, a, -float("inf"))
    peak = tl.max(masked, axis=0)
    peak = tl.where(peak == -float("inf"), 0., peak)
    shift = masked - peak[None, :]
    mass = tl.sum(tl.exp(shift), axis=0)
    return shift - tl.log(tl.maximum(mass, 1.))[None, :]


@triton.jit
def _rows(Q, RX, b, bh, u, n, d, N, U, D: tl.constexpr):
    ix = ((bh * N + n) * U + u)[:, None] * D + d[None, :]
    live = (n < N) & (u < U)
    q = _rn(tl.load(Q + ix, live[:, None] & (d[None, :] < D), other=0.))
    q_ok = tl.load(RX + (b * N + n) * U + u, live, other=0).to(tl.int1)
    return ix, q, q_ok


@triton.jit
def _columns(K, V, EV, b, bh, t, d, P, D: tl.constexpr):
    ix = (bh * P + t[:, None]) * D + d[None, :]
    mask = (t[:, None] < P) & (d[None, :] < D)
    k = _rn(tl.load(K + ix, mask, other=0.))
    v = _rn(tl.load(V + ix, mask, other=0.))
    v_ok = tl.load(EV + b * P + t, t < P, other=0).to(tl.int1)
    return k, v, v_ok


@triton.jit
def _weights(log_beta, bias, top, denom):
    return tl.exp((log_beta + bias[None, :]) - top[:, None]) / tl.abs(denom)[:, None]


@triton.jit
def _forward(Q, K, V, RX, EV, LAG, O, TOP, MASS, H, N, U, P, START,
             D: tl.constexpr, R: tl.constexpr, C: tl.constexpr, J: tl.constexpr,
             F: tl.constexpr, SCALE: tl.constexpr):
    u, bh = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    n, d = tl.arange(0, C), tl.arange(0, F)
    ix, q, q_ok = _rows(Q, RX, b, bh, u, n, d, N, U, D)
    high = tl.full((C,), -float("inf"), tl.float32)
    mass = tl.full((C,), 0., tl.float32)
    acc = tl.full((C, F), 0., tl.float32)
    count = tl.full((), 0, tl.int32)
    last = tl.full((), 0, tl.int32)
    for block in range(tl.cdiv(P, J)):
        t = block * J + tl.arange(0, J)
        k, v, v_ok = _columns(K, V, EV, b, bh, t, d, P, D)
        count += tl.sum(v_ok.to(tl.int32), 0)
        last = tl.maximum(last, tl.max(tl.where(v_ok, t, 0), 0))
        log_beta = _affinity(q, k, q_ok, v_ok, SCALE)
        idx = tl.minimum(R, tl.maximum(-R, START + u - t)) + R
        ell = log_beta + tl.load(LAG + h * (2*R+1) + idx)[None, :]
        hi = tl.maximum(high, tl.max(ell, 1))
        origin = tl.where(hi == -float("inf"), 0., hi)
        rescale = tl.exp(high - origin)
        alpha = tl.exp(ell - origin[:, None])
        acc = acc * rescale[:, None] + tl.dot(_rn(alpha), v, input_precision="tf32")
        mass = mass * rescale + tl.sum(alpha, 1)
        high = hi
    den = tl.maximum(mass, 1.)
    out = acc / den[:, None]
    if count == 1:
        single = tl.load(V + (bh * P + last) * D + d, d < D, other=0.).to(tl.float32)
        out = tl.where(q_ok[:, None], single[None, :], 0.)
    tl.store(O + ix, out, (n[:, None] < N) & (d[None, :] < D))
    ridx = (bh * N + n) * U + u
    tl.store(TOP + ridx, tl.where(mass > 0, high, 0.), n < N)
    tl.store(MASS + ridx, tl.where(count == 1, -den, den), n < N)


@triton.jit
def _load_upstream(DO, O, TOP, MASS, ix, bh, n, d, u, U, N, D: tl.constexpr):
    live = (n < N) & (u < U)
    mask = live[:, None] & (d[None, :] < D)
    g = tl.load(DO + ix, mask, other=0.).to(tl.float32)
    out = tl.load(O + ix, mask, other=0.)
    delta = tl.sum(out * g, axis=1)
    ridx = (bh * N + n) * U + u
    top = tl.load(TOP + ridx, live, other=0.)
    denom = tl.load(MASS + ridx, live, other=1.)
    return _rn(g), delta, top, denom


@triton.jit
def _local_vjp(q, k, v, g, delta, q_ok, v_ok, bias, top, denom, SCALE: tl.constexpr):
    lb = _affinity(q, k, q_ok, v_ok, SCALE)
    w = _weights(lb, bias, top, denom)
    d_time = w * (tl.dot(g, tl.trans(v), input_precision="tf32") - delta[:, None])
    d_time = tl.where(denom[:, None] > 0., d_time, 0.)
    summed = tl.sum(d_time, axis=0)
    d_score = d_time - tl.exp(lb) * summed[None, :]
    return _rn(d_score * SCALE), _rn(w), summed


@triton.jit
def _back_query(Q, K, V, RX, EV, LAG, O, TOP, MASS, DO, DQ, DB, H, N, U, P, START,
                D: tl.constexpr, R: tl.constexpr, C: tl.constexpr, J: tl.constexpr,
                F: tl.constexpr, BINS: tl.constexpr, SCALE: tl.constexpr):
    u, bh = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    n, d = tl.arange(0, C), tl.arange(0, F)
    ix, q, q_ok = _rows(Q, RX, b, bh, u, n, d, N, U, D)
    g, delta, top, denom = _load_upstream(DO, O, TOP, MASS, ix, bh, n, d, u, U, N, D)
    dq = tl.full((C,F), 0., tl.float32)
    db = tl.full((BINS,), 0., tl.float32)
    bucket = tl.arange(0, BINS)
    for block in range(tl.cdiv(P, J)):
        t = block * J + tl.arange(0, J)
        k, v, v_ok = _columns(K, V, EV, b, bh, t, d, P, D)
        idx = tl.minimum(R, tl.maximum(-R, START + u - t)) + R
        bias = tl.load(LAG + h*(2*R+1) + idx)
        a, _, summed = _local_vjp(q,k,v,g,delta,q_ok,v_ok,bias,top,denom,SCALE)
        dq += tl.dot(a, k, input_precision="tf32")
        db += tl.sum(tl.where(idx[:,None] == bucket[None,:], summed[:,None], 0.), axis=0)
    tl.store(DQ + ix, dq, (n[:,None] < N) & (d[None,:] < D))
    tl.store(DB + (bh*U+u)*(2*R+1) + bucket, db, bucket < 2*R+1)


@triton.jit
def _back_evidence(Q, K, V, RX, EV, LAG, O, TOP, MASS, DO, DK, DV, H, N, U, P, START,
                   D: tl.constexpr, R: tl.constexpr, C: tl.constexpr, J: tl.constexpr,
                   F: tl.constexpr, GROUP: tl.constexpr, SCALE: tl.constexpr):
    block, bh, group = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    b, h = bh // H, bh % H
    n, d = tl.arange(0,C), tl.arange(0,F)
    t = block * J + tl.arange(0,J)
    k, v, v_ok = _columns(K, V, EV, b, bh, t, d, P, D)
    dk = tl.full((J,F), 0., tl.float32)
    dv = tl.full((J,F), 0., tl.float32)
    for u in range(group*GROUP, tl.minimum((group+1)*GROUP, U)):
        ix, q, q_ok = _rows(Q, RX, b, bh, u, n, d, N, U, D)
        g, delta, top, denom = _load_upstream(DO, O, TOP, MASS, ix, bh, n, d, u, U, N, D)
        idx = tl.minimum(R, tl.maximum(-R, START + u - t)) + R
        bias = tl.load(LAG + h*(2*R+1) + idx)
        a, w, _ = _local_vjp(q,k,v,g,delta,q_ok,v_ok,bias,top,denom,SCALE)
        dk += tl.dot(tl.trans(a), q, input_precision="tf32")
        dv += tl.dot(tl.trans(w), g, input_precision="tf32")
    ix_out = (((bh*tl.cdiv(U,GROUP)+group)*P+t[:,None])*D + d[None,:])
    mask = (t[:,None] < P) & (d[None,:] < D)
    tl.store(DK + ix_out, dk, mask)
    tl.store(DV + ix_out, dv, mask)


class _Slot(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, rx, ev, lag, start, key_tile):
        b,h,n,u,d = q.shape
        p = k.shape[-2]
        with torch.cuda.device(q.device):
            out = torch.empty_like(q, dtype=torch.float32)
            top = torch.empty((b,h,n,u), device=q.device, dtype=torch.float32)
            mass = torch.empty_like(top)
            c, f = max(16,triton.next_power_of_2(n)), max(16,triton.next_power_of_2(d))
            j = max(16,min(64,triton.next_power_of_2(key_tile)))
            warps = 8 if c >= 64 else 4
            spec = (d,lag.shape[-1]//2,c,j,f)
            _forward[(u,b*h)](q,k,v,rx,ev,lag,out,top,mass,h,n,u,p,start,
                              *spec,d**-.5,num_warps=warps)
            ctx.save_for_backward(q,k,v,rx,ev,lag,out,top,mass)
            ctx.schedule = start,spec,warps
            return out.to(q.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        q,k,v,rx,ev,lag,out,top,mass = ctx.saved_tensors
        start,spec,warps = ctx.schedule
        b,h,n,u,d = q.shape
        p = k.shape[-2]
        with torch.cuda.device(q.device):
            g = grad_out.contiguous()
            dq = torch.empty_like(q)
            db = torch.empty((b,h,u,lag.shape[-1]), device=q.device, dtype=torch.float32)
            common = (q,k,v,rx,ev,lag,out,top,mass,g)
            _back_query[(u,b*h)](*common,dq,db,h,n,u,p,start,*spec,
                                 triton.next_power_of_2(lag.shape[-1]),d**-.5,num_warps=warps)
            # Fixed-order partials eliminate contended floating point atomics on shared K/V.
            # Size is O(B H ceil(U/group) P d), independent of channel count.
            group = min(32, max(4, triton.next_power_of_2(u)//8))
            groups = triton.cdiv(u,group)
            tmp = torch.empty((2,b,h,groups,p,d),device=q.device,dtype=torch.float32)
            _back_evidence[(triton.cdiv(p,spec[3]),b*h,groups)](
                *common,tmp[0],tmp[1],h,n,u,p,start,*spec,group,d**-.5,num_warps=warps)
            sums = tmp.sum(3) if groups > 1 else tmp.squeeze(3)
            dk,dv = sums.unbind(0)
            return dq, dk.to(k.dtype), dv.to(v.dtype), None, None, db.sum((0,2)).to(lag.dtype), None,None


def triton_slot(q,k,v,rx,ev,lag,start,key_tile):
    return _Slot.apply(q.contiguous(),k.contiguous(),v.contiguous(),rx.contiguous(),
                       ev.contiguous(),lag.contiguous(),start,key_tile)
