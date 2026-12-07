"""Exact full-window ACER: shared system K/V, signed lag and query-specific visibility.

Layout Q[B,H,C,U,d] K,V[B,H,P,d]; absolute query patch p=query_start+u.
The production CUDA operator never materializes a C*U*P score/mask/bias tensor.
"""
import torch
from torch.autograd.function import once_differentiable


def _tiles(n, size):
    for a in range(0, n, size):
        yield slice(a, min(n, a + size))


def _scores(x, k, lag, recv, ev, first, key_first):
    r = lag.shape[-1] // 2
    a = torch.arange(first, first + x.shape[-2], device=x.device)
    b = torch.arange(key_first, key_first + k.shape[-2], device=x.device)
    idx = (a[:, None] - b).clamp(-r, r) + r
    valid = recv[:, None, :, :, None] & ev[:, None, None, None, :]
    s = torch.einsum("bhcud,bhpd->bhcup", x, k) * (x.shape[-1] ** -.5)
    return (s + lag[:, idx][None, :, None]).masked_fill(~valid, -torch.inf), idx


def _dense(q,k,v,lag,recv,ev,start):
    s,_ = _scores(q,k,lag,recv,ev,start,0)
    good = recv[:,None,:,:,None] & ev.any(-1)[:,None,None,None,None]
    a = torch.where(good, s, 0.).softmax(-1) * good
    return torch.einsum("bhcup,bhpd->bhcud",a,v)


class _Stream(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, lag, recv, ev, start):
        B,H,C,U,D = q.shape
        with torch.autocast(q.device.type, enabled=False):
            out = torch.zeros_like(q)
            lse = torch.zeros_like(q[...,0])
            for c in _tiles(C,4):
                for u in _tiles(U,64):
                    x=q[:,:,c,u]
                    m = torch.full_like(x[...,0],-torch.inf)
                    count=torch.zeros_like(m)
                    acc=torch.zeros_like(x)
                    for w in _tiles(k.shape[-2],128):
                        s,_ = _scores(x,k[:,:,w],lag,recv[:,c,u],ev[:,w],start+u.start,w.start)
                        mnew=torch.maximum(m,s.amax(-1))
                        origin=torch.where(mnew.isfinite(),mnew,0.)
                        alpha=(m-origin).exp()
                        weight=(s-origin[...,None]).exp()
                        acc=alpha[...,None]*acc+torch.einsum("bhcup,bhpd->bhcud",weight,v[:,:,w])
                        count=alpha*count+weight.sum(-1)
                        m=mnew
                    out[:,:,c,u]=acc/count.clamp_min(1)[...,None]
                    lse[:,:,c,u]=torch.where(count>0,m+count.clamp_min(1).log(),0.)
        ctx.save_for_backward(q,k,v,lag,recv,ev,out,lse)
        ctx.start=start
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx,g):
        q,k,v,lag,recv,ev,out,lse=ctx.saved_tensors
        B,H,C,U,D=q.shape
        dq,dk,dv,db=(torch.zeros_like(t) for t in (q,k,v,lag))
        multiple=ev.sum(-1)>1
        with torch.autocast(q.device.type,enabled=False):
            for c in _tiles(C,4):
                for u in _tiles(U,64):
                    x=q[:,:,c,u]
                    d_o=g[:,:,c,u]
                    delta=(d_o*out[:,:,c,u]).sum(-1)
                    for w in _tiles(k.shape[-2],128):
                        s,idx=_scores(x,k[:,:,w],lag,recv[:,c,u],ev[:,w],ctx.start+u.start,w.start)
                        a=(s-lse[:,:,c,u,None]).exp()
                        ds=a*(torch.einsum("bhcud,bhpd->bhcup",d_o,v[:,:,w])-delta[...,None])
                        ds=ds*multiple[:,None,None,None,None]
                        dq[:,:,c,u]+=torch.einsum("bhcup,bhpd->bhcud",ds,k[:,:,w])*D**-.5
                        dk[:,:,w]+=torch.einsum("bhcup,bhcud->bhpd",ds,x)*D**-.5
                        dv[:,:,w]+=torch.einsum("bhcup,bhcud->bhpd",a,d_o)
                        db.scatter_add_(1,idx.flatten().expand(H,-1),ds.sum((0,2)).flatten(1))
        return dq,dk,dv,db,None,None,None


def acer_attention(q,k,v,lag,receiver,evidence,query_start=0,*,backend="auto"):
    """Read all evidence patches; masks are True=legal and empty support yields zero VJP."""
    if q.ndim!=5 or k.ndim!=4:
        raise ValueError("expected 5D Q and 4D K,V")
    b,h,c,u,d=q.shape
    p=k.shape[-2]
    if (min(b,h,c,u,d,p)<1 or k.shape!=v.shape or k.shape!=(b,h,p,d)
            or lag.ndim!=2 or lag.shape[0]!=h or lag.shape[1]%2!=1
            or receiver.shape!=(b,c,u) or evidence.shape!=(b,p)
            or receiver.dtype!=torch.bool or evidence.dtype!=torch.bool
            or query_start<0 or query_start+u>p):
        raise ValueError("incompatible ACER input or patch offsets")
    if any(x.device!=q.device for x in (k,v,lag,receiver,evidence)):
        raise ValueError("ACER tensors must share one device")
    if backend not in ("auto","triton","dense","tiled"):
        raise ValueError("unknown ACER backend")
    fused = (q.is_cuda and q.dtype in (torch.float32,torch.bfloat16)
             and d in (16,32,64,128) and lag.shape[1]<=33
             and torch.cuda.get_device_capability(q.device)[0]>=8)
    if backend=="triton" and not fused:
        raise ValueError("ACER Triton requires SM80+, float32/bfloat16, and a supported head width")
    if backend=="triton" or (backend=="auto" and fused):
        from ._acer_triton import triton_acer
        return triton_acer(q,k,v,lag,receiver,evidence,query_start)
    # No silent conversion of fp64 audits or accidental AMP casts of row statistics.
    work=torch.float64 if q.dtype==torch.float64 else torch.float32
    with torch.autocast(q.device.type, enabled=False):
        args=(*[x.to(work) for x in (q,k,v,lag)],receiver,evidence,query_start)
        return (_dense(*args) if backend=="dense" else _Stream.apply(*args)).to(q.dtype)
