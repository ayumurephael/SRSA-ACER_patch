"""SM80+ ACER kernels. FP32 row statistics and gradient accumulation, no quadratic buffers.

Q/K/V projections in the SRSA production path are BF16 GEMMs returned as FP32.
TF32 RNE dot operands on Tensor Cores preserve these projections and give
higher precision for weights and VJPs than converting probabilities to BF16.
"""
import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _rn(x):
    return tl.inline_asm_elementwise("cvt.rna.tf32.f32 $0, $1;", constraints="=f,f",
                                     args=[x.to(tl.float32)], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _forward(Q,K,V,LAG,RX,EV,O,LSE,H,C,U,P,START,
             D:tl.constexpr,R:tl.constexpr,M:tl.constexpr,N:tl.constexpr,SCALE:tl.constexpr):
    ub=tl.program_id(0)
    ix=tl.program_id(1)
    c=ix%C
    bh=ix//C
    h=bh%H
    b=bh//H
    u=ub*M+tl.arange(0,M)
    d=tl.arange(0,D)
    q=_rn(tl.load(Q+(ix*U+u[:,None])*D+d[None,:],u[:,None]<U,other=0.))
    rec=tl.load(RX+(b*C+c)*U+u,u<U,other=0).to(tl.int1)
    m=tl.full((M,),-float('inf'),tl.float32)
    mass=tl.full((M,),0,tl.float32)
    acc=tl.full((M,D),0,tl.float32)
    nkeys=tl.full((),0,tl.int32)
    last=tl.full((),0,tl.int32)
    for w in range(0,tl.cdiv(P,N)):
        v=w*N+tl.arange(0,N)
        valid=tl.load(EV+b*P+v,v<P,other=0).to(tl.int1)
        nkeys+=tl.sum(valid.to(tl.int32),0)
        last=tl.maximum(last,tl.max(tl.where(valid,v,0),0))
        k=_rn(tl.load(K+(bh*P+v[:,None])*D+d[None,:],v[:,None]<P,other=0.))
        val=_rn(tl.load(V+(bh*P+v[:,None])*D+d[None,:],v[:,None]<P,other=0.))
        idx=tl.minimum(R,tl.maximum(-R,u[:,None]+START-v[None,:]))+R
        bias=tl.load(LAG+h*(2*R+1)+idx)
        s=tl.dot(q,tl.trans(k),input_precision="tf32")*SCALE+bias
        s=tl.where(rec[:,None]&valid[None,:],s,-float('inf'))
        mx=tl.maximum(m,tl.max(s,1))
        safe=tl.where(mx==-float('inf'),0.,mx)
        alpha=tl.exp(m-safe)
        a=tl.exp(s-safe[:,None])
        acc=acc*alpha[:,None]+tl.dot(_rn(a),val,input_precision="tf32")
        mass=mass*alpha+tl.sum(a,1)
        m=mx
    mass_safe=tl.maximum(mass,1.)
    result=acc/mass_safe[:,None]
    # When exactly one key exists the derivative wrt every logit is exactly zero.
    # Avoid TF32 roundoff masquerading as a gradient on singleton rows.
    if nkeys==1:
        single=tl.load(V+(bh*P+last)*D+d)
        result=tl.where(rec[:,None],single[None,:],0.)
    tl.store(O+(ix*U+u[:,None])*D+d[None,:],result,u[:,None]<U)
    tl.store(LSE+ix*U+u,tl.where((nkeys==1)&rec,float('inf'),tl.where(mass>0,m+tl.log(mass_safe),0.)),u<U)


@triton.jit
def _back(Q,K,V,LAG,RX,EV,O,LSE,DO,DQ,DK,DV,DB,H,C,U,P,START,
          D:tl.constexpr,R:tl.constexpr,M:tl.constexpr,N:tl.constexpr,SCALE:tl.constexpr):
    ub=tl.program_id(0)
    ix=tl.program_id(1)
    c=ix%C
    bh=ix//C
    h=bh%H
    b=bh//H
    u=ub*M+tl.arange(0,M)
    d=tl.arange(0,D)
    adr=(ix*U+u[:,None])*D+d[None,:]
    q=_rn(tl.load(Q+adr,u[:,None]<U,other=0.))
    g=tl.load(DO+adr,u[:,None]<U,other=0.).to(tl.float32)
    o=tl.load(O+adr,u[:,None]<U,other=0.)
    delta=tl.sum(o*g,1)
    g=_rn(g)
    l=tl.load(LSE+ix*U+u,u<U,other=0.)
    rec=tl.load(RX+(b*C+c)*U+u,u<U,other=0).to(tl.int1)
    dq=tl.full((M,D),0,tl.float32)
    for w in range(0,tl.cdiv(P,N)):
        v=w*N+tl.arange(0,N)
        valid=tl.load(EV+b*P+v,v<P,other=0).to(tl.int1)
        ka=(bh*P+v[:,None])*D+d[None,:]
        k=_rn(tl.load(K+ka,v[:,None]<P,other=0.))
        val=_rn(tl.load(V+ka,v[:,None]<P,other=0.))
        idx=tl.minimum(R,tl.maximum(-R,u[:,None]+START-v[None,:]))+R
        bias=tl.load(LAG+h*(2*R+1)+idx)
        s=tl.dot(q,tl.trans(k),input_precision="tf32")*SCALE+bias
        ok=rec[:,None]&valid[None,:]
        one=l==float('inf')
        a=tl.where(one[:,None]&ok,1.,tl.exp(tl.where(ok,s-l[:,None],-float('inf'))))
        dp=tl.dot(g,tl.trans(val),input_precision="tf32")
        ds=tl.where(one[:,None],0.,a*(dp-delta[:,None]))
        ds_tc=_rn(ds*SCALE)
        dq+=tl.dot(ds_tc,k,input_precision="tf32")
        dk=tl.dot(tl.trans(ds_tc),q,input_precision="tf32")
        dv=tl.dot(tl.trans(_rn(a)),g,input_precision="tf32")
        tl.atomic_add(DK+ka,dk,mask=v[:,None]<P,sem="relaxed")
        tl.atomic_add(DV+ka,dv,mask=v[:,None]<P,sem="relaxed")
        if R>0:
            if ub*M+START-(w*N+N-1)>=R:
                tl.atomic_add(DB+h*(2*R+1)+2*R,tl.sum(tl.sum(ds,1),0),sem="relaxed")
            elif ub*M+M-1+START-w*N<=-R:
                tl.atomic_add(DB+h*(2*R+1),tl.sum(tl.sum(ds,1),0),sem="relaxed")
            else:
                for t in tl.static_range(2*R+1):
                    gb=tl.sum(tl.sum(tl.where(idx==t,ds,0.),1),0)
                    tl.atomic_add(DB+h*(2*R+1)+t,gb,sem="relaxed")
    tl.store(DQ+adr,dq,u[:,None]<U)


class _Fused(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,lag,rx,ev,start):
        b,h,c,u,d=q.shape
        p=k.shape[-2]
        r=lag.shape[-1]//2
        out=torch.empty_like(q,dtype=torch.float32)
        lse=torch.empty((b,h,c,u),device=q.device,dtype=torch.float32)
        with torch.cuda.device(q.device):
            _forward[(triton.cdiv(u,32),b*h*c)](q,k,v,lag,rx,ev,out,lse,h,c,u,p,start,
                d,r,32,64,d**-.5,num_warps=4,num_stages=2)
        ctx.save_for_backward(q,k,v,lag,rx,ev,out,lse)
        ctx.start=start
        return out.to(q.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx,g):
        q,k,v,lag,rx,ev,out,lse=ctx.saved_tensors
        b,h,c,u,d=q.shape
        p=k.shape[-2]
        r=lag.shape[-1]//2
        dq=torch.empty_like(q)
        dk,dv,db=[torch.zeros_like(x,dtype=torch.float32) for x in (k,v,lag)]
        with torch.cuda.device(q.device):
            _back[(triton.cdiv(u,32),b*h*c)](q,k,v,lag,rx,ev,out,lse,g.contiguous(),dq,dk,dv,db,
                h,c,u,p,ctx.start,d,r,32,32,d**-.5,num_warps=4,num_stages=2)
        return dq,dk.to(k.dtype),dv.to(v.dtype),db.to(lag.dtype),None,None,None


def triton_acer(q,k,v,lag,rx,ev,start):
    return _Fused.apply(*(x.contiguous() for x in (q,k,v,lag,rx,ev)),start)
