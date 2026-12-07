"""Independent dense forward/autograd oracle for the production tiled SRSA."""
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from shifted_attention.config import ModelConfig
from shifted_attention.srsa import SoftRoutedChannelAttention, _RouteLME, _mix_tile


def _safe_softmax(x, mask, dim):
    filled = x.masked_fill(~mask, -torch.inf)
    filled = torch.where(mask.any(dim,keepdim=True), filled, 0.0)
    return filled.softmax(dim).masked_fill(~mask,0.0)


def _dense(layer, z, c, queries, visible):
    """Reference: operating on all sources, slots and times, no tile helpers."""
    b,n,p,s = z.shape
    h,k,e = layer.heads,layer.slots,layer.head_dim
    def heads(x):
        return x.reshape(b,n,p,h,e).permute(0,3,1,2,4)
    q,key = heads(layer.q_proj(z)), heads(layer.k_proj(z))
    value = heads(layer.v_proj(torch.cat((z,layer.value_norm(c)),dim=-1)))
    if k > 1:
        def routes(x):
            return x.reshape(b,n,p,h,k,-1).permute(0,3,4,1,2,5)
        rq,rk = routes(layer.route_q(z)),routes(layer.route_k(z))
    else:
        rq,rk = q.unsqueeze(2),key.unsqueeze(2)
    t = F.softplus(layer.theta) + layer.tau_min
    affinity = torch.einsum("bhkiud,bhkjud->bhkiju",rq,rk) / rq.size(-1)**.5
    other = ~torch.eye(n,device=z.device,dtype=torch.bool)
    both = (visible[:,:,None] & visible[:,None,:] & other[None,:,:,None])[:,None,None]
    overlap = both.any(-1)
    temp = t[None,:,:,None,None,None]
    scaled = (affinity * temp).masked_fill(~both,-torch.inf)
    scaled = torch.where(overlap[...,None],scaled,0.)
    route = (torch.logsumexp(scaled,-1) - both.sum(-1).clamp_min(1).to(z.dtype).log()) / temp[...,0]
    donor = overlap[...,None] & visible[:,None,None,None]
    weights = _safe_softmax(route[...,None],donor,-2)
    memory_k = torch.einsum("bhkijv,bhjve->bhikve",weights,key)
    memory_v = torch.einsum("bhkijv,bhjve->bhikve",weights,value)
    if layer.merge_slots:
        memory_k = memory_k.mean(3,keepdim=True)
        memory_v = memory_v.mean(3,keepdim=True)
    times = torch.arange(p,device=z.device)
    lag = (times[:,None]-times).clamp(-layer.radius,layer.radius)+layer.radius
    dot = torch.einsum("bhipe,bhikve->bhipkv",q,memory_k)/e**.5
    logit = dot + layer.lag_bias[:,lag][None,:,None,:,None,:]
    lives = donor[:,0,0].any(-2)[:,None,:,None,None]
    soft = _safe_softmax(logit.flatten(-2),lives.expand_as(logit).flatten(-2),-1).reshape_as(logit)
    read = torch.einsum("bhipkv,bhikve->bhipe",soft,memory_v)
    out = layer.out_proj(read.transpose(1,2).transpose(2,3).flatten(-2) * layer.gate_proj(z).sigmoid())
    return torch.where(queries[...,None],out,0.0)


def _cfg(**kw):
    return replace(ModelConfig.fixture(),channel_chunk_size=2,source_chunk_size=3,time_chunk_size=3,**kw)


@pytest.mark.parametrize("slots,system,remat",[(1,"F",False),(2,"F",True),(2,"Kmerge",True)])
def test_full_dense_agreement_all_gradients(slots,system,remat):
    torch.manual_seed(14)
    layer = SoftRoutedChannelAttention(_cfg(route_slots=slots,system=system,checkpoint_blocks=remat)).double()
    z,c = [torch.randn(2,5,7,16,dtype=torch.double,requires_grad=True) for _ in range(2)]
    query = torch.rand(2,5,7) > .18
    source = query & (torch.rand(2,5,7) > .28)
    source[1,0] = False
    with torch.no_grad():
        layer.lag_bias.uniform_(-.4,.4)
    actual, gold = layer(z,c,query,source), _dense(layer,z,c,query,source)
    torch.testing.assert_close(actual,gold,rtol=1e-10,atol=2e-11)
    params = (z,c,*layer.parameters())
    upstream = torch.randn_like(actual)
    ga = torch.autograd.grad(actual,params,grad_outputs=upstream)
    gg = torch.autograd.grad(gold,params,grad_outputs=upstream)
    for observed, expected in zip(ga,gg):
        torch.testing.assert_close(observed,expected,rtol=2e-9,atol=1e-10)


@pytest.mark.parametrize("n,all_missing",[(1,False),(3,True)])
def test_empty_donor_rows_and_ddp_connectivity(n,all_missing):
    layer = SoftRoutedChannelAttention(_cfg())
    z = torch.randn(2,n,5,16,requires_grad=True)
    c = torch.randn_like(z,requires_grad=True)
    v = torch.full((2,n,5),not all_missing)
    out = layer(z,c,v,v)
    assert torch.count_nonzero(out) == 0
    out.sum().backward()
    for param in (*layer.parameters(),z,c):
        assert param.grad is not None and torch.count_nonzero(param.grad) == 0


def test_permutation_masked_queries_and_outside_window():
    torch.manual_seed(8)
    layer = SoftRoutedChannelAttention(_cfg()).eval().double()
    z,c = [torch.randn(1,4,5,16,dtype=torch.double) for _ in range(2)]
    src = torch.tensor([[[1,1,0,0,0],[1,0,1,0,0],[1,1,0,0,0],[0,0,0,0,1]]],dtype=torch.bool)
    query = src.clone()
    query[0,0,3] = True
    expected = layer(z,c,query,src)
    assert expected[0,0,3].abs().sum() > 0 and expected[0,3].count_nonzero() == 0
    perm = [1,3,0,2]
    torch.testing.assert_close(layer(z[:,perm],c[:,perm],query[:,perm],src[:,perm]),expected[:,perm])
    zp, cp = [F.pad(a,(0,0,0,2,0,2),value=100) for a in (z,c)]
    vp,sp = [F.pad(a,(0,2,0,2)) for a in (query,src)]
    torch.testing.assert_close(layer(zp,cp,vp,sp)[:,:4,:5],expected)


def test_conditional_route_underflow():
    scores = torch.tensor([0.,-1000.]).reshape(1,1,1,1,2).requires_grad_()
    assert scores.softmax(-1)[...,1].item() == 0
    pair = torch.ones(1,1,2,dtype=torch.bool)
    live = torch.tensor([[[False,True]]])
    kv = torch.tensor([[[[[30.,40.],[2.,3.]]]]],requires_grad=True)
    _,mass,num = _mix_tile(scores,pair,live,kv)
    output = (num/mass).flatten()
    torch.testing.assert_close(output,torch.tensor([2.,3.]))
    output.sum().backward()
    torch.testing.assert_close(kv.grad.flatten(),torch.tensor([0.,0.,1.,1.]))


@pytest.mark.parametrize("slots",[1,2])
def test_diagnostics_match_eligible_pairs_and_dense_softmax(slots):
    torch.manual_seed(13)
    layer = SoftRoutedChannelAttention(_cfg(route_slots=slots)).double()
    z = torch.randn(1,4,5,16,dtype=torch.double)
    s = torch.tensor([[[1,1,1,0,0],[1,1,0,1,0],[0,1,0,1,0],[0,0,0,0,1]]],dtype=torch.bool)
    got = layer.route_weights(z,s)
    common = (s[:,:,None,:] & s[:,None,:,:]).sum(-1)
    eligible = (common > 0) & ~torch.eye(4,dtype=torch.bool)
    torch.testing.assert_close(got["common_visible_count"],common)
    torch.testing.assert_close(got["pair_valid"],eligible)
    torch.testing.assert_close(got["candidate_count"],eligible.sum(-1))
    h,d = layer.heads,layer.route_dim
    def projected(proj):
        return proj(z).reshape(1,4,5,h,slots,d).permute(0,3,4,1,2,5)
    q = projected(layer.route_q if slots > 1 else layer.q_proj)
    key = projected(layer.route_k if slots > 1 else layer.k_proj)
    t = (F.softplus(layer.theta) + layer.tau_min)[None,:,:,None,None,None]
    logits = torch.einsum("bhkipd,bhkjpd->bhkijp",q,key) * t / d**.5
    allowed = (s[:,:,None,:] & s[:,None,:,:])[:,None,None]
    score = (logits.masked_fill(~allowed,-torch.inf).logsumexp(-1)
             - common.clamp_min(1).to(z.dtype)[:,None,None].log()) / t[...,0]
    expected = _safe_softmax(score,eligible[:,None,None],-1)
    torch.testing.assert_close(got["weights"],expected)
    assert not got["weights"].requires_grad


def test_lme_numerical_gradient_inverse_temperature():
    torch.manual_seed(17)
    rq = torch.randn(1,1,2,3,2,2,dtype=torch.double,requires_grad=True)
    rk = torch.randn_like(rq,requires_grad=True)
    t = torch.tensor([[.100001,4.99999]],dtype=torch.double,requires_grad=True)
    mask = torch.tensor([[[True,False],[False,True],[True,True]]])
    different = torch.tensor([[False,True],[True,False]])
    assert torch.autograd.gradcheck(lambda q,k,temp:_RouteLME.apply(q,k,mask,mask.flip(1),different,temp,2)[0],
                                    (rq,rk,t),fast_mode=True)


def test_cpu_bf16_masks_and_gradients():
    torch.manual_seed(2)
    layer = SoftRoutedChannelAttention(_cfg())
    z,c = [torch.randn(1,4,7,16,requires_grad=True) for _ in range(2)]
    visible = torch.rand(1,4,7) > .25
    with torch.amp.autocast("cpu",dtype=torch.bfloat16):
        y = layer(z,c,visible,visible)
    assert y.dtype == torch.float32
    y.square().mean().backward()
    for param in (*layer.parameters(),z,c):
        assert torch.isfinite(param.grad).all()
