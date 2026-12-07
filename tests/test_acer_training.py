"""Proof-of-reduction checks using differently sized all-rank supervised sets."""
import pytest
import torch

from shifted_attention.config import ACERConfig
from shifted_attention.profiling import forward_flops
from shifted_attention.train import diagnostic_counts, root_zlpr_sum, scaled_loss, task_weights
from shifted_attention.view_schedule import view_work


def test_zlpr_batched_matches_per_window_reference_and_is_finite_on_empty_support():
    z=torch.tensor([[1000.,-1000.,2.],[2.,99.,5.],[2.,4.,3.],[9.,8.,7.]],requires_grad=True)
    labels=torch.tensor([[0.,1.,1.],[0.,torch.nan,0.],[1.,1.,1.],[torch.nan]*3])
    valid=labels.isfinite()
    zf=torch.where(valid,z,torch.nan)
    value=root_zlpr_sum(zf,labels,valid)
    ref=z.new_zeros((),dtype=torch.float64)
    for zz,yy,mm in zip(z.double(),labels,valid):
        zero=zz.new_zeros(1)
        ref=ref+torch.logsumexp(torch.cat([zero,-zz[mm & (yy==1)]]),0)
        ref=ref+torch.logsumexp(torch.cat([zero, zz[mm & (yy==0)]]),0)
    grad=torch.autograd.grad(value,z,retain_graph=True)[0]
    torch.testing.assert_close(value.double(),ref,rtol=1e-6,atol=1e-6)
    torch.testing.assert_close(grad,torch.autograd.grad(ref,z)[0],rtol=1e-6,atol=1e-7)
    assert torch.isfinite(grad).all() and torch.all(grad[~valid]==0)
    point_ok=torch.zeros((4,7),dtype=torch.bool)
    assert diagnostic_counts((valid,point_ok)).tolist()==[3,0]


def test_six_rank_gradient_with_split_views_matches_single_global_objective():
    gen=torch.Generator().manual_seed(81)
    r=torch.randint(2,(6,4,8),generator=gen)
    y=torch.randint(2,(6,4,5),generator=gen)
    rm=torch.rand(r.shape,generator=gen)>.3
    am=torch.rand(y.shape,generator=gen)>.1
    rm[0]=False; rm[3,:,1:]=False; r[1]=0; r[5]=1; am[3]=False
    nr,na=rm.any(-1).sum(),am.sum()
    nm=torch.tensor(23)
    weights=task_weights(torch.stack([nr,na,nm]),6)
    p=torch.tensor(.3,requires_grad=True)
    xr=torch.randn(r.shape,generator=gen)
    xa=torch.randn(y.shape,generator=gen)
    rankgrads=[]
    for k in range(6):
        terms=[]
        for b in range(4):
            bsl=slice(b,b+1)
            result={"root_logits":p*xr[k,bsl],"anomaly_logits":p*xa[k,bsl]}
            loss,_=scaled_loss(result,dict(R=r[k,bsl],Y=y[k,bsl]),(rm[k,bsl],am[k,bsl]),weights[:2])
            terms.append(loss)
            if k*4+b<23:
                terms.append((p-(k*4+b)/24)**2 * weights[2])
        rankgrads.append(torch.autograd.grad(sum(terms),p)[0])
    flat=lambda x:x.flatten(0,1)
    root=root_zlpr_sum(flat(p*xr),flat(r),flat(rm))/nr
    ad=torch.nn.functional.binary_cross_entropy_with_logits((p*xa)[am],y[am].float())
    aux=(p-torch.arange(23)/24).square().mean()
    expected=torch.autograd.grad(root+ad+aux,p)[0]
    torch.testing.assert_close(torch.stack(rankgrads).mean(),expected)


@pytest.mark.parametrize("length",[2048,4096,8192])
def test_clean_and_damaged_work_are_distinct(length):
    cfg=ACERConfig(); d=cfg.final_width; n=128; w=cfg.patch_width; p=length//w
    cost=forward_flops(cfg,1,length,n,selected_patches=7)
    assert cost['root_readout']==22*n*p*d*d+4*p*d*d+4*n*p*p*d+2*n*p*d
    assert cost['auxiliary_decoder']==7*(4*d*d+2*d*w)
    assert cost['joint']==cost['total']+cost['auxiliary']
    # Splitting a view repeats tokenizer work, not supervised diagnostic heads.
    v=view_work(cfg,length,n)
    assert v['clean']+v['masked']==v['joint']+cost['tokenizer']
