import sys
import os
from pathlib import Path
import json
import subprocess
from hashlib import sha256

import pytest
import torch
from shifted_attention.lag_vjp import ReadLag, backend_for, read_lag
from shifted_attention.config import ModelConfig
from shifted_attention.model import SRSA
from shifted_attention.train import execution_config
from shifted_attention import lag_vjp


def test_cpu_and_high_order_fallback():
    offset=torch.tensor([[0,0,1,4],[2,1,4,4]])
    table=torch.randn(3,5,dtype=torch.float64,requires_grad=True)
    assert backend_for(torch.device('cpu'))=='native'
    assert torch.equal(read_lag(table,offset),table[:,offset])
    assert torch.autograd.gradcheck(lambda v:read_lag(v,offset),table)
    # Exercise the custom boundary's native higher-order branch even without a GPU.
    assert torch.autograd.gradgradcheck(lambda v:ReadLag.apply(v,offset).square(),table)


def test_unsupported_device_or_missing_triton_selects_native_without_cuda(monkeypatch):
    # Simulate capability/version queries; exercise the selector without a CUDA allocation.
    monkeypatch.setattr(torch,'__version__','2.10.0+cu128')
    monkeypatch.setattr(torch.version,'cuda','12.8')
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'get_device_capability',lambda _: (8,0))
    monkeypatch.setattr(lag_vjp,'_kernel',lambda: None)
    backend_for.cache_clear()
    try:
        assert backend_for(torch.device('cuda:0'))=='native'
        monkeypatch.setattr(torch.cuda,'get_device_capability',lambda _: (9,0))
        backend_for.cache_clear()
        assert backend_for(torch.device('cuda:0'))=='native'
        monkeypatch.setattr(lag_vjp,'_kernel',lambda: object())
        backend_for.cache_clear()
        assert backend_for(torch.device('cuda:0'))=='triton-3.6.0-sm90'
    finally:
        backend_for.cache_clear()


def test_only_new_profile_enables_lag_and_cpu_results_are_bitwise_equal():
    torch.manual_seed(44)
    cfg=ModelConfig.fixture()
    wide=SRSA(execution_config(cfg,'wide-tiles-v1'),execution_profile='wide-tiles-v1').double()
    cand=SRSA(execution_config(cfg,'adaptive-lag-v1'),execution_profile='adaptive-lag-v1').double()
    cand.load_state_dict(wide.state_dict())
    assert not wide.adaptive_execution and cand.adaptive_execution
    assert not wide.blocks[0].channel_attention.use_lag_vjp and cand.blocks[0].channel_attention.use_lag_vjp
    v=torch.randn(1,23,4,dtype=torch.double);seen=torch.rand(1,23,4)>.2
    clock=torch.arange(23,dtype=torch.double)[None];ch=torch.ones(1,4,dtype=torch.bool)
    sel=torch.rand(1,4,3)>.5
    def evaluate(net):
        out=net(v,seen,clock,ch,reconstruction_mask=sel)
        (out['root_logits'].sum()+out['anomaly_logits'].sum()+out['reconstruction_sse']).backward()
        return [x.detach().contiguous().reshape(-1).view(torch.uint8) for x in [*out.values(),*[p.grad for p in net.parameters()]]]
    for a,b in zip(evaluate(wide),evaluate(cand),strict=True):
        assert torch.equal(a,b)


def test_probe_resumes_native_checkpoint_without_writing_it(tmp_path):
    data=os.getenv('SSTER_INTEGRATION_DATA')
    if not data:pytest.skip('requires the three-split integration data')
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    out=tmp_path/'baseline';probe=tmp_path/'probe'
    cmd=[sys.executable,'-m','shifted_attention.train','--fixture','--device','cpu','--workers','0',
         '--dataset',data,'--steps','3','--global-batch','4','--warmup','1','--interval','3','--recovery-interval','1']
    subprocess.run(cmd+['--output',str(out),'--execution-profile','wide-tiles-v1','--defer-final-evaluation'],env=env,check=True)
    snap=out/'step-000001.pt';signature=sha256(snap.read_bytes()).hexdigest()
    measure=cmd+['--output',str(probe),'--execution-profile','adaptive-lag-v1','--activation-extra-gib','6',
                 '--throughput-updates','1','--throughput-warmup','1','--throughput-from-checkpoint',str(snap)]
    subprocess.run(measure,env=env,check=True)
    report=json.loads((probe/'throughput.json').read_text())
    assert (report['start_step'],report['first_measured_step'],report['last_measured_step'],report['cursor'])==(1,3,3,12)
    assert report['ranks'][0]['eligible_lag_backend']=='native' and report['mean_seconds_per_update']>0
    assert not list(probe.glob('*.pt')) and not (probe/'complete.json').exists()
    assert sha256(snap.read_bytes()).hexdigest()==signature
    retry=subprocess.run(measure,env=env,text=True,capture_output=True)
    assert retry.returncode!=0 and 'fresh output directory' in retry.stderr
