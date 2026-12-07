"""Architecture-level contracts for the deployed and pretraining models."""
from dataclasses import asdict, replace

import pytest
import torch
from torch.nn import functional as F

from shifted_attention.config import ModelConfig
from shifted_attention.model import SRSA
from shifted_attention.evaluation.inference import Predictor


def inputs():
    torch.manual_seed(72)
    x = torch.randn(2, 19, 3)
    obs = torch.rand_like(x) > .24
    obs[1,:,2] = False
    obs[0,1] = False
    return x, obs, torch.arange(19, dtype=torch.double).expand(2,-1), obs.any(1)


def test_production_parameter_counts_and_training_only_weights():
    with torch.device("meta"):
        model = SRSA()
    assert len(model.blocks) == 8 and len({id(b) for b in model.blocks}) == 8
    assert sum(p.numel() for p in model.blocks[0].parameters()) == 7873176
    assert sum(p.numel() for p in model.parameters()) == 117868227
    assert sum(p.numel() for p in model.remove_reconstruction_head().parameters()) == 115767490


def test_channel_set_equivariance_padding_and_missing_point():
    model = SRSA(ModelConfig.fixture()).eval()
    x, obs, time, active = inputs()
    y = model(x, obs, time, active)
    order = [1,2,0]
    perm = model(x[:,:,order], obs[:,:,order], time, active[:,order])
    torch.testing.assert_close(y["root_logits"][:,order],perm["root_logits"])
    torch.testing.assert_close(y["anomaly_logits"],perm["anomaly_logits"])
    assert not y["anomaly_valid"][0,1] and not y["root_valid"][1,2]
    # Append arbitrary values under missing channels/rows. Their clock may be invalid.
    xp = F.pad(x, (0,1,0,8), value=float("nan"))
    op = F.pad(obs,(0,1,0,8),value=False)
    tp = F.pad(time,(0,8),value=float("nan"))
    rows = torch.arange(27).expand(2,-1) < 19
    padded = model(xp,op,tp,F.pad(active,(0,1)),rows)
    torch.testing.assert_close(padded["root_logits"][:,:3], y["root_logits"],atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(padded["anomaly_logits"][:,:19],y["anomaly_logits"],atol=1e-5,rtol=1e-5)


def test_no_relation_for_single_channel_but_own_time_readout_is_live():
    model = SRSA(ModelConfig.fixture()).eval()
    x, obs, time, active = inputs()
    tokens, q, _ = model.tokenize(x[:,:,:1],obs[:,:,:1],time,active[:,:1])
    h = model.encode(tokens,q,q)
    assert h[...,model.config.stream_width:].count_nonzero()==0
    assert h[...,:model.config.stream_width].abs().max()>0
    for block in model.blocks:
        assert block.channel_attention.out_proj.bias is None


def test_masked_view_cannot_copy_hidden_values_and_has_distinct_supervision():
    model = SRSA(ModelConfig.fixture()).eval()
    x, obs, time, active = inputs()
    _, q, _ = model.tokenize(x,obs,time,active)
    mask = torch.zeros_like(q)
    mask[0,0,1] = True
    predictions = []
    handle = model.reconstructor.register_forward_hook(
        lambda m,args,out: predictions.append(out.detach().clone()))
    clean = model(x,obs,time,active)
    original = model(x,obs,time,active,reconstruction_mask=mask)
    changed_x = x.clone()
    changed_x[0,8:16,0] += 100
    changed = model(changed_x,obs,time,active,reconstruction_mask=mask)
    handle.remove()
    torch.testing.assert_close(clean["root_logits"], original["root_logits"])
    torch.testing.assert_close(clean["anomaly_logits"], original["anomaly_logits"])
    torch.testing.assert_close(predictions[0],predictions[1],rtol=0,atol=0)
    assert changed["reconstruction_sse"]>original["reconstruction_sse"]
    original["reconstruction_sse"].backward()
    assert model.unpatch.weight.grad.abs().sum()>0
    assert model.tokenizer.skip.weight.grad.abs().sum()>0
    assert model.point_pool.seeds.grad is None and model.root_pool.seeds.grad is None


def test_strict_checkpoint_and_inference(tmp_path):
    cfg = ModelConfig.fixture()
    x, obs, time, active = inputs()
    model = SRSA(cfg).eval()
    old = model(x,obs,time,active)
    file = tmp_path/"good.pt"
    bundle = {"model_config":asdict(cfg),"model":model.state_dict()}
    torch.save(bundle,file)
    predictor = Predictor(file, "cpu")
    assert not predictor.model.config.aux_reconstruction
    new = predictor.model(x,obs,time,active)
    torch.testing.assert_close(old["anomaly_logits"],new["anomaly_logits"])
    del bundle["model_config"]["architecture_id"]
    torch.save(bundle,file)
    with pytest.raises(ValueError,match="architecture"):
        Predictor(file,"cpu")


@pytest.mark.parametrize("system", ("B","H192","H512","A","Kmerge"))
def test_comparison_presets_keep_clean_task_heads(system):
    cfg = ModelConfig.for_system(system)
    h = cfg.relation_heads if cfg.shifted_control else 2
    cfg = replace(cfg,blocks=1,stream_width=h*4,temporal_heads=h,relation_heads=h,readout_heads=h,route_dim=4)
    model = SRSA(cfg)
    x, obs, time, active = inputs()
    out = model(x,obs,time,active)
    (out["anomaly_logits"].sum()+out["root_logits"].sum()).backward()
    assert torch.isfinite(out["anomaly_logits"]).all()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
