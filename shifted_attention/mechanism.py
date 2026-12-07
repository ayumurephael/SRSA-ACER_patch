"""Opt-in SRSA routing probes on a fixed batch; ordinary forward installs no hooks."""
import torch
from torch.nn import functional as F

from .srsa import SoftRoutedChannelAttention


def _masked(logits, mask, axis):
    scores = logits.masked_fill(~mask, -torch.inf)
    scores = torch.where(mask.any(axis, keepdim=True), scores, 0.0)
    return scores.softmax(axis).masked_fill(~mask, 0.0)


def _distribution(x, threshold=None):
    x = x.flatten().double()
    result = {"count": x.numel(), "mean": None, "median": None}
    if x.numel():
        result.update(mean=x.mean().item(),median=x.quantile(.5).item())
    if threshold is not None:
        below = (x < threshold).sum().item()
        result.update(count_below_threshold=below,
                      fraction_below_threshold=below/x.numel() if x.numel() else None,
                      threshold=threshold)
    return result


@torch.no_grad()
def dense_relation(layer, z, c_prev, query, source, *, diagnostics=False, include_weights=False):
    """Independent reference scoring one receiver at a time; valid for small held-out batches.

    Slot TV uses only identifiable (at least two eligible donors) head/receiver
    rows. Local slot TV uses only source patches with two currently visible donors.
    """
    b,n,p,s = z.shape
    h,k,e = layer.heads,layer.slots,layer.head_dim
    def heads(x):
        return x.reshape(b,n,p,h,e).permute(0,3,1,2,4)
    q, key = heads(layer.q_proj(z)), heads(layer.k_proj(z))
    value = heads(layer.v_proj(torch.cat((z,layer.value_norm(c_prev)),-1)))
    gates = heads(layer.gate_proj(z)).sigmoid()
    if k == 1:
        rq,rk = q.unsqueeze(2),key.unsqueeze(2)
    else:
        def routes(x):
            return x.reshape(b,n,p,h,k,layer.route_dim).permute(0,3,4,1,2,5)
        rq,rk = routes(layer.route_q(z)),routes(layer.route_k(z))
    temp = (F.softplus(layer.theta) + layer.tau_min)[None,:,:,None,None]
    ts = torch.arange(p,device=z.device)
    offsets = ts[:,None]-ts[None,:]
    ids = offsets.clamp(-layer.radius,layer.radius) + layer.radius
    gate_values, global_tv, local_tv, entropies, raw = [],[],[],[],[]
    candidate_counts, local_counts, overlap_counts = [],[],[]
    lag_sum = z.new_zeros((h, 5))
    query_total = 0
    output = []
    for i in range(n):
        overlap = source[:,i,None] & source
        overlap[:,i] = False
        pair = overlap.any(-1)
        affinity = torch.einsum("bhkpd,bhkjpd->bhkjp",rq[:,:,:,i],rk) * layer.route_dim**-.5
        scaled = (affinity * temp).masked_fill(~overlap[:,None,None],-torch.inf)
        safe = torch.where(pair[:,None,None,:,None],scaled,0.0)
        score = (safe.logsumexp(-1) - overlap.sum(-1).clamp_min(1).to(z.dtype)[:,None,None].log()) / temp[...,0]
        donors = pair[:,:,None] & source
        weights = _masked(score[...,None],donors[:,None,None],-2)
        km = torch.einsum("bhkjp,bhjpe->bhkpe",weights,key)
        vm = torch.einsum("bhkjp,bhjpe->bhkpe",weights,value)
        if layer.merge_slots:
            km, vm = km.mean(2,keepdim=True),vm.mean(2,keepdim=True)
        logits = torch.einsum("bhue,bhkve->bhukv",q[:,:,i],km) * e**-.5
        logits = logits + layer.lag_bias[:,ids][None,:,:,None,:]
        allowed = query[:,i,:,None] & donors.any(1)[:,None,:]
        prob = _masked(logits.flatten(-2),allowed[:,None,:,None,:].expand_as(logits).flatten(-2),-1)
        prob = prob.reshape_as(logits)
        out = torch.einsum("bhukv,bhkve->bhue",prob,vm)
        output.append(gates[:,:,i] * out)
        if not diagnostics:
            continue
        g = _masked(score,pair[:,None,None],-1)
        if include_weights:
            raw.append(g.cpu())
        receiver = query[:,i].any(-1)
        num = pair.sum(-1)
        live = donors.sum(1)
        src_times = receiver[:,None] & query.any(1)
        candidate_counts.append(num[receiver])
        local_counts.append(live[src_times])
        possible = receiver[:,None] & query.any(-1)
        possible[:,i] = False
        overlap_counts.append(overlap.sum(-1)[possible])
        entropy = -torch.special.xlogy(g,g).sum(-1)
        entropies.append(entropy[num[:,None,None].expand_as(entropy)>0])
        if k == 2:
            tv = .5*(g[:,:,0]-g[:,:,1]).abs().sum(-1)
            global_tv.append(tv[num[:,None].expand_as(tv)>=2])
            tv = .5*(weights[:,:,0]-weights[:,:,1]).abs().sum(-2)
            local_tv.append(tv[((live>=2)&src_times)[:,None].expand_as(tv)])
        active = query[:,i] & donors.any(1).any(-1,keepdim=True)
        query_total += active.sum()
        gate_values.append(gates[:,:,i][active[:,None,:,None].expand_as(gates[:,:,i])])
        att = prob.sum(-2)
        for j, subset in enumerate((offsets>0, offsets==0, offsets<0,
                                    offsets>layer.radius, offsets< -layer.radius)):
            lag_sum[:,j] += (att * subset).sum((0,2,3))
    full = torch.stack(output,2).permute(0,2,3,1,4).reshape_as(z)
    full = torch.where(query[...,None],layer.out_proj(full),0.0)
    if not diagnostics:
        return full
    def histogram(parts):
        all_values = torch.cat(parts)
        labels, counts = torch.unique(all_values,return_counts=True)
        return {str(int(x)):int(y) for x,y in zip(labels,counts)}
    all_local = torch.cat(local_counts)
    denom = int(query_total)
    result = dict(candidate_count_histogram=histogram(candidate_counts),
                  jointly_visible_patch_count_histogram=histogram(overlap_counts),
                  local_candidate_count_histogram=histogram(local_counts),
                  local_two_donor_fraction=(all_local>=2).double().mean().item() if all_local.numel() else None,
                  entropy_nats=_distribution(torch.cat(entropies)),
                  gate_on_nonempty_reads=_distribution(torch.cat(gate_values)),
                  inverse_temperatures=temp[0,:,:,0,0].cpu().tolist(),
                  lag_logit_bias=layer.lag_bias.cpu().tolist(),
                  valid_queries_per_head=denom, lag_mass_order=["past","same","future","past_gt_R","future_gt_R"],
                  lag_mass_per_head=(lag_sum/denom).cpu().tolist() if denom else None)
    if k == 2:
        result["global_identifiable_slot_tv"] = _distribution(torch.cat(global_tv),.05)
        result["conditional_identifiable_slot_tv"] = _distribution(torch.cat(local_tv),.05)
    if raw:
        result["G_BHKij"] = torch.stack(raw,dim=3).tolist()
    return full, result


@torch.inference_mode()
def probe_batch(model, batch, layers=None, *, include_weights=False):
    """Observe the real normalized clean-view inputs of selected encoder blocks."""
    ids = list(range(len(model.blocks))) if layers is None else list(layers)
    if not ids or len(set(ids)) != len(ids) or any(i<0 or i>=len(model.blocks) for i in ids):
        raise ValueError("Select distinct valid zero-based encoder layers")
    handles, results = [], {}
    def hook_for(index):
        def collect(module,args):
            _, report = dense_relation(module,*args,diagnostics=True,include_weights=include_weights)
            results[str(index)] = report
        return collect
    try:
        for i in ids:
            layer = model.blocks[i].channel_attention
            if not isinstance(layer,SoftRoutedChannelAttention):
                raise ValueError("Slot diagnostics require a soft-routed system (F, A or Kmerge)")
            handles.append(layer.register_forward_pre_hook(hook_for(i)))
        keys = ("values","observed","time","channel_valid","row_valid")
        model(*(batch[k] for k in keys))
    finally:
        for handle in handles:
            handle.remove()
    return dict(view="clean",weight_axes="B,H,K,target_channel,source_channel",
                denominators="global TV: head/receiver with at least 2 eligible donors; local TV: head/receiver/source-patch with at least 2 currently visible donors; local candidate histogram: receiver with any valid patch and source patch with any valid channel", layers=results)
