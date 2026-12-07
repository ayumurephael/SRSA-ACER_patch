"""Dual-stream Soft-Routed Spatiotemporal Attention for RCA and TSAD."""
import math

from dataclasses import replace

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .attention import MultiHeadAttention, ShiftedChannelAttention, StateLinear, masked_rows
from .config import ModelConfig, ACERConfig, SlotACERConfig
from .srsa import SoftRoutedChannelAttention
from .activation_policy import activation_policy


class CorrectedProjection(nn.Module):
    """An affine map plus an initially zero learned nonlinear correction."""
    def __init__(self, in_features, out_features, linear_only=False):
        super().__init__()
        self.skip = StateLinear(in_features, out_features)
        self.hidden = None if linear_only else StateLinear(in_features, out_features)
        self.correction = None if linear_only else StateLinear(out_features, out_features)

    def forward(self, x):
        base = self.skip(x)
        if self.correction is None:
            return base
        return base + self.correction(F.gelu(self.hidden(x)))


def feed_forward(dim, bias=True):
    return nn.Sequential(StateLinear(dim, dim * 4, bias=bias), nn.GELU(),
                         StateLinear(dim * 4, dim, bias=bias))


def patch_positions(time, row_valid, patch_width, dim):
    # FP64 subtraction before reduction prevents loss of precision at large epochs.
    clock = time.double()
    delta = clock[:, 1:] - clock[:, :-1]
    good = row_valid[:, 1:] & row_valid[:, :-1] & (delta > 0)
    if clock.shape[1] == 1:
        step = torch.ones_like(clock[:, 0])
    else:
        ordered = torch.sort(torch.where(good, delta, torch.inf), dim=-1).values
        count = good.sum(dim=-1, keepdim=True)
        lo = ordered.gather(1, ((count - 1).clamp_min(0) // 2))
        hi = ordered.gather(1, (count // 2))
        step = torch.where(count > 0, (lo + hi) / 2, 1.0).squeeze(1)
    relative = torch.where(row_valid, clock - clock[:, :1], 0.0)
    patch_time = relative.unflatten(-1, (-1, patch_width)).sum(dim=-1)
    n = row_valid.unflatten(-1, (-1, patch_width)).sum(dim=-1).clamp_min(1)
    pos = patch_time / (n * patch_width * step[:, None])
    k = torch.arange(0, dim, 2, device=time.device, dtype=torch.float64)
    phase = pos[:, :, None] * torch.exp(k * (-math.log(10000.0) / dim))
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)


class DualStreamBlock(nn.Module):
    def __init__(self, cfg, *, use_lag_vjp=False):
        super().__init__()
        s = cfg.stream_width
        self.time_norm = nn.LayerNorm(s)
        self.time_attention = MultiHeadAttention(s, cfg.temporal_heads,
                                                 gauge_fix_key_bias=isinstance(cfg, ACERConfig))
        self.channel_norm = nn.LayerNorm(s)
        self.channel_attention = (ShiftedChannelAttention(cfg) if cfg.shifted_control
                                  else SoftRoutedChannelAttention(cfg, use_lag_vjp=use_lag_vjp))
        self.t_ff_norm = nn.LayerNorm(s)
        self.c_ff_norm = nn.LayerNorm(s, bias=False)
        self.t_ff = feed_forward(s)
        self.c_ff = feed_forward(s, bias=False)

    def forward(self, temporal, relational, query_valid, source_visible, tile_remat=None):
        time_input = self.time_norm(temporal).flatten(0, 1)
        query = query_valid.flatten(0, 1)
        source = source_visible.flatten(0, 1)
        context = self.time_attention(time_input, time_input, source, query)
        a = masked_rows(temporal + context.reshape_as(temporal), query_valid)
        args = (self.channel_norm(a), relational, query_valid, source_visible)
        evidence = (self.channel_attention(*args, tile_remat=tile_remat)
                    if isinstance(self.channel_attention, SoftRoutedChannelAttention)
                    else self.channel_attention(*args))
        b = masked_rows(relational + evidence, query_valid)
        temporal = masked_rows(a + self.t_ff(self.t_ff_norm(a)), query_valid)
        relational = masked_rows(b + self.c_ff(self.c_ff_norm(b)), query_valid)
        return temporal, relational


class SeedPool(nn.Module):
    """Shared learned seeds; the whole residual path vanishes on empty sets."""
    def __init__(self, dim, heads, seeds, source_chunk=None, *, gauge_fix_key_bias=False):
        super().__init__()
        self.seeds = nn.Parameter(torch.empty(seeds, dim))
        nn.init.normal_(self.seeds, std=0.02)
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.ff_norm = nn.LayerNorm(dim)
        self.attention = MultiHeadAttention(dim, heads, gauge_fix_key_bias=gauge_fix_key_bias)
        self.ff = feed_forward(dim)
        self.source_chunk = source_chunk

    def forward(self, memory, valid):
        seed = self.seeds.unsqueeze(0).expand(memory.shape[0], -1, -1)
        # Match residual dtype to the surrounding features under mixed precision.
        seed = seed.to(memory.dtype)
        query_ok = valid.any(dim=-1, keepdim=True).expand(-1, seed.shape[1])
        a = seed + self.attention(self.q_norm(seed), self.kv_norm(memory), valid,
                                  query_ok, self.source_chunk)
        return masked_rows(a + self.ff(self.ff_norm(a)), query_ok)


class SRSA(nn.Module):
    def __init__(self, config=None, *, activation_extra_gib=0, execution_profile=None):
        super().__init__()
        self.config = cfg = config or ModelConfig()
        if activation_extra_gib < 0:
            raise ValueError('activation_extra_gib must be nonnegative')
        self.activation_extra_gib = activation_extra_gib
        if execution_profile not in (None, "recipe", "wide-tiles-v1", "adaptive-remat-v1", "adaptive-lag-v1"):
            raise ValueError("Unrecognized model execution profile")
        self.adaptive_execution = (activation_extra_gib > 0 if execution_profile is None else
                                   execution_profile in ("adaptive-remat-v1", "adaptive-lag-v1"))
        if not self.adaptive_execution and activation_extra_gib:
            raise ValueError("Memory budgets require an adaptive execution profile")
        use_lag_vjp = execution_profile == "adaptive-lag-v1"
        w, s, d = cfg.patch_width, cfg.stream_width, cfg.final_width
        self.tokenizer = CorrectedProjection(3*w, s)
        self.blocks = nn.ModuleList(DualStreamBlock(cfg, use_lag_vjp=use_lag_vjp) for _ in range(cfg.blocks))
        self.t_final = nn.LayerNorm(s)
        self.c_final = nn.LayerNorm(s, bias=False)
        self._build_heads(cfg, s, d, w)
        self._initialize()

    def _build_heads(self, cfg, s, d, w):
        self.root_pool = SeedPool(d, cfg.readout_heads, cfg.root_seeds)
        self.root_compress = CorrectedProjection(cfg.root_seeds*d, d)
        self.root_norm = nn.LayerNorm(d)
        self.root_self = MultiHeadAttention(d, cfg.readout_heads)
        self.root_score = nn.Sequential(nn.LayerNorm(d), StateLinear(d, 1))
        self.unpatch = StateLinear(d, w*d)
        self.point_pool = SeedPool(d, cfg.readout_heads, cfg.point_seeds, cfg.source_chunk_size)
        self.point_compress = CorrectedProjection(cfg.point_seeds*d, d)
        self.point_score = nn.Sequential(nn.LayerNorm(d), StateLinear(d, 1))
        if cfg.aux_reconstruction:
            self.mask_embedding = nn.Parameter(torch.empty(s))
            nn.init.normal_(self.mask_embedding,std=.02)
            self.reconstructor = nn.Sequential(StateLinear(d,d), nn.GELU(), StateLinear(d,d),
                                              nn.GELU(), StateLinear(d,1))

    def _initialize(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for m in self.modules():
            if isinstance(m, CorrectedProjection) and m.correction is not None:
                nn.init.zeros_(m.correction.weight)
                nn.init.zeros_(m.correction.bias)

    def remove_reconstruction_head(self):
        """Convert a strictly loaded training model into the clean diagnostic model."""
        if self.config.aux_reconstruction:
            del self.mask_embedding, self.reconstructor
            self.config = replace(self.config, aux_reconstruction=False)
        return self

    def decay_parameter_groups(self, weight_decay):
        """Decoupled decay applies only to affine projection/FFN weights."""
        decay_ids = {id(m.weight) for m in self.modules() if isinstance(m, nn.Linear)}
        return [
            {"params": [p for p in self.parameters() if p.requires_grad and id(p) in decay_ids],
             "weight_decay": weight_decay},
            {"params": [p for p in self.parameters() if p.requires_grad and id(p) not in decay_ids],
             "weight_decay": 0.0},
        ]

    def tokenize(self, values, observed, time, channel_valid, row_valid=None):
        tokens, valid, observed_padded, _ = self._tokenize_with_positions(
            values, observed, time, channel_valid, row_valid)
        return tokens, valid, observed_padded

    def _tokenize_with_positions(self, values, observed, time, channel_valid, row_valid):
        if values.ndim != 3 or min(values.shape) < 1 or observed.shape != values.shape:
            raise ValueError("Expected nonempty values and observed tensors [batch,time,channel].")
        b, t, c = values.shape
        if time.shape != (b,t) or channel_valid.shape != (b,c):
            raise ValueError("Time and channel masks must match observation axes.")
        if row_valid is None:
            row_valid = torch.ones((b, t), dtype=torch.bool, device=values.device)
        if row_valid.shape != (b,t):
            raise ValueError("row_valid must have shape [batch,time].")
        w = self.config.patch_width
        pad = (-t) % w
        rows = F.pad(row_valid.bool(), (0,pad))
        obs = observed.bool() & channel_valid.bool()[:, None, :] & row_valid.bool()[:, :, None]
        clean = torch.where(obs, values, 0.0)
        x_patch = F.pad(clean.transpose(1, 2), (0,pad)).unflatten(-1, (-1,w))
        observed_padded = F.pad(obs.transpose(1, 2), (0,pad))
        obs_patch = observed_padded.unflatten(-1, (-1,w))
        valid = obs_patch.any(dim=-1)
        row_patch = rows.unflatten(-1, (-1,w))[:,None].expand_as(obs_patch)
        patch_input = torch.cat((x_patch, obs_patch.to(clean.dtype), row_patch.to(clean.dtype)), dim=-1)
        z = self.tokenizer(patch_input)
        pos = patch_positions(F.pad(time, (0,pad)), rows, w, z.shape[-1])
        return masked_rows(z + pos[:, None].to(z.dtype), valid), valid, observed_padded, pos

    def _run(self, fn, *args, rematerialize):
        if rematerialize and self.training and torch.is_grad_enabled():
            # These blocks and decoders are deterministic. Mask draws occur in the trainer.
            return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=not self.adaptive_execution)
        return fn(*args)

    def encode(self, tokens, query_valid, source_visible):
        policy = activation_policy(self.config, *query_valid.shape, self.activation_extra_gib)
        temporal, relational = tokens, torch.zeros_like(tokens)
        for block in self.blocks:
            temporal, relational = self._run(block, temporal, relational, query_valid, source_visible, policy.tile,
                                              rematerialize=policy.block)
        return masked_rows(torch.cat((self.t_final(temporal), self.c_final(relational)), dim=-1), query_valid)

    def root_head(self, encoded, valid):
        b, c, p, d = encoded.shape
        present = valid.any(dim=-1)
        pooled = self.root_pool(encoded.reshape(b*c, p, d), valid.reshape(b*c, p))
        u = masked_rows(self.root_compress(pooled.reshape(b,c,-1)), present)
        z = self.root_norm(u)
        summary = u + self.root_self(z,z,present,present,self.config.source_chunk_size)
        logits = self.root_score(summary).squeeze(-1)
        return torch.where(present, logits, 0.0), present

    def _point_chunk(self, encoded, observed):
        b,c,p,d = encoded.shape
        w = self.config.patch_width
        projected = self.unpatch(encoded)
        points = projected.reshape(b,c,p,w,d)
        features = points.reshape(b,c,p*w,d).transpose(1,2).reshape(b*p*w,c,d)
        valid = observed.transpose(1,2).reshape(b*p*w,c)
        pooled = self.point_pool(features, valid)
        summarised = self.point_compress(pooled.flatten(1))
        logits = self.point_score(summarised).reshape(b,p*w)
        return torch.where(valid.any(-1).reshape(b,p*w), logits, 0.0)

    def _reconstruction_sum(self,tokens,valid,selected,values,observed_pad,time,row_valid,pos):
        if selected.shape != valid.shape or selected.dtype != torch.bool:
            raise ValueError("reconstruction mask must be boolean [B,C,P]")
        selected = selected & valid
        w = self.config.patch_width
        pad = (-values.shape[1]) % w
        if (pos is None or (torch.is_grad_enabled() and time.requires_grad)
                or (row_valid is not None and row_valid.dtype != torch.bool)):
            # Use the original graph for differentiable clocks or noncanonical row masks.
            rows = torch.ones_like(time,dtype=torch.bool) if row_valid is None else row_valid
            pos = patch_positions(F.pad(time,(0,pad)),F.pad(rows,(0,pad)),w,tokens.shape[-1])
        masked = (pos[:,None].to(tokens.dtype) + self.mask_embedding.to(tokens.dtype))
        memory = self.encode(torch.where(selected[...,None],masked,tokens), valid, valid & ~selected)[selected]
        observed = observed_pad.unflatten(-1,(-1,w))[selected]
        target = F.pad(values.transpose(1,2),(0,pad)).unflatten(-1,(-1,w))[selected]
        def reconstruct(x,y,measured):
            prediction = self._reconstruct_tokens(x)
            accum_type = torch.float64 if prediction.dtype == torch.float64 else torch.float32
            residual = prediction.to(accum_type) - torch.where(measured,y,0.0).to(accum_type)
            return torch.where(measured,residual.square(),0.).sum()
        stride = self.config.patch_chunk_size * valid.shape[1]
        policy = activation_policy(self.config, *valid.shape, self.activation_extra_gib)
        # A zero-length slice still connects all auxiliary parameters to DDP.
        terms = [self._run(reconstruct,memory[i:i+stride],target[i:i+stride],observed[i:i+stride],
                           rematerialize=policy.decoder)
                 for i in range(0,max(1,len(memory)),stride)]
        return torch.stack(terms).sum()

    def _reconstruct_tokens(self,x):
        points = self.unpatch(x).reshape(-1,self.config.patch_width,self.config.final_width)
        return self.reconstructor(points).squeeze(-1)

    def forward(self, values, observed, time, channel_valid, row_valid=None, reconstruction_mask=None, *, reconstruction_only=False):
        """Return logits and validity. Invalid logits are neutral placeholders.

        For scores use where(valid, sigmoid(logits), 0), preserving all benchmark
        rows and eligible candidates. time is the physical clock, not a row index.
        """
        if self.adaptive_execution:
            tokens, valid, observed_pad, pos = self._tokenize_with_positions(
                values, observed, time, channel_valid, row_valid)
        else:
            tokens, valid, observed_pad = self.tokenize(values, observed, time, channel_valid, row_valid)
            pos = None
        if reconstruction_only:
            if reconstruction_mask is None or not self.config.aux_reconstruction:
                raise ValueError("a masked-only view requires a reconstruction mask and head")
            return {"reconstruction_sse": self._reconstruction_sum(
                tokens, valid, reconstruction_mask, values, observed_pad, time, row_valid, pos)}
        encoded = self.encode(tokens, valid, valid)
        policy = activation_policy(self.config, *valid.shape, self.activation_extra_gib)
        root_logits, root_valid = self.root_head(encoded, valid)
        w, chunk = self.config.patch_width, self.config.patch_chunk_size
        point_scores = []
        for start in range(0, encoded.shape[2], chunk):
            stop = min(start + chunk, encoded.shape[2])
            point_scores.append(self._run(self._point_chunk, encoded[:,:,start:stop],
                                          observed_pad[:,:,start*w:stop*w],
                                          rematerialize=policy.decoder))
        t = values.shape[1]
        output = {"root_logits": root_logits, "root_valid": root_valid,
                "anomaly_logits": torch.cat(point_scores, dim=-1)[:, :t],
                "anomaly_valid": observed_pad.any(dim=1)[:, :t]}
        if reconstruction_mask is not None:
            if not self.config.aux_reconstruction:
                raise ValueError("the reconstruction control must be enabled in ModelConfig")
            output["reconstruction_sse"] = self._reconstruction_sum(
                tokens, valid, reconstruction_mask, values, observed_pad, time, row_valid, pos)
        return output


# The platform's existing training and benchmark adapters import this name.
ShiftedAttentionModel = SRSA


def masked_logmeanexp(logits, valid, inverse_temperature=1.):
    """Smooth maximum on supported patches. Empty support: constant zero, zero VJP."""
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    n = valid.sum(-1)
    safe = valid | ((n == 0).unsqueeze(-1) & (torch.arange(valid.shape[-1], device=valid.device)==0))
    s = torch.where(valid, logits, 0.).to(dtype).mul(inverse_temperature)
    z = (s.masked_fill(~safe, -torch.inf).logsumexp(-1) - n.clamp_min(1).to(dtype).log()) / inverse_temperature
    return torch.where(n > 0, z, 0.), n > 0


class SRSAACER(SRSA):
    """Dual-stream encoder with system evidence and conditional patch-to-root readout."""
    def __init__(self, config=None, **kwargs):
        cfg = SlotACERConfig() if config is None else config
        if not isinstance(cfg, ACERConfig):
            raise ValueError("SRSAACER requires an ACERConfig")
        super().__init__(cfg, **kwargs)

    def _build_heads(self,cfg,s,d,w):
        self.evidence_pool = SeedPool(d,cfg.readout_heads,cfg.point_seeds,gauge_fix_key_bias=True)
        self.evidence_compress = CorrectedProjection(cfg.point_seeds*d,d)
        self.evidence_norm = nn.LayerNorm(d)
        self.point_affine = StateLinear(d,w)
        self.acer_qnorm, self.acer_enorm, self.acer_ffnorm = (nn.LayerNorm(d) for _ in range(3))
        self.acer_q, self.acer_k, self.acer_v, self.acer_gate, self.acer_out = (
            StateLinear(d,d,bias=False) for _ in range(5))
        self.acer_lag = nn.Parameter(torch.zeros(cfg.readout_heads,2*cfg.acer_radius+1))
        self.acer_ff = feed_forward(d)
        self.root_score = nn.Sequential(nn.LayerNorm(d), StateLinear(d,1))
        if cfg.aux_reconstruction:
            self.mask_embedding = nn.Parameter(torch.empty(s))
            nn.init.normal_(self.mask_embedding, std=.02)
            self.reconstructor = nn.Sequential(StateLinear(d,d),nn.GELU(),StateLinear(d,d),
                                              nn.GELU(),StateLinear(d,w))

    def _reconstruct_tokens(self,x):
        return self.reconstructor(x)

    def _evidence_chunk(self,H,m):
        b,n,p,d = H.shape
        ok = m.transpose(1,2).reshape(b*p,n)
        features = H.transpose(1,2).reshape(b*p,n,d)
        seeds = self.evidence_pool(features,ok).reshape(b,p,-1)
        return masked_rows(self.evidence_norm(self.evidence_compress(seeds)), m.any(1))

    def evidence(self,H,m,remat):
        # Bound channel PMA projection tensors. Never unpatch the high-dimensional H.
        step = max(1, 8192 // (H.shape[0]*H.shape[1]))
        return torch.cat([self._run(self._evidence_chunk,H[:,:,p:p+step],m[:,:,p:p+step],
                                    rematerialize=remat) for p in range(0,H.shape[2],step)],dim=1)

    def _conditioned_score(self,H,q0,c,m):
        a = masked_rows(H + self.acer_out(self.acer_gate(q0).sigmoid()*c),m)
        Hc = masked_rows(a+self.acer_ff(self.acer_ffnorm(a)),m)
        return torch.where(m,self.root_score(Hc).squeeze(-1),0.)

    def _query_heads(self,H):
        q0 = self.acer_qnorm(H)
        q = self.acer_q(q0).unflatten(-1,(self.config.readout_heads,-1)).permute(0,3,1,2,4)
        return q0, q

    def _root_tile(self,H,k,v,m,e_ok,start):
        from .acer_kernel import acer_attention
        q0, q = self._query_heads(H)
        c = acer_attention(q,k,v,self.acer_lag,m,e_ok,query_start=start)
        return self._conditioned_score(H,q0,c.permute(0,2,3,1,4).reshape_as(H),m)

    def _slot_root_scores(self,H,k,v,m,e_ok,remat):
        from .acer_slot import slot_attention
        cfg = self.config
        backend = cfg.acer_backend
        if backend == "auto" and not self.training and H.is_cuda and H.shape[1] > 128:
            # The fused kernel tiles at most 128 channel lanes. Keep *all* receivers
            # in the exact streaming reduction on larger external evaluation series.
            backend = "tiled"
        scores = []
        for start in range(0,H.shape[2],cfg.acer_query_tile):
            strip = H[:,:,start:start+cfg.acer_query_tile]
            valid = m[:,:,start:start+cfg.acer_query_tile]
            q0, q = self._query_heads(strip)
            # Competition spans every receiver of this sample. K/V cover the entire window.
            context = slot_attention(q,k,v,valid,e_ok,self.acer_lag,query_start=start,
                                     backend=backend,key_tile=cfg.acer_key_tile)
            context = context.permute(0,2,3,1,4).reshape_as(strip)
            # Only the receiver-local nonlinear readout can be split into independent channels.
            parts = []
            for channel in range(0,H.shape[1],cfg.acer_channel_tile):
                sl = slice(channel,channel+cfg.acer_channel_tile)
                parts.append(self._run(self._conditioned_score,strip[:,sl],q0[:,sl],context[:,sl],
                                       valid[:,sl],rematerialize=remat))
            scores.append(torch.cat(parts,dim=1))
        return torch.cat(scores,dim=2)

    def root_from_evidence(self,H,E,m,remat=False,*,return_blocks=False):
        cfg = self.config
        e_ok = m.any(1)
        e0 = self.acer_enorm(E)
        # Shared once per sample, across all receiver channels and query tiles.
        k,v = (f(e0).unflatten(-1,(cfg.readout_heads,-1)).transpose(1,2).contiguous()
               for f in (self.acer_k,self.acer_v))
        if isinstance(cfg, SlotACERConfig):
            block = self._slot_root_scores(H,k,v,m,e_ok,remat)
        else:
            block = self._temporal_root_scores(H,k,v,m,e_ok,remat)
        z,ok = masked_logmeanexp(block,m,cfg.pool_inverse_temperature)
        return (z,ok,block) if return_blocks else (z,ok)

    def _temporal_root_scores(self,H,k,v,m,e_ok,remat):
        nc,nt = self.config.acer_channel_tile,self.config.acer_query_tile
        per_channel = []
        for i in range(0,H.shape[1],nc):
            per_time = []
            for p in range(0,H.shape[2],nt):
                sl = (slice(None),slice(i,i+nc),slice(p,p+nt))
                per_time.append(self._run(self._root_tile,H[sl],k,v,m[sl],e_ok,p,rematerialize=remat))
            per_channel.append(torch.cat(per_time,-1))
        return torch.cat(per_channel,1)

    def root_head(self, encoded, valid):
        # Standalone use; the joint path below computes E only once for both tasks.
        return self.root_from_evidence(encoded,self.evidence(encoded,valid,False),valid)

    def forward(self, values, observed, time, channel_valid, row_valid=None, reconstruction_mask=None, *,
                reconstruction_only=False, tasks="both"):
        if tasks not in ("both","tsad","rca"):
            raise ValueError("Expected tasks='both', 'tsad', or 'rca'")
        tokens, valid, obs, pos = self._tokenize_with_positions(values,observed,time,channel_valid,row_valid)
        if reconstruction_only and reconstruction_mask is None:
            raise ValueError("Masked-only view requires a reconstruction mask")
        if reconstruction_mask is not None and not self.config.aux_reconstruction:
            raise ValueError("No reconstruction head in exported inference model")
        out = {}
        if not reconstruction_only:
            H = self.encode(tokens, valid, valid)
            remat = activation_policy(self.config, *valid.shape,self.activation_extra_gib).decoder
            E = self.evidence(H,valid,remat)
            if tasks != "rca":
                ok = obs.any(1)[:,:values.shape[1]]
                out["anomaly_logits"] = torch.where(ok,self.point_affine(E).flatten(1)[:,:values.shape[1]],0.)
                out["anomaly_valid"] = ok
            if tasks != "tsad":
                out["root_logits"],out["root_valid"] = self.root_from_evidence(H,E,valid,remat)
        if reconstruction_mask is not None:
            out["reconstruction_sse"] = self._reconstruction_sum(
                tokens, valid, reconstruction_mask, values, obs, time, row_valid, pos)
        return out
