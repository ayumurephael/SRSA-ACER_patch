"""Audit physically executed views while counting each canonical window exactly once."""
import hashlib
import numpy as np
from .profiling import forward_flops

VERSION="canonical-24x-two-view-addresses-v1"


def counters(kind,source_rows,channels,padded_rows,root_scalars,point_scalars,mask_scalars,mask_patches,cfg):
    """Per-rank contributions; all-reduce SUM before deriving any exposure/rate."""
    if kind not in ("joint","clean","masked"):raise ValueError("invalid view")
    clean=kind!="masked";masked=kind!="clean"
    if min(source_rows,channels,padded_rows)<1 or padded_rows<source_rows:raise ValueError("invalid window")
    if min(root_scalars,point_scalars,mask_scalars,mask_patches)<0:raise ValueError("negative count")
    f=forward_flops(cfg,1,padded_rows,channels,mask_patches if masked else 0)
    return dict(training_windows=int(clean),training_rows=int(clean)*source_rows,exposure_windows=int(clean),
        root_scalars=int(clean)*root_scalars,point_scalars=int(clean)*point_scalars,
        masked_scalars=int(masked)*mask_scalars,masked_reconstruction_patches=int(masked)*mask_patches,
        supervised_forward_gemm_flops=int(clean)*f["total"],auxiliary_encoder_gemm_flops=int(masked)*f["auxiliary_encoder"],
        auxiliary_decoder_gemm_flops=int(masked)*f["auxiliary_decoder"],
        extra_tokenizer_forward_gemm_flops=int(kind=="masked")*f["tokenizer"])


def audit_update(start,indices,plan,rank_observations):
    """Validate actual loader visits. Entries are (ordinal,index,kind,stable mask digest).

    The two addresses encode rank*5+local slot. In a joint task the same address
    covers both views; this ledger must not be decoded using a four-slot rank stride.
    """
    if start<0 or start%24 or len(indices)!=24 or len(plan)!=6 or len(rank_observations)!=6:
        raise ValueError("incomplete update")
    addresses=np.full((24,2),255,dtype=np.uint8);keys={}
    for rank,(scheduled,observed) in enumerate(zip(plan,rank_observations)):
        if len(scheduled)!=len(observed) or len(scheduled) not in (4,5):raise ValueError("physical visit count differs")
        for pos,((slot,expected_kind),(ordinal,index,kind,mask_id)) in enumerate(zip(scheduled,observed)):
            if kind not in ("joint","clean","masked") or not 0<=slot<24 or ordinal!=start+slot or index!=indices[slot] or kind!=expected_kind:
                raise ValueError("received window/ordinal/task differs from assignment")
            if not isinstance(mask_id,str) or len(mask_id)!=64:raise ValueError("missing stable mask fingerprint")
            try:bytes.fromhex(mask_id)
            except ValueError as e:raise ValueError("malformed mask fingerprint") from e
            if slot in keys and keys[slot]!=mask_id:raise ValueError("duplicated reads sampled different masks")
            keys[slot]=mask_id
            roles=(0,1) if kind=="joint" else ((0,) if kind=="clean" else (1,))
            for role in roles:
                if addresses[slot,role]!=255:raise ValueError("duplicate task for a canonical window")
                addresses[slot,role]=rank*5+pos
    if len(keys)!=24 or np.any(addresses==255):raise ValueError("missing canonical window or task")
    return np.asarray(indices,dtype="<u4"),addresses


def pack_receipt(policy_hash,indices,addresses,phase_codes):
    idx=np.asarray(indices,dtype="<u4");addr=np.asarray(addresses,dtype=np.uint8);phase=np.asarray(phase_codes,dtype=np.uint8)
    if idx.ndim!=1 or len(idx)%24 or addr.shape!=(len(idx),2) or phase.shape!=(len(idx)//24,):
        raise ValueError("inconsistent receipt dimensions")
    if not np.all(addr<30) or not np.all(phase<=3):raise ValueError("invalid slot address or dispatch identifier")
    h=hashlib.sha256()
    for block in (VERSION.encode(),policy_hash.encode(),idx.tobytes(),addr.tobytes(),phase.tobytes()):h.update(block)
    return dict(version=VERSION,policy=policy_hash,cursor=len(idx),indices=idx.copy(),addresses=addr.copy(),
                phase_codes=phase.copy(),sha256=h.hexdigest())


def verify_resume(saved,policy_hash,planned_prefix,step,training_windows,exposure_windows):
    """Check a published recovery receipt; the trainer separately restores optimizer, RNG, loss contract."""
    cursor=int(saved["cursor"])
    if saved["version"]!=VERSION or saved["policy"]!=policy_hash or not(cursor==24*step==training_windows==exposure_windows):
        raise ValueError("incompatible resume policy or double-counted training prefix")
    check=pack_receipt(policy_hash,saved["indices"],saved["addresses"],saved["phase_codes"])
    if check["sha256"]!=saved["sha256"] or not np.array_equal(saved["indices"],planned_prefix):
        raise ValueError("checkpoint view receipt is corrupted or sample schedule changed")
    return cursor
