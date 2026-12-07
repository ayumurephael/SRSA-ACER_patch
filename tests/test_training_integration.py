"""Real-generator integration tests. Set SSTER_INTEGRATION_DATA to a three-split smoke release."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

import pytest
import torch

from shifted_attention.data import Corpus, consumption_order
from shifted_attention.train import publish_checkpoint


def test_checkpoint_without_hardlink(tmp_path,monkeypatch):
    source=tmp_path/"step.pt"
    destination=tmp_path/"latest.pt"
    source.write_bytes(b"checkpoint payload")
    destination.write_bytes(b"previous state")
    def denied(*_args):
        raise PermissionError("hard links unavailable")
    monkeypatch.setattr(os,"link",denied)
    publish_checkpoint(source,destination)
    assert destination.read_bytes()==source.read_bytes()
    assert sorted(p.name for p in tmp_path.iterdir())==["latest.pt","step.pt"]


@pytest.fixture(scope="module")
def corpus():
    path=os.getenv("SSTER_INTEGRATION_DATA")
    if not path:
        pytest.skip("SSTER_INTEGRATION_DATA is unset")
    path=Path(path).resolve()
    for s in ("train","validation","test"):
        assert (path/s/"_SUCCESS").is_file()
    return path


def command(corpus,output):
    return [sys.executable,"-m","shifted_attention.train","--dataset",str(corpus),
            "--output",str(output),"--fixture","--device","cpu","--workers","0",
            "--steps","2","--interval","1","--warmup","1","--global-batch","4",
            "--microbatch","1","--eval-batch","2"]


def launch_env():
    return {**os.environ,"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
            "PYTHONUTF8":"1","PYTHONIOENCODING":"utf-8","USE_LIBUV":"0"}


@pytest.fixture(scope="module")
def single(corpus,tmp_path_factory):
    out=tmp_path_factory.mktemp("training-single")
    subprocess.run(command(corpus,out),env=launch_env(),check=True,timeout=240)
    state=json.loads((out/"complete.json").read_text())
    assert state["step"]==2 and state["consumed"]==8 and state["threshold"] is not None
    table=Corpus(corpus/"train").table
    expected=consumption_order(table,17,8)[:8]
    snapshot=torch.load(out/"latest.pt",weights_only=False)
    assert expected.tolist()==snapshot["consumed_indices"].tolist()
    perf=json.loads((out/"performance.json").read_text())
    expected_rows=sum(Corpus(corpus/"train")[int(i)]["values"].shape[0] for i in expected)
    assert perf["training_rows"]==expected_rows and perf["training_windows"]==8
    assert perf["training_seconds"]>0 and perf["training_gpu_hours"]==0
    assert perf["training_real_rows_per_second"]==pytest.approx(expected_rows/perf["training_seconds"])
    ledger=json.loads((out/"parameter-ledger.json").read_text())
    assert sum(ledger["direct_by_module"].values())==ledger["total"]
    digest=hashlib.sha256(b"".join(bytes(table[i]["id"])+b"\n" for i in expected)).hexdigest()
    assert state["consumed_id_sha256"]==digest and state["reconstructed_prefix"]==0
    return out


def test_resume_is_bit_exact(corpus,single,tmp_path):
    snapshot=single/"step-000001.pt"
    for name in ("latest.pt","best.pt"):
        shutil.copyfile(snapshot,tmp_path/name)
    subprocess.run(command(corpus,tmp_path)+["--resume"],env=launch_env(),check=True,timeout=240)
    a=torch.load(single/"latest.pt",weights_only=False)
    b=torch.load(tmp_path/"latest.pt",weights_only=False)
    assert a["cursor"]==b["cursor"]==8 and a["step"]==b["step"]==2
    assert a["contract"]["mask_version"]==b["contract"]["mask_version"]=="srsa-mask-v1"
    assert a["resources"]["training_rows"]==b["resources"]["training_rows"]
    for name,tensor in a["model"].items():
        assert torch.equal(tensor,b["model"][name]),name
    for key in ("complete.json","consumption.json","synthetic-test.json"):
        assert json.loads((single/key).read_text())==json.loads((tmp_path/key).read_text())


def test_private_coverage_matches_actual_batches(corpus, single, tmp_path):
    from shifted_attention.consumption import audit

    expected = audit(corpus, 17, 8)
    actual = audit(corpus, 17, 8, single)
    assert expected["source"] == "sampler_only" and actual["source"] == "completed_training"
    assert actual["reconstructed_prefix"] == 0
    for key in ("id_sequence_sha256", "cells", "templates", "root_exposure"):
        assert actual[key] == expected[key]
    assert sum(c["windows"] for c in actual["cells"]) == 8
    assert sum(sum(v["raw"]) for v in actual["root_exposure"].values()) == sum(c["direct"] for c in actual["cells"])
    assert all(r["events"] >= r["windows"] >= r["windows_witnessed"] for r in actual["templates"])
    with pytest.raises(ValueError, match="different schedule"):
        audit(corpus, 29, 8, single)
    for name in ("latest.pt", "complete.json", "consumption.json"):
        shutil.copyfile(single/name,tmp_path/name)
    summary = json.loads((tmp_path/"consumption.json").read_text())
    summary[0]["known_positive"] += 1
    (tmp_path/"consumption.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="directly observed"):
        audit(corpus,17,8,tmp_path)


def test_coverage_after_unsupervised_global_batch(corpus,tmp_path,monkeypatch):
    from shifted_attention import train
    from shifted_attention.consumption import audit

    original = train.masks
    calls = 0
    def masks(batch):
        nonlocal calls
        calls += 1
        result = original(batch)
        return tuple(torch.zeros_like(v) for v in result) if calls <= 4 else result
    monkeypatch.setattr(train,"masks",masks)
    monkeypatch.setattr(sys,"argv",["srsa-train",*command(corpus,tmp_path)[3:],"--no-aux-reconstruction"])
    train.main()
    actual = audit(corpus,17,8,tmp_path)
    forecast = audit(corpus,17,8)
    assert actual["visits"] == 12 and forecast["visits"] == 8
    assert actual["scheduled_prefix_sha256"] == forecast["id_sequence_sha256"]
    assert actual["id_sequence_sha256"] != actual["scheduled_prefix_sha256"]
    assert sum(c["windows"] for c in actual["cells"]) == 12


def test_spawn_workers_read_real_tar_train_and_evaluation(corpus,tmp_path,monkeypatch):
    from shifted_attention import train,validation
    from torch.utils.data import DataLoader
    seen=[]
    def loader(*args,**kwargs):
        assert kwargs["multiprocessing_context"]=="spawn" and kwargs["num_workers"]==2
        seen.append(type(args[0]).__name__)
        return DataLoader(*args,**kwargs)
    monkeypatch.setattr(train,"DataLoader",loader)
    monkeypatch.setattr(validation,"DataLoader",loader)
    monkeypatch.setattr(sys,"argv",["shifted-train",*command(corpus,tmp_path)[3:],"--steps","1","--workers","2"])
    train.main()
    assert seen==["Corpus","Subset","Subset","Subset"]
    result=json.loads((tmp_path/"complete.json").read_text())
    assert result["step"]==1 and result["consumed"]==4 and result["point_ap"] is not None


def launch_two_ranks(cli, tmp_path, world=2):
    # Use the same env:// rendezvous as torchrun. Launching ranks directly also
    # works on Windows wheels with a TCPStore but without the elastic libuv backend.
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo is unavailable")
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1",0))
        port=str(listener.getsockname()[1])
    workers=[]
    log_handles=[]
    try:
        for rank in range(world):
            f=open(tmp_path/f"rank-{rank}.log","wb")
            log_handles.append(f)
            env={**launch_env(),"MASTER_ADDR":"127.0.0.1","MASTER_PORT":port,
                 "WORLD_SIZE":str(world),"RANK":str(rank),"LOCAL_RANK":str(rank)}
            workers.append(subprocess.Popen(cli,env=env,stdout=f,stderr=f))
        for rank,worker in enumerate(workers):
            status=worker.wait(timeout=150)
            assert status==0,(tmp_path/f"rank-{rank}.log").read_text(errors="replace")[-3000:]
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
            worker.wait()
        for f in log_handles:
            f.close()


def test_two_rank_single_rank_parity(corpus,single,tmp_path):
    launch_two_ranks(command(corpus,tmp_path),tmp_path)
    a=torch.load(single/"latest.pt",weights_only=False)
    b=torch.load(tmp_path/"latest.pt",weights_only=False)
    assert b["contract"]["world"]==2 and len(b["rng"])==2
    assert a["selection"]["denominators"]==b["selection"]["denominators"]
    assert a["step"]==b["step"]==2 and a["cursor"]==b["cursor"]==8
    assert a["resources"]["training_rows"]==b["resources"]["training_rows"]
    for key in ("complete.json","consumption.json"):
        first=json.loads((single/key).read_text())
        second=json.loads((tmp_path/key).read_text())
        if key=="complete.json":
            assert first["consumed_id_sha256"]==second["consumed_id_sha256"]
            assert first["root_map"]==pytest.approx(second["root_map"],abs=2e-4)
            assert first["point_ap"]==pytest.approx(second["point_ap"],abs=2e-4)
        else:
            assert first==second
    # Null-gradient directions can differ slightly after Adam's epsilon scaling.
    for name,tensor in a["model"].items():
        torch.testing.assert_close(tensor,b["model"][name],rtol=1e-4,atol=1e-4,msg=name)


def test_balanced_two_rank_resume_across_corpus_boundary(corpus,tmp_path):
    import numpy as np
    from shifted_attention.consumption import audit

    size=len(Corpus(corpus/"train"))
    batch=10
    if size!=48:
        pytest.skip("cross-pass fixture requires the 48-window verification release")
    steps=size//batch+1
    reference,balanced,restarted=(tmp_path/k for k in ("plain","balanced","resume"))
    for path in (reference,balanced,restarted):
        path.mkdir()
    def cli(out):
        return [*command(corpus,out),"--global-batch",str(batch),"--steps",str(steps),
                "--recovery-interval",str(steps-1),"--selection-windows","8","--interval",str(steps)]
    def logs(lines):
        return [item for line in lines.splitlines() if line.startswith("{")
                and "counts" in (item:=json.loads(line))]
    plain_run=subprocess.run(cli(reference),env=launch_env(),check=True,capture_output=True,text=True,timeout=240)
    launch_two_ranks([*cli(balanced),"--balance-ranks"],balanced)
    plain_log=logs(plain_run.stdout)
    balanced_log=logs((balanced/"rank-0.log").read_text(errors="replace"))
    assert len(plain_log)==len(balanced_log)==steps
    for a,b in zip(plain_log,balanced_log):
        assert a["counts"]==b["counts"] and a["mask_statistics"]==b["mask_statistics"]
        for field in ("rca_zlpr","tsad_bce"):
            assert a[field]==pytest.approx(b[field],abs=2e-4)
        assert a["reconstruction_mse"]==pytest.approx(b["reconstruction_mse"],rel=2e-4,abs=2e-4)
    recovery=balanced/f"step-{steps-1:06d}.pt"
    shutil.copyfile(recovery,restarted/"latest.pt")
    launch_two_ranks([*cli(restarted),"--balance-ranks","--resume"],restarted)
    plain,first,second=[torch.load(p/"latest.pt",weights_only=False) for p in (reference,balanced,restarted)]
    assert "rank_assignment" not in plain["contract"] and first["contract"]["rank_assignment"]=="within-update-lpt-v1"
    assert np.array_equal(first["physical_slots"],second["physical_slots"])
    assert np.any(first["physical_slots"]!=np.arange(steps*batch)%batch)
    assert np.array_equal(first["consumed_indices"],plain["consumed_indices"])
    assert np.array_equal(first["consumed_indices"],second["consumed_indices"])
    assert all(torch.equal(first["model"][name],tensor) for name,tensor in second["model"].items())
    assert all(json.loads((p/"complete.json").read_text())["consumed_id_sha256"]==
               json.loads((reference/"complete.json").read_text())["consumed_id_sha256"] for p in (balanced,restarted))
    result=audit(corpus,17,steps*batch,balanced)
    assert result["rank_assignment"]["verified_visits"]==steps*batch


def test_guarded_six_rank_updates_and_resume(corpus,tmp_path):
    import numpy as np
    from shifted_attention.view_receipt import pack_receipt
    policy = Path(__file__).resolve().parents[1]/"presets/srsa256/h100-six-expanded.json"
    cli = [sys.executable,"-m","shifted_attention.train","--fixture","--device","cpu","--workers","0",
           "--dataset",str(corpus),"--steps","2","--warmup","1","--interval","2","--recovery-interval","1",
           "--global-batch","24","--microbatch","1","--eval-batch","2","--balance-ranks","--aux-reconstruction",
           "--execution-profile","adaptive-lag-v1","--defer-final-evaluation"]
    guarded = ["--view-policy",str(policy),"--activation-extra-gib","6","6","6","6","6","0"]
    out=tmp_path/"six"
    launch_two_ranks(cli+guarded+["--output",str(out)],tmp_path,world=6)
    state=torch.load(out/"latest.pt",map_location="cpu",weights_only=False)
    receipt=state["view_receipt"]
    assert len(state["consumed_indices"])==state["resources"]["training_windows"]==48
    assert state["exposure"][:,:,:,0].sum()==48
    assert receipt["addresses"].shape==(48,2) and np.any(receipt["addresses"][:,0]!=receipt["addresses"][:,1])
    assert pack_receipt(receipt["policy"], state["consumed_indices"],receipt["addresses"],
                        receipt["phase_codes"])["sha256"]==receipt["sha256"]
    reference=tmp_path/"reference"
    subprocess.run(cli+["--output",str(reference)],env=launch_env(),check=True,timeout=150)
    control=torch.load(reference/"latest.pt",weights_only=False)
    assert np.array_equal(state["consumed_indices"],control["consumed_indices"])
    assert np.array_equal(state["exposure"],control["exposure"])
    for key in ("training_rows","training_windows","masked_reconstruction_patches","auxiliary_encoder_gemm_flops",
                "auxiliary_decoder_gemm_flops","supervised_forward_gemm_flops"):
        assert state["resources"][key]==control["resources"][key]
    for key,expected in control["model"].items():
        torch.testing.assert_close(state["model"][key],expected,rtol=5e-4,atol=3e-5)
    resumed=tmp_path/"resume"
    resumed.mkdir()
    shutil.copy2(out/"step-000001.pt",resumed/"latest.pt")
    launch_two_ranks(cli+guarded+["--output",str(resumed),"--resume"],tmp_path,world=6)
    replay=torch.load(resumed/"latest.pt",weights_only=False)
    assert replay["view_receipt"]["sha256"]==receipt["sha256"]
    assert np.array_equal(replay["exposure"],state["exposure"])
    for key,expected in state["model"].items():
        torch.testing.assert_close(replay["model"][key],expected,rtol=1e-5,atol=1e-7)
