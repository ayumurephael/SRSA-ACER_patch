"""Native release contracts, long clocks and compatibility with historical cache files."""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch

from shifted_attention import data
from shifted_attention.model import patch_positions


def write_json(path, obj):
    path.write_text(json.dumps(obj), encoding="utf8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def release_split(path, role, edition=None, manifest_sha=None):
    path.mkdir(exist_ok=True)
    if manifest_sha is None:
        manifest_sha = data.FROZEN_HELDOUT.get(role, "a" * 64)
    count = data.PER_WIDTH[edition] if role == "train" else 48_000
    cells = [[n, 0, "healthy", count] for n in data.PRODUCTION_WIDTHS]
    audit = dict(profile=data.PROFILE, windows=count * len(cells), smoke=False,
                 manifest_sha256=manifest_sha, split=role, cells=cells,
                 calibration_sha256=data.FROZEN_CALIBRATION)
    if edition:
        audit["training_edition"] = edition
    if edition == data.REPLACEMENT_EDITION:
        audit["generator_source_sha256"] = data.GENERATOR_PACKAGE
    marker = {k: audit[k] for k in ("profile", "windows", "smoke", "manifest_sha256", "training_edition") if k in audit}
    marker["audit_sha256"] = write_json(path / "audit.json", audit)
    write_json(path / "_SUCCESS", marker)
    return marker


def certify(root, marker):
    certificate = dict(status="complete", release=marker,
                       source=dict(repository=data.GENERATOR_REPOSITORY,sha=data.GENERATOR_COMMIT,
                                   tree=data.GENERATOR_TREE),
                       source_binding=dict(training_edition=data.REPLACEMENT_EDITION, source_sha256=data.GENERATOR_PACKAGE),
                       validation=dict(unique_windows=marker["windows"], heldout_hashes=data.FROZEN_HELDOUT,
                                       old_train_id_overlap=0, heldout_id_overlap=0))
    write_json(root / "COMPLETE.json", certificate)
    return certificate


def test_replacement_checks_completion_calibration_and_frozen_splits(tmp_path, monkeypatch):
    calibration = write_json(tmp_path / "calibration.json", {"fixture": True})
    monkeypatch.setattr(data, "FROZEN_CALIBRATION", calibration)
    release_split(tmp_path / "validation", "validation")
    release_split(tmp_path / "test", "test")
    train = release_split(tmp_path / "train", "train", data.REPLACEMENT_EDITION)
    with pytest.raises(ValueError, match="completed deep verification"):
        data.production_edition(tmp_path)
    certificate = certify(tmp_path, train)
    assert data.production_edition(tmp_path) == data.REPLACEMENT_EDITION
    assert train["windows"] == 2_016_000
    certificate["validation"]["heldout_id_overlap"] = 1
    write_json(tmp_path / "COMPLETE.json", certificate)
    with pytest.raises(ValueError, match="completion certificate"):
        data.production_edition(tmp_path)
    for section, key in (("source","repository"),("source","sha"),("source","tree"),("source_binding","source_sha256")):
        different_source = certify(tmp_path, train)
        different_source[section][key] = "other"
        write_json(tmp_path / "COMPLETE.json", different_source)
        with pytest.raises(ValueError, match="completion certificate"):
            data.production_edition(tmp_path)
    certify(tmp_path, train)
    write_json(tmp_path / "calibration.json", {})
    with pytest.raises(ValueError, match="frozen held-out data or calibration"):
        data.production_edition(tmp_path)
    write_json(tmp_path / "calibration.json", {"fixture": True})
    release_split(tmp_path / "test", "test", manifest_sha="7" * 64)
    with pytest.raises(ValueError, match="frozen held-out data"):
        data.production_edition(tmp_path)


@pytest.mark.parametrize("edition", [None, data.ROUND1_EDITION])
def test_older_formal_editions_remain_identifiable(tmp_path, edition):
    for role in ("train", "validation", "test"):
        release_split(tmp_path / role, role, edition if role == "train" else None)
    assert data.production_edition(tmp_path) == edition


def test_v4_index_keeps_legacy_cache_and_recovers_bitflip(tmp_path, monkeypatch):
    row = dict(id="1" * 32, N=4, K=1, mode="process", family="linear", ancestor=42,
               focal=["process","L17",2], shard="shards/0.tar", input_offset=512,
               target_offset=1024, input_size=8, target_size=8, T=703, w=1024)
    (tmp_path / "manifest.jsonl").write_text(json.dumps(row) + "\n", encoding="utf8")
    audit_sha = write_json(tmp_path / "audit.json", {})
    manifest_sha = hashlib.sha256((tmp_path / "manifest.jsonl").read_bytes()).hexdigest()
    write_json(tmp_path / "_SUCCESS", dict(profile=data.PROFILE, smoke=True, windows=1,
                                           manifest_sha256=manifest_sha, audit_sha256=audit_sha))
    legacy = tmp_path / "reader-index.json"
    legacy.write_bytes(b"old reader cache")
    cache = tmp_path / "cache"
    monkeypatch.setenv("SRSA_INDEX_CACHE", str(cache))
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(data.build_index, [tmp_path] * 3))
    metadata = json.loads((cache / manifest_sha / data.INDEX_META).read_text())
    table_path = cache / manifest_sha / metadata["data"]
    original = table_path.read_bytes()
    stamp = table_path.stat()
    table_path.write_bytes(b"\0" * len(original))
    os.utime(table_path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    data.build_index(tmp_path)
    assert table_path.read_bytes() == original
    ds = data.Corpus(tmp_path)
    assert tuple(int(ds.table[0][k]) for k in ("t", "w", "recipe", "duration_bin", "severity")) == (703,1024,0,-1,2)
    assert legacy.read_bytes() == b"old reader cache" and not (tmp_path / data.INDEX_META).exists()


def test_native_generator_long_records(tmp_path, monkeypatch):
    """Opt-in interop test using the independent source tree at SSTER_GENERATOR_ROOT."""
    generator = os.environ.get("SSTER_GENERATOR_ROOT")
    if not generator:
        pytest.skip("Set SSTER_GENERATOR_ROOT to the native Data-Generator checkout")
    monkeypatch.syspath_prepend(str(Path(generator).resolve()))
    from sster_data import corpus, release, replacement_plan as plan
    from sster_data.scm import FAMILIES, reserved_ancestors

    root = tmp_path / "train"
    for sub in ("build", "receipts", "shards", "private"):
        (root / sub).mkdir(parents=True)
    release.bind(root, plan.EDITION)
    n = 4
    tickets = np.zeros(4, dtype=plan.PLAN_TYPE)
    tickets["ancestor"] = reserved_ancestors("train", n, "linear", 1, plan.CANDIDATE_FLOOR)[0]
    tickets["episode"] = np.arange(4)
    tickets["k"] = [0,1,0,2]
    tickets["mode"] = [0,1,0,3]
    for field in ("layer", "kind", "severity"):
        tickets[field] = -1
    views = np.zeros(4, dtype=plan.VIEWS)
    views["duration_bin"] = views["state"] = views["healthy_kind"] = -1
    views["sustained"][2:] = True
    views["w"][2:] = [4096,8192]
    views["role"][2:] = [3,1]
    views["d"][3] = 7500
    views["duration_bin"][3] = 5
    views["state"][3] = 1
    views["healthy_kind"][2:] = [0,1]
    path = root / "build" / "plan-4.npy"
    np.save(path, tickets)
    np.save(plan.view_path(path), views)
    corpus.stage((root, "train", False, n, 0, 4, dict.fromkeys(FAMILIES, 1.0)))
    corpus.prepare_orders(root, n, tickets, [0])
    corpus.publish_batch((root, n, 0))
    rows = json.loads(corpus.paths(root, n, 0)[-1].read_text())["rows"]
    assert [row["w"] for row in rows[2:]] == [4096,8192]
    # Downscale only the formal counts for this generated four-record integration fixture.
    monkeypatch.setattr(data, "PRODUCTION_WIDTHS", (n,))
    monkeypatch.setitem(data.PER_WIDTH, data.REPLACEMENT_EDITION, 4)
    payload = "".join(json.dumps(row) + "\n" for row in rows).encode()
    (root / "manifest.jsonl").write_bytes(payload)
    marker = release_split(root, "train", data.REPLACEMENT_EDITION, hashlib.sha256(payload).hexdigest())
    certify(tmp_path, marker)
    dataset = data.Corpus(root)
    assert list(dataset.table["recipe"]) == [1,1,2,2]
    assert list(dataset.table["duration_bin"]) == [r["primary_duration_bin"] for r in rows]
    samples = [dataset[i] for i in range(4)]
    for row, record, idx in zip(rows, samples, dataset.table):
        assert record["values"].shape == record["observed"].shape == (idx["t"],idx["n"])
        assert record["time"][0] == 0 and record["time"][-1] == idx["w"]-1
        assert record["Y"].shape == record["Y_known"].shape == (idx["t"],)
        assert record["R"].sum() == row["K"]
        assert set(record) == set(data.INPUTS + data.TARGETS + ("index",))
    batch = data.collate(samples)
    assert batch["row_valid"].sum(1).tolist() == dataset.table["t"].tolist()
    # Window-relative positions are unchanged by translating the physical clock.
    time = samples[-1]["time"][:4096].double()[None]
    mask = torch.ones_like(time, dtype=torch.bool)
    assert torch.equal(patch_positions(time, mask, 16, 8), patch_positions(time + 10**9, mask, 16, 8))
    dataset.table = dataset.table.copy()
    dataset.table["t"][-1] -= 1
    with pytest.raises(ValueError, match="dimensions or clock"):
        dataset[-1]
