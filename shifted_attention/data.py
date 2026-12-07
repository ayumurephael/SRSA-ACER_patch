"""Read-only indexed access to the generator's public input and supervision streams."""
from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch.utils.data import Dataset

FAMILIES = ("linear", "additive", "interaction", "saturating")
MODES = ("healthy", "process", "observation", "mixed")
PROFILE = "sster-direct-state-20261125-v1"
ROUND1_EDITION = "round1-1680k-v1"
ROUND1_PER_WIDTH = 240_000
REPLACEMENT_EDITION = "replacement-2016k-v2"
GENERATOR_REPOSITORY = "https://github.com/ayumurephael/Data-Generator.git"
GENERATOR_COMMIT = "3b31e5a33301e04f8606b601302814d08711d55e"
GENERATOR_TREE = "aff139f7370a8fa18c72b6b253855dc17d6466e9"
GENERATOR_PACKAGE = "fe8983bcfce407ff2c38c180d4c6df1574c3308e254bc3fd02e237e4f0e12841"
PER_WIDTH = {None: 960_000, ROUND1_EDITION: ROUND1_PER_WIDTH, REPLACEMENT_EDITION: 288_000}
FROZEN_CALIBRATION = "9ab03607b82784a05d4e084ee0b3e9362408409a1213a43e24717d4b4f0d23d3"
FROZEN_HELDOUT = {
    "validation": "8cb912bf0559edb3b3d0fdf04a9b7ddc3514e990913bb6ca6e699c4b9e08e528",
    "test": "c09a85ad850cc2c903315946b55f4ceb1944573a6a17d3c7a6262bfe74b09466",
}
INDEX_VERSION = 4
INDEX_META = "reader-index-v4.json"
PRODUCTION_WIDTHS = (1,4,8,16,32,64,128)
DTYPE = np.dtype([("shard", "<u4"), ("io", "<u8"), ("il", "<u4"), ("to", "<u8"),
                  ("tl", "<u4"), ("n", "u1"), ("k", "u1"), ("mode","u1"), ("family","u1"),
                  ("ancestor","<u4"), ("focal","u1"), ("id","S32"), ("t","<u2"), ("w","<u2"),
                  ("recipe","u1"), ("duration_bin","i1"), ("severity","i1")])
INPUTS = ("values","observed","time","channel_valid")
TARGETS = ("Y","Y_known","R","R_known","E")


def atomic_json(path, payload):
    path = Path(path)
    temp = path.with_name(path.name + f".{os.getpid()}.part")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    os.replace(temp, path)


def _release_info(split):
    release = json.loads((split/"_SUCCESS").read_text(encoding="utf8"))
    if release["profile"] != PROFILE:
        raise ValueError(f"unexpected corpus profile in {split}")
    raw_audit = (split/"audit.json").read_bytes()
    if hashlib.sha256(raw_audit).hexdigest() != release["audit_sha256"]:
        raise ValueError(f"release audit hash mismatch in {split}")
    audit = json.loads(raw_audit)
    edition = release.get("training_edition")
    if (("training_edition" in release)!=("training_edition" in audit) or edition != audit.get("training_edition")
            or ("training_edition" in release and edition not in (ROUND1_EDITION, REPLACEMENT_EDITION))):
        raise ValueError(f"unrecognized or inconsistent training edition in {split}")
    role=audit.get("split")
    if edition is not None and (role!="train" or release["smoke"]):
        raise ValueError(f"training edition applies only to a formal train split: {split}")
    if not release["smoke"]:
        if role not in ("train","validation","test") or any(audit.get(k)!=release[k] for k in ("windows","manifest_sha256","profile","smoke")):
            raise ValueError(f"release marker and audit disagree in {split}")
        per_width = PER_WIDTH[edition] if role=="train" else 48_000
        totals=Counter()
        for n,k,mode,count in audit["cells"]:
            totals[n]+=count
        if (release["windows"]!=per_width*len(PRODUCTION_WIDTHS) or
                totals!={n:per_width for n in PRODUCTION_WIDTHS}):
            raise ValueError(f"unexpected corpus counts for the production profile in {split}")
    if edition == REPLACEMENT_EDITION:
        complete_path = split.parent / "COMPLETE.json"
        if not complete_path.is_file():
            raise ValueError(f"replacement training requires completed deep verification: {complete_path}")
        complete = json.loads(complete_path.read_text(encoding="utf8"))
        validation = complete.get("validation", {})
        binding = complete.get("source_binding", {})
        source = complete.get("source", {})
        if (complete.get("status") != "complete" or complete.get("release") != release
                or (source.get("repository"),source.get("sha"),source.get("tree"))
                   != (GENERATOR_REPOSITORY,GENERATOR_COMMIT,GENERATOR_TREE)
                or validation.get("unique_windows") != release["windows"]
                or validation.get("old_train_id_overlap") != 0 or validation.get("heldout_id_overlap") != 0
                or validation.get("heldout_hashes") != FROZEN_HELDOUT
                or binding.get("training_edition") != edition
                or audit.get("generator_source_sha256") != GENERATOR_PACKAGE
                or binding.get("source_sha256") != GENERATOR_PACKAGE
                or audit.get("calibration_sha256") != FROZEN_CALIBRATION):
            raise ValueError("completion certificate does not match the replacement release")
    return release,audit


def production_edition(root):
    """Identify a formal training edition paired with its validation and test releases."""
    root = Path(root)
    info=[_release_info(root/name) for name in ("train","validation","test")]
    if (any(release["smoke"] for release,_ in info) or
            [audit.get("split") for _,audit in info]!=["train","validation","test"]):
        raise ValueError("production training requires three formal split releases")
    calibrations=[audit["calibration_sha256"] for _,audit in info]
    if (any(not isinstance(sha,str) or len(sha)!=64 or any(c not in "0123456789abcdef" for c in sha)
            for sha in calibrations) or len(set(calibrations))!=1):
        raise ValueError("split calibration hashes differ")
    edition = info[0][0].get("training_edition")
    if edition == REPLACEMENT_EDITION:
        if ({a["split"]:r["manifest_sha256"] for r,a in info[1:]} != FROZEN_HELDOUT or
                hashlib.sha256((root/"calibration.json").read_bytes()).hexdigest() != FROZEN_CALIBRATION):
            raise ValueError("frozen held-out data or calibration differs from the replacement release")
    return edition


def _cache_files(split, release):
    cache = os.getenv("SRSA_INDEX_CACHE")
    if cache:
        directory = Path(cache)/release["manifest_sha256"]
        return directory/INDEX_META, directory/"reader-v4.bin"
    return split/INDEX_META, split/f'reader-v4-{release["manifest_sha256"]}.bin'


def _fingerprint(split,release):
    st=(split/"manifest.jsonl").stat()
    return [st.st_size,st.st_mtime_ns,DTYPE.itemsize,release["manifest_sha256"],INDEX_VERSION,release["audit_sha256"]]


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def _index_lock(path):
    """Share index construction between jobs; the OS releases the lock after a crash."""
    with path.open("a+b") as lock:
        if os.name == "nt":
            import errno
            import msvcrt
            import time
            while True:
                try:
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EDEADLK):
                        raise
                    time.sleep(0.2)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def _matches(meta,index,release,fingerprint):
    return (meta.get("fingerprint")==fingerprint and meta.get("count")==release["windows"]
            and meta.get("manifest_sha256")==release["manifest_sha256"]
            and meta.get("training_edition")==release.get("training_edition")
            and meta.get("data")==index.name and index.is_file()
            and index.stat().st_mtime_ns==meta.get("index_mtime_ns")
            and index.stat().st_size==release["windows"]*DTYPE.itemsize)


def _read_index_meta(path):
    try:
        meta = json.loads(path.read_bytes())
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return meta if isinstance(meta,dict) else {}


def _window_fields(row, edition, smoke):
    # Historical smoke fixtures can predate the explicit dimensions in the generator manifest.
    if smoke and "T" not in row and "w" not in row:
        return 0,0,0,-1
    t,w = row["T"],row["w"]
    if type(t) is not int or type(w) is not int or not 0 < t <= w <= 8192:
        raise ValueError(f"invalid T/w for {row['id']}")
    if edition != REPLACEMENT_EDITION:
        return t,w,0,-1
    recipe,duration = row["recipe"],row["primary_duration_bin"]
    allowed = {"reference":(256,512,1024,2048),"sustained":(512,1024,2048,4096,8192)}
    if (w not in allowed.get(recipe, ()) or type(duration) is not int
            or (duration not in range(6) if row["K"] else duration != -1)
            or (recipe=="reference" and duration>2)):
        raise ValueError(f"invalid replacement sampling metadata for {row['id']}")
    return t,w,1 if recipe=="reference" else 2,duration


def build_index(split):
    split = Path(split)
    release,_ = _release_info(split)
    meta,index = _cache_files(split,release)
    meta.parent.mkdir(parents=True,exist_ok=True)
    with _index_lock(meta.with_suffix(".lock")):
        _build_locked(split, release, meta, index)


def _build_locked(split, release, meta, index):
    source = split / "manifest.jsonl"
    edition = release.get("training_edition")
    fingerprint = _fingerprint(split,release)
    previous = _read_index_meta(meta)
    if _matches(previous,index,release,fingerprint):
        if _file_sha256(source) != release["manifest_sha256"]:
            raise ValueError(f"manifest differs from the verified generator release in {split}")
        if _file_sha256(index) == previous.get("index_sha256"):
            return
    shards = {}
    buffer = []
    digest = hashlib.sha256()
    widths = Counter()
    count = 0
    with tempfile.NamedTemporaryFile(dir=meta.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            with source.open("rb") as manifest:
                for line in manifest:
                    digest.update(line)
                    r = json.loads(line)
                    if edition:
                        widths[r["N"]]+=1
                    path = r["shard"]
                    if Path(path).is_absolute() or ".." in Path(path).parts:
                        raise ValueError("invalid shard path")
                    focus = r["focal"]
                    code = 0
                    severity = -1
                    if focus is not None:
                        layer, kind, severity = focus
                        if type(severity) is not int or severity not in (-1,0,1,2):
                            raise ValueError("invalid focal severity")
                        if layer not in MODES[1:3] or kind[0] not in "LS" or not 1 <= int(kind[1:]) <= 20:
                            raise ValueError("invalid template code")
                        code = int(kind[1:]) + 20*(kind[0]=="S") + 40*(layer=="observation")
                    buffer.append((shards.setdefault(path,len(shards)), r["input_offset"],r["input_size"],
                                   r["target_offset"],r["target_size"],r["N"],r["K"],MODES.index(r["mode"]),
                                   FAMILIES.index(r["family"]),r["ancestor"],code,r["id"].encode("ascii"),
                                   *_window_fields(r,edition,release["smoke"]),severity))
                    count += 1
                    if len(buffer) == 8192:
                        np.asarray(buffer,dtype=DTYPE).tofile(f)
                        buffer.clear()
                np.asarray(buffer,dtype=DTYPE).tofile(f)
            if not count:
                raise ValueError("empty corpus split")
            if count != release["windows"] or digest.hexdigest() != release["manifest_sha256"]:
                raise ValueError(f"manifest differs from the verified generator release in {split}")
            if edition and widths!={n:PER_WIDTH[edition] for n in PRODUCTION_WIDTHS}:
                raise ValueError("manifest channel-width counts disagree with the training edition")
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    name = index.name
    os.replace(tmp, index)
    metadata=dict(count=count, data=name, manifest_sha256=digest.hexdigest(),index_sha256=_file_sha256(index),
                  index_mtime_ns=index.stat().st_mtime_ns,
                  shards=list(shards),fingerprint=fingerprint)
    if edition:
        metadata["training_edition"]=edition
    atomic_json(meta,metadata)


class Corpus(Dataset):
    def __init__(self, split):
        self.split = Path(split)
        release,_ = _release_info(self.split)
        meta,index = _cache_files(self.split,release)
        fingerprint = _fingerprint(self.split,release)
        self.meta = _read_index_meta(meta)
        if not _matches(self.meta,index,release,fingerprint):
            build_index(self.split)
            self.meta = _read_index_meta(meta)
            if not _matches(self.meta,index,release,fingerprint):
                raise ValueError(f"reader index does not belong to the selected release in {self.split}")
        self.table = np.memmap(index, mode="r", dtype=DTYPE, shape=(self.meta["count"],))
        self._handles = OrderedDict()
        self._pid = None

    def __len__(self):
        return len(self.table)

    def __getstate__(self):
        return {"split": self.split}

    def __setstate__(self, state):
        self.__init__(state["split"])

    def _handle(self, shard):
        if self._pid != os.getpid():
            for h in self._handles.values():
                h.close()
            self._handles.clear()
            self._pid = os.getpid()
        if shard in self._handles:
            self._handles.move_to_end(shard)
        else:
            self._handles[shard] = (self.split/self.meta["shards"][shard]).open("rb")
            if len(self._handles)>16:
                self._handles.popitem(last=False)[1].close()
        return self._handles[shard]

    def __getitem__(self, index):
        ordinal = None
        if isinstance(index, tuple):
            ordinal, index = index
        r = self.table[index]
        handle = self._handle(int(r["shard"]))
        sample = {}
        for offset, length, keys in (("io","il",INPUTS), ("to","tl",TARGETS)):
            handle.seek(int(r[offset]))
            payload = handle.read(int(r[length]))
            if len(payload)!=int(r[length]):
                raise IOError(f"truncated record {r['id']!r}")
            with np.load(io.BytesIO(payload),allow_pickle=False) as data:
                sample.update({key:torch.from_numpy(data[key]) for key in keys})
        if r["recipe"]:
            t,n = int(r["t"]),int(r["n"])
            if (sample["values"].shape != (t,n) or sample["observed"].shape != (t,n)
                    or any(sample[key].shape != (t,) for key in ("time","Y","Y_known"))
                    or any(sample[key].shape != (n,) for key in ("channel_valid","R","R_known","E"))
                    or sample["time"][0].item() != 0 or sample["time"][-1].item() != int(r["w"])-1):
                raise ValueError(f"public sample dimensions or clock disagree with the native manifest: {r['id']!r}")
        sample["index"] = int(index)
        if ordinal is not None:
            sample["ordinal"] = int(ordinal)
        return sample


def collate(samples):
    batch = len(samples)
    length = max(s["values"].shape[0] for s in samples)
    width = max(s["values"].shape[1] for s in samples)
    result = {k:torch.zeros((batch, length, width),dtype=dtype) for k,dtype in
              (("values",torch.float32),("observed",torch.bool))}
    for key in ("time","row_valid","Y","Y_known"):
        result[key] = torch.zeros((batch,length),dtype=torch.float64 if key=="time" else torch.bool)
    for key in ("channel_valid","R","R_known","E"):
        result[key] = torch.zeros((batch,width),dtype=torch.bool)
    for j,s in enumerate(samples):
        t,c = s["values"].shape
        result["row_valid"][j,:t] = True
        for key in ("values","observed"):
            result[key][j,:t,:c] = s[key]
        for key in ("time","Y","Y_known"):
            result[key][j,:t] = s[key]
        for key in ("channel_valid","R","R_known","E"):
            result[key][j,:c] = s[key]
    result["index"] = torch.tensor([s["index"] for s in samples])
    if "ordinal" in samples[0]:
        result["ordinal"] = torch.tensor([s["ordinal"] for s in samples], dtype=torch.int64)
    return result


def apportion(counts, seats):
    counts = np.asarray(counts, dtype=np.int64)
    total = int(counts.sum())
    base, remainder = np.divmod(counts*seats,total)
    order = np.argsort(-remainder,kind="stable")
    base[order[:seats-int(base.sum())]] += 1
    return base


def consumption_order(table, seed, budget, epoch=0):
    """Return an epoch permutation with the edition's stratified budget prefix."""
    if not 0 < budget <= len(table):
        raise ValueError("budget must fall inside an epoch")
    from .replacement_sampling import is_replacement, replacement_order
    if is_replacement(table):
        return replacement_order(table, seed, budget, epoch)
    rng = np.random.default_rng(np.random.SeedSequence([seed,epoch]))
    strata = ((table["n"].astype(np.int32)*7+table["k"])*4+table["mode"])*128+table["focal"]
    ordered = np.argsort(strata,kind="stable")
    keys, sizes = np.unique(strata[ordered],return_counts=True)
    starts = np.r_[0,sizes.cumsum()]
    main = keys//128
    cells, boundaries = np.unique(main,return_index=True)
    ends = np.r_[boundaries[1:],len(keys)]
    quotas = apportion(np.add.reduceat(sizes,boundaries),budget)
    front,back=[],[]
    for left,right,quota in zip(boundaries,ends,quotas):
        for idx,take in enumerate(apportion(sizes[left:right],int(quota)),int(left)):
            block = ordered[starts[idx]:starts[idx+1]].copy()
            rng.shuffle(block)
            front.append(block[:take])
            back.append(block[take:])
    front,back = np.concatenate(front),np.concatenate(back)
    rng.shuffle(front)
    rng.shuffle(back)
    return np.concatenate((front,back))


def validation_halves(table, tiny=False):
    keys = np.stack([table["n"],table["family"],table["ancestor"]],axis=1)
    unique, inv = np.unique(keys,axis=0,return_inverse=True)
    buckets = defaultdict(list)
    half = np.zeros(len(unique),dtype=bool)
    for j,(n,f,i) in enumerate(unique):
        full = f"{PROFILE}|generic|{n}|{FAMILIES[f]}|{i}"
        buckets[(n,f)].append((hashlib.sha256(full.encode()).hexdigest(),int(i),j))
    for (n,f), group in buckets.items():
        if not tiny and len(group)!=750:
            raise ValueError(f"validation ancestor count for {(n,f)}: {len(group)}")
        take = (int(f)%2 == 0) if len(group)==1 else len(group)//2
        for _,_,j in sorted(group)[:int(take)]:
            half[j] = True
    mask = half[inv.reshape(-1)]
    return np.flatnonzero(mask),np.flatnonzero(~mask)


def selection_subset(table, selection, windows):
    """A seed-independent stratified subset of the established selection half."""
    if type(windows) is not int or not 0 < windows <= len(selection):
        raise ValueError(f"selection-windows must be in [1,{len(selection)}]")
    groups = defaultdict(list)
    for index in selection:
        row = table[index]
        key = tuple(int(row[field]) for field in ("n","k","mode","family"))
        groups[key].append(int(index))
    labels = sorted(groups)
    quotas = apportion([len(groups[key]) for key in labels],windows)
    version = "srsa-selection-subset-v1"
    prefix = (version + "|").encode("ascii")
    def order(index):
        identity = bytes(table[index]["id"])
        return hashlib.sha256(prefix + identity).digest(), identity
    selected, strata = [], []
    for key, quota in zip(labels,quotas):
        indices = groups[key]
        selected.extend(sorted(indices,key=order)[:int(quota)])
        n,k,mode,family = key
        strata.append(dict(n=n,k=k,mode=MODES[mode],family=FAMILIES[family],
                           available=len(indices),selected=int(quota)))
    indices = np.array(sorted(selected,key=lambda i:bytes(table[i]["id"])),dtype=np.int64)
    ids = [bytes(table[i]["id"]).decode("ascii") for i in indices]
    digest = hashlib.sha256("".join(x+"\n" for x in ids).encode("ascii")).hexdigest()
    return indices, dict(version=version,source_windows=len(selection),selected_windows=len(indices),
                         id_sha256=digest,id_encoding="ordered ASCII window IDs followed by LF",
                         strata=strata,window_ids=ids)
