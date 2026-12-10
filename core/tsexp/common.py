"""Strict configuration, frozen dependencies, atomic receipts and bounded stages."""
from contextlib import contextmanager
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid


def read_json(path):
    path = Path(path)
    if path.stat().st_size > 16 * 1024 ** 2:
        raise ValueError("Metadata exceeds 16 MiB")
    def unique(items):
        d = {}
        for k,v in items:
            if k in d:
                raise ValueError("Duplicate JSON key")
            d[k] = v
        return d
    def bad(_):
        raise ValueError("Nonfinite JSON number")
    def finite(s):
        x = float(s)
        return x if math.isfinite(x) else bad(s)
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique,
                      parse_constant=bad, parse_float=finite)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(8 * 1024 ** 2),b""):
            h.update(b)
    return h.hexdigest()


def code_hash():
    h = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()


def atomic_json(path,value):
    p = Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    t = p.with_name(p.name + ".part." + uuid.uuid4().hex)
    t.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(t,p)


def load_config(path):
    p = Path(path).resolve(); c = read_json(p)
    required = ("schema_version","baseline_package","baseline_config","structure_package","output_root",
        "expected_baseline_code_sha256","expected_baseline_config_sha256","expected_structure_code_sha256",
        "periods","lead_days","normalization","numerical","repair","smoothing","upstream","pairs",
        "corrector","loss","evaluation","bootstrap","observations","explicit_synthetic_test","initialization_stride_days")
    if not isinstance(c,dict) or any(k not in c for k in required) or c["schema_version"] != 3:
        raise ValueError("Use experiments_v3/configs/hpc.json, NOT preprocessing/v1/v2 configs")
    order = ("upstream_fit","upstream_selection","correction_fit","validation","test_seen","later_seen")
    previous = None
    for key in order:
        interval = c["periods"].get(key)
        if (not isinstance(interval,list) or len(interval)!=2 or any(type(v) is not int for v in interval)
                or interval[0]>interval[1] or (previous is not None and interval[0]<=previous)):
            raise ValueError("All fit/selection/correction/evaluation periods must be disjoint and ordered")
        previous = interval[1]
    for key in ("baseline_package","baseline_config","structure_package","output_root"):
        q = Path(c[key]); c[key] = str(q if q.is_absolute() else (p.parent/q).resolve())
    if (not c["lead_days"] or any(type(v) is not int or v<=0 for v in c["lead_days"])
            or len(set(c["lead_days"]))!=len(c["lead_days"])):
        raise ValueError("Positive unique discrete leads required")
    if c["initialization_stride_days"]<1 or not 0<c["normalization"]["minimum_valid_day_fraction"]<=1:
        raise ValueError("Invalid sampling/normalization settings")
    if (not c["numerical"]["iteration_budgets"] or c["numerical"]["selected_budget"] not in c["numerical"]["iteration_budgets"]
            or any(type(v) is not int or v<=0 for v in c["numerical"]["iteration_budgets"])):
        raise ValueError("Selected numerical budget must be among positive declared budgets")
    seeds = c["corrector"]["seeds"]
    if (len(seeds)<3 or len(set(seeds))!=len(seeds) or any(type(v) is not int or v<0 for v in seeds)
            or c["corrector"]["variants"] != ["unconstrained","physical"]):
        raise ValueError("At least three seeds and both matched-capacity variants are required")
    if type(c["explicit_synthetic_test"]) is not bool:
        raise ValueError("Synthetic test flag must be explicit")
    if (c["evaluation"]["primary_temperature_threshold_c"]!=.2 or
            .2 not in c["evaluation"]["temperature_thresholds_c"]):
        raise ValueError("This release fixes the primary layer definition at 0.2 C")
    if (not set(c["numerical"]["lead_days"]).issubset(c["lead_days"]) or
            c["numerical"]["dates_per_season"]<1 or c["numerical"]["columns_per_stratum"]<1):
        raise ValueError("Invalid predeclared numerical sampling")
    if any(v<0 or v>1 for v in c["numerical"]["strengths"]):
        raise ValueError("Cost matching only scales down paths within [0,1]")
    for section in ("upstream","corrector"):
        for key in ("batch_size","epochs","steps_per_epoch","validation_samples","checkpoint_every_steps"):
            if type(c[section][key]) is not int or c[section][key]<1:
                raise ValueError(f"Invalid {section}.{key}")
    for section in ("repair","loss"):
        if any(type(v) not in (int,float) or v<=0 for v in c[section].values()):
            raise ValueError(f"All {section} values must be positive")
    for key in ("width","blocks"):
        if type(c["corrector"][key]) is not int or c["corrector"][key]<1:
            raise ValueError("Corrector width/blocks must be positive integers")
    return c


def dependencies(c):
    sys.dont_write_bytecode = True
    root = Path(c["baseline_package"]).resolve(); sroot = Path(c["structure_package"]).resolve()
    for p in (root/"vendor",root,sroot):
        sys.path.insert(0,str(p))
    old = importlib.import_module("tsocean.common")
    sc = importlib.import_module("structure.common")
    if Path(old.__file__).resolve().parents[1]!=root or Path(sc.__file__).resolve().parents[1]!=sroot:
        raise RuntimeError("Different imported dependency package; start a fresh process")
    b = old.load_config(c["baseline_config"])
    if old.code_hash()!=c["expected_baseline_code_sha256"] or old.digest(b)!=c["expected_baseline_config_sha256"]:
        raise RuntimeError("Frozen v1 code/config differs; do not bypass provenance pins")
    if sc.code_hash()!=c["expected_structure_code_sha256"]:
        raise RuntimeError("Frozen v2 diagnostic code differs")
    output = Path(c["output_root"]).resolve()
    for protected in (root,sroot,Path(b["cache_root"]).resolve(),Path(b["prepared_root"]).resolve(),Path(b["run_root"]).resolve()):
        if output==protected or output in protected.parents or protected in output.parents:
            raise ValueError("New output root must be separate from all frozen code/data/results")
    if not set(c["lead_days"]).issubset(b["lead_days"]):
        raise ValueError("Leads differ from the cached input specification")
    return b


def root(c):
    return Path(c["output_root"])


def binding(c):
    return {"configuration_sha256":digest(c),"code_sha256":code_hash(),"explicit_synthetic_test":c["explicit_synthetic_test"]}


def bind(c):
    from importlib.metadata import version,PackageNotFoundError
    versions={}
    for name in ("numpy","pandas","xarray","gsw","netCDF4","torch"):
        try:versions[name]=version(name)
        except PackageNotFoundError:versions[name]="not_installed"
    p = root(c)/"experiment.json"
    record = {**binding(c),"configuration":c,"runtime_versions":versions}
    if p.exists() and read_json(p)!=record:
        raise ValueError("Different code/config in this output root; preserve it and use a new version")
    atomic_json(p,record)


@contextmanager
def lock(c):
    root(c).mkdir(parents=True,exist_ok=True); p = root(c)/".v3.lock"
    fd = os.open(p,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(fd,"w") as f:
        json.dump({"pid":os.getpid(),"job":os.environ.get("SLURM_JOB_ID","local")},f)
    try:
        bind(c); yield
    finally:
        p.unlink(missing_ok=True)


def checkpoint_status(c,directory,status,**extra):
    atomic_json(root(c)/directory/"status.json",{**binding(c),"status":status,**extra})


def finished(c,directory):
    p = root(c)/directory/"status.json"
    if not p.exists():
        return False
    r = read_json(p)
    if any(r.get(k)!=v for k,v in binding(c).items()):
        raise ValueError("Stage status recipe differs")
    if r["status"]!="finished":
        return False
    for name,expected in r.get("files",{}).items():
        if sha(root(c)/directory/name)!=expected:
            raise ValueError("Committed stage artifact changed")
    return True


def complete(c,directory,files,**extra):
    checkpoint_status(c,directory,"finished",files={str(p):sha(root(c)/directory/p) for p in files},**extra)


def require(c,directory):
    if not finished(c,directory):
        raise ValueError(f"Finish stage {directory} first")


class Budget:
    def __init__(self,hours):
        if not math.isfinite(hours) or hours<=0:
            raise ValueError("Positive finite runtime budget required")
        self.deadline=time.monotonic()+3600*hours
    def expired(self):
        return time.monotonic()>=self.deadline


def period_rows(rows,interval,stride=1):
    from datetime import date
    low,high=interval
    selected=[r for r in rows if all(low<=int(day[:4])<=high for day in [*r["history"],*r["targets"]])]
    if not selected:
        raise ValueError(f"No complete samples in requested period {interval}")
    origin=date.fromisoformat(selected[0]["day"]).toordinal()
    return [r for r in selected if (date.fromisoformat(r["day"]).toordinal()-origin)%stride==0]
