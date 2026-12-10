"""Source-coverage audit. A platform holdout is never proof of independence."""
import csv
from collections import Counter
import hashlib
from pathlib import Path
import numpy as np
import xarray as xr

from .common import atomic_json,checkpoint_status,complete,dependencies,finished,read_json,root,sha


def token(group):return hashlib.sha256(str(group).encode()).hexdigest()


def audit(c,budget):
    if finished(c,"observations"):return 0
    b=dependencies(c);prepared=Path(b["prepared_root"])/"en4"
    files=sorted(prepared.glob("en4_????-??.nc"))
    if not files:raise ValueError("Prepared EN4 monthly files not found")
    catalogue=c["observations"]["glorys_profile_catalog"];catalogue_keys=None
    if catalogue is not None:
        path=Path(catalogue)
        if not path.is_file() or path.is_symlink() or path.stat().st_size>128*1024**2:
            raise ValueError("GLORYS catalogue must be a regular local CSV <=128MiB")
        catalogue_keys=set()
        with path.open(encoding="utf-8-sig",newline="") as f:
            reader=csv.DictReader(f,strict=True)
            if not {"platform_group","observation_day"}.issubset(reader.fieldnames or []):
                raise ValueError("Catalogue schema needs canonical platform_group and observation_day")
            for i,row in enumerate(reader):
                if i>=2000000:raise ValueError("Catalogue row limit exceeded")
                from datetime import date
                day=date.fromisoformat(row["observation_day"]).isoformat()
                catalogue_keys.add((token(row["platform_group"]),day))
        catalogue_hash=sha(path)
    else:catalogue_hash=None
    counts=Counter();platforms={};potential=0;receipts=[]
    for path in files:
        month=path.stem[-7:]
        record_path=root(c)/"observations/months"/(month+".json")
        stat=path.stat();source={"bytes":stat.st_size,"mtime_ns":stat.st_mtime_ns,"catalogue_sha256":catalogue_hash}
        if record_path.exists():
            item=read_json(record_path)
            if item["source"]!=source:raise ValueError("EN4 audit source changed")
        else:
            if budget.expired():checkpoint_status(c,"observations","checkpointed_budget",months_completed=len(receipts));return 75
            with xr.open_dataset(path) as ds:
                group=ds.platform_group.values.astype(str);split=ds.split.values.astype(str)
                day=ds.observation_time.values.astype("datetime64[D]").astype(str)
            subsets={s:sorted({token(g) for g,sp in zip(group,split) if sp==s}) for s in np.unique(split)}
            matched=0 if catalogue_keys is None else sum((token(g),d) in catalogue_keys for g,d in zip(group,day))
            item={"source":source,"profile_counts":dict(Counter(split)),"platform_tokens":subsets,
                  "potential_common_platform_day_records":matched}
            atomic_json(record_path,item)
        counts.update(item["profile_counts"]);potential+=item["potential_common_platform_day_records"]
        for name,values in item["platform_tokens"].items():platforms.setdefault(name,set()).update(values)
        receipts.append(str(record_path.relative_to(root(c)/"observations")))
    validation=platforms.get("validation",set());other=platforms.get("assimilation_candidate",set())
    result={"profile_counts":dict(counts),"platform_groups":{q:len(v) for q,v in platforms.items()},
        "internal_split_platform_overlap":len(validation&other),"months":len(files),
        "GLORYS_catalogue_available":catalogue is not None,"catalogue_complete_asserted_by_user":c["observations"]["catalog_complete_asserted"],
        "potential_common_platform_day_records":potential if catalogue_keys is not None else None,
        "independent_of_GLORYS_proven":False,
        "limitation":"Without an independently documented complete assimilation-source catalogue, overlap is unresolved. Even canonical platform/day linkage is not an exact profile proof; no match is not proof of independence.",
        "requires_external_evidence":["GLORYS product/version and assimilation-source documentation","matching complete source catalogue or defensibly independent observational source"],
        "no_raw_platform_identifiers_exported":True}
    atomic_json(root(c)/"observations/overlap_audit.json",result)
    complete(c,"observations",[*receipts,"overlap_audit.json"],independence_proven=False)
    return 0
