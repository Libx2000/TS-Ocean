"""Single-job experiment stages with manual scientific gates."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import zipfile

from .common import Budget,dependencies,finished,load_config,lock,read_json,root,atomic_json,require

STAGES=("check","smoke","pilot","numeric","approve-numerics","obs-audit","normalize","train-upstream",
        "forecast","pairs","train-correctors","validate","learn","freeze","test","later",
        "report","export")


def learn(c,budget,device):
    from .governance import require_numerics
    from .observations import audit
    from .data import normalize
    from .train import fit,fit_all
    from .predict import forecast
    from .pairs import build
    from .evaluate import run
    require_numerics(c)
    for name,action in (("obs-audit",lambda:audit(c,budget)),("normalize",lambda:normalize(c,budget)),
            ("train-upstream",lambda:fit(c,budget,device)),("forecast",lambda:forecast(c,budget,device)),
            ("pairs",lambda:build(c,budget)),("train-correctors",lambda:fit_all(c,budget,device)),
            ("validate",lambda:run(c,budget,"validation",device))):
        print(f"PIPELINE stage={name}",flush=True)
        result=action()
        if result:return result
    print("Calibration finished. Review validation, then manually freeze. No test/blind job auto-submitted.",flush=True)
    return 0


def report(c):
    import pandas as pd
    from .governance import require_frozen
    frames=[]
    for period in ("validation","test_seen","later_seen"):
        if not finished(c,"evaluation/"+period):continue
        if period!="validation":require_frozen(c)
        table=pd.read_csv(root(c)/"evaluation"/period/"paired_comparisons.csv")
        table.insert(0,"period",period);frames.append(table)
    if not frames:raise ValueError("No complete formal evaluation")
    combined=pd.concat(frames,ignore_index=True);combined.to_csv(root(c)/"cross_period_comparisons.csv",index=False)
    atomic_json(root(c)/"report_status.json",{"status":"summary_written","periods":len(frames),
        "journal_acceptance":"not inferred","seen_2019_2023_not_untouched":True,
        "seed_mean_scores_not_ensemble":True,"observational_independence_not_automatically_proven":True})
    return 0


def export(c):
    names=["experiment.json","numerical_lock.json","design_lock.json",
           "report_status.json","cross_period_comparisons.csv","observations/overlap_audit.json"]
    for folder in ("numeric","evaluation/validation","evaluation/test_seen","evaluation/later_seen"):
        d=root(c)/folder
        if d.is_dir():names.extend(str(p.relative_to(root(c))) for p in d.iterdir() if p.is_file() and p.suffix in (".csv",".json"))
    paths=[root(c)/name for name in names if (root(c)/name).is_file()]
    if not paths:raise ValueError("No lightweight results")
    if any(p.stat().st_size>128*1024**2 for p in paths):raise ValueError("Unexpectedly large summary; inspect before exporting")
    path=root(c)/("light_results_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+".zip")
    if path.exists():raise FileExistsError("Preserve existing export; retry in a later second")
    temp=path.with_suffix(".zip.part")
    with zipfile.ZipFile(temp,"x",compression=zipfile.ZIP_DEFLATED) as stream:
        for p in sorted(set(paths)):stream.write(p,p.relative_to(root(c)).as_posix())
    os.replace(temp,path);print(json.dumps({"path":str(path),"bytes":path.stat().st_size,
        "excludes":["weights","OOF fields","pair arrays","daily tables","maps","platform tokens","raw data"]}),flush=True)
    return 0


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=STAGES)
    p.add_argument("--config",required=True);p.add_argument("--workers",type=int,default=4)
    p.add_argument("--hours",type=float,default=22);p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--acknowledge",action="store_true")
    args=p.parse_args(argv)
    try:
        if args.workers<1:raise ValueError("Positive worker count required")
        c=load_config(args.config);b=dependencies(c);budget=Budget(args.hours)
        if args.stage=="check":
            print(json.dumps({"status":"metadata_ready","output_root":str(root(c)),"cache_root":b["cache_root"],
                "scope":"metadata only; real data, numeric performance and GPU are checked within stages"}));return 0
        with lock(c):
            if args.stage=="smoke":
                from .smoke import run
                return run(c,args.device)
            if args.stage in ("pilot","numeric"):
                from .numerical import run
                return run(c,budget,args.workers,args.stage=="pilot")
            if args.stage=="approve-numerics":
                from .governance import approve_numerics
                print(json.dumps(approve_numerics(c,args.acknowledge)));return 0
            if args.stage=="obs-audit":
                from .observations import audit
                return audit(c,budget)
            if args.stage=="normalize":
                from .data import normalize
                return normalize(c,budget)
            if args.stage in ("train-upstream","forecast","pairs","train-correctors","validate","learn"):
                from .governance import require_numerics
                require_numerics(c)
                if args.stage=="learn":return learn(c,budget,args.device)
                if args.stage in ("train-upstream","train-correctors"):
                    from .train import fit,fit_all
                    return fit(c,budget,args.device) if args.stage=="train-upstream" else fit_all(c,budget,args.device)
                if args.stage=="forecast":
                    from .predict import forecast
                    return forecast(c,budget,args.device)
                if args.stage=="pairs":
                    from .pairs import build
                    return build(c,budget)
                from .evaluate import run
                return run(c,budget,"validation",args.device)
            if args.stage=="freeze":
                from .governance import freeze
                print(json.dumps(freeze(c,args.acknowledge)));return 0
            if args.stage in ("test","later"):
                from .evaluate import run
                return run(c,budget,"test_seen" if args.stage=="test" else "later_seen",args.device)
            if args.stage=="report":return report(c)
            if args.stage=="export":return export(c)

    except (ValueError,RuntimeError,OSError,KeyError,FloatingPointError) as exc:
        print(f"TS-Ocean v3 stopped: {exc}\nNo automatic approval, job fanout or deletion performed.",file=sys.stderr);return 2


if __name__=="__main__":raise SystemExit(main())
