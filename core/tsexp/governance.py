"""Author-reviewed numerical design and frozen all-seed model selection."""
from .common import atomic_json,binding,finished,read_json,require,root,sha


def approve_numerics(c,acknowledged):
    if not acknowledged:raise ValueError("Review numerical traces/failures and pass --acknowledge")
    if c["explicit_synthetic_test"]:raise ValueError("Synthetic tests cannot approve formal experiments")
    require(c,"numeric")
    record={**binding(c),"numeric_status_sha256":sha(root(c)/"numeric/status.json"),
        "selected_iteration_budget":c["numerical"]["selected_budget"],
        "meaning":"author accepts reporting residual violations and equal-cost failures, NOT proof of convergence/success"}
    p=root(c)/"numerical_lock.json"
    if p.exists() and read_json(p)!=record:raise ValueError("Different numerical design already approved")
    atomic_json(p,record);return record


def require_numerics(c):
    record=read_json(root(c)/"numerical_lock.json")
    if any(record.get(k)!=v for k,v in binding(c).items()):raise ValueError("Numerical lock differs")
    require(c,"numeric")
    if sha(root(c)/"numeric/status.json")!=record["numeric_status_sha256"]:raise ValueError("Numerical status changed")


def freeze(c,acknowledged):
    if not acknowledged:raise ValueError("Review all validation seeds, censoring and EN4 source limits; pass --acknowledge")
    if c["explicit_synthetic_test"]:raise ValueError("Synthetic tests cannot authorize formal holdout evaluation")
    require_numerics(c);require(c,"observations");require(c,"evaluation/validation");require(c,"upstream")
    files={"upstream/checkpoints/best.pt":sha(root(c)/"upstream/checkpoints/best.pt"),
        "normalization/early_statistics.npz":sha(root(c)/"normalization/early_statistics.npz"),
        "evaluation/validation/status.json":sha(root(c)/"evaluation/validation/status.json"),
        "observations/status.json":sha(root(c)/"observations/status.json"),"numerical_lock.json":sha(root(c)/"numerical_lock.json")}
    from .train import model_directory
    for seed in c["corrector"]["seeds"]:
        for variant in c["corrector"]["variants"]:
            d=model_directory(variant,seed);require(c,d)
            files[d+"/checkpoints/best.pt"]=sha(root(c)/d/"checkpoints/best.pt")
    record={**binding(c),"files":files,"all_seeds_retained":True,"best_seed_selection_forbidden":True,
        "EN4_independence_proven":False,"seen_periods":[c["periods"]["test_seen"],c["periods"]["later_seen"]],
        "meaning":"design/checkpoint freeze, NOT a favorable result or journal acceptance"}
    p=root(c)/"design_lock.json"
    if p.exists() and read_json(p)!=record:raise ValueError("A different frozen design exists")
    atomic_json(p,record);return record


def require_frozen(c):
    record=read_json(root(c)/"design_lock.json")
    if any(record.get(k)!=v for k,v in binding(c).items()):raise ValueError("Frozen design differs from code/config")
    for name,expected in record["files"].items():
        if sha(root(c)/name)!=expected:raise ValueError("Frozen artifact changed")
    require(c,"evaluation/validation")
    return record
