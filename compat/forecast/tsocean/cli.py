import argparse
import json
import os
from pathlib import Path

from .common import atomic_json, code_hash, digest, gate, load_config


def approve(cfg, acknowledged=False):
    if not acknowledged:
        raise ValueError("Review audit results first; then explicitly pass --acknowledge-audit")
    status = Path(cfg["run_root"]) / "audit/audit_status.json"
    info = json.loads(status.read_text(encoding="utf-8"))
    if info["status"] != "finished" or info["pilot_only"]:
        raise ValueError("Only a completed non-pilot audit can be approved for formal training")
    atomic_json(status.parent / "approval.json", {"configuration_sha256": digest(cfg),
        "code_sha256": code_hash(), "status": "author_approved_method_and_scope_not_a_scientific_success_claim"})


def main():
    parser = argparse.ArgumentParser(description="TS-Ocean P1 audit and P2 high-resolution deterministic baseline")
    parser.add_argument("stage", choices=["check", "audit", "cache", "approve", "train", "predict", "evaluate"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--split", choices=["validation", "test_seen", "later_seen"], default="validation")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--hours", type=float, default=23)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--acknowledge-audit", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.hours <= 0:
        parser.error("Workers and hours must be positive")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    print(f"Experiment config: {Path(args.config).resolve()}", flush=True)
    cfg = load_config(args.config)
    if args.stage == "check":
        audit = gate(cfg, args.pilot)
        print(json.dumps({"prepared_audit": audit, "config_sha256": digest(cfg), "experiment_code_sha256": code_hash()}, ensure_ascii=False))
    elif args.stage == "audit":
        from .audit import run
        run(cfg, args.workers, args.pilot)
    elif args.stage == "cache":
        from .cache import build
        print(build(cfg, args.workers, args.pilot))
    elif args.stage == "approve":
        approve(cfg, args.acknowledge_audit)
    elif args.stage == "train":
        from .train import fit
        return fit(cfg, args.device, args.pilot, args.hours)
    elif args.stage == "predict":
        from .predict import forecast
        forecast(cfg, args.split, args.device, args.pilot)
    elif args.stage == "evaluate":
        from .evaluate import run
        run(cfg, args.split, args.pilot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
