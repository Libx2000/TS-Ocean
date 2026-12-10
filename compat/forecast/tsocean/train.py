from __future__ import annotations
import json
import math
import os
from pathlib import Path
import random
import time
import uuid

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .cache import Store
from .common import atomic_json, bind, digest, sha256, writer_lock
from .dataset import PatchDataset
from .model import ForecastUNet, channel_count, masked_loss


def save_checkpoint(path, state):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part." + uuid.uuid4().hex)
    torch.save(state, temp); os.replace(temp, path)


def fit(cfg, device="cuda", pilot=False, hours=23):
    t = cfg["training"]; root = Path(cfg["run_root"])
    store = Store(cfg)
    if not pilot:
        from .common import code_hash
        approval = json.loads((root / "audit/approval.json").read_text(encoding="utf-8"))
        if approval["configuration_sha256"] != digest(cfg) or approval["code_sha256"] != code_hash():
            raise RuntimeError("Audit approval does not match this configuration/code")
    if store.meta["pilot_only"] and not pilot:
        raise RuntimeError("Refusing production training on a pilot-only cache")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; CPU mode requires explicit --device cpu")
    seed = t["seed"]; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    amp = t["precision"] == "amp_fp16"
    if t["precision"] not in ("fp32", "amp_fp16") or (amp and device != "cuda"):
        raise ValueError("Use fp32, or explicitly enabled CUDA amp_fp16")
    train = PatchDataset(cfg, "train")
    val = PatchDataset(cfg, "validation", validation=True)
    val_ids = np.linspace(0, len(val) - 1, min(len(val), t["validation_samples"]), dtype=int)
    val_loader = DataLoader(Subset(val, val_ids), batch_size=t["batch_size"], shuffle=False,
                            num_workers=0, pin_memory=device == "cuda")
    model = ForecastUNet(channel_count(cfg), t["base_channels"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    manifest_hash = sha256(Path(cfg["cache_root"]) / "cache_manifest.json")
    with writer_lock(root, "train"):
        binding = bind(root, cfg, "run_manifest", {"cache_manifest_sha256": manifest_hash,
                       "pilot_only": bool(pilot), "torch_version": str(torch.__version__), "numpy_version": np.__version__})
        latest, best_path = root / "checkpoints/latest.pt", root / "checkpoints/best.pt"
        epoch, cursor, global_step, best, stale = 0, 0, 0, math.inf, 0
        if latest.exists():
            state = torch.load(latest, map_location="cpu", weights_only=True)
            if state["configuration_sha256"] != digest(cfg) or state["cache_manifest_sha256"] != manifest_hash:
                raise RuntimeError("Checkpoint recipe/cache differs; do not mix normalization or sources")
            if state["code_sha256"] != binding["code_sha256"]:
                raise RuntimeError("Checkpoint code differs; create a new run_root")
            model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
            for params in optimizer.state.values():
                for k, value in params.items():
                    if isinstance(value, torch.Tensor):
                        params[k] = value.to(device)
            scaler.load_state_dict(state["scaler"])
            epoch, cursor, global_step = state["epoch"], state["cursor"], state["global_step"]
            best, stale = state["best_validation"], state["stale_epochs"]
            torch.set_rng_state(state["torch_rng"].cpu())
            if device == "cuda" and state["cuda_rng"]:
                torch.cuda.set_rng_state_all(state["cuda_rng"])
        started = time.monotonic()
        def checkpoint(e, c):
            return {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "epoch": e, "cursor": c, "global_step": global_step, "best_validation": best,
                "stale_epochs": stale, "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else [],
                "configuration_sha256": digest(cfg), "code_sha256": binding["code_sha256"],
                "cache_manifest_sha256": manifest_hash, "pilot_only": bool(pilot)}
        while epoch < t["epochs"] and stale < t["early_stopping_patience"]:
            train.epoch = epoch
            order = np.random.default_rng(seed + epoch).permutation(len(train))
            limit = min(len(order), t["steps_per_epoch"] * t["batch_size"])
            chosen = order[:limit].tolist()
            loader = DataLoader(Subset(train, chosen[cursor:]), batch_size=t["batch_size"], shuffle=False,
                num_workers=t["num_workers"], pin_memory=device == "cuda", persistent_workers=False,
                multiprocessing_context="spawn" if t["num_workers"] else None)
            model.train(); losses = []
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                x, base, truth, mask, lead = [batch[k].to(device, non_blocking=True) for k in ("x", "base", "truth", "valid", "lead")]
                with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                    pred = base + model(x, lead)
                    loss = masked_loss(pred.float(), truth, mask, batch["depth"][0].to(device),
                                       batch["latitude"].to(device), t["depth_weight_scale_m"])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss; retain latest checkpoint for inspection")
                scaler.scale(loss).backward(); scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), t["gradient_clip"], error_if_nonfinite=True)
                scaler.step(optimizer); scaler.update()
                losses.append(float(loss.detach())); global_step += 1; cursor += len(x)
                if global_step % t["checkpoint_every_steps"] == 0:
                    save_checkpoint(latest, checkpoint(epoch, cursor))
                    print(f"TRAIN epoch={epoch} step={global_step} loss={np.mean(losses):.6g}", flush=True)
                if time.monotonic() - started >= hours * 3600:
                    save_checkpoint(latest, checkpoint(epoch, cursor))
                    atomic_json(root / "training_status.json", {"status": "checkpointed_budget", "epoch": epoch,
                        "global_step": global_step, "pilot_only": bool(pilot)})
                    return 75
            model.eval(); validation = []
            with torch.inference_mode():
                for batch in val_loader:
                    x, base, truth, mask, lead = [batch[k].to(device) for k in ("x", "base", "truth", "valid", "lead")]
                    with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                        pred = base + model(x, lead)
                    value = masked_loss(pred.float(), truth, mask, batch["depth"][0].to(device),
                                        batch["latitude"].to(device), t["depth_weight_scale_m"])
                    validation.append(float(value))
            metric = float(np.mean(validation))
            if not math.isfinite(metric):
                raise FloatingPointError("Nonfinite validation score")
            improved = metric < best
            stale = 0 if improved else stale + 1
            best = min(best, metric); epoch += 1; cursor = 0
            state = checkpoint(epoch, cursor)
            if improved:
                save_checkpoint(best_path, state)
            save_checkpoint(latest, state)
            log = {"epoch": epoch, "global_step": global_step, "training_loss": float(np.mean(losses)) if losses else None,
                   "validation_loss": metric, "best_validation": best, "selection_split": "validation",
                   "validation_fixed_patch_samples": len(val_ids), "pilot_only": bool(pilot)}
            atomic_json(root / "history" / f"epoch_{epoch:03d}.json", log)
            print(json.dumps(log), flush=True)
        atomic_json(root / "training_status.json", {"status": "finished", "epoch": epoch,
            "global_step": global_step, "best_validation": best, "pilot_only": bool(pilot)})
    return 0
