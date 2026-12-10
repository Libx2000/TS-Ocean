from datetime import date
import json
import os
from pathlib import Path
import uuid

import numpy as np
import torch
import xarray as xr

from .cache import Store
from .common import digest, code_hash, sha256, writer_lock
from .dataset import make_input
from .model import ForecastUNet, channel_count


def forecast(cfg, split, device="cuda", pilot=False):
    store = Store(cfg); root = Path(cfg["run_root"])
    if store.meta["pilot_only"] and not pilot:
        raise RuntimeError("Pilot-only cache cannot produce production forecasts")
    checkpoint = root / "checkpoints/best.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (state["configuration_sha256"] != digest(cfg) or state["code_sha256"] != code_hash()
            or state["cache_manifest_sha256"] != sha256(Path(cfg["cache_root"]) / "cache_manifest.json")):
        raise RuntimeError("Best checkpoint recipe/code/cache differs")
    if state["pilot_only"] != bool(pilot):
        raise RuntimeError("Cannot relabel a pilot checkpoint as a formal model")
    model = ForecastUNet(channel_count(cfg), cfg["training"]["base_channels"]).to(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model.load_state_dict(state["model"]); model.eval()
    rows = [r for r in store.rows if r["split"] == split]
    if not rows:
        raise ValueError("No samples for requested split")
    origin = date.fromisoformat(rows[0]["day"]).toordinal()
    rows = [r for r in rows if (date.fromisoformat(r["day"]).toordinal() - origin) % cfg["evaluation"]["initialization_stride_days"] == 0]
    ids = [cfg["ocean_variables"].index(v) for v in ("thetao", "so")]
    checkpoint_hash = sha256(checkpoint)
    output = root / "forecasts" / split
    with writer_lock(output, "predict"):
        for row in rows:
            path = output / (row["day"] + ".nc")
            if path.exists():
                with xr.open_dataset(path) as old:
                    if old.attrs["checkpoint_sha256"] != checkpoint_hash or old.attrs["configuration_sha256"] != digest(cfg):
                        raise RuntimeError("Existing forecast differs; preserve and inspect")
                continue
            x, base, mask = make_input(store, row)
            means, std = [store.norm["ocean_" + k][ids, :, None, None] for k in ("mean", "std")]
            outputs = []
            with torch.inference_mode():
                tensor = torch.from_numpy(x[None]).to(device)
                for lead in cfg["lead_days"]:
                    delta = model(tensor, torch.tensor([lead], device=device, dtype=torch.float32))[0].cpu().numpy()
                    state_pred = (base + delta) * std + means
                    outputs.append(np.where(mask, state_pred, np.nan).astype("float32"))
            values = np.stack(outputs)
            ds = xr.Dataset({v: (("lead", "depth", "lat", "lon"), values[:, i])
                             for i, v in enumerate(("thetao", "so"))},
                coords={"lead": cfg["lead_days"], "depth": store.grid["depth"], "lat": store.grid["lat"],
                        "lon": store.grid["lon"], "target_day": ("lead", np.array(row["targets"], "datetime64[ns]"))})
            ds.thetao.attrs.update(units="degree_Celsius", temperature_type="potential_temperature_surface_reference")
            ds.so.attrs.update(units="1", salinity_type="practical_salinity")
            ds.attrs.update(initial_day_label=row["day"], initialization_time=row["initialization_time"],
                lead_note="target daily label = last historical daily label + lead; target mean interval starts at initialization + lead - 1 days",
                configuration_sha256=digest(cfg), code_sha256=code_hash(), checkpoint_sha256=checkpoint_hash,
                split=split, pilot_only=int(pilot), ensemble_members=1,
                future_reanalysis_forcing_used=0, inference="whole buffered regional field, not stitched patches")
            temp = path.with_name(path.name + ".part." + uuid.uuid4().hex)
            enc = {v: {"dtype": "float32", "zlib": True, "complevel": 2, "_FillValue": np.nan} for v in ("thetao", "so")}
            ds.to_netcdf(temp, engine="netcdf4", encoding=enc); os.rename(temp, path)
            print(f"FORECAST {row['day']} {split}", flush=True)

