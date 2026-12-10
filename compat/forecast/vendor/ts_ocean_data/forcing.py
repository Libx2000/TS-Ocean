"""Offline CRA5 decoding and area-weighted regional aggregation.

CRA5 does not contain the heat/evaporation fluxes needed for E5. This module
never invents them from cloud cover or 1000-hPa humidity.
"""
from __future__ import annotations
import importlib
import json
from datetime import datetime
from pathlib import Path
import sys
import time
import uuid

import numpy as np
import xarray as xr
from netCDF4 import Dataset, date2num

from .common import (atomic_netcdf, canonical_grid, completed, provenance, sha256,pipeline_code_hash,
                     source_record, subset_region)
from .inventory import read_manifest

UNITS = {"u10": "m s-1", "v10": "m s-1", "u100": "m s-1", "v100": "m s-1",
         "t2m": "K", "tcc": "1", "sp": "Pa", "tp": "m", "msl": "Pa",
         "q_1000": "kg kg-1", "t_1000": "K", "tau_x_proxy": "N m-2", "tau_y_proxy": "N m-2"}


def grid_edges(centers):
    centers = np.asarray(centers, dtype=float)
    if len(centers) < 2 or np.any(np.diff(centers) <= 0):
        raise ValueError("At least two increasing grid centers required")
    mid = (centers[:-1] + centers[1:]) / 2
    return np.r_[centers[0] - (mid[0] - centers[0]), mid, centers[-1] + (centers[-1] - mid[-1])]


def overlap_weights(source, target, latitude=False):
    se, te = grid_edges(source), grid_edges(target)
    left = np.maximum(te[:-1, None], se[None, :-1])
    right = np.minimum(te[1:, None], se[None, 1:])
    overlap = np.maximum(right - left, 0)
    if latitude:
        overlap = np.where(overlap > 0, np.sin(np.deg2rad(right)) - np.sin(np.deg2rad(left)), 0)
        total = np.sin(np.deg2rad(te[1:])) - np.sin(np.deg2rad(te[:-1]))
    else:
        total = np.diff(te)
    if not np.allclose(overlap.sum(axis=1), total, rtol=1e-7, atol=1e-10):
        raise ValueError("Source does not fully cover target cell bounds")
    return overlap / total[:, None]


def area_average(values, source_lat, source_lon, target_lat, target_lon):
    wy = overlap_weights(source_lat, target_lat, latitude=True)
    wx = overlap_weights(source_lon, target_lon)
    finite = np.isfinite(values)
    out = np.einsum("ai,...ij,bj->...ab", wy, np.where(finite, values, 0), wx, optimize=True)
    coverage = np.einsum("ai,...ij,bj->...ab", wy, finite.astype(float), wx, optimize=True)
    return np.where(coverage > 0.999999, out, np.nan).astype(np.float32)


def wind_proxy(u, v, cfg):
    magnitude = np.hypot(u, v)
    factor = cfg["drag_proxy"]["air_density"] * cfg["drag_proxy"]["drag_coefficient"] * magnitude
    return factor * u, factor * v


def init_offline_decoder(cfg, device):
    """Use local weights explicitly; no torch-hub/CDS downloads on compute nodes."""
    import torch
    checkpoint = Path(cfg["cra5_checkpoint"])
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Local decoder checkpoint missing: {checkpoint}")
    sys.path.insert(0, cfg["cra5_code_root"])
    module = importlib.import_module("cra5.api.cra5_api")
    from cra5.models.compressai.zoo.image import model_architectures
    from cra5.models.compressai.zoo.pretrained import load_pretrained
    if cfg.get("cra5_attention_backend", "source_default") != "source_default":
        raise ValueError("Preserve the source attention implementation; backend changes require entropy-index equivalence validation")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; decoding is a GPU job")
        probe = torch.ones(8, device="cuda")
        _ = probe + probe
        torch.cuda.synchronize()
    def local_factory(quality, pretrained=True, **kwargs):
        if quality != 268:
            raise ValueError("Only the supplied 268-channel codec is supported")
        try:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        except TypeError as exc:
            raise RuntimeError("PyTorch must support weights_only=True; upgrade the decoder environment") from exc
        if "state_dict" in state:
            state = state["state_dict"]
        if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
            raise ValueError("Expected a tensor-only model state_dict")
        return model_architectures["vaeformer-pretrained"].from_state_dict(load_pretrained(state))
    module.vaeformer_pretrained = local_factory
    api = module.cra5_api(device=device, local_root=cfg["cra5_root"], initialize_era5=False)
    if len(api.vname_to_channels) != 268:
        raise ValueError("CRA5 channel mapping differs from expected 268-channel codec")
    return api


def create_hourly_file(path, stamps, lat, lon, names, cfg, metadata):
    nc = Dataset(path, "w", format="NETCDF4")
    for dim, size in (("time", len(stamps)), ("lat", len(lat)), ("lon", len(lon))):
        nc.createDimension(dim, size)
    t = nc.createVariable("time", "f8", ("time",))
    t.units = "hours since 1970-01-01 00:00:00"
    t.calendar = "proleptic_gregorian"
    t[:] = date2num(stamps, t.units, t.calendar)
    for name, val, unit in (("lat", lat, "degrees_north"), ("lon", lon, "degrees_east")):
        var = nc.createVariable(name, "f4", (name,))
        var[:] = val
        var.units = unit
    for name in names:
        v = nc.createVariable(name, "f4", ("time", "lat", "lon"), fill_value=np.nan,
                              zlib=True, complevel=cfg["compression"], shuffle=True,
                              chunksizes=(1, min(len(lat), 64), min(len(lon), 64)))
        v.units = UNITS[name]
        v.coordinates = "time lat lon"
        if name == "tp":
            v.note = "raw denormalized CRA5 channel; not differenced and not clipped; temporal semantics unverified unless config confirms"
        if "1000" in name:
            v.note = "1000 hPa pressure-level quantity, NOT a 2-m surface-humidity observation"
        if "proxy" in name:
            v.note = "constant Cd wind-derived proxy; NOT ERA5 stress, NOT COARE, excludes ocean current"
    nc.setncatts(metadata)
    return nc


def process_cra5(cfg, month, device="cuda", start=None, end=None):
    from .common import fingerprint
    rows = read_manifest(cfg, month, "cra5")
    rows = [r for r in rows if (start is None or r["time"][:10] >= start) and (end is None or r["time"][:10] <= end)]
    if not rows:
        raise ValueError("No CRA5 files after date filtering")
    groups = {}
    for row in rows:
        groups.setdefault(row["time"][:10], []).append(row["time"])
    for day, times in groups.items():
        expected = [day + f"T{h:02d}:00:00" for h in range(24)]
        if sorted(times) != expected:
            raise ValueError(f"CRA5 day is not exactly 24 unique UTC hours: {day}")
    suffix = f"_{start}_{end}" if start or end else ""
    root = Path(cfg["output_root"])
    output = root / "atmosphere_hourly" / f"cra5_{month}{suffix}.nc"
    native = root / "atmosphere_native_hourly" / f"cra5_native_{month}{suffix}.nc"
    if completed(output, cfg) and (not cfg["cra5_keep_native_hourly"] or completed(native, cfg)):
        print(f"Already complete: CRA5 {month}")
        return
    # Restart refuses to silently replace a valid single product left by interruption.
    if output.exists() or (cfg["cra5_keep_native_hourly"] and native.exists()):
        raise FileExistsError("Partial product pair exists; preserve it and use a new output_root to rerun")
    ocean_path = root / "ocean" / f"ocean_{month}.nc"
    if not ocean_path.exists():
        raise FileNotFoundError("Run the corresponding unfiltered ocean month first")
    with xr.open_dataset(ocean_path) as ocean:
        target_lat, target_lon = ocean.lat.values, ocean.lon.values
    latitude = np.linspace(90, -90, 721)
    longitude = np.arange(1440) / 4
    yi = np.flatnonzero((latitude >= target_lat.min() - 0.5) & (latitude <= target_lat.max() + 0.5))
    xi = np.flatnonzero((longitude >= target_lon.min() - 0.5) & (longitude <= target_lon.max() + 0.5))
    ys, xs = slice(yi[0], yi[-1] + 1), slice(xi[0], xi[-1] + 1)
    slat, slon = latitude[ys][::-1], longitude[xs]
    overlap_weights(slat, target_lat, True)
    overlap_weights(slon, target_lon)
    api = init_offline_decoder(cfg, device)
    import torch
    names = cfg["cra5_variables"]
    ids = [api.vname_to_channels[v] for v in names]
    mean = api.mean[ids].detach().cpu().numpy().reshape(len(ids), 1, 1)
    std = api.std[ids].detach().cpu().numpy().reshape(len(ids), 1, 1)
    checkpoint_hash = sha256(cfg["cra5_checkpoint"])
    code_hash = sha256(Path(cfg["cra5_code_root"]) / "cra5/api/cra5_api.py")
    metadata = {"title": "CRA5 lossy reconstruction, regional selected channels",
                "pipeline_code_sha256":pipeline_code_hash(),
                "configuration_sha256": fingerprint(cfg), "checkpoint_sha256": checkpoint_hash,
                "decoder_api_sha256": code_hash, "tp_semantics": cfg["cra5_tp_semantics"],
                "missing_forcing": "ssr,str,sshf,slhf,e,d2m; cannot run complete E5 from this alone",
                "torch_version": torch.__version__, "device": device,
                "attention_backend":cfg.get("cra5_attention_backend","source_default"),
                "pipeline_version": "1.0.0", "processing_complete": 0}
    all_names = names + ["tau_x_proxy", "tau_y_proxy"]
    output.parent.mkdir(parents=True, exist_ok=True)
    native.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name + ".part." + uuid.uuid4().hex)
    native_temp = native.with_name(native.name + ".part." + uuid.uuid4().hex)
    stamps = [datetime.fromisoformat(r["time"]) for r in rows]
    nc = create_hourly_file(temp, stamps, target_lat, target_lon, all_names, cfg, metadata)
    native_nc = create_hourly_file(native_temp, stamps, slat, slon, all_names, cfg, metadata) if cfg["cra5_keep_native_hourly"] else None
    timings = []
    negative_tp = 0
    try:
        for i, row in enumerate(rows):
            begin = time.monotonic()
            with torch.inference_mode():
                result = api.decode_from_bin(custom_path=row["path"], return_format="normalized")
                tensor = result["x_hat"]
                if tuple(tensor.shape) != (1, 268, 721, 1440):
                    raise ValueError(f"Unexpected full reconstructed shape: {tensor.shape}")
                selected = tensor[0, ids, ys, xs].float().cpu().numpy()[:, ::-1, :]
            values = selected * std + mean
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite codec output: {row['path']}")
            fields = {name: values[j] for j, name in enumerate(names)}
            fields["tau_x_proxy"], fields["tau_y_proxy"] = wind_proxy(fields["u10"], fields["v10"], cfg)
            negative_tp += int((fields["tp"] < 0).sum())
            for name in all_names:
                nc[name][i] = area_average(fields[name], slat, slon, target_lat, target_lon)
                if native_nc is not None:
                    native_nc[name][i] = fields[name]
            del result, tensor, selected, values, fields
            timings.append(time.monotonic() - begin)
            print(f"CRA5 {row['time']} {timings[-1]:.2f}s [{i+1}/{len(rows)}]", flush=True)
        nc.processing_complete = 1
        if native_nc is not None:
            native_nc.processing_complete = 1
    finally:
        nc.close()
        if native_nc is not None:
            native_nc.close()
    temp.rename(output)
    if native_nc is not None:
        native_temp.rename(native)
    qc = {"hours": len(rows), "mean_seconds_per_hour": float(np.mean(timings)),
          "negative_tp_native_cells": negative_tp, "negative_tp_clipped": False,
          "precipitation_differenced": False, "checkpoint_sha256": checkpoint_hash}
    sources = [{k:v for k,v in r.items() if k != "time"} for r in rows]
    provenance(output, sources, cfg, qc)
    if native_nc is not None:
        provenance(native, sources, cfg, qc)


def aggregate_daily(cfg):
    """All months present together: precipitation day uses next day's 00 hour."""
    root = Path(cfg["output_root"])
    paths = sorted((root / "atmosphere_hourly").glob("cra5_????-??.nc"))
    if not paths:
        raise FileNotFoundError("No full monthly CRA5 outputs")
    for path in paths:
        month = path.stem[-7:]
        output = root / "atmosphere_daily" / f"atmosphere_{month}.nc"
        if completed(output, cfg):
            continue
        with xr.open_dataset(path) as opened:
            ds = opened.load()
        times = ds.time.values.astype("datetime64[h]")
        days = np.unique(times.astype("datetime64[D]"))
        fields = {}
        for name in ds.data_vars:
            if name != "tp":
                fields[name] = ds[name].resample(time="1D").mean(skipna=False)
        daily = xr.Dataset(fields)
        count = ds.u10.resample(time="1D").count()
        daily["hour_count"] = count.astype(np.int16)
        for name in fields:
            daily[name] = daily[name].where(count == 24)
            daily[name].attrs.update(ds[name].attrs)
            daily[name].attrs["cell_methods"] = "time: mean (24 unique UTC hourly samples)"
        raw = ds.tp
        next_day = days[-1] + np.timedelta64(1, "D")
        next_month = np.datetime_as_string(next_day, unit="M")
        candidates = [root / "atmosphere_hourly" / f"cra5_{next_month}.nc"]
        if candidates[0].exists() and candidates[0] != path:
            with xr.open_dataset(candidates[0]) as nxt:
                extra = nxt.tp.sel(time=slice(str(next_day), str(next_day) + "T00:00:00")).load()
            raw = xr.concat([raw, extra], dim="time")
        if cfg["cra5_tp_semantics"] == "ERA5_hour_ending_accumulation":
            shifted = raw.assign_coords(time=raw.time - np.timedelta64(1, "h"))
            rain = shifted.resample(time="1D").sum(skipna=False).reindex(time=daily.time)
            n = shifted.resample(time="1D").count().reindex(time=daily.time)
            daily["precipitation_raw_daily"] = rain.where(n == 24)
            daily.precipitation_raw_daily.attrs.update(units="m day-1", temporal_semantics="sum of hours ending 01..23 and next-day 00 UTC; no clip")
            daily["precipitation_negative_hour_count"] = (shifted < 0).resample(time="1D").sum().reindex(time=daily.time)
        daily.attrs.update(source="CRA5 lossy reconstruction", precipitation_status=cfg["cra5_tp_semantics"],
                           full_heat_freshwater_forcing_ready=0,
                           training_note="Never expose future reanalysis forcing beyond the initialization availability time")
        atomic_netcdf(daily, output, cfg)
        provenance(output, [source_record(path)] + ([source_record(candidates[0])] if candidates[0].exists() and candidates[0] != path else []), cfg)
