"""Optional exact ERA5 flux supplement; does not fetch data automatically."""
from pathlib import Path
import numpy as np
import xarray as xr

from .common import atomic_netcdf, canonical_grid, completed, provenance, source_record
from .forcing import area_average


def process_fluxes(cfg, month):
    if not cfg["flux_root"]:
        raise ValueError("flux_root is unset. CRA5 does not contain these fluxes; obtain the documented supplement first.")
    root = Path(cfg["output_root"])
    output = root / "fluxes_hourly" / f"fluxes_{month}.nc"
    if completed(output, cfg):
        return
    path = Path(cfg["flux_root"]) / f"era5_fluxes_{month}.nc"
    if not path.exists():
        raise FileNotFoundError(path)
    grid_path = root / "ocean" / f"ocean_{month}.nc"
    if not grid_path.exists():
        candidates = sorted((root/"ocean").glob("ocean_????-??.nc"))
        if not candidates:raise FileNotFoundError("An ocean regional grid must be prepared first")
        grid_path = candidates[0]  # allows the extra 2024-01-01 00 boundary hour
    with xr.open_dataset(grid_path) as model:
        lat, lon = model.lat.values, model.lon.values
    with xr.open_dataset(path) as raw:
        ds = canonical_grid(raw)
        ds = ds.sel(lat=slice(lat.min()-0.5, lat.max()+0.5), lon=slice(lon.min()-0.5, lon.max()+0.5))
        names = ("ssr", "str", "sshf", "slhf", "e", "tp", "ewss", "nsss")
        if not all(n in ds for n in names):
            raise ValueError("Supplement must contain ssr,str,sshf,slhf,e,tp,ewss,nsss, with short ERA5 variable names")
        if any(set(ds[n].dims) != {"time", "lat", "lon"} for n in names):
            raise ValueError("Unexpected ERA5 dimensions (e.g. expver/number): explicitly resolve first")
        values = {}
        for name in names:
            units = ds[name].attrs.get("units", "")
            if name in ("e", "tp"):
                if units not in ("m", "m of water equivalent"):
                    raise ValueError(f"Expected hourly accumulated metres for {name}, got {units}")
            elif name in ("ewss", "nsss"):
                if units not in ("N m**-2 s", "N m-2 s", "N s m-2"):
                    raise ValueError(f"Expected hourly accumulated N m-2 s for {name}, got {units}")
            elif units not in ("J m**-2", "J m-2", "J/m^2", "J m^-2"):
                raise ValueError(f"Expected hourly accumulated J m-2 for {name}, got {units}")
            values[name] = area_average(ds[name].transpose("time", "lat", "lon").values,
                                       ds.lat.values, ds.lon.values, lat, lon) / 3600
        times = ds.time.values
    t = np.sort(times.astype("datetime64[h]"))
    if len(np.unique(t)) != len(t) or np.any(np.diff(t) != np.timedelta64(1, "h")):
        raise ValueError("ERA5 supplement must contain continuous unique hourly time coordinates")
    # ERA5 CDS hourly accumulation labels the END of each interval.
    begin = times - np.timedelta64(1, "h")
    bounds = np.stack([begin, times], axis=1)
    dims = ("time", "lat", "lon")
    out = xr.Dataset({
        "net_shortwave_down": (dims, values["ssr"]),
        "net_longwave_down": (dims, values["str"]),
        "sensible_heat_down": (dims, values["sshf"]),
        "latent_heat_down": (dims, values["slhf"]),
        "net_heat_down": (dims, values["ssr"]+values["str"]+values["sshf"]+values["slhf"]),
        "evaporation_signed_down": (dims, values["e"]),
        "precipitation_down": (dims, values["tp"]),
        "freshwater_down": (dims, values["e"]+values["tp"]),
        "tau_eastward": (dims, values["ewss"]),
        "tau_northward": (dims, values["nsss"]),
        "time_bounds": (("time", "bounds"), bounds)},
        coords={"time": times, "lat": lat, "lon": lon})
    for name in out.data_vars:
        if name == "time_bounds":
            continue
        out[name].attrs.update(units="N m-2" if name.startswith("tau_") else "m s-1" if any(x in name for x in ("evaporation", "precipitation", "freshwater")) else "W m-2",
                               positive="eastward" if name == "tau_eastward" else "northward" if name == "tau_northward" else "downward_into_ocean",
                               temporal_type="interval_mean_over_previous_hour")
    out.time.attrs["bounds"] = "time_bounds"
    out.attrs.update(source="ERA5 original hourly accumulation supplement; not CRA5 reconstruction",
                     radiation_note="net shortwave already includes reflected component; don't subtract again",
                     evaporation_note="ERA5 e negative for evaporation; freshwater_down=(tp+e)/3600",
                     E5_note="same realized historical forcing across experiments gives a conditional hindcast, not operational forecast skill")
    atomic_netcdf(out, output, cfg)
    provenance(output, [source_record(path, hash_content=True)], cfg)


def aggregate_flux_daily(cfg):
    root = Path(cfg["output_root"])
    paths = sorted((root / "fluxes_hourly").glob("fluxes_????-??.nc"))
    for path in paths:
        month = path.stem[-7:]
        if not cfg["years"][0] <= int(month[:4]) <= cfg["years"][1]:
            continue  # boundary-hour-only following month supplies the previous final day
        output = root / "fluxes_daily" / f"fluxes_daily_{month}.nc"
        if completed(output, cfg):
            continue
        with xr.open_dataset(path) as raw:
            ds = raw.drop_vars("time_bounds").load()
        following = str(np.datetime64(month, "M") + np.timedelta64(1, "M"))
        next_path = root / "fluxes_hourly" / f"fluxes_{following}.nc"
        if next_path.exists():
            with xr.open_dataset(next_path) as nxt:
                ds = xr.concat([ds, nxt.drop_vars("time_bounds").isel(time=slice(0, 1)).load()], dim="time")
        shifted = ds.assign_coords(time=ds.time-np.timedelta64(1,"h"))
        daily = shifted.resample(time="1D").mean(skipna=False)
        count = shifted.net_heat_down.resample(time="1D").count()
        day_month = daily.time.values.astype("datetime64[M]") == np.datetime64(month, "M")
        daily = daily.isel(time=np.flatnonzero(day_month)).where(count.isel(time=np.flatnonzero(day_month)) == 24)
        daily["hour_count"] = count.isel(time=np.flatnonzero(day_month)).astype(np.int16)
        daily.attrs["day_bounds"] = "UTC 00:00 to next-day 00:00, hours ending 01..23 and next-day 00"
        atomic_netcdf(daily, output, cfg)
        provenance(output, [source_record(path)] + ([source_record(next_path)] if next_path.exists() else []), cfg)
