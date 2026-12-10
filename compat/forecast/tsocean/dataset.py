from datetime import date
import numpy as np

from .cache import Store


def make_input(store, row, region=None):
    cfg = store.cfg; grid, norm = store.grid, store.norm
    region = region or (slice(None), slice(None))
    sy, sx = region; z, lat, lon = grid["depth"], grid["lat"][sy], grid["lon"][sx]
    ocean = np.stack([store.read(day)[:, :, sy, sx] for day in row["history"]]).copy()
    finite = np.isfinite(ocean)
    normalized = (ocean - norm["ocean_mean"][None, :, :, None, None]) / norm["ocean_std"][None, :, :, None, None]
    fields = [np.where(finite, normalized, 0).reshape(-1, len(z), len(lat), len(lon))]
    if cfg["use_atmosphere"]:
        atm = np.stack([store.read(day, "atmosphere")[:, sy, sx] for day in row["history"]])
        if not np.isfinite(atm).all():
            raise ValueError("Missing atmospheric input; do not silently substitute future days/zeros")
        atm = (atm - norm["atmosphere_mean"][None, :, None, None]) / norm["atmosphere_std"][None, :, None, None]
        fields.append(np.broadcast_to(atm.reshape(-1, 1, len(lat), len(lon)),
                                      (atm.shape[0] * atm.shape[1], len(z), len(lat), len(lon))))
    shape = (len(z), len(lat), len(lon))
    dayofyear = date.fromisoformat(row["day"]).timetuple().tm_yday
    coords = [z[:, None, None] / max(z),
              np.sin(np.deg2rad(lat))[None, :, None], np.cos(np.deg2rad(lat))[None, :, None],
              np.sin(np.deg2rad(lon))[None, None, :], np.cos(np.deg2rad(lon))[None, None, :],
              np.sin(2 * np.pi * dayofyear / 365.2425), np.cos(2 * np.pi * dayofyear / 365.2425),
              grid["wet_mask"][:, sy, sx]]
    fields.append(np.stack([np.broadcast_to(c, shape) for c in coords]))
    x = np.concatenate(fields).astype("float32")
    target_ids = [cfg["ocean_variables"].index(v) for v in ("thetao", "so")]
    base = normalized[-1, target_ids].astype("float32")
    history_valid = finite[:, target_ids].all(axis=0) & grid["wet_mask"][None, :, sy, sx]
    return x, np.nan_to_num(base, nan=0), history_valid


class PatchDataset:
    def __init__(self, cfg, split, validation=False):
        # fit() verifies all array hashes once in the parent, before creating
        # these datasets. Avoid rehashing 31 years in every spawned worker/epoch.
        self.store, self.cfg = Store(cfg, verify_hashes=False), cfg
        self.rows = [r for r in self.store.rows if r["split"] == split]
        if not self.rows:
            raise ValueError(f"No complete samples for {split}")
        self.validation, self.epoch = validation, 0

    def __len__(self):
        return len(self.rows) * len(self.cfg["lead_days"])

    def __getitem__(self, index):
        t = self.cfg["training"]; lead_index = index % len(self.cfg["lead_days"])
        row = self.rows[index // len(self.cfg["lead_days"])]
        epoch = 0 if self.validation else self.epoch
        rng = np.random.default_rng(t["seed"] + index + 1000003 * epoch + (999983 if self.validation else 0))
        lat, lon = self.store.grid["lat"], self.store.grid["lon"]
        h, w = min(t["patch_lat"], len(lat)), min(t["patch_lon"], len(lon))
        # Bounded rejection of nearly empty land/deep patches, never target-skill based.
        for _ in range(20):
            y = int(rng.integers(len(lat) - h + 1)); x = int(rng.integers(len(lon) - w + 1))
            sy, sx = slice(y, y + h), slice(x, x + w)
            if self.store.grid["wet_mask"][:, sy, sx].mean() > .3:
                break
        inputs, base, history_valid = make_input(self.store, row, (sy, sx))
        ids = [self.cfg["ocean_variables"].index(v) for v in ("thetao", "so")]
        target = self.store.read(row["targets"][lead_index])[ids, :, sy, sx].copy()
        truth = (target - self.store.norm["ocean_mean"][ids, :, None, None]) / self.store.norm["ocean_std"][ids, :, None, None]
        valid = history_valid & np.isfinite(truth)
        return {"x": inputs, "base": base, "truth": np.nan_to_num(truth).astype("float32"),
                "valid": valid, "lead": np.float32(self.cfg["lead_days"][lead_index]),
                "depth": self.store.grid["depth"].astype("float32"), "latitude": lat[sy].astype("float32")}
