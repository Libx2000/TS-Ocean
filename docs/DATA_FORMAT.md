# Input data contract

The compact results deposit is sufficient for aggregate analysis and plotting.
The following files are needed only for fresh data preparation/training.

```text
prepared_v1/
  ocean/ocean_YYYY-MM.nc
  atmosphere_daily/atmosphere_YYYY-MM.nc
  en4/en4_YYYY-MM.nc
  artifacts/...
```

- Complete daily months from 1993 through 2023; no duplicate UTC day labels.
- Latitude and longitude increase; longitude uses 0-360 degrees east.
- Buffered grid: 135-205 E, 15 S-15 N at 0.5 degree (141 x 61).
- Scored core: 140-200 E, 10 S-10 N.
- Ocean variables: `thetao`, `so`, `uo`, `vo`; dimensions time/depth/lat/lon.
- Experiment depth selection: 32 native nodes from 0.494 to 541.089 m.
  State scores use the 31 nodes at or above 500 m; the deeper node supports
  adjacent-pair stratification diagnostics with midpoints within 500 m.
- Temperature is surface-referenced potential temperature; Practical Salinity
  is dimensionless. TEOS-10 diagnostics convert to Absolute Salinity and
  Conservative Temperature using pressure, latitude and longitude.
- Atmospheric-history variables: `u10,v10,u100,v100,t2m,tcc,sp,msl,q_1000,t_1000,
  tau_x_proxy,tau_y_proxy`. Each daily atmosphere field must have 24 valid
  hourly inputs, with the same ocean horizontal grid.
- EN4 uses jointly valid temperature/salinity levels, native observed depths,
  profile times, split labels, canonical platform groups and collocation
  weights. The preprocessing modules generate this schema from provider files;
  raw EN4 files cannot simply be renamed as prepared files.
- The prepared products carry processing/configuration attributes and artifact
  completeness reports checked by `tsocean.cache`. These are necessary for a
  fresh cache; arbitrary look-alike NetCDF files do not satisfy that contract.

Only three past days of ocean/atmospheric histories are used at initialization.
Future ERA5/CRA5 forcing is not supplied as an inference input. MLD and ILD use
a supported 10-m reference and resolved threshold crossings. Missing crossings
remain missing. The primary temperature offset is 0.2 C; 0.1 and 0.5 C are
sensitivity cases. See the source functions for gap limits and QC rules.

Source download/version identifiers and provider terms should accompany the
actual raw archive. The release stores the paper's processed-result provenance;
it does not invent a missing raw product release identifier.
