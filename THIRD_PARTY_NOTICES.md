# Third-party materials

`assets/ne_110m_land.geojson` is Natural Earth 1:110m land geographic context.
Natural Earth map data are public domain:
<https://www.naturalearthdata.com/about/terms-of-use/>.
Source: <https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_land.geojson>.

The external CRA5 decoder and its model checkpoint are not bundled; obtain
them from <https://github.com/taohan10200/CRA5> and retain its provider license.
NumPy, pandas, xarray, PyTorch, GSW, SciPy, Matplotlib and netCDF4 are external
dependencies, not relicensed or copied into this repository.

The small plot-geometry helper in `analysis/plot_support.py` is original release
code. Private authoring-tool/skill helper implementations are not redistributed.
The compatibility packages are the project's own frozen experiment dependencies.
