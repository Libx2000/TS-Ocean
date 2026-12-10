# TS-Ocean：温盐联合结构订正与障碍层预报

[English README](README.md) · [实验流程](docs/EXPERIMENTS.md) · [数据格式](docs/DATA_FORMAT.md)

本仓库包含论文 *Improving Medium-Range Forecasts of Tropical Pacific Barrier Layers by Learning Thermohaline Structure* 实际使用的预报模型、温盐联合结构订正、数值对照、统计评估和绘图代码。研究区域为西部和中部热带太平洋，网格分辨率为 0.5°，预报时效为 1、3、5、7 和 10 天。三个训练种子的结果按评分取平均，不构成集合预报。

## 下载代码

```bash
git clone https://github.com/Libx2000/TS-Ocean.git
cd TS-Ocean
```

## 快速复现论文结果

使用 Python 3.11，安装复现依赖。配套结果包名为 `TS-Ocean_Zenodo_20261210.zip`，Zenodo DOI 待发布后补充。将结果包解压到代码仓库的同级目录，或修改下面的 `--data` 路径。

```bash
python -m pip install -r requirements-reproduce.txt
python scripts/verify_release.py --data ../TS-Ocean_Zenodo_20261210
python scripts/rebuild_results.py --data ../TS-Ocean_Zenodo_20261210 --output outputs/rebuilt_tables
python scripts/export_tables.py --data ../TS-Ocean_Zenodo_20261210 --output outputs/table_views
python scripts/reproduce_figures.py --data ../TS-Ocean_Zenodo_20261210 --output outputs/figures
python scripts/recompute_primary.py --data ../TS-Ocean_Zenodo_20261210
```

以上步骤可重建汇总表、导出主稿及补充表的数值视图、重绘七幅定量主图及补充图 S1–S2，并重新计算主要置信区间。图 1 为静态框架示意图，从结果包复制。该路线不需要 GPU、完整训练数据或模型权重。

**图号对应：** 当前手稿图 1–8 分别对应绘图输出及结果归档中的 Figure1、Figure2、Figure7、Figure8、Figure3、Figure4、Figure5、Figure6。为保留归档复现关系，脚本沿用原始编号；详细对应表见英文 README。

## 完整训练和超算运行

完整实验需要准备 GLORYS、CRA5 和 EN4 数据，配置新的输出目录，按 [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) 中的顺序执行。训练依赖、配置命令和时间划分见英文 README。代码只保留论文主实验的依赖，未包含另外开展的扩散集合和预报同化循环实验。

超算使用 `bash slurm/submit.sh STAGE` 提交，每次提交一个阶段。默认采用 `yhbatch/yhrun`、`5090` 分区和 `tsocean` 环境；单任务内部支持多 CPU 并行，默认排除 `node-5090-2`。请先按集群实际情况配置资源和路径。

代码采用 **MIT** 许可证；配套派生结果数据采用 **CC BY 4.0**。原始数据和外部 CRA5 解码器遵循各自许可。引用方式见 [CITATION.md](CITATION.md)。
