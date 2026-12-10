"""Create relocated configs; preserve all scientific settings and code pins."""
import argparse,copy,json
from pathlib import Path
from _paths import ROOT
from tsocean.common import load_config as baseline_load,digest,code_hash as baseline_hash
from structure.common import code_hash as diagnostic_hash

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['prepared','cache','legacy-run','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--en4',type=Path);p.add_argument('--write-dir',type=Path,default=ROOT/'configs')
    a=p.parse_args();dest=a.write_dir.resolve();dest.mkdir(parents=True,exist_ok=True)
    baseline=json.loads((ROOT/'configs/baseline.example.json').read_text())
    baseline.update(prepared_root=str(a.prepared.resolve()),cache_root=str(a.cache.resolve()),run_root=str(a.legacy_run.resolve()))
    bp=dest/'baseline.local.json';bp.write_text(json.dumps(baseline,indent=2)+'\n')
    c=json.loads((ROOT/'configs/paper.json').read_text())
    c.update(baseline_package=str(ROOT/'compat/forecast'),baseline_config=str(bp),
             structure_package=str(ROOT/'compat/diagnostics'),output_root=str(a.output.resolve()),
             expected_baseline_code_sha256=baseline_hash(),expected_structure_code_sha256=diagnostic_hash(),
             expected_baseline_config_sha256=digest(baseline_load(bp)))
    c['observations']['original_EN4_root']=str(a.en4.resolve()) if a.en4 else str(a.prepared.resolve()/'../EN4')
    cp=dest/'paper.local.json';cp.write_text(json.dumps(c,indent=2)+'\n')
    from tsexp.common import dependencies,load_config
    dependencies(load_config(cp))
    print(str(cp))
    print('Paths are relocated and hash pins recalculated. Use a new output directory; old private run receipts are not relabeled.')
if __name__=='__main__':main()
