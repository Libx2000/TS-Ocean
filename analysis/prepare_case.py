"""Reproduce a fixed five-day spatial case using frozen experimental code.

No training, checkpoint selection, or new forecast is performed. The first
2019 test initialization and seed 3407 are fixed before viewing spatial skill.
The output contains actual MLD/ILD/BLT diagnostics, not reconstructed error maps.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--cache-dir',type=Path,required=True)
    p.add_argument('--baseline-config',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'case_fields.npz')
    a=p.parse_args();root=a.project_root
    run=a.run_root
    day='2019-01-03';lead=5;seed=3407;target='2019-01-08'
    ocean=a.cache_dir/'ocean_2019-01.npy';receipt=a.cache_dir/'2019-01.complete.json'
    manifest=a.cache_dir/'cache_manifest.json'
    forecast=run/f'upstream_forecasts/test_seen/{day}.nc'
    checkpoint=run/f'correctors/physical_seed{seed}/checkpoints/best.pt'
    evaluation=run/f'evaluation/test_seen/daily/{day}'
    required=[ocean,receipt,manifest,forecast,checkpoint,evaluation/'maps.npz',evaluation/'complete.json']
    missing=[str(q) for q in required if not q.is_file()]
    if missing:
        print('Missing actual source files; no spatial fields or proxy truth will be invented:\n'+'\n'.join(missing),file=sys.stderr)
        return 2
    for package in ['compat/forecast/vendor','compat/forecast','compat/diagnostics','core']:
        sys.path.insert(0,str(root/package))
    import numpy as np
    import torch
    import xarray as xr
    from tsexp.network import Corrector
    from tsexp.evaluate import corrected_fields
    from structure.metrics import diagnose_all
    cfg=json.loads((run/'experiment.json').read_text(encoding='utf-8'))['configuration']
    bcfg=json.loads(a.baseline_config.read_text(encoding='utf-8'))
    r=json.loads(receipt.read_text(encoding='utf-8'))
    e=json.loads((evaluation/'complete.json').read_text(encoding='utf-8'))
    assert r['days'].index(day)==2 and r['days'].index(target)==7
    assert sha(ocean)==r['outputs'][ocean.name], 'Downloaded ocean file differs from original cache receipt'
    assert sha(forecast)==e['forecast_sha256']
    assert sha(checkpoint)==e['model_hashes'][f'physical_s{seed}']
    values=np.load(ocean,mmap_mode='r',allow_pickle=False)
    ids=[bcfg['ocean_variables'].index(v) for v in ['thetao','so']]
    base=np.asarray(values[r['days'].index(day),ids],float).transpose(0,2,3,1)
    truth=np.asarray(values[r['days'].index(target),ids],float).transpose(0,2,3,1)
    with xr.open_dataset(forecast) as ds:
        assert str(ds.target_day.sel(lead=lead).values.astype('datetime64[D]'))==target
        z,lat,lon=[ds[k].values.copy() for k in ['depth','lat','lon']]
        raw=np.stack([ds[k].sel(lead=lead).transpose('lat','lon','depth').values for k in ['thetao','so']]).astype(float)
    assert values.shape==(31,4,len(z),len(lat),len(lon))
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model=Corrector(cfg['corrector']);model.load_state_dict(state['model']);model.eval()
    torch.set_num_threads(min(4,torch.get_num_threads()))
    predicted=corrected_fields({f'physical_s{seed}':model},raw,base,z,lat,lon,lead,cfg,'cpu')[f'physical_s{seed}']
    diagnostics={name:diagnose_all(*field,z,lat[:,None],lon[None,:],bcfg['physics'],[.2])[.2]
                 for name,field in [('reference',truth),('raw',raw),('structural',predicted)]}
    error=np.abs(diagnostics['structural']['blt']-diagnostics['reference']['blt'])
    with np.load(evaluation/'maps.npz',allow_pickle=False) as saved:
        original=saved[f'physical_s{seed}__blt_abs_error'][np.flatnonzero(saved['lead']==lead)[0]]
        common=np.isfinite(error)&np.isfinite(original)
        assert common.any()
        assert np.all(np.isfinite(error[np.isfinite(original)])), 'An archived resolved column became unresolved'
        max_difference=float(np.max(np.abs(error[common]-original[common])))
        rms_difference=float(np.sqrt(np.mean((error[common]-original[common])**2)))
        print(json.dumps({'reproduction_comparison_columns':int(common.sum()),
                          'max_abs_difference_m':max_difference,
                          'rms_difference_m':rms_difference,
                          'difference_quantiles_m':np.quantile(np.abs(error[common]-original[common]),[.5,.95,.99,.999]).tolist()},indent=2),flush=True)
        # CPU/GPU float32 arithmetic is not bitwise identical. Require sub-cm
        # maximum and sub-mm RMS discrepancies, and separately check raw fields.
        assert max_difference<.01 and rms_difference<.001, f'Reproduced spatial error differs from original evaluation: {max_difference}'
        raw_error=np.abs(diagnostics['raw']['blt']-diagnostics['reference']['blt'])
        raw_original=saved['raw__blt_abs_error'][np.flatnonzero(saved['lead']==lead)[0]]
        support=np.isfinite(raw_original)
        assert np.isfinite(raw_error[support]).all()
        raw_max_difference=float(np.max(np.abs(raw_error[support]-raw_original[support])))
        assert raw_max_difference<1e-5, 'Raw/reference layer diagnosis differs from archived evaluation'
    # Export the complete available forecast buffer for geographic context.
    # This does not change the core domain used for the archived skill scores.
    iy=np.ones(len(lat),dtype=bool);ix=np.ones(len(lon),dtype=bool)
    fields={'lat':lat[iy],'lon':lon[ix], 'initial_day':np.array(day),'target_day':np.array(target),
            'lead_days':np.array(lead),'seed':np.array(seed)}
    for name,d in diagnostics.items():
        for variable in ['mld','ild','blt']:
            fields[f'{name}_{variable}']=d[variable][np.ix_(iy,ix)]
    fields['wet_mask']=np.isfinite(truth[0,...,0]+truth[1,...,0])[np.ix_(iy,ix)]
    paired=np.ones((iy.sum(),ix.sum()),bool)
    for name in diagnostics:
        paired &= np.isfinite(fields[f'{name}_mld']+fields[f'{name}_ild'])
    fields['common_resolved_mask']=paired
    a.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output,**fields)
    note={'case_selection':'First chronologically available 2019 test initialization; fixed before viewing spatial skill',
          'initial_day':day,'target_day':target,'lead_days':lead,'seed':seed,
          'reference':'GLORYS reanalysis; not independent ocean truth',
          'three_dimensional_meaning':'Vertical segments between diagnosed MLD and ILD only where ILD>MLD; not a volumetric state variable or ocean circulation simulation',
          'spatial_smoothing':False,'grid_degrees':.5,'common_resolved_columns':int(paired.sum()),
          'diagnostic_domain':{'west':float(lon[0]),'east':float(lon[-1]),'south':float(lat[0]),'north':float(lat[-1])},
          'core_score_domain':{'west':140,'east':200,'south':-10,'north':10},
          'original_error_map_check_columns':int(common.sum()),'original_error_map_max_difference_m':max_difference,
          'original_error_map_rms_difference_m':rms_difference,'raw_error_map_max_difference_m':raw_max_difference,
          'reproduction_tolerances_m':{'structural_max':.01,'structural_rms':.001,'raw_max':1e-5},
          'ocean_sha256':sha(ocean),'forecast_sha256':sha(forecast),'checkpoint_sha256':sha(checkpoint),
          'source_code':'Existing features, Corrector, corrected_fields, diagnose_all and TEOS-10 layer crossings'}
    a.output.with_suffix('.json').write_text(json.dumps(note,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(note,ensure_ascii=False,indent=2));return 0

if __name__=='__main__':raise SystemExit(main())
