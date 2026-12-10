"""Recompute all 30 archived primary endpoints from compact paired scores."""
import argparse,json
from pathlib import Path
from _paths import ROOT
import numpy as np
import pandas as pd
from structure.summarize import bootstrap_delta

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'outputs/recomputed_primary.csv');a=p.parse_args()
    settings=json.loads((a.data/'metadata/bootstrap_input_verification.json').read_text())['settings']
    records=[]
    for period in ['validation','test_seen','later_seen']:
        expected=pd.read_csv(a.data/f'evaluation/{period}/paired_comparisons.csv',float_precision='round_trip')
        for scope,metric in [('grid','N2_MAE'),('observations','blt_MAE')]:
            frame=pd.read_csv(a.data/f'bootstrap_inputs/{period}_{scope}.csv.gz',float_precision='round_trip')
            for lead,part in frame.groupby('lead',sort=True):
                offset=int(part.seed_offset.iloc[0])
                stat=bootstrap_delta(part,metric,settings,scope=='observations',True,10,offset)
                target=expected.loc[expected.in_primary_family&expected.scope.eq(scope)&expected.lead.eq(lead)].iloc[0]
                for col in ['mean_delta','ci95_low','ci95_high','family_ci_low','family_ci_high']:
                    actual=stat[col];value=target[col]
                    assert (actual is None and pd.isna(value)) or np.isclose(actual,value,rtol=2e-11,atol=1e-13),(period,scope,lead,col)
                records.append({'period':period,'scope':scope,'lead':lead,**stat,'matches_archived_result':True})
    a.output.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(records).to_csv(a.output,index=False)
    print(f'{len(records)} primary endpoints reproduced; adjusted families are separate within each period.')
if __name__=='__main__':main()
