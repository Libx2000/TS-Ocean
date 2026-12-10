"""Export unrounded numeric views corresponding to all main and SI tables."""
from pathlib import Path
import argparse,json
import pandas as pd

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    c=json.loads((a.data/'metadata/paper_design.json').read_text())['configuration']
    tables={'Table1':pd.DataFrame([{'stage':k,'first_year':v[0],'last_year':v[1]} for k,v in c['periods'].items()]),
            'Table2':pd.read_csv(a.data/'derived/five_day_overview.csv')}
    primary=pd.read_csv(a.data/'derived/primary_endpoints.csv')
    tables['Table3']=primary.loc[primary.period.isin(['test_seen','later_seen'])&primary.scope.eq('observations')]
    gm=pd.read_csv(a.data/'derived/grid_means_including_seedscore_means.csv')
    keep=['persistence','raw','joint_reference','CT_full','SA_full','mixing_full','smooth_equal','CT_equal','SA_equal','mixing_equal','unconstrained_seedmean','physical_seedmean']
    for i,period in enumerate(['validation','test_seen','later_seen'],1):
        tables[f'TableS{i}']=gm.loc[gm.period.eq(period)&gm.lead.eq(5)&gm.region.eq('core')&gm.temperature_threshold_c.eq(.2)&gm.method.isin(keep)]
    meta=pd.read_csv(a.data/'derived/control_metadata.csv');tables['TableS4']=meta.loc[meta.lead.eq(5)]
    sd=pd.read_csv(a.data/'derived/seed_variability.csv')
    tables['TableS5']=sd.loc[sd.period.isin(['test_seen','later_seen'])]
    annual=pd.read_csv(a.data/'derived/annual_scores.csv');rows=[]
    for year in range(2019,2024):
        q=annual.loc[annual.year.eq(year)&annual.lead.eq(5)&annual.region.eq('core')&annual.temperature_threshold_c.eq(.2)]
        values={v:q.loc[q.method.isin([f'{v}_s{s}' for s in [3407,5129,2026]]),['N2_MAE','blt_MAE']].mean() for v in ['physical','unconstrained']}
        r=100*(values['unconstrained']-values['physical'])/values['unconstrained']
        rows.append({'year':year,'N2_reduction_percent':r.N2_MAE,'BLT_reduction_percent':r.blt_MAE})
    tables['TableS6']=pd.DataFrame(rows)
    support=pd.read_csv(a.data/'derived/observation_support.csv')
    tables['TableS7']=support.loc[support.period.isin(['test_seen','later_seen'])&support.method.eq('raw')&support.region.eq('core')&support.temperature_threshold_c.eq(.2)]
    tables['TableS8']=pd.read_csv(a.data/'derived/upper50_component_moments.csv')
    for name,frame in tables.items():frame.to_csv(a.output/f'{name}.csv',index=False,float_format='%.17g')
    print('Exported 11 numeric table views. Archived .tex files retain the displayed rounding and row selections.')
if __name__=='__main__':main()
