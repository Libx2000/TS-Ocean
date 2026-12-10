"""Rebuild the paper's aggregate source tables from committed run summaries."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

PERIODS=['validation','test_seen','later_seen'];SEEDS=[3407,5129,2026]
def seed_scores(frame,keys,columns):
    pieces=[frame.loc[~frame.method.str.contains('_s',regex=False)].copy()]
    for variant in ['physical','unconstrained']:
        sub=frame.loc[frame.method.isin([f'{variant}_s{s}' for s in SEEDS])]
        g=sub.groupby(keys,dropna=False)[columns]
        m=g.mean().where(g.count()==3).reset_index();m['method']=variant+'_seedmean';pieces.append(m)
    return pd.concat(pieces,ignore_index=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if out==a.data.resolve() or a.data.resolve() in out.parents:raise ValueError('Write outside the immutable deposit')
    outputs={}
    def read_all(name):
        pieces=[]
        for period in PERIODS:
            f=pd.read_csv(a.data/f'evaluation/{period}/{name}');f.insert(0,'period',period);pieces.append(f)
        return pd.concat(pieces,ignore_index=True)
    comp=read_all('paired_comparisons.csv');core=comp.loc[comp.region.eq('core')&comp.temperature_threshold_c.eq(.2)]
    outputs['primary_endpoints']=core.loc[core.in_primary_family];outputs['core_comparisons']=core
    sources={'grid_means':'grid_means_and_support.csv','diagnostics':'diagnostic_means.csv','layer_paths':'layer_error_paths.csv',
             'observation_support':'observation_support.csv','annual_scores':'annual_grid_scores.csv',
             'seed_variability':'seed_variability.csv','control_metadata':'control_metadata_means.csv'}
    for name,file in sources.items():outputs[name]=read_all(file)
    grid=outputs['grid_means'];keys=['period','lead','region','temperature_threshold_c']
    gm=seed_scores(grid,keys,[q for q in grid if q not in ['method','oracle_not_a_forecast',*keys]])
    outputs['grid_means_including_seedscore_means']=gm
    rows=[]
    for key,part in gm.groupby(keys):
        methods=part.set_index('method');u=methods.loc['unconstrained_seedmean'];s=methods.loc['physical_seedmean']
        for metric in ['N2_MAE','blt_MAE','mld_MAE','ild_MAE']:
            rows.append(dict(zip(keys,key))|{'metric':metric,'physical':s[metric],'unconstrained':u[metric],
                'percent_reduction':100*(u[metric]-s[metric])/u[metric] if u[metric]>0 else np.nan})
    outputs['regional_threshold_sensitivity']=pd.DataFrame(rows)
    dg=outputs['diagnostics'];keys=['period','lead','depth_low_m','depth_high_m','background_regime','negative_threshold_s2']
    dg=seed_scores(dg,keys,[q for q in dg if q not in ['method','diagnostic_reference_only',*keys]])
    outputs['diagnostics_including_seedscore_means']=dg
    lp=outputs['layer_paths'];keys=['period','lead']
    outputs['layer_paths_including_seedscore_means']=seed_scores(lp,keys,[q for q in lp if q not in ['method',*keys]])
    traces=pd.read_csv(a.data/'numeric/traces.csv');outputs['numerical_traces']=traces
    outputs['numerical_equal_cost']=pd.read_csv(a.data/'numeric/equal_cost_metadata.csv')
    pooled=traces.groupby(['variable','iteration']).agg(remaining_pairs=('remaining_pairs','sum'),finite_pairs=('finite_pairs','sum'),
       worst_negative_N2=('max_negative_N2_s2','max'),max_integral_drift_SA=('SA_integral_drift_max','max'),
       max_integral_drift_CT=('CT_integral_drift_max','max')).reset_index()
    pooled['violating_fraction']=pooled.remaining_pairs/pooled.finite_pairs;outputs['numerical_residuals_pooled_stratified_sample']=pooled
    outputs['numerical_terminal_states']=traces.sort_values('iteration').groupby(['initial_day','lead','variable'],as_index=False).tail(1)
    overview=[];moments=[];reduction=[]
    paths=['persistence','raw','joint_reference','mixing_full','unconstrained_seedmean','physical_seedmean']
    labels=['Persistence','Raw forecast','Joint stabilization','Full mixing','State-only correction','Structural correction']
    for period,label in [('test_seen','2019--2020'),('later_seen','2021--2023')]:
        part=gm.loc[gm.period.eq(period)&gm.lead.eq(5)&gm.region.eq('core')&gm.temperature_threshold_c.eq(.2)].set_index('method')
        for method,name in zip(paths,labels):overview.append({'period':period,'period_label':label,'method':method,'label':name,
             **{k:float(part.loc[method,k]) for k in ['T_RMSE','S_RMSE','N2_MAE','blt_MAE']}})
        band=dg.loc[dg.period.eq(period)&dg.lead.eq(5)&dg.depth_low_m.eq(0)&dg.depth_high_m.eq(50)&
                    dg.background_regime.eq('all')&dg.negative_threshold_s2.eq(1e-7)].set_index('method')
        for method in ['raw','unconstrained_seedmean','physical_seedmean']:
            r=band.loc[method];t=r.N2_T_error_MSE;s=r.N2_S_error_MSE;c=2*r.N2_component_error_cross_moment
            moments.append({'period':period,'method':method,'N2_T_error_MSE':t,'N2_S_error_MSE':s,'twice_cross_moment':c,'total_N2_MSE':t+s+c})
        u=band.loc['unconstrained_seedmean'];s=band.loc['physical_seedmean']
        terms={'temperature':u.N2_T_error_MSE-s.N2_T_error_MSE,'salinity':u.N2_S_error_MSE-s.N2_S_error_MSE,
               'cross':2*(u.N2_component_error_cross_moment-s.N2_component_error_cross_moment)}
        total=sum(terms.values());baseline=u.N2_T_error_MSE+u.N2_S_error_MSE+2*u.N2_component_error_cross_moment
        corrected=s.N2_T_error_MSE+s.N2_S_error_MSE+2*s.N2_component_error_cross_moment
        reduction.append({'period':period,**terms,'total_reduction':total,'state_only_N2_MSE':baseline,'structural_N2_MSE':corrected,
             'cross_share_percent':100*terms['cross']/total,'relative_MSE_reduction_percent':100*total/baseline})
    outputs['five_day_overview']=pd.DataFrame(overview)
    outputs['upper50_component_moments']=pd.DataFrame(moments);outputs['upper50_error_reduction']=pd.DataFrame(reduction)
    for name,frame in outputs.items():frame.to_csv(out/f'{name}.csv',index=False)
    print(f'Rebuilt {len(outputs)} aggregate source tables. Source summaries and data deposit were not modified.')
if __name__=='__main__':main()
