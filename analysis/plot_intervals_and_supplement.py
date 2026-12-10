import argparse
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True)
a=p.parse_args();DATA_ROOT=a.data.resolve();OUTPUT=a.output_dir.resolve();OUTPUT.mkdir(parents=True,exist_ok=True)
"""Reproduce draft figures from committed summaries, without new tests."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import xarray as xr

OUT=DATA_ROOT
SOURCE=DATA_ROOT
PERIODS=[('test_seen','2019-2020; 144 initializations'),('later_seen','2021-2023; 217 initializations')]
COLORS={'raw':'#555555','joint_reference':'#CC79A7','mixing_full':'#D55E00','unconstrained_seedmean':'#0072B2','physical_seedmean':'#007A5E'}
LABELS={'raw':'Raw','joint_reference':'Joint repair','mixing_full':'Full mixing','unconstrained_seedmean':'T/S-only','physical_seedmean':'Structural'}
MARKERS=['o','s','^','D','v']; records=[]

def save(fig,name,sources,meaning):
    for suffix in ['pdf','png']:fig.savefig(OUTPUT/f'{name}.{suffix}',dpi=300,facecolor='white')
    records.append({'figure':name,'sources':sources,'interpretation':meaning,
        'width_in':fig.get_figwidth(),'height_in':fig.get_figheight(),
        'human_review_pending':True,'no_smoothing_or_intermediate_leads':True})
    plt.close(fig)

def lines(ax,frame,metric,scale=1):
    for (method,color),marker in zip(COLORS.items(),MARKERS):
        p=frame.loc[frame.method==method].sort_values('lead')
        ax.plot(p.lead,p[metric]*scale,color=color,marker=marker,ms=3.7,lw=1,
            label=LABELS[method],ls='--' if method=='raw' else '-')
    ax.set(xticks=[1,3,5,7,10],xlabel='Forecast lead (days)'); ax.grid(alpha=.15)

def build():
    gm=pd.read_csv(OUT/'derived/grid_means_including_seedscore_means.csv')
    gm=gm.loc[(gm.region=='core')&(gm.temperature_threshold_c==.2)]
    p=pd.read_csv(OUT/'derived/primary_endpoints.csv')
    fig,axs=plt.subplots(2,2,figsize=(7.05,5.5),layout='constrained')
    for row,(period,label) in enumerate(PERIODS):
        for col,(scope,mult,xl) in enumerate([('grid',1e6,r'Difference in $N^2$ MAE ($10^{-6}$ s$^{-2}$)'),('observations',1,'Difference in EN4 BLT MAE (m)')]):
            ax=axs[row,col];part=p.loc[(p.period==period)&(p.scope==scope)].sort_values('lead')
            for i,(_,v) in enumerate(part.iterrows()):
                ax.plot([v.family_ci_low*mult,v.family_ci_high*mult],[i,i],color='#888888',lw=1.3)
                ax.plot([v.ci95_low*mult,v.ci95_high*mult],[i,i],color='#0072B2',lw=3)
                ax.scatter(v.mean_delta*mult,i,s=20,c='black',zorder=3)
                if scope=='observations':ax.annotate(f'n={int(v.paired_rows)}, platforms={int(v.platform_groups)}',
                    (v.mean_delta,i),xytext=(0,8),textcoords='offset points',fontsize=5.6,ha='center')
            ax.axvline(0,color='black',ls='--',lw=.6)
            ax.set(yticks=range(5),yticklabels=['1 day','3 days','5 days','7 days','10 days'],xlabel=xl,title=f'{chr(97+row*2+col)}  {label}')
            ax.invert_yaxis();ax.grid(axis='x',alpha=.15);ax.margins(y=.17)
            ax.set_xlim((-8.5,.5) if col==0 else (-3.4,1.5))
    save(fig,'Figure3',['primary_endpoints.csv'],
         'Structural minus T/S-only. Thick blue: pointwise 95%; thin gray: Bonferroni 99.5% percentile intervals, ten endpoints per period, not jointly across periods. Conditional on trained seeds; EN4 crossed time-block/platform weights.')
    fig,axs=plt.subplots(2,2,figsize=(7.05,5.2),layout='constrained')
    for row,(period,label) in enumerate(PERIODS):
        for col,(metric,yl) in enumerate([('T_RMSE','Potential-temperature RMSE (deg C)'),('S_RMSE','Practical-salinity RMSE')]):
            lines(axs[row,col],gm.loc[gm.period==period],metric);axs[row,col].set(title=f'{chr(97+row*2+col)}  {label}',ylabel=yl)
    axs[0,0].legend(frameon=False,ncol=2)
    save(fig,'figS01_bulk_errors',['grid_means_including_seedscore_means.csv'],
         'Five discrete lead times. No claim that structural loss uniformly improves temperature/salinity scores relative to T/S-only.')
    traces=pd.read_csv(OUT/'derived/numerical_traces.csv')
    fig,axs=plt.subplots(1,3,figsize=(7.05,2.7),layout='constrained')
    for ax,var,lab in zip(axs,['joint','CT_only','SA_only'],['Joint','Temperature only','Salinity only']):
        part=traces.loc[traces.variable==var]
        for _,q in part.groupby(['initial_day','lead']):
            q=q.sort_values('iteration');ax.plot(q.iteration,q.remaining_pairs/q.finite_pairs*100,c='#0072B2',alpha=.4,lw=.7)
        ax.axvline(120,c='#D55E00',ls='--',lw=.7)
        ax.set(title=lab,xlabel='Completed repair sweeps',ylabel='Remaining unstable pairs (%)',xscale='symlog',xlim=(0,500));ax.grid(alpha=.15)
    save(fig,'figS02_numerical_traces',['numerical_traces.csv'],
         'Eight 2018 dates from the earlier upstream forecast, three leads, instability-stratified columns; each curve is one date/lead, not area-representative. Dashed: 120 sweeps. Horizontal scale symlog (linear through 2 sweeps).')

if __name__=="__main__":
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":8,"axes.titlesize":8.5,"axes.labelsize":8,"legend.fontsize":6.8,"pdf.fonttype":42,"ps.fonttype":42,"axes.spines.top":False,"axes.spines.right":False}):build()
