"""Seasonal BLT error differences with the geographic context of Figure 7.

One question: where do structural-versus-state-only error changes occur in
each target-date season, and do their patterns recur across the two periods?
Four season rows and two period columns display the eight unchanged maps.
Only map context and layout change: no spatial interpolation, clipping of
finite data, new significance mask or extension of the evaluation domain.
"""
from pathlib import Path
import argparse,hashlib,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm,ListedColormap
from matplotlib.patches import Polygon,Rectangle
import numpy as np
import xarray as xr
from plot_support import require_matplotlib_panel_alignment
from map_context import VIEW,land_polygons

PERIODS=[('test_seen','2019–2020'),('later_seen','2021–2023')]
SEASONS=[('DJF','Dec–Feb',[12,1,2]),('MAM','Mar–May',[3,4,5]),
         ('JJA','Jun–Aug',[6,7,8]),('SON','Sep–Nov',[9,10,11])]
SEEDS=[3407,5129,2026]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load_maps(evaluation):
    differences=[];physical=[];state=[];counts=[];sources=[];support_equal=True
    for period,_ in PERIODS:
        path=evaluation/period/'summary_maps.nc'
        if path.is_symlink() or not path.is_file() or path.stat().st_size>64*1024**2:
            raise ValueError('Seasonal map source is missing or outside its bounded input contract')
        with xr.open_dataset(path,engine='netcdf4',decode_times=False) as ds:
            z=ds.sel(lead=5,lat=slice(-10,10),lon=slice(140,200))
            # Explicit indexer dictionaries avoid xarray's reserved method kwarg.
            p=z.blt_abs_error.sel({'method':[f'physical_s{s}' for s in SEEDS]}).mean('method',skipna=False)
            u=z.blt_abs_error.sel({'method':[f'unconstrained_s{s}' for s in SEEDS]}).mean('method',skipna=False)
            differences.append((p-u).sel(season=[s[0] for s in SEASONS]).values.copy())
            physical.append(p.sel(season=[s[0] for s in SEASONS]).values.copy())
            state.append(u.sel(season=[s[0] for s in SEASONS]).values.copy())
            cc=[]
            for variant in ['physical','unconstrained']:
                cc.append(z.blt_abs_error_n_dates.sel({'method':[f'{variant}_s{s}' for s in SEEDS],
                           'season':[s[0] for s in SEASONS]}).transpose('method','season','lat','lon').values.copy())
            cc=np.stack(cc);counts.append(cc)
            support_equal &= bool(np.all(cc==cc[0,0][None,None,...]))
            if not differences[:-1]:lat,lon=z.lat.values.copy(),z.lon.values.copy()
            else:assert np.array_equal(lat,z.lat.values) and np.array_equal(lon,z.lon.values)
        sources.append({'period':period,'path':str(path),'sha256':sha(path)})
    difference=np.stack(differences)
    assert difference.shape==(2,4,41,121)
    assert np.any(np.isfinite(difference))
    # Identical symmetric linear limit to the previous Figure 8 calculation.
    limit=max(1,float(np.ceil(np.nanmax(np.abs(difference)))))
    return {'difference_m':difference,'physical_mae_m':np.stack(physical),'state_only_mae_m':np.stack(state),
            'n_target_dates':np.stack(counts),'lat':lat,'lon':lon,
            'period':np.array([p for p,_ in PERIODS]),'season':np.array([s[0] for s in SEASONS])},limit,sources,support_equal

def lon_label(x):return f'{int(x)}°E' if x<180 else ('180°' if x==180 else f'{int(360-x)}°W')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manuscript-root',type=Path,required=True)
    p.add_argument('--evaluation-root',type=Path)
    p.add_argument('--land',type=Path,default=Path(__file__).resolve().parent/'ne_110m_land.geojson')
    p.add_argument('--output-dir',type=Path);p.add_argument('--qa-dir',type=Path)
    a=p.parse_args();root=a.manuscript_root
    evaluation=a.evaluation_root or root.parent/'data/experiments_v3/oof_structure_v1/evaluation'
    output=a.output_dir or root/'figures';qa=a.qa_dir or Path(__file__).resolve().parent
    output.mkdir(parents=True,exist_ok=True);qa.mkdir(parents=True,exist_ok=True)
    values,limit,sources,support_equal=load_maps(evaluation)
    np.savez_compressed(qa/'Figure8_source_maps.npz',**values)
    land=land_polygons(a.land)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
        'font.size':9.,'axes.labelsize':9.5,'xtick.labelsize':8.5,'ytick.labelsize':8.5,
        'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.dpi':300,
        'figure.facecolor':'white','axes.facecolor':'white','mathtext.fontset':'dejavusans'})
    fig,axes=plt.subplots(4,2,figsize=(7.05,7.8))
    fig.subplots_adjust(left=.105,right=.96,bottom=.19,top=.93,wspace=.31,hspace=.44)
    # Globally deepen both color branches without changing the linear scale.
    positions=np.linspace(0,1,1025)
    colors=.35*plt.get_cmap('RdBu_r')(positions)+.65*plt.get_cmap('seismic')(positions)
    cmap=ListedColormap(colors,name='RdBu_seismic_65pct').with_extremes(bad='#C9CFD2')
    norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)
    panel_records=[]
    for row,(season,months,month_numbers) in enumerate(SEASONS):
        for col,(period,label) in enumerate(PERIODS):
            ax=axes[row,col];v=values['difference_m'][col,row]
            ax.set_facecolor('#E1EFF3')
            mesh=ax.pcolormesh(values['lon'],values['lat'],v,shading='nearest',cmap=cmap,norm=norm,rasterized=True)
            assert np.array_equal(np.ma.filled(mesh.get_array(),np.nan),v,equal_nan=True)
            for polygon in land:
                ax.add_patch(Polygon(polygon,closed=True,facecolor='#858B8E',edgecolor='#5B6265',
                                     linewidth=.4,zorder=4,rasterized=True))
            ax.add_patch(Rectangle((140,-10),60,20,fill=False,edgecolor='#313D43',linewidth=.65,
                                   linestyle=(0,(4,2)),zorder=5))
            ax.plot([170,170],[-10,10],color='#3C474C',ls=':',lw=.65,zorder=5)
            ax.set(xlim=VIEW[:2],ylim=VIEW[2:],xticks=[120,140,160,180,200,220],yticks=[-20,0,20],
                   xlabel='Longitude' if row==3 else '',ylabel='Latitude' if col==0 else '')
            ax.set_xticklabels([lon_label(v) for v in [120,140,160,180,200,220]])
            ax.set_yticklabels(['20°S','0°','20°N']);ax.set_aspect('equal')
            ax.tick_params(pad=2,length=3,width=.6)
            ax.set_title(f'{season} ({months})',fontsize=9.5,pad=6)
            letter=chr(97+row*2+col)
            ax.annotate(letter,(0,1),xycoords='axes fraction',xytext=(-12,6),textcoords='offset points',
                        fontsize=10.5,fontweight='bold',ha='left',va='bottom',annotation_clip=False)
            panel_records.append({'panel':letter,'period':period,'season':season,'target_months':month_numbers,
                'finite_cells':int(np.isfinite(v).sum()),'missing_cells':int((~np.isfinite(v)).sum()),
                'minimum_m':float(np.nanmin(v)),'maximum_m':float(np.nanmax(v))})
    fig.canvas.draw()
    for col,(_,label) in enumerate(PERIODS):
        bounds=axes[0,col].get_position()
        fig.text((bounds.x0+bounds.x1)/2,.988,label,ha='center',va='top',fontsize=11.,fontweight='bold')
    cbax=fig.add_axes([.25,.075,.58,.018])
    cb=fig.colorbar(mesh,cax=cbax,orientation='horizontal')
    cb.set_label('BLT absolute-error difference (m): structural − state-only',fontsize=9.,labelpad=4)
    cb.ax.tick_params(labelsize=8.5,length=2,pad=2)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,axes=axes.ravel().tolist(),
        json_out=qa/'Figure8.alignment.json',overlay_svg=qa/'Figure8.alignment.svg',
        tolerance_pt=1.5,gutter_tolerance_pt=1.5,require_panel_labels=True,strict=True)
    fig.savefig(output/'Figure8.pdf',dpi=300,metadata={'Title':'Figure 8. Seasonal barrier-layer forecast error differences'})
    fig.savefig(output/'Figure8.svg',dpi=300);fig.savefig(output/'Figure8.png',dpi=300)
    plt.close(fig)
    checks={'sources':sources,'panels':panel_records,'width_in':7.05,'height_in':7.8,'dpi':300,
        'layout':'Four season rows, two evaluation-period columns; row-major panel lettering',
        'quantity':'Mean absolute BLT error, structural minus state-only; metres',
        'aggregation':'Archived target-date seasonal means, then mean of three seed scores; skipna=False',
        'seeds':SEEDS,'target_date_month_groups':{s:m for s,_,m in SEASONS},
        'seed_and_variant_target_date_counts_equal':support_equal,
        'symmetric_color_limit_m':limit,'color_limit_matches_original_figure_rule':True,
        'color_map':'0.35 RdBu_r + 0.65 seismic (RGBA blend); unchanged linear normalization',
        'geographic_name_annotations':False,
        'evaluation_grid':[41,121],'evaluation_domain':[140,200,-10,10],'map_view':VIEW,
        'no_interpolation_or_imputation':True,'no_finite_values_clipped':bool(np.nanmax(abs(values['difference_m']))<=limit),
        'land_source':'Natural Earth 1:110m land polygons, same context as Figure7',
        'land_sha256':sha(a.land),'uncertainty_exemption':'Descriptive seasonal mean error differences; no new significance mask or inferred intervals',
        'pdf_sha256':sha(output/'Figure8.pdf')}
    (qa/'Figure8.data_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'pdf':str(output/'Figure8.pdf'),'shape':list(values['difference_m'].shape),
        'color_limit_m':limit,'support_counts_equal':support_equal,'finite_cells':int(np.isfinite(values['difference_m']).sum())},indent=2))

if __name__=='__main__':main()
