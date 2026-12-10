"""Spatial barrier-layer structure above the original four skill panels.

Contract: compare a fixed, paired five-day GLORYS/structural case in depth and
plan view, then locate the aggregate gains by region and layer criterion.
Spatial fields are native-grid diagnostics, without spatial interpolation.
PCHIP lines only guide the eye through the five evaluated lead times.
"""
from pathlib import Path
import argparse
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Polygon, Rectangle
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from plot_support import require_matplotlib_panel_alignment

PERIODS=[('test_seen','2019–2020'),('later_seen','2021–2023')]
GROUPS=[('west','West','#8D43B5','o'),
        ('central','Central','#E67E22','s'),
        ('core_initial_barrier','Initial BLT ≥10 m','#D53991','^'),
        ('core_initial_no_barrier','Initial BLT <10 m','#2479B4','D')]
THRESHOLDS=[(.1,'0.1°C','#2479B4','o'),(.2,'0.2°C','#D94A45','s'),(.5,'0.5°C','#29934C','^')]
LEADS=np.array([1,3,5,7,10],float)
VIEW=(120,220,-20,20)
LAND_SOURCE='https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_land.geojson'
LEFT_STYLES=['solid',(0,(4,1.4)),(0,(2,1)),(0,(4,1,1,1))]

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def curve_data(path):
    d=pd.read_csv(path,float_precision='round_trip')
    regions=d.loc[d.period.isin([p for p,_ in PERIODS]) & d.region.isin([g[0] for g in GROUPS]) &
                  d.metric.eq('blt_MAE') & d.temperature_threshold_c.eq(.2)].copy()
    thresholds=d.loc[d.period.isin([p for p,_ in PERIODS]) & d.region.eq('core') &
                     d.metric.eq('blt_MAE') & d.temperature_threshold_c.isin([.1,.2,.5])].copy()
    assert len(regions)==40 and len(thresholds)==30
    return regions,thresholds

def line(ax,x,y,color,marker,label,width=1.8,style='solid',marker_size=4.5):
    assert np.array_equal(x,LEADS) and np.isfinite(y).all()
    f=PchipInterpolator(x,y,extrapolate=False)
    assert np.allclose(f(x),y,rtol=0,atol=1e-12)
    xx=np.unique(np.r_[np.linspace(x.min(),x.max(),301),x])
    # Shape-preserving interpolation must stay between neighboring real values.
    for lo,hi,a,b in zip(x[:-1],x[1:],y[:-1],y[1:]):
        yy=f(xx[(xx>=lo)&(xx<=hi)])
        assert yy.min()>=min(a,b)-1e-10 and yy.max()<=max(a,b)+1e-10
    ax.plot(xx,f(xx),color=color,lw=width,ls=style,zorder=3)
    points,=ax.plot(x,y,color=color,marker=marker,ms=marker_size,mec='white',mew=.35,
                   linestyle='none',label=label,zorder=4)
    assert np.array_equal(points.get_ydata(),y)

def panel_letter(ax,letter,three=False):
    if three:ax.text2D(-.06,1.02,letter,transform=ax.transAxes,fontweight='bold',fontsize=11)
    else:ax.annotate(letter,(0,1),xycoords='axes fraction',xytext=(-13,6),textcoords='offset points',
                     fontsize=11,fontweight='bold',ha='left',va='bottom',annotation_clip=False)

def draw_curves(fig,axes,regions,thresholds,letters):
    plotted=[]
    for row,(period,label) in enumerate(PERIODS):
        left,right=axes[row]
        for group_i,(key,name,color,marker) in enumerate(GROUPS):
            q=regions.loc[(regions.period==period)&(regions.region==key)].sort_values('lead')
            line(left,q.lead.to_numpy(float),q.percent_reduction.to_numpy(float),color,marker,name,
                 width=1.05,style=LEFT_STYLES[group_i],marker_size=3.8)
            plotted.extend([{'panel':letters[row*2],**r} for r in q.to_dict('records')])
        for threshold,name,color,marker in THRESHOLDS:
            q=thresholds.loc[(thresholds.period==period)&thresholds.temperature_threshold_c.eq(threshold)].sort_values('lead')
            line(right,q.lead.to_numpy(float),q.percent_reduction.to_numpy(float),color,marker,name)
            plotted.extend([{'panel':letters[row*2+1],**r} for r in q.to_dict('records')])
        for j,ax in enumerate([left,right]):
            ax.set(xlim=(.75,10.25),ylim=(-12,25),xticks=LEADS,yticks=[-10,0,10,20],
                   xlabel='Forecast lead (days)',ylabel='BLT MAE reduction (%)' if j==0 else '')
            ax.set_facecolor('#FAFCFC')
            panel_letter(ax,letters[row*2+j])
            ax.set_title(label+(' | Regions and initial BLT' if j==0 else ' | Layer criteria'),fontsize=9.5,pad=10)
            ax.legend(loc='upper left',frameon=False,fontsize=8.5,handlelength=1.,labelspacing=.25,
                      borderaxespad=.3,columnspacing=.7,ncol=2 if j==0 else 1)
    # Independent categorical detail for both periods; the underlying curves
    # and their closely spaced real values are never spread or shifted.
    for row,(period,_) in enumerate(PERIODS):
        inset=axes[row,0].inset_axes([.48,.16,.49,.28])
        five=regions.loc[regions.period.eq(period)&regions.lead.eq(5)].set_index('region')
        values=[float(five.loc[g[0],'percent_reduction']) for g in GROUPS]
        for i,((_,_,color,marker),value) in enumerate(zip(GROUPS,values)):
            inset.plot(i,value,marker=marker,color=color,ms=4,linestyle='none')
            inset.annotate(f'{value:.2f}',(i,value),xytext=(0,4),textcoords='offset points',
                           fontsize=8.,ha='center',va='bottom',color='#333333')
        upper_margin=max(.75,max(values)-min(values)+.45)
        inset.set(xlim=(-.5,3.5),ylim=(min(values)-.15,max(values)+upper_margin),xticks=range(4),
                  xticklabels=['W','C','B+','B−'],yticks=[])
        inset.tick_params(labelsize=8.,length=2,pad=2)
        inset.set_title('5-day detail (%)',fontsize=8.5,pad=3)
        for s in inset.spines.values():s.set_visible(True);s.set_color('#7C8689');s.set_linewidth(.6)
    return plotted

def lon_label(x):
    return f'{int(x)}°E' if x<180 else ('180°' if x==180 else f'{int(360-x)}°W')

def clip_ring(ring):
    points=np.asarray(ring,float)
    for axis,bound,greater in [(0,VIEW[0],True),(0,VIEW[1],False),(1,VIEW[2],True),(1,VIEW[3],False)]:
        if len(points)<3:return np.empty((0,2))
        output=[];previous=points[-1]
        inside=lambda q:q[axis]>=bound if greater else q[axis]<=bound
        for current in points:
            pi,ci=inside(previous),inside(current)
            if pi!=ci:
                fraction=(bound-previous[axis])/(current[axis]-previous[axis])
                output.append(previous+fraction*(current-previous))
            if ci:output.append(current)
            previous=current
        points=np.asarray(output)
    return points

def land_polygons(path):
    source=json.loads(path.read_text(encoding='utf-8'))
    result=[]
    for feature in source['features']:
        geometry=feature['geometry']
        polys=[geometry['coordinates']] if geometry['type']=='Polygon' else geometry['coordinates']
        for polygon in polys:
            ring=np.asarray(polygon[0],float)
            ring[:,0]=np.rad2deg(np.unwrap(np.deg2rad(ring[:,0])))
            for offset in [-360,0,360]:
                q=ring+np.array([offset,0])
                if q[:,0].max()<VIEW[0] or q[:,0].min()>VIEW[1] or q[:,1].max()<VIEW[2] or q[:,1].min()>VIEW[3]:continue
                clipped=clip_ring(q)
                if len(clipped)>=3:result.append(clipped)
    assert result
    return result

def spatial(fig,case,land):
    lon,lat=case['lon'],case['lat'];xx,yy=np.meshgrid(lon,lat)
    mask=case['common_resolved_mask'].astype(bool)
    assert mask.shape==xx.shape and mask.any()
    for name in ['reference','structural']:
        m,i,b=[case[f'{name}_{q}'] for q in ['mld','ild','blt']]
        assert np.allclose(np.maximum(i[mask]-m[mask],0),b[mask],atol=1e-5)
    max_b=max(float(case[f'{n}_blt'][mask].max()) for n in ['reference','structural'])
    vmax=max(10,float(np.ceil(max_b/10)*10))
    cmap=LinearSegmentedColormap.from_list('BarrierThickness',[(0,'#F4EDF8'),(.2,'#AF77C4'),(.5,'#CF428D'),(.75,'#EC6559'),(1,'#8C2046')])
    cmap.set_bad('#C9CFD2');norm=Normalize(0,vmax,clip=False)
    zmax=max(float(case[f'{n}_ild'][mask&(case[f'{n}_blt']>0)].max()) for n in ['reference','structural'])
    zmax=max(50,float(np.ceil(zmax/50)*50))
    top=[];maps=[];counts={}
    for col,name in enumerate(['reference','structural']):
        x=.105+col*.485
        ax=fig.add_axes([x-.012,.7,.37,.245],projection='3d');top.append(ax)
        floor=[np.c_[q,np.full(len(q),zmax)] for q in land]
        ax.add_collection3d(Poly3DCollection(floor,facecolors='#858B8E',edgecolors='#666B6D',
                                             linewidths=.35,alpha=.85,rasterized=True))
        surface=[np.c_[q,np.zeros(len(q))] for q in land]
        ax.add_collection3d(Line3DCollection(surface,colors='#666B6D',linewidths=.5,rasterized=True),autolim=False)
        m,i,b=[case[f'{name}_{q}'] for q in ['mld','ild','blt']]
        good=mask&(b>0)
        upper=np.c_[xx[good],yy[good],m[good]];lower=np.c_[xx[good],yy[good],i[good]]
        segments=np.stack([upper,lower],axis=1)
        art=Line3DCollection(segments,colors=cmap(norm(b[good])),linewidths=.9,alpha=.85,rasterized=True)
        ax.add_collection3d(art)
        ax.set(xlim=VIEW[:2],ylim=VIEW[2:],zlim=(zmax,0),xticks=[120,170,220],yticks=[-20,0,20],
               zticks=np.arange(0,zmax+1,50),zlabel='Depth (m)' if col==0 else '')
        ax.set_xticklabels([lon_label(v) for v in [120,170,220]])
        ax.set_yticklabels(['','0°',''])
        ax.tick_params(labelsize=8.5,pad=3)
        ax.xaxis.labelpad=1;ax.yaxis.labelpad=1;ax.zaxis.labelpad=1
        ax.set_box_aspect((2.5,1,1.25));ax.view_init(elev=21,azim=-67)
        ax.xaxis.set_pane_color((.98,.90,.90,1));ax.yaxis.set_pane_color((1,1,.94,1));ax.zaxis.set_pane_color((.84,.93,.95,1))
        for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:
            axis._axinfo['grid'].update(color='#B6C4C8',linewidth=.45)
        ax.set_title('GLORYS reference' if col==0 else 'Structural forecast',fontsize=10.5,pad=3)
        panel_letter(ax,'ab'[col],three=True)
        ax=fig.add_axes([x,.565,.37,.11]);maps.append(ax)
        ax.set_facecolor('#E1EFF3')
        im=ax.pcolormesh(lon,lat,np.ma.array(b,mask=~mask),cmap=cmap,norm=norm,shading='nearest',rasterized=True)
        for polygon in land:
            ax.add_patch(Polygon(polygon,closed=True,facecolor='#858B8E',edgecolor='#5B6265',
                                 linewidth=.4,zorder=4,rasterized=True))
        ax.add_patch(Rectangle((140,-10),60,20,fill=False,edgecolor='#313D43',linewidth=.7,
                               linestyle=(0,(4,2)),zorder=5))
        ax.set(xlim=VIEW[:2],ylim=VIEW[2:],xticks=[120,140,160,180,200,220],yticks=[-20,0,20],
               xlabel='Longitude',ylabel='Latitude' if col==0 else '')
        ax.set_xticklabels([lon_label(v) for v in [120,140,160,180,200,220]])
        ax.set_yticklabels(['20°S','0°','20°N'])
        ax.set_aspect('equal');ax.plot([170,170],[-10,10],color='#545F64',ls=(0,(3,2)),lw=.65)
        ref=np.ma.array(case['reference_blt'],mask=~mask)
        ax.contour(lon,lat,ref,levels=[10],colors='#393C42',linewidths=.5,linestyles='dashed')
        ax.text(.35,1.08,'West',color=GROUPS[0][2],transform=ax.transAxes,fontsize=8.5,ha='center')
        ax.text(.65,1.08,'Central',color=GROUPS[1][2],transform=ax.transAxes,fontsize=8.5,ha='center')
        ax.text(139,-18,'Australia',color='#30383B',fontsize=7.5,ha='center',va='center',zorder=6)
        panel_letter(ax,'cd'[col])
        counts[name]={'positive_BLT_columns':int(good.sum()),'spatial_cells_drawn':int(mask.sum())}
    cbax=fig.add_axes([.34,.513,.38,.012])
    cb=fig.colorbar(im,cax=cbax,orientation='horizontal')
    cbax.text(1.035,.5,'BLT (m)',transform=cbax.transAxes,fontsize=9.,va='center',ha='left')
    cb.ax.tick_params(labelsize=8.5,length=2,pad=2)
    return top,maps,{'color_max_m':vmax,'depth_max_m':zmax,'counts':counts,
                     'no_spatial_interpolation_or_decimation':True,'volumes':'All positive-BLT columns on common resolved-layer support; exact MLD-to-ILD segments',
                     'view_domain':VIEW,'data_domain':{'west':float(lon[0]),'east':float(lon[-1]),'south':float(lat[0]),'north':float(lat[-1])},
                     'core_score_domain':[140,200,-10,10],
                     'masked_cells':'Light gray means missing/unresolved forecast-grid layers; dark gray is Natural Earth land; pale blue outside the grid is geographic context only'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manuscript-root',type=Path,required=True)
    p.add_argument('--case-fields',type=Path,default=Path(__file__).resolve().parent/'case_fields.npz')
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--qa-dir',type=Path)
    p.add_argument('--land',type=Path,default=Path(__file__).resolve().parent/'ne_110m_land.geojson')
    p.add_argument('--curves-only',action='store_true',help='Create a clearly named curve preview; never overwrite Figure7 with incomplete spatial panels')
    a=p.parse_args();root=a.manuscript_root
    if not a.curves_only and not a.case_fields.is_file():
        raise FileNotFoundError('Actual paired layer fields are required. Run prepare_case.py after downloading the reference cache. No spatial proxy is generated.')
    out=a.output_dir or root/'figures';out.mkdir(parents=True,exist_ok=True)
    qa=a.qa_dir or Path(__file__).resolve().parent;qa.mkdir(parents=True,exist_ok=True)
    source=root/'derived/regional_threshold_sensitivity.csv';regions,thresholds=curve_data(source)
    pd.concat([regions,thresholds]).to_csv(qa/'Figure7_curve_source_data.csv',index=False,float_format='%.17g')
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
        'font.size':9.,'axes.labelsize':9.5,'xtick.labelsize':8.5,'ytick.labelsize':8.5,
        'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.dpi':300,
        'figure.facecolor':'white','axes.facecolor':'white','mathtext.fontset':'dejavusans'})
    if a.curves_only:
        fig,axes=plt.subplots(2,2,figsize=(7.05,5.5))
        fig.subplots_adjust(left=.105,right=.975,bottom=.10,top=.93,wspace=.31,hspace=.51)
        prefix='Figure7_curves_preview';spatial_note={'pending':True};letters='abcd'
    else:
        fig=plt.figure(figsize=(7.05,10.2));axes=np.empty((2,2),object)
        for row,y in enumerate([.295,.06]):
            for col in range(2):axes[row,col]=fig.add_axes([.105+col*.485,y,.37,.16])
        with np.load(a.case_fields,allow_pickle=False) as z:case={k:z[k] for k in z.files}
        assert str(case['initial_day'])=='2019-01-03' and str(case['target_day'])=='2019-01-08'
        top,maps,spatial_note=spatial(fig,case,land_polygons(a.land))
        prefix='Figure7';letters='efgh'
    plotted=draw_curves(fig,axes,regions,thresholds,letters)
    assert len(plotted)==70
    pd.DataFrame(plotted).to_csv(qa/'Figure7_plotted_curve_values.csv',index=False,float_format='%.17g')
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,axes=axes.ravel().tolist(),json_out=qa/(prefix+'.curves_alignment.json'),
        panel_ids=list(letters),row_groups=[list(letters[:2]),list(letters[2:])],
        column_groups=[[letters[0],letters[2]],[letters[1],letters[3]]],
        overlay_svg=qa/(prefix+'.curves_alignment.svg'),tolerance_pt=1.5,gutter_tolerance_pt=1.5,require_panel_labels=True,strict=True)
    if not a.curves_only:
        for group,names,ids in [(top,'depth',['a','b']),(maps,'maps',['c','d'])]:
            require_matplotlib_panel_alignment(fig,axes=group,json_out=qa/(prefix+'.'+names+'_alignment.json'),
                panel_ids=ids,row_groups=[ids],
                overlay_svg=qa/(prefix+'.'+names+'_alignment.svg'),tolerance_pt=1.5,gutter_tolerance_pt=1.5,
                require_panel_labels=False,strict=True)
    fig.savefig(out/(prefix+'.pdf'),dpi=300,metadata={'Title':prefix+' Barrier-layer structure and regional skill'})
    fig.savefig(out/(prefix+'.svg'),dpi=300)
    fig.savefig(out/(prefix+'.png'),dpi=300)
    plt.close(fig)
    checks={'source_sha256':sha(source),'curve_points':70,'all_five_evaluated_leads_preserved':True,
            'smooth_line':'PCHIP through evaluated points, no extrapolation or overshoot; visual guide only',
            'inset':'Both regional panels e/g show four five-day scores on independent categorical x axes; W/C/B+/B- follow legend order',
            'inset_count':2,'regional_line_width_pt':1.05,'threshold_line_width_pt':1.8,
            'alignment_exemptions':['Both insets have deliberately independent categorical scales; excluded from parent plot-area alignment'],
            'uncertainty_exemption':'Descriptive period-score ratios; no intervals inferred from mean-only table',
            'case_sha256':sha(a.case_fields) if not a.curves_only else None,'spatial':spatial_note,
            'date_header_removed':True,
            'land_source':LAND_SOURCE,'land_sha256':sha(a.land) if not a.curves_only else None,
            'width_in':7.05,'height_in':5.5 if a.curves_only else 10.2,'dpi':300,'pdf_sha256':sha(out/(prefix+'.pdf'))}
    (qa/(prefix+'.data_checks.json')).write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'pdf':str(out/(prefix+'.pdf')),'curve_points':70,'spatial_complete':not a.curves_only},indent=2))

if __name__=='__main__':main()
