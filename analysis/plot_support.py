"""Small original geometry check used by the portable figure entry points.

Checks repeated plot rows and columns in physical points. It does not inspect
scientific values or certify significance. No external authoring-skill runtime
is required to reproduce a paper figure.
"""
from pathlib import Path
import json

def require_matplotlib_panel_alignment(fig,axes=None,json_out=None,overlay_svg=None,
 tolerance_pt=1.5,gutter_tolerance_pt=1.5,exclude_axes=(),**kwargs):
    fig.canvas.draw()
    axes=[a for a in (fig.axes if axes is None else axes) if a not in exclude_axes]
    width,height=fig.get_size_inches()*72
    boxes=[]
    for ax in axes:
        p=ax.get_position();boxes.append([float(p.x0*width),float(p.y0*height),float(p.width*width),float(p.height*height)])
    failures=[]
    for i,a in enumerate(boxes):
        for j,b in enumerate(boxes[:i]):
            if abs(a[0]-b[0])<=tolerance_pt and abs(a[2]-b[2])>tolerance_pt:
                failures.append(f'Column widths differ: {i},{j}')
            if abs(a[1]-b[1])<=tolerance_pt and abs(a[3]-b[3])>tolerance_pt:
                failures.append(f'Row heights differ: {i},{j}')
    result={'status':'PASS' if not failures else 'FAIL','verdict':'PASS' if not failures else 'FAIL',
            'plot_rectangles_pt':boxes,'tolerance_pt':tolerance_pt,'failures':failures,
            'scope':'Repeated plot rows and columns; insets/colorbars excluded by caller where applicable.'}
    if json_out:
        p=Path(json_out);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(result,indent=2)+'\n')
    if overlay_svg:
        p=Path(overlay_svg);p.parent.mkdir(parents=True,exist_ok=True)
        shapes=''.join(f'<rect x="{x}" y="{height-y-h}" width="{w}" height="{h}" fill="none" stroke="blue"/>' for x,y,w,h in boxes)
        p.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}pt" height="{height}pt" viewBox="0 0 {width} {height}">{shapes}</svg>')
    if failures:raise ValueError('; '.join(failures))
    return result
