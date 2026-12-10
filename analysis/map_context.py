"""Natural Earth land polygons for geographic context; no forecast data."""
import json
import numpy as np
VIEW=(120,220,-20,20)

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
