from pathlib import Path
import ezdxf
import numpy as np
from shapely.geometry import LineString
from shapely.ops import polygonize
import trimesh

for path in Path('source').glob('*.DXF'):
    lines = []
    for e in ezdxf.readfile(path).modelspace().query('ARC LINE CIRCLE'):
        points = list(ezdxf.path.make_path(e).flattening(.015))
        lines.append(LineString(np.round(np.array(points)[:, :2], 4)))
    polys = sorted(polygonize(lines), key=lambda p:p.area, reverse=True)
    print(path,[(round(p.area,2),p.bounds,len(p.interiors)) for p in polys[:4]])
    assert polys[0].area > 5000
    mesh = trimesh.creation.extrude_polygon(polys[0],1.6,engine='earcut')
    mesh.apply_translation([0,0,-.8])
    mesh.export('top.stl' if '+' in path.name else 'bottom.stl')
