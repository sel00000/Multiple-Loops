"""Generate standalone MuJoCo scenes from the local OreSat meshes."""
from xml.etree import ElementTree as ET
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
add = ET.SubElement

def vec(values):
    return ' '.join(f'{v:.9g}' for v in values)

def scene(name, extent):
    global root, assets, world
    root = ET.Element('mujoco', model=name)
    root.append(ET.Comment(' PSAS OreSat, CERN-OHL-S v2. Converted 2026-12-14. See README.md and source/. '))
    add(root,'option', gravity='0 0 0', timestep='.001', integrator='implicitfast')
    add(root,'statistic',center='0 0 0',extent=extent)
    vis=add(root,'visual')
    add(vis,'global',azimuth='130',elevation='-25',offwidth='1000',offheight='1000')
    add(vis,'headlight',ambient='.42 .42 .45',diffuse='.62 .62 .62',specular='.25 .25 .25')
    assets=add(root,'asset')
    add(assets,'mesh',name='oresat_board',file='board.stl',scale='.001 .001 .001',inertia='shell')
    world=add(root,'worldbody')
    add(world,'light',pos='.25 -.35 .5',dir='-.25 .35 -.5')
    body=add(world,'body',name=name)
    add(body,'freejoint',name=name+'_free')
    return body

def panel(body, prefix):
    for g in ET.parse('panel_geoms.xml').getroot():
        if prefix:
            g.set("mass","0")
        if g.get('name'):
            g.set('name',prefix+g.get('name'))
        if g.get('size','').startswith('3.25e-05'):
            g.set('rgba','.36 .43 .57 1')
        body.append(g)

def save(path):
    ET.indent(root)
    ET.ElementTree(root).write(path)

panel(scene('oresat_panel','.115'),'')
save('panel.xml')
sat=scene('oresat_1u','.185')
# Uniform box approximation for the full spacecraft including payload.
add(sat,'inertial',pos='0 0 0',mass='1',diaginertia='.00191 .00191 .001667')
for key in ['plusX','minusX','Y','top','bottom']:
    add(assets,'mesh',name=key,file=key+'.stl',scale='.001 .001 .001',inertia='shell')

def visual(mesh,pos,axes='1 0 0 0 1 0',color='.61 .65 .71 1'):
    add(sat,'geom',type='mesh',mesh=mesh,pos=vec(pos),xyaxes=axes,rgba=color,
        mass='0',contype='0',conaffinity='0')

def box(name,pos,size):
    add(sat,'geom',name=name,type='box',pos=vec(pos),size=vec(size),
        rgba='0 0 0 0',mass='0',group='3')

for side,mesh,x,y in [('px','plusX',1,0),('nx','minusX',-1,0),
                      ('py','Y',0,1),('ny','Y',0,-1)]:
    visual(mesh,[x*.05,y*.05,0],vec([y,-x,0,0,0,1]))
    face=add(sat,'body',name='panel_'+side,pos=vec([x*.053823,y*.053823,0]),
             xyaxes=vec([-y,x,0,0,0,1]))
    panel(face,side+'_')
for i,x in enumerate([-.04575,.04575]):
    for j,y in enumerate([-.04575,.04575]):
        box(f'rail_{i}{j}',[x,y,0],[.00425,.00425,.05675])
for key,z in [('top',.05055),('bottom',-.05055)]:
    visual(key,[0,0,z],color='.045 .225 .165 1')
box('base',[0,0,-.05055],[.049,.049,.0008])
for i,s in enumerate([-1,1]):
    box('rim_x'+str(i),[s*.044,0,.05055],[.0088,.0415,.0008])
    box('rim_y'+str(i),[0,s*.044,.05055],[.0352,.0088,.0008])
save('satellite.xml')
