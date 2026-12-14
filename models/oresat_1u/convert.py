from pathlib import Path
from OCP.STEPControl import STEPControl_Reader
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.StlAPI import StlAPI_Writer
import trimesh
import os
os.chdir(Path(__file__).resolve().parent)
for path in Path("source").glob("*.STEP"):
    reader = STEPControl_Reader()
    reader.ReadFile(str(path))
    reader.TransferRoots()
    shape = reader.OneShape()
    BRepMesh_IncrementalMesh(shape, 0.04, False, 0.24, True).Perform()
    writer = StlAPI_Writer()
    writer.ASCIIMode = False
    target = path.stem + ".stl"
    writer.Write(shape, target)
    mesh = trimesh.load(target)
    print(target,mesh.bounds,mesh.center_mass,mesh.volume,len(mesh.faces),flush=True)
