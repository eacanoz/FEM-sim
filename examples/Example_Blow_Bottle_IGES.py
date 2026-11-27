"""Blow molding of a bottle whose mold cavity comes from a CAD file (IGES, STEP, STL...): the connection of Source/Pre_processing/CAD.py
to Membrane3D. The file is the outer surface of the bottle; it is meshed with gmsh (triangles, mm -> m), its normals are turned into the cavity
and it becomes the MoldSurface. A parison, a tube closed at the bottom by a dome and clamped at the neck, is blown into it in a quarter
model (symmetry planes x = 0, y = 0: the bottle must be symmetric about them and its axis be z, as the file of the example is).

Run from the project root:  python -u examples/Example_Blow_Bottle_IGES.py "path/to/bottle.igs"
Writes Blow_Bottle_IGES_*.vtu (the mold, the parison at the start and the blown wall with thickness and contact) for ParaView.
"""

import sys
import time

import numpy as np

sys.path.insert(0, '.')
from Source.Pre_processing.CAD import CADGeometry
from Source.Pre_processing.MembraneMesh import revolve, octant_sphere, merge
from Source.Physics.Membrane import ViscoelasticLaw
from Source.Physics.Membrane3D import Membrane3D, MoldSurface
from Source.Physics.Rheology import arrhenius_shift
from Source.Post_processing.VTK import write_vtu
from Source.Pre_processing.Mesh import Mesh

PATH = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\Alejandro Cano\Downloads\blowing-bottle-blow-moulding-container-model-1.snapshot.1\Bloing Pink Bottle.igs"
MOLD_SIZE = 3.0                    # mm, element size of the mold surface
R0, H0 = 7.0e-3, 2.0e-3            # parison: radius and wall [m]
N_ALONG, N_THETA, N_DOME = 12, 4, 4
P_MAX, T_RAMP, DT, T_END = 5.0e4, 0.06, 2.0e-3, 0.2

# --- the mold from the CAD file
cad = CADGeometry(PATH)
print(cad.summary(), flush=True)
mold_mesh = cad.mesh(size=MOLD_SIZE, dim=2, curvature=12, scale=1e-3)
P = np.array([n.coor for n in mold_mesh.NL])
T = np.array([[n.id for n in e.nodes] for e in mold_mesh.EL])
z_top = P[:, 2].max()
mold = MoldSurface(P, T, flip=True)                       # the CAD normals point out of the bottle: the cavity is inside
inside = mold.signed_distance(np.array([[0.0, 0.0, 0.5 * z_top]]))[0][0]
assert inside > 0, "the mold normals do not point into the cavity"
print(f"mold: {len(T)} triangles, box {np.round(np.ptp(P, axis=0) * 1e3, 1)} mm, z top {z_top * 1e3:.1f} mm", flush=True)

# --- the parison: a quarter of a tube closed by a dome, hanging from the neck. The dome is an octant of a sphere (mirrored: normals
# towards the axis, as the revolved tube) welded to the tube by coordinates; the tube takes the angles of the equator of the dome.
Z_EQ = 12.0e-3                                                      # equator of the dome; its pole is 5 mm over the base of the bottle
dome, dome_t = octant_sphere(R0, N_DOME, 2)
dome = dome * np.array([1.0, 1.0, -1.0]) + np.array([0.0, 0.0, Z_EQ])
equator = dome[np.abs(dome[:, 2] - Z_EQ) < 1e-12]
angles = np.sort(np.arctan2(equator[:, 1], equator[:, 0]))
Zs = np.linspace(Z_EQ, z_top, 2 * N_ALONG + 1)
tube, tube_t = revolve(np.full(len(Zs), R0), Zs, N_THETA, 2, 0.0, np.pi / 2)
tube = tube.reshape(len(Zs), len(angles), 3)
tube[..., 0], tube[..., 1] = R0 * np.cos(angles), R0 * np.sin(angles)
X, conn = merge((tube.reshape(-1, 3), tube_t), (dome, dome_t))
X, inverse = np.unique(np.round(X, 12), axis=0, return_inverse=True)
conn = inverse.reshape(-1)[conn]
law = ViscoelasticLaw(G=[2.0e4, 4.0e3], lam=[0.05, 1.0], eta_s=500.0, alpha=0.2, shift=arrhenius_shift(3000.0, 200.0))
m = Membrane3D(X, conn, H0, law, layers=1, wrinkle=1e3)
m.fix_where(lambda x, y, z: np.abs(y) < 1e-12, 1, 0.0)                    # symmetry planes
m.fix_where(lambda x, y, z: np.abs(x) < 1e-12, 0, 0.0)
m.fix_where(lambda x, y, z: z > z_top - 1e-9)                             # clamped at the neck (the blow pin)
print(f"parison: {m.n} nodes, {len(conn)} triangles, volume of the quarter {m.V0 * 1e6:.2f} cm3; mold cavity there ~ "
      f"{abs(np.sum(np.einsum('ij,ij->i', np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), P[T[:, 0]])) / 6) * 1e6 / 4:.1f} cm3", flush=True)

pressure = lambda t: P_MAX * min(t / T_RAMP, 1.0)
start = time.time()
try:
    m.blow(T_END, DT, pressure=pressure, mold=mold, on_step=lambda mb: print(f"  t = {mb.t * 1e3:6.1f} ms  p = {mb.p / 1e3:5.1f} kPa  stuck {int(mb.stuck.sum()):4d}/{mb.n}", flush=True) if int(round(mb.t / DT)) % 10 == 0 else None)
except RuntimeError as error:
    print("stops:", error)
h = m.thickness()
free = ~m.stuck & ~m.fixed.reshape(-1, 3).all(axis=1)
print(f"{time.time() - start:.0f} s; stuck {int(m.stuck.sum())} of {m.n} ({int(free.sum())} free); wall {h.min() * 1e3:.2f} to {h.max() * 1e3:.2f} mm (parison {H0 * 1e3:.1f}); "
      f"material conserved to {m.polymer_volume() / m.polymer_volume(m.X) - 1:.1e}")
write_vtu('Blow_Bottle_IGES_mold.vtu', mold_mesh, {}, binary=True)
m.write_vtu('Blow_Bottle_IGES_wall.vtu')
print("wrote Blow_Bottle_IGES_mold.vtu and Blow_Bottle_IGES_wall.vtu")
