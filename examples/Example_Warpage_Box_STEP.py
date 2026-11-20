"""Warpage of a part from a STEP: the open box with a rib (90 x 56 x 18 mm, base 2 mm, walls 1.5 mm, rib 1 mm) of Example_Filling_Box_STEP.py, filled through a
cold runner with a glass-fibre grade, cooled to the ejection and freed to cool to room temperature.

1. Filling on the two skins of the solid (DualDomain, HeleShawFilling.from_dual_domain), non-isothermal, with a cold runner and the orientation of the
   fibres (Folgar-Tucker, r = 20, C_I = 0.01: illustrative values, not fitted to the material).
2. Cooling of the columns of every node, mirrored across the midplane, with both faces at the mold temperature until the hottest core is at the ejection
   temperature (PartWarpage.cool_to_ejection): the thin walls end colder than the thick ones.
3. The solid of the same STEP in tetrahedra (tet10), with in every point the stiffness and the shrinkage of its layer: Mori-Tanaka and the orientation average
   of the fibres of the cell. The PVT of the file is that of the filled grade (30 % of glass by weight: 13.3 % by volume), so the strain of the matrix is the one that, by
   this model with random fibres, gives the contraction that the law measures (pvt_is = 'composite'; the glass contracts by 5e-6 1/K): the part with random fibres
   shrinks as the law says and the oriented one less along the flow and more across it.
4. The free body: displacements (warpage), and the same with random fibres for comparison.
5. The two halves of the mold at different temperatures (cavity half at 40 C, core half at 80 C): the two skins of every wall are paired and the column of the whole
   thickness cools between its two faces (PartWarpage.cool_paired). Writes Warpage_Box_STEP.vtu (the volume mesh with the displacement,
   its von Mises stress and the deformed shape for ParaView).

Run from the project root:  python -u examples/Example_Warpage_Box_STEP.py        (about 6 min; the filling is 2.5 of them)
"""

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import gmsh
import numpy as np

from Source.Material import material
from Source.Pre_processing.DualDomain import DualDomain
from Source.Physics.HeleShaw import HeleShawFilling
from Source.Physics.FiberOrientation import FolgarTucker
from Source.Physics.Runners import RunnerSystem
from Source.Physics.PartWarpage import PartWarpage, cool_to_ejection, volume_mesh_from_step
from Source.Physics.Warpage import fibre_volume_fraction
from Source.Physics.Elasticity import von_mises
from Source.Post_processing.VTK import write_vtu

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "resultados_vtk")
os.makedirs(OUT, exist_ok=True)
STEP = os.path.join(OUT, "caja_inyeccion.step")
LX, LY, LZ = 90.0, 56.0, 18.0
RIB_Y, RIB_X0, RIB_X1, RIB_H = 28.0, 20.0, 70.0, 10.0
H_BASE, H_WALL, H_RIB = 2.0, 1.5, 1.0
T_MELT, T_MOLD, HTC, T_EJECT, T_ROOM = 230.0, 50.0, 5000.0, 130.0, 25.0
FILL_TIME = 0.6
E_M, NU_M, E_F, NU_F, ALPHA_F = 1.5e9, 0.40, 72e9, 0.22, 5e-6              # PP and glass; illustrative (E_M is not fitted)
GLASS_MASS_FRACTION = 0.30

mat = material.from_file('POLYFORT_FPP30GFC_K1079')
FIBER_VOLUME = fibre_volume_fraction(mat.pvt, GLASS_MASS_FRACTION)                          # 0.133 from the PVT of the filled grade
T_NOFLOW = mat.pvt.b['b5'] - 273.15

# the solid
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
try:
    occ = gmsh.model.occ
    w, b = H_WALL / 2, H_BASE / 2
    outer = occ.addBox(-w, -w, -b, LX + 2 * w, LY + 2 * w, LZ + b)
    inner = occ.addBox(w, w, b, LX - 2 * w, LY - 2 * w, LZ)
    box, _ = occ.cut([(3, outer)], [(3, inner)])
    rib = occ.addBox(RIB_X0, RIB_Y - H_RIB / 2, b, RIB_X1 - RIB_X0, H_RIB, RIB_H - b)
    occ.fuse(box, [(3, rib)])
    occ.synchronize()
    gmsh.write(STEP)
finally:
    gmsh.finalize()

# 1. the filling
dual = DualDomain.from_step(STEP, size=3.5, curvature=0, scale=1e-3)
fill = HeleShawFilling.from_dual_domain(dual, mat.viscosity_law, T=T_MELT)
fill.setThermal(T_MELT, T_MOLD, mat.rho, mat.Cp, mat.k, htc=HTC, T_noflow=T_NOFLOW, cells=10)
volume = float(fill.volume.sum())
P = np.array([45.0, 14.0, -1.0]) * 1e-3
rs = RunnerSystem()
nozzle = rs.addNode(P + 26.5e-3 * np.array([0.0, 0.0, -1.0]))
end = rs.addSegment(nozzle, P + 1.5e-3 * np.array([0.0, 0.0, -1.0]), 6e-3, divisions=8)
rs.addGate(end, tuple(P), 3e-3, 1.5e-3)
rs.setInlet(nozzle, volume / FILL_TIME)
fill.addRunners(rs, cold=True, T_wall=T_MOLD, htc=HTC)
fill.setFibers(FolgarTucker(20.0, 0.01, max_strain=0.2))
t0 = time.perf_counter()
fill.fill(progress=True, every=60, batch=0.1)
print(f"cavity {volume * 1e6:.2f} cm3 filled at t = {fill.time:.3f} s in {time.perf_counter() - t0:.0f} s; frozen layer {fill.frozen_fraction().mean():.1%}", flush=True)

# 2. cooling to the ejection
edges = fill.thermal['edges']
t0 = time.perf_counter()
mesh = volume_mesh_from_step(STEP, 2.0)
part = PartWarpage(dual, mesh)
h_node = part.node_thickness()
T_eject_cols, t_cool = cool_to_ejection(fill.T, edges, h_node, mat.rho * mat.Cp, mat.k, T_MOLD, T_EJECT, htc=HTC)
print(f"cooled {t_cool:.1f} s to a core of {T_EJECT:.0f} C: the coldest core {T_eject_cols[:, 0].min():.0f} C (thin walls), mean {T_eject_cols[:, 0].mean():.0f} C", flush=True)

# 3 and 4. the solid and its warpage
part.locate()
print(f"volume mesh: {mesh.getNoN()} nodes, {mesh.getNoE()} tetrahedra ({time.perf_counter() - t0:.0f} s)", flush=True)
results = {}
for name, c, A in (('with fibres', FIBER_VOLUME, fill.orientation()), ('random fibres', FIBER_VOLUME, None)):
    part.set_material(T_eject_cols, edges, mat.pvt, E_M, NU_M, E_F, NU_F, c=c, aspect=20.0, A_cells=A, T_room=T_ROOM, pvt_is='composite', fibre_alpha=ALPHA_F)
    t0 = time.perf_counter()
    u = part.solve().copy()
    X = part.solid.disc.node_xy
    base = np.abs(X[:, 2] + H_BASE / 2 * 1e-3) < 1e-6                                          # the lower face of the base
    plane = np.column_stack([np.ones(base.sum()), X[base, 0], X[base, 1]])
    fit = np.linalg.lstsq(plane, u[base, 2], rcond=None)[0]
    bow = u[base, 2] - plane @ fit                                                           # the base without its tilt
    sigma = part.solid.nodal(von_mises(part.solid.stress()))
    results[name] = (u, sigma)
    print(f"{name}: largest displacement {np.linalg.norm(u, axis=1).max() * 1e3:.3f} mm; the lower face of the base, without its tilt, spans "
          f"{(bow.max() - bow.min()) * 1e3:.3f} mm; von Mises up to {sigma.max() / 1e6:.1f} MPa ({time.perf_counter() - t0:.0f} s)", flush=True)

# 5. the two halves of the mold at different temperatures: the cavity half (outer skins) at 40 C and the core half (inner skins) at 80 C. The two skins of every
# wall are paired by the links of the dual domain, the column of the whole thickness cools between the two faces, and each skin keeps its half.
centre = dual.xyz.mean(axis=0)
T_face = part.face_temperatures(lambda X, N: np.where(np.sum(N * (X - centre), axis=1) < 0.0, 80.0, 40.0))       # the normals point out of the part: inner skins look at the core
T_halves, t_halves = part.cool_paired(fill.T, edges, h_node, mat.rho * mat.Cp, mat.k, T_face, T_EJECT, htc=HTC)
part.set_material(T_halves, edges, mat.pvt, E_M, NU_M, E_F, NU_F, c=FIBER_VOLUME, aspect=20.0, A_cells=fill.orientation(), T_room=T_ROOM, pvt_is='composite', fibre_alpha=ALPHA_F)
u_halves = part.solve().copy()
sigma_halves = part.solid.nodal(von_mises(part.solid.stress()))
base = np.abs(part.solid.disc.node_xy[:, 2] + H_BASE / 2 * 1e-3) < 1e-6
plane = np.column_stack([np.ones(base.sum()), part.solid.disc.node_xy[base, 0], part.solid.disc.node_xy[base, 1]])
bow = u_halves[base, 2] - plane @ np.linalg.lstsq(plane, u_halves[base, 2], rcond=None)[0]
print(f"halves at 40 / 80 C: cooled {t_halves:.1f} s; largest displacement {np.linalg.norm(u_halves, axis=1).max() * 1e3:.3f} mm (equal halves "
      f"{np.linalg.norm(results['with fibres'][0], axis=1).max() * 1e3:.3f} mm); the lower face of the base spans {(bow.max() - bow.min()) * 1e3:.3f} mm; "
      f"von Mises up to {sigma_halves.max() / 1e6:.1f} MPa", flush=True)

u, sigma = results['with fibres']
write_vtu(os.path.join(OUT, "Warpage_Box_STEP.vtu"), mesh, {'displacement': u, 'von_mises': sigma, 'displacement_random_fibres': results['random fibres'][0],
                                                            'displacement_halves_40_80': u_halves, 'von_mises_halves_40_80': sigma_halves}, binary=True)
print("wrote Warpage_Box_STEP.vtu")
