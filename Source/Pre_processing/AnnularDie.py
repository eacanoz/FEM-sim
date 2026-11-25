"""Mesh of an annular die with its extrudate, axisymmetric (x = r, y = z, flow along z), for the swell of a parison
(Source/Physics/FreeSurface.py AnnularFreeSurface): the gap between Ri and Ro from z = -L1 to the lips at z = 0, then the free extrudate to
z = L2, refined at the two lips. Boundary groups: 'inlet', 'inner_wall', 'inner_surface', 'outlet', 'outer_surface', 'outer_wall'."""

import gmsh
import numpy as np

from Source.Pre_processing.Mesh import Mesh


def annular_die_mesh(Ri, Ro, L1, L2, lip, far, order=2, dist_min=None, dist_max=None):

    """Triangles of `order` (1 or 2) with size `lip` at the two lips growing to `far` (from dist_min to dist_max away from the lips, by default
    1 % and 100 % of the gap)."""

    gap = Ro - Ri
    dist_min = 0.01 * gap if dist_min is None else dist_min
    dist_max = 1.0 * gap if dist_max is None else dist_max
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        geo = gmsh.model.geo
        pts = [(Ri, -L1, far), (Ri, 0.0, lip), (Ri, L2, far), (Ro, L2, far), (Ro, 0.0, lip), (Ro, -L1, far)]
        tags = [geo.addPoint(x, y, 0, c) for x, y, c in pts]
        lines = [geo.addLine(tags[i], tags[(i + 1) % 6]) for i in range(6)]
        geo.addPlaneSurface([geo.addCurveLoop(lines)])
        geo.synchronize()
        names = ('inner_wall', 'inner_surface', 'outlet', 'outer_surface', 'outer_wall', 'inlet')
        for name, line in zip(names, lines):
            gmsh.model.addPhysicalGroup(1, [line], name=name)
        field = gmsh.model.mesh.field
        dist = field.add('Distance')
        field.setNumbers(dist, 'PointsList', [tags[1], tags[4]])
        thr = field.add('Threshold')
        field.setNumber(thr, 'InField', dist)
        field.setNumber(thr, 'SizeMin', lip)
        field.setNumber(thr, 'SizeMax', far)
        field.setNumber(thr, 'DistMin', dist_min)
        field.setNumber(thr, 'DistMax', dist_max)
        field.setAsBackgroundMesh(thr)
        gmsh.option.setNumber('Mesh.MeshSizeExtendFromBoundary', 0)
        gmsh.model.mesh.generate(2)
        if order == 2:
            gmsh.model.mesh.setOrder(2)
        return Mesh.from_gmsh_model()
    finally:
        gmsh.finalize()


def annular_poiseuille(Ri, Ro, Q=1.0):

    """Fully developed Newtonian velocity u_z(r) in the annulus with the volumetric flow rate Q [m3/s]."""

    a = np.log(Ro / Ri)
    shape = lambda r: (Ro ** 2 - r ** 2) + (Ro ** 2 - Ri ** 2) * np.log(r / Ro) / a
    # flow rate of the shape: 2 pi integral of shape r dr, exact
    I = (np.pi / 2) * ((Ro ** 4 - Ri ** 4) - (Ro ** 2 - Ri ** 2) ** 2 / a)
    return lambda r: Q * shape(r) / I
