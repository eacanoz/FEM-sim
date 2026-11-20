"""Mesh of a die with its extrudate for the 3D free surface (Source/Physics/FreeSurface3D.py): a quarter of a die of round or rectangular
section (symmetry planes y = 0 and z = 0), hex27 extruded along x from a mesh of quadrilaterals of the section, so that the surface nodes form
columns along the flow. The lip is at x = 0."""

import gmsh
import numpy as np

from Source.Pre_processing.Mesh import Mesh


def layers(n, ratio):

    """Cumulative heights (fractions of 1) of n layers whose thickness grows by `ratio` from the first one."""

    sizes = ratio ** np.arange(n)
    return list(np.cumsum(sizes) / sizes.sum())


def extruded_die_mesh(section, size, L1=4.0, L2=8.0, n_up=8, n_down=16, grow=1.25, n=4, ratio_cross=1.0):

    """A quarter of a die with a round (radius `size`) or rectangular (half sides size = (a, b)) section, of length L1 upstream of the lip
    (x < 0) and the extrudate of length L2, hex27 extruded along x from one mesh of quadrilaterals of the section, in layers that are thin at the lip.
    Groups: inlet, outlet, wall (x < 0), surface (x > 0), sym_y (y = 0), sym_z (z = 0)."""

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 2)
    try:
        geo = gmsh.model.geo
        if section == 'circle':
            R = size
            c, a, b = (geo.addPoint(-L1, 0, 0), geo.addPoint(-L1, R, 0), geo.addPoint(-L1, 0, R))
            curves = [geo.addLine(c, a), geo.addCircleArc(a, c, b), geo.addLine(b, c)]
            names = ['sym_z', 'lateral', 'sym_y']
            for line in (curves[0], curves[2]):
                geo.mesh.setTransfiniteCurve(line, n + 1)
            geo.mesh.setTransfiniteCurve(curves[1], 2 * n + 1)
        else:
            A, B = size
            p = [geo.addPoint(-L1, y, z) for y, z in ((0, 0), (A, 0), (A, B), (0, B))]
            curves = [geo.addLine(p[i], p[(i + 1) % 4]) for i in range(4)]
            names = ['sym_z', 'side_y', 'side_z', 'sym_y']
            for i, line in enumerate(curves):
                geo.mesh.setTransfiniteCurve(line, (n if i % 2 == 0 else max(2, int(round(n * B / A)))) + 1)
        surface = geo.addPlaneSurface([geo.addCurveLoop(curves)])
        geo.mesh.setRecombine(2, surface)
        if section != 'circle':
            geo.mesh.setTransfiniteSurface(surface)
        out1 = geo.extrude([(2, surface)], L1, 0, 0, numElements=[1] * n_up, heights=layers(n_up, 1.0 / grow), recombine=True)
        out2 = geo.extrude([out1[0]], L2, 0, 0, numElements=[1] * n_down, heights=layers(n_down, grow), recombine=True)
        geo.synchronize()
        lateral1 = [tag for _, tag in out1[2:]]
        lateral2 = [tag for _, tag in out2[2:]]
        gmsh.model.addPhysicalGroup(2, [surface], name='inlet')
        gmsh.model.addPhysicalGroup(2, [out2[0][1]], name='outlet')
        for k, name in enumerate(names):
            if name in ('sym_y', 'sym_z'):
                gmsh.model.addPhysicalGroup(2, [lateral1[k], lateral2[k]], name=name)
            elif name == 'lateral' or name.startswith('side'):
                gmsh.model.addPhysicalGroup(2, [lateral1[k]], name='wall' if name == 'lateral' else 'wall_' + name)
                gmsh.model.addPhysicalGroup(2, [lateral2[k]], name='surface' if name == 'lateral' else 'surface_' + name)
        gmsh.model.addPhysicalGroup(3, [out1[1][1], out2[1][1]], name='fluid')
        gmsh.model.mesh.generate(3)
        gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 0)
        gmsh.model.mesh.setOrder(2)
        return Mesh.from_gmsh_model()
    finally:
        gmsh.finalize()
