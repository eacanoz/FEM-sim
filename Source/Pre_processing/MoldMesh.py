# The block of a mold with straight cooling channels, meshed with gmsh (OpenCASCADE): a box from z = -depth to z = 0 (its top face, z = 0, is the
# surface of the cavity) minus cylinders along the channels. The boundary comes out in named groups: 'cavity' (the top face), 'channel_0', 'channel_1',
# ... (the wall of each hole, whatever its direction) and 'outer' (the rest). Tetrahedra of size `element_size`, with `per_circle` elements around
# each hole. Returns a Source.Pre_processing.Mesh.Mesh (tet4; groups in mesh.groups: mesh.boundary_faces('channel_0')). Units: those of the numbers
# given (m).

import numpy as np


def block_with_channels(size, channels, element_size, per_circle=12):

    """size = (Lx, Ly, depth): the block [0, Lx] x [0, Ly] x [-depth, 0]. channels = [(p0, p1, diameter), ...] with the ends of the axis (points
    of the block or beyond its faces). element_size: the largest edge; per_circle: elements around each hole (the area of the hole is then that
    of a polygon, a bit less than the smooth cylinder: the Channel of Source/Physics/Cooling.py corrects it)."""

    import gmsh
    from Source.Pre_processing.Mesh import Mesh

    Lx, Ly, depth = (float(v) for v in size)
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.add("mold")
        occ = gmsh.model.occ
        box = occ.addBox(0.0, 0.0, -depth, Lx, Ly, depth)
        holes, axes = [], []
        for p0, p1, d in channels:
            p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
            holes.append((3, occ.addCylinder(*p0, *(p1 - p0), d / 2.0)))
            axes.append((p0, p1, d / 2.0))
        if holes:
            occ.cut([(3, box)], holes)
        occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", float(element_size))
        gmsh.option.setNumber("Mesh.MeshSizeMin", float(element_size) / 4.0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", float(per_circle))
        gmsh.model.mesh.generate(2)

        groups = {'cavity': [], 'outer': []}
        for k in range(len(axes)):
            groups[f'channel_{k}'] = []
        for _, tag in gmsh.model.getEntities(2):
            _, xyz, _ = gmsh.model.mesh.getNodes(2, tag, True)
            X = np.asarray(xyz).reshape(-1, 3)
            if np.all(np.abs(X[:, 2]) < 1e-9 * max(Lx, Ly, depth)):
                groups['cavity'].append(tag)
                continue
            owner = None
            for k, (p0, p1, r) in enumerate(axes):
                u = (p1 - p0) / np.linalg.norm(p1 - p0)
                rel = X - p0
                perpendicular = rel - np.outer(rel @ u, u)
                if np.max(np.linalg.norm(perpendicular, axis=1)) < r * 1.01:
                    owner = k
                    break
            groups['outer' if owner is None else f'channel_{owner}'].append(tag)
        for name, tags in groups.items():
            if tags:
                gmsh.model.addPhysicalGroup(2, tags, name=name)
        gmsh.model.addPhysicalGroup(3, [t for _, t in gmsh.model.getEntities(3)], name='block')
        gmsh.model.mesh.generate(3)
        return Mesh.from_gmsh_model()
    finally:
        gmsh.finalize()
