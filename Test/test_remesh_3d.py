"""Remeshing of a 3D domain and transfer of the fields (remesh_3d, locate and transfer of Source/Pre_processing/Remesh.py), against references that do not
use the remeshing: the volume and the face areas of an affine image of the cube (det F, |det F F^-T n|), the volume of the boundary by the divergence theorem,
a linear field (exact) and a quadratic one (exact on straight tet10, order h^2 on tet4), and the shape quality of Quality.py.

Run from the project root:  python -u Test/test_remesh_3d.py
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")

import gmsh
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.Mesh import Mesh
from Source.Pre_processing.Quality import shape_quality
from Source.Pre_processing.Remesh import remesh_3d, locate, transfer, scaled_jacobian, element_sizes
from Source.enums import ElementType
from Source.logger_config import sim_logger

import logging
sim_logger.setLevel(logging.WARNING)

F = np.array([[1.5, 0.8, 0.0], [0.0, 0.7, 0.3], [0.2, 0.0, 1.2]])            # affine image of the unit cube
NAMES = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")


def cube(n, element, order=1):

    """The unit cube with a named group on every face."""

    mesh = Mesh()
    mesh.generate3DMesh((1.0, 1.0, 1.0), (n, n, n), element, order)
    for k, name in enumerate(NAMES):
        axis, value = k // 2, float(k % 2)
        mesh.groups[name] = mesh.boundary_faces(lambda *p, axis=axis, value=value: abs(p[axis] - value) < 1e-9)
    return mesh


def coords_of(mesh):
    return np.array([n.coor for n in mesh.NL], dtype=float)


def volume_of_boundary(mesh):

    """Volume by the divergence theorem on the vertex triangles of the boundary groups (every face counted once, outward normal)."""

    from Source.Pre_processing.Remesh import _surface_triangles
    x = coords_of(mesh)
    centre = x.mean(axis=0)
    total = 0.0
    for tris in _surface_triangles(mesh).values():
        for a, b, c in tris:
            v = np.dot(x[a] - centre, np.cross(x[b] - x[a], x[c] - x[a])) / 6.0          # volume of the tetrahedron (centre, a, b, c)
            total += abs(v)                                                             # the sign of the orientation is not known: the centre is inside
    return total


def volume_of(mesh):
    x = coords_of(mesh)
    conn = np.array(mesh.conn)[:, :4]
    return float(np.abs(np.linalg.det(np.stack([x[conn[:, k]] - x[conn[:, 0]] for k in (1, 2, 3)], axis=1))).sum() / 6.0)


def group_areas(mesh):
    from Source.Pre_processing.Remesh import _surface_triangles
    x = coords_of(mesh)
    return {name: sum(0.5 * np.linalg.norm(np.cross(x[b] - x[a], x[c] - x[a])) for a, b, c in tris) for name, tris in _surface_triangles(mesh).items()}


def test_cube_with_inverted_elements_is_remeshed_with_volume_areas_and_quality():

    """A hexahedral cube mapped by F with its interior nodes shaken until 100s of elements invert: the remeshed tetrahedra are valid and good, the volume is
    det F, every face has the area |det F F^-T n| and the names are those of the old groups."""

    old = cube(8, ElementType.hexahedron)
    rng = np.random.default_rng(1)
    boundary = {n for faces in old.groups.values() for f in faces for n in f}
    shake = {i: rng.uniform(-0.12, 0.12, 3) for i in range(old.NoN) if i not in boundary}
    for i, node in enumerate(old.NL):
        node.coor = tuple(F @ (np.asarray(node.coor) + shake.get(i, 0.0)))
    moved = old
    q_old = shape_quality(moved)['scaled_jacobian']
    inverted = int((q_old <= 0).sum())
    assert inverted > 10, f"la malla deformada debe tener elementos invertidos ({inverted})"

    new = remesh_3d(moved, scale=1.0)
    q = shape_quality(new)
    vol, expected = volume_of(new), abs(np.linalg.det(F))
    print(f"   {inverted} hexaedros invertidos de {moved.NoE}; malla nueva {new.element_type}: {new.NoE} elementos, jacobiano escalado min {q['scaled_jacobian'].min():.3f}, "
          f"razon de aspecto max {q['aspect_ratio'].max():.2f}; volumen {vol:.6f} (det F = {expected:.6f})")
    assert new.element_type == 'tet4' and new.NoE > 100
    assert q['scaled_jacobian'].min() > 0.08 and q['aspect_ratio'].max() < 8.0
    assert abs(vol - expected) < 1e-9 * expected                                         # planar faces: the surface is exact
    assert abs(volume_of_boundary(new) - expected) < 1e-9 * expected
    assert set(new.groups) == set(NAMES)
    areas, cof = group_areas(new), np.linalg.det(F) * np.linalg.inv(F).T
    for k, name in enumerate(NAMES):
        reference = np.linalg.norm(cof @ np.eye(3)[k // 2])
        assert abs(areas[name] - reference) < 1e-9 * reference, (name, areas[name], reference)


def test_linear_field_is_transferred_exactly_and_quadratic_with_the_order_of_the_element():

    """Linear field: exact on tet4 and on tet10. Quadratic: exact on a straight tet10 (it contains it), order h^2 on tet4 (error / 4 on halving h)."""

    f_lin = lambda p: 2.0 + p @ np.array([1.0, -3.0, 0.5])
    f_quad = lambda p: 1.0 + p[:, 0] ** 2 - 2.0 * p[:, 0] * p[:, 1] + 0.5 * p[:, 2] ** 2 + p[:, 1] * p[:, 2]
    errors = {}
    for element, order, n in ((ElementType.tetrahedron, 1, 4), (ElementType.tetrahedron, 1, 8), (ElementType.tetrahedron, 2, 3)):
        old = cube(n, element, order)
        for node in old.NL:
            node.coor = tuple(F @ np.asarray(node.coor))
        moved = old
        new = remesh_3d(moved, size=0.45 if n == 3 else None, order=order)
        x_old, x_new = coords_of(moved), coords_of(new)
        located = locate(moved, x_new)
        out = transfer(moved, {'lin': f_lin(x_old), 'quad': f_quad(x_old)}, new, located)
        e_lin = np.abs(out['lin'] - f_lin(x_new)).max()
        e_quad = np.abs(out['quad'] - f_quad(x_new)).max()
        errors[(order, n)] = e_quad
        print(f"   {old.element_type} n={n} -> {new.element_type} ({new.NoN} nodos): error lineal {e_lin:.1e}, cuadratico {e_quad:.1e}, "
              f"fuera del elemento en {int((located[2] > 1e-9).sum())} nodos")
        assert e_lin < 1e-8
        if order == 2:
            assert e_quad < 1e-8
    ratio = errors[(1, 4)] / errors[(1, 8)]
    print(f"   cuadratico en tet4: error {errors[(1, 4)]:.2e} -> {errors[(1, 8)]:.2e}, razon {ratio:.1f} (orden 2: 4)")
    assert 2.5 < ratio < 6.5


def cylinder(h, order=1, radius=0.5, length=2.0):

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.occ.addCylinder(0, 0, 0, 0, 0, length, radius)
        gmsh.model.occ.synchronize()
        for _, tag in gmsh.model.getEntities(2):
            z = gmsh.model.occ.getCenterOfMass(2, tag)[2]
            name = 'wall' if 1e-6 < z < length - 1e-6 else ('bottom' if z < 1e-6 else 'top')
            gmsh.model.addPhysicalGroup(2, [tag], name=name)
        gmsh.model.addPhysicalGroup(3, [1], name='fluid')
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.model.mesh.generate(3)
        if order == 2:
            gmsh.model.mesh.setOrder(2)
        return Mesh.from_gmsh_model()
    finally:
        gmsh.finalize()


def test_cylinder_stretched_with_inverted_elements_conserves_the_volume_to_the_surface_tolerance():

    """A cylinder (R 0.5, L 2) stretched by diag(1.3, 0.8, 1.1) with its interior nodes shaken until elements invert: the exact volume is
    1.144 pi R^2 L; the remeshed one loses what the facets of the surface lose (a wall of flat facets: order h^2), less with half the size. Groups,
    region, quality, and the volume enclosed by the new boundary equal to the one of the new tetrahedra."""

    radius, length, G = 0.5, 2.0, np.diag([1.3, 0.8, 1.1])
    old = cylinder(0.2, radius=radius, length=length)
    rng = np.random.default_rng(3)
    boundary = {n for faces in old.groups.values() for f in faces for n in f}
    shake = {i: rng.uniform(-0.15, 0.15, 3) for i in range(old.NoN) if i not in boundary}
    for i, node in enumerate(old.NL):
        node.coor = tuple(G @ (np.asarray(node.coor) + shake.get(i, 0.0)))
    inverted = int((shape_quality(old)['scaled_jacobian'] <= 0).sum())
    exact = np.linalg.det(G) * np.pi * radius ** 2 * length
    v_old = volume_of_boundary(old)
    new, fine = remesh_3d(old), remesh_3d(old, scale=0.5)
    v_new, v_fine = volume_of(new), volume_of(fine)
    q = shape_quality(new)
    print(f"   cilindro: {inverted} de {old.NoE} tetraedros invertidos; volumen exacto {exact:.5f}, de las caras viejas {v_old:.5f} ({100 * (v_old / exact - 1):+.2f}%), "
          f"remallado {v_new:.5f} ({100 * (v_new / exact - 1):+.2f}%, {new.NoE} elementos), con scale=0.5 {v_fine:.5f} ({100 * (v_fine / exact - 1):+.2f}%, {fine.NoE})")
    print(f"   calidad: jacobiano escalado min {q['scaled_jacobian'].min():.3f}, razon de aspecto max {q['aspect_ratio'].max():.2f}")
    assert inverted > 5
    assert set(new.groups) == {'wall', 'bottom', 'top'} and 'fluid' in new.regions
    assert q['scaled_jacobian'].min() > 0.08 and q['aspect_ratio'].max() < 8.0
    assert abs(v_new / exact - 1.0) < 0.08 and abs(v_fine / exact - 1.0) < abs(v_new / exact - 1.0)
    assert abs(volume_of_boundary(new) / v_new - 1.0) < 1e-6                         # the new boundary closes the new tetrahedra
    # the faces of the end caps are planes: their areas are those of the ellipse, G maps the disc to an ellipse of semi-axes 1.3 R and 0.8 R
    areas = group_areas(new)
    ellipse = np.pi * 1.3 * 0.8 * radius ** 2
    print(f"   tapas: areas {areas['bottom']:.4f} y {areas['top']:.4f}, elipse {ellipse:.4f}")
    assert all(abs(areas[name] / ellipse - 1.0) < 0.08 for name in ('bottom', 'top'))

    f = lambda p: 1.0 + np.sin(p[:, 0]) + 0.5 * p[:, 1] * p[:, 2]
    out = transfer(old, {'f': f(coords_of(old))}, new)['f']
    error = np.abs(out - f(coords_of(new))).max()
    print(f"   campo suave transferido: error {error:.1e} (h ~ 0.2)")
    assert error < 0.05


def test_quadratic_remesh_and_the_triggers():

    """Order 2 gives tet10 whose faces are tri6 of the groups; scaled_jacobian of Remesh is the 3D measure of Quality.py and element_sizes the edge length."""

    old = cube(4, ElementType.tetrahedron)
    assert np.allclose(scaled_jacobian(old), shape_quality(old)['scaled_jacobian'])
    size = element_sizes(old)
    assert size.shape == (old.NoE,) and 0.25 < size.min() and size.max() < 0.25 * np.sqrt(3) + 1e-12
    new = remesh_3d(old, order=2)
    assert new.element_type == 'tet10' and all(len(f) == 6 for faces in new.groups.values() for f in faces)
    q = shape_quality(new)['scaled_jacobian']
    assert q.min() > 0.08
    assert abs(volume_of(new) - 1.0) < 1e-9
    coarse = remesh_3d(old, scale=2.0)
    print(f"   tet4 {old.NoE} -> tet10 {new.NoE} elementos; con scale=2: {coarse.NoE} tetraedros")
    assert coarse.NoE < old.NoE / 2
    bad = Mesh()
    bad.generate3DMesh((1.0, 1.0, 1.0), (2, 2, 2), ElementType.hexahedron)
    for k, name in enumerate(NAMES[:5]):                                              # a face left out of the groups
        axis, value = k // 2, float(k % 2)
        bad.groups[name] = bad.boundary_faces(lambda *p, axis=axis, value=value: abs(p[axis] - value) < 1e-9)
    try:
        remesh_3d(bad)
        raise AssertionError("debia rechazar un contorno con caras fuera de los grupos")
    except ValueError:
        pass


LY = 0.3


def tank(n=4):

    """The half of a tank [0, 1] x [0, LY] x [0, 1] of hexahedra (hex27) with a named group on every face (symmetry planes, bottom and top = surface)."""

    mesh = Mesh()
    mesh.generate3DMesh((1.0, LY, 1.0), (n, 2, n), ElementType.hexahedron, order=2)
    for name, (axis, value) in {'xmin': (0, 0.0), 'xmax': (0, 1.0), 'ymin': (1, 0.0), 'ymax': (1, LY), 'bottom': (2, 0.0), 'top': (2, 1.0)}.items():
        mesh.groups[name] = mesh.boundary_faces(lambda *p, axis=axis, value=value: abs(p[axis] - value) < 1e-9)
    return mesh


def tank_builder(amplitude=None):

    """build(mesh) -> (model, free) of a standing gravity-capillary wave in the 3D tank (symmetry on the sides and the bottom, free surface on top)."""

    from Source.core import Model
    from Source.Material import material
    from Source.Physics.FluidFlow import ff
    from Source.Physics.MovingFreeSurface import MovingFreeSurface
    from Source.enums import StudyType, ProblemType, SolverType, DirectSolvers

    def build(mesh):
        model = Model(name='wave3d', dim=3, mesh=mesh, mat=material('X', miu=0.01, rho=1.0), psc=ff)
        flow = model.physics
        top = mesh.boundary_faces('top')
        flow.addBC_FreeSurfaceEdges(top, 0.05)
        for name in ('xmin', 'xmax', 'ymin', 'ymax', 'bottom'):
            flow.addBC_SymmetryEdges(mesh.boundary_faces(name))
        flow.setInertia(True)
        flow.setGravity((0.0, 0.0, -1.0))
        model.solverConfiguration(Study=StudyType.transient, Type=ProblemType.nonlinear, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
        free = MovingFreeSurface(model, top, planes=[(0, 0.0), (0, 1.0), (1, 0.0), (1, LY), (2, 0.0)])
        if amplitude:
            model.moveNodes(free.motion.move(free.nodes, amplitude * np.cos(np.pi * free.motion.reference[free.nodes, 0]), components=2))
        return model, free

    return build


def test_march_remeshing_3d_follows_the_run_without_remeshing():

    """A standing wave in a 3D tank (hex27, amplitude 0.02) marched 30 steps with a remesh every 15 (one remesh, hex27 -> tet10, at t = 0.3) against the
    same run without remeshing: the elevation at the corner x = y = 0 (it goes from 0.02 to about -0.01) agrees within 10 % of the amplitude, the
    volume does not jump at the remesh, and the mesh after it is made of tetrahedra with valid quality."""

    from Source.Physics.MovingFreeSurface import march_remeshing
    amplitude, dt, steps = 0.02, 0.02, 30
    build = tank_builder(amplitude)

    def corner(mesh_coords, nodes):
        c = mesh_coords[nodes]
        return float(c[np.argmin(c[:, 0] ** 2 + c[:, 1] ** 2), 2]) - 1.0

    model, free = build(tank())
    plain = free.march(dt, steps)
    eta_plain = corner(plain['coords'][-1], free.nodes)
    model, free = build(tank())
    run = march_remeshing(lambda mesh: tank_builder()(mesh), model, free, dt, steps, quality_min=-1.0, remesh_every=15)
    final = run['model'].mesh
    eta = corner(np.array(final.coords), run['free'].nodes)
    jump = abs(run['segments'][0]['volumes'][-1][1] - run['segments'][1]['volumes'][0][1])
    q = shape_quality(final)['scaled_jacobian'].min()
    print(f"   remallado en t = {run['remesh_times']}: {[s['mesh'].element_type for s in run['segments']]}; elevacion en la esquina {eta:+.5f} "
          f"(sin remallar {eta_plain:+.5f}); salto de volumen {jump:.1e}; calidad min {q:.3f}")
    assert len(run['remesh_times']) >= 1 and final.element_type == 'tet10'
    assert abs(eta - eta_plain) < 0.1 * amplitude and abs(eta_plain) > 0.2 * amplitude
    assert jump < 1e-3 * LY and q > 0.05


if __name__ == "__main__":
    tests = [test_cube_with_inverted_elements_is_remeshed_with_volume_areas_and_quality,
             test_linear_field_is_transferred_exactly_and_quadratic_with_the_order_of_the_element,
             test_cylinder_stretched_with_inverted_elements_conserves_the_volume_to_the_surface_tolerance, test_quadratic_remesh_and_the_triggers,
             test_march_remeshing_3d_follows_the_run_without_remeshing]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}", flush=True)
        except Exception as e:
            import traceback
            traceback.print_exc()
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}", flush=True)
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
