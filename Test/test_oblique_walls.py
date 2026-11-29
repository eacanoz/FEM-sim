"""Walls that are not aligned with the axes (block 3 of docs/PLAN_LIMITACIONES.md): symmetry, slip with a law and fully developed outlets
in any direction. The reference is the same flow with the channel along an axis: Poiseuille with Navier slip, exact, and the rotation of
the aligned solution by the angle of the channel.

Run from the project root:  python Test/test_oblique_walls.py
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(__file__))

from Source.Pre_processing.Mesh import Mesh
from Source.core import Model
from Source.Material import material
from Source.Physics.FluidFlow import ff
from Source.Physics.Rheology import NavierSlip, PowerSlip
from Source.enums import ElementType, StudyType, ProblemType, SolverType, DirectSolvers

G, MU = 2.0, 0.5


def solve(model):
    model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.nonlinear, Method=SolverType.direct,
                              Solver=DirectSolvers.PARDISO)
    model.solve()
    assert model.nonlinear_converged


def channel(law, theta, element=ElementType.quadrilateral, order=2, ny=6):

    """Half channel (symmetry on y0 = 0, slipping wall on y0 = 1, pressure G at x0 = 0 and 0 at x0 = 1) turned by the angle theta."""

    mesh = Mesh()
    mesh.generate2DMesh((1.0, 1.0), (3, ny), element, order=order)
    c, s = np.cos(theta), np.sin(theta)

    for node in mesh.NL:
        x0, y0 = node.coor[:2]
        node.coor = (c * x0 - s * y0, s * x0 + c * y0)

    back = lambda x, y: (c * x + s * y, -s * x + c * y)
    model = Model(name='tilt', dim=2, mesh=mesh, mat=material('X', miu=MU), psc=ff)
    flow = model.physics
    flow.addBC_SymmetryEdges(mesh.boundary_edges(lambda x, y: back(x, y)[1] < 1e-9))
    flow.addBC_SlipLawEdges(mesh.boundary_edges(lambda x, y: back(x, y)[1] > 1 - 1e-9), law)
    flow.addBC_OutletEdges(mesh.boundary_edges(lambda x, y: back(x, y)[0] < 1e-9), G)
    flow.addBC_OutletEdges(mesh.boundary_edges(lambda x, y: back(x, y)[0] > 1 - 1e-9), 0.0)

    return model, mesh, back


def exact_velocity(back, xy, theta, slip):
    y0 = back(xy[:, 0], xy[:, 1])[1]
    speed = G * (1 - y0 ** 2) / (2 * MU) + slip
    return np.stack([speed * np.cos(theta), speed * np.sin(theta)], axis=1)


def xy_of(mesh):
    return np.array([n.coor[:2] for n in mesh.NL], dtype=float)


def test_tilted_channel_with_navier_slip_is_exact():

    """Poiseuille with slip, u = G (1 - y^2) / (2 mu) + G / beta along the channel, at 30 and 51.6 degrees: exact with Taylor-Hood (the
    same 1e-10 as the aligned channel), whatever the angle."""

    beta = 4.0

    for theta in (np.pi / 6, 0.9):
        for element in (ElementType.quadrilateral, ElementType.triangle):
            model, mesh, back = channel(NavierSlip(beta), theta, element)
            solve(model)
            error = np.max(np.abs(model.sol['u'] - exact_velocity(back, xy_of(mesh), theta, G / beta)))
            print(f"   {element.name} a {np.degrees(theta):.1f} grados: error {error:.2e}")
            assert error < 1e-10, (element, theta, error)


def test_a_turned_mesh_gives_the_aligned_solution_turned():

    """With equal-order elements the solution is only approximate, but turning the whole mesh must turn the solution: the same linear
    system up to the rotation. The difference is round-off, for the quadrilateral and the triangle."""

    beta = 4.0

    for element in (ElementType.quadrilateral, ElementType.triangle):
        aligned, _, _ = channel(NavierSlip(beta), 0.0, element, order=1, ny=12)
        solve(aligned)
        theta = 0.7
        turned, _, _ = channel(NavierSlip(beta), theta, element, order=1, ny=12)
        solve(turned)
        c, s = np.cos(theta), np.sin(theta)
        rotated = aligned.sol['u'] @ np.array([[c, s], [-s, c]])
        difference = np.max(np.abs(turned.sol['u'] - rotated))
        print(f"   {element.name}: |turned - rotated aligned| = {difference:.2e}")
        assert difference < 1e-9, (element, difference)


def test_power_slip_on_a_tilted_wall():

    """tau = k u_s^m: the slip velocity is (tau_w / k)^(1 / m), also on a wall at 30 degrees (nonlinear: Newton with the tangent of the
    vector law)."""

    for k, m in ((4.0, 0.5), (1.5, 2.0)):
        theta = np.pi / 6
        model, mesh, back = channel(PowerSlip(k, m), theta)
        model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.nonlinear, Method=SolverType.direct,
                                  Solver=DirectSolvers.PARDISO, globalization='pseudo-transient')
        model.solve()
        assert model.nonlinear_converged
        error = np.max(np.abs(model.sol['u'] - exact_velocity(back, xy_of(mesh), theta, (G / k) ** (1.0 / m))))
        print(f"   k = {k}, m = {m}: error {error:.2e}")
        assert error < 1e-7, (k, m, error)


def test_tilted_channel_in_3d():

    """The same channel in 3D, turned about z (hex8 and hex27), with symmetry planes in z (aligned: the edges where they meet the oblique
    walls keep one free component), and the exact velocity at the ends; a body force G drives it."""

    beta, theta, H = 4.0, 0.6, 0.5
    c, s = np.cos(theta), np.sin(theta)
    back = lambda x, y: (c * x + s * y, -s * x + c * y)
    exact = lambda x, y, z: tuple(v * (G * (1 - back(x, y)[1] ** 2) / (2 * MU) + G / beta) for v in (c, s, 0.0))

    for order, ny in ((1, 8), (2, 4)):
        mesh = Mesh()
        mesh.generate3DMesh((1.0, 1.0, H), (3, ny, 2), ElementType.hexahedron, order)

        for node in mesh.NL:
            x0, y0, z0 = node.coor
            node.coor = (c * x0 - s * y0, s * x0 + c * y0, z0)

        model = Model(name='tilt3d', dim=3, mesh=mesh, mat=material('X', miu=MU), psc=ff)
        flow = model.physics
        flow.addBC_SymmetryEdges(mesh.boundary_faces(lambda x, y, z: back(x, y)[1] < 1e-9))
        flow.addBC_SlipLawEdges(mesh.boundary_faces(lambda x, y, z: back(x, y)[1] > 1 - 1e-9), NavierSlip(beta))
        flow.addBC_SymmetryEdges(mesh.boundary_faces(lambda x, y, z: z < 1e-9 or z > H - 1e-9))
        flow.addBC_VelocityEdges(mesh.boundary_faces(lambda x, y, z: back(x, y)[0] < 1e-9 or back(x, y)[0] > 1 - 1e-9), exact)
        flow.setBodyForce((G * c, G * s, 0.0))
        flow.setPressureReference((0.0, 0.0, 0.0), 0.0)
        solve(model)

        xyz = np.array([n.coor for n in mesh.NL], dtype=float)
        error = np.max(np.abs(model.sol['u'] - np.array([exact(*p) for p in xyz])))
        print(f"   hex{8 if order == 1 else 27}: {len(xyz)} nodos, error {error:.2e}")
        assert error < 1e-10, (order, error)


def test_refusals():

    # a fully developed outlet that is not aligned is 2D only
    mesh = Mesh()
    mesh.generate3DMesh((1.0, 1.0, 1.0), (2, 2, 2), ElementType.hexahedron, 1)
    for node in mesh.NL:
        x0, y0, z0 = node.coor
        node.coor = (np.cos(0.5) * x0 - np.sin(0.5) * y0, np.sin(0.5) * x0 + np.cos(0.5) * y0, z0)
    model = Model(name='r', dim=3, mesh=mesh, mat=material('X', miu=MU), psc=ff)
    try:
        model.physics.addBC_OutletEdges(mesh.boundary_faces(lambda x, y, z: np.cos(0.5) * x + np.sin(0.5) * y < 1e-9), 0.0)
        raise AssertionError("una salida desarrollada oblicua en 3D debia rechazarse")
    except NotImplementedError:
        pass

    # a prescribed non-zero velocity on a node of a tilted wall has no meaning
    model, mesh, back = channel(NavierSlip(1.0), 0.5)
    model.physics.addBC_VelocityEdges(mesh.boundary_edges(lambda x, y: back(x, y)[0] < 1e-9), [1.0, None])
    try:
        solve(model)
        raise AssertionError("una velocidad no nula en un nodo de pared oblicua debia rechazarse")
    except ValueError:
        pass


if __name__ == "__main__":
    tests = [test_tilted_channel_with_navier_slip_is_exact, test_a_turned_mesh_gives_the_aligned_solution_turned,
             test_power_slip_on_a_tilted_wall, test_tilted_channel_in_3d, test_refusals]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
