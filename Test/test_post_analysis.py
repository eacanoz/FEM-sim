"""Post-processing, phase 2: values at points, profiles, histories, integrals and fluxes (Source/Post_processing/Analysis.py), checked
against exact values of linear and quadratic fields on 1D, 2D (Q4, T3, Q9, axisymmetric) and 3D (hex8, tet4) meshes.

Run from the project root:  python Test/test_post_analysis.py
"""

import os
import sys
import traceback
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.Mesh import Mesh
from Source.core import Model
from Source.Material import material
from Source.Physics.HeatTransfer import ht
from Source.Post_processing import Analysis
from Source.enums import ElementType


def box2d(element=ElementType.quadrilateral, order=1, n=6):
    mesh = Mesh()
    mesh.generate2DMesh((1.0, 1.0), (n, n), element, order=order)
    return mesh


def fake(mesh, axisymmetric=False, **arrays):
    return SimpleNamespace(sol=arrays, mesh=mesh, timeVector=None, axisymmetric=axisymmetric)


def linear(mesh):
    x = mesh.coords
    return 2.0 * x[:, 0] + 3.0 * x[:, 1] + 1.0


def test_sample_and_line_are_exact_for_a_linear_field():
    for element in (ElementType.quadrilateral, ElementType.triangle):
        source = fake(box2d(element), T=linear(box2d(element)))
        points = np.array([[0.2, 0.3], [0.77, 0.91], [0.0, 0.0], [1.0, 1.0], [0.5, 1.0]])
        assert np.allclose(Analysis.sample(source, 'T', points), 2 * points[:, 0] + 3 * points[:, 1] + 1)
        assert np.isclose(Analysis.sample(source, 'T', (0.31, 0.12)), 2 * 0.31 + 3 * 0.12 + 1)
        assert np.isnan(Analysis.sample(source, 'T', [(1.5, 0.5)])[0]) and np.isnan(Analysis.sample(source, 'T', (-0.1, 0.5)))

        s, values = Analysis.line(source, 'T', (0.0, 0.5), (1.0, 0.5), n=11)
        assert np.allclose(s, np.linspace(0, 1, 11)) and np.allclose(values, 2 * s + 2.5)
        s, values = Analysis.line(source, 'T', (0.0, 0.0), (2.0, 0.0), n=5)                 # leaves the mesh halfway
        assert np.isclose(s[-1], 2.0) and np.all(np.isnan(values[3:])) and not np.any(np.isnan(values[:3]))


def test_quadratic_elements_are_sampled_and_integrated():
    mesh = box2d(ElementType.quadrilateral, order=2, n=3)
    x = mesh.coords
    source = fake(mesh, T=linear(mesh), q=x[:, 0] ** 2)
    assert np.isclose(Analysis.sample(source, 'T', (0.43, 0.61)), 2 * 0.43 + 3 * 0.61 + 1)
    assert np.isclose(Analysis.integrate(source, 'q'), 1.0 / 3.0)                           # exact in Q9
    assert np.isclose(Analysis.integrate(fake(box2d(ElementType.triangle, 2, 3), q=box2d(ElementType.triangle, 2, 3).coords[:, 0] ** 2),
                                         'q'), 1.0 / 3.0)


def test_integrals_averages_measure_and_regions():
    for element in (ElementType.quadrilateral, ElementType.triangle):
        mesh = box2d(element)
        source = fake(mesh, T=linear(mesh))
        assert np.isclose(Analysis.measure(source), 1.0)
        assert np.isclose(Analysis.integrate(source, 'T'), 3.5) and np.isclose(Analysis.average(source, 'T'), 3.5)

    mesh = box2d()
    centroids = np.array([mesh.coords[e.getNodesId()].mean(axis=0) for e in mesh.EL])
    mesh.regions = {'izq': list(np.flatnonzero(centroids[:, 0] < 0.5))}
    source = fake(mesh, T=linear(mesh))
    assert np.isclose(Analysis.measure(source, 'izq'), 0.5)
    assert np.isclose(Analysis.integrate(source, 'T', region='izq'), 0.5 * (2 * 0.25 + 3 * 0.5 + 1))
    try:
        Analysis.measure(source, 'nada')
    except KeyError:
        pass
    else:
        raise AssertionError("unknown region")


def test_boundary_integral_and_flux():
    mesh = box2d()
    u = np.column_stack([np.ones(len(mesh.coords)), np.zeros(len(mesh.coords))])
    source = fake(mesh, T=linear(mesh), u=u)
    outlet, inlet = (lambda x, y: x > 0.99), (lambda x, y: x < 0.01)

    assert np.isclose(Analysis.boundary_measure(source), 4.0) and np.isclose(Analysis.boundary_measure(source, outlet), 1.0)
    assert np.isclose(Analysis.boundary_integral(source, 'T', outlet), 4.5)                 # integral of 3 + 3y
    assert np.isclose(Analysis.flux(source, 'u', outlet), 1.0) and np.isclose(Analysis.flux(source, 'u', inlet), -1.0)
    assert np.isclose(Analysis.flux(source, 'u'), 0.0)                                      # closed boundary
    facets = mesh.boundary_facets(outlet)
    assert np.isclose(Analysis.flux(source, 'u', facets), 1.0)                              # a list of facets

    for bad in (lambda: Analysis.flux(source, 'T', outlet), lambda: Analysis.boundary_integral(source, 'T', lambda x, y: x > 5)):
        try:
            bad()
        except ValueError:
            pass
        else:
            raise AssertionError("invalid boundary or field accepted")


def test_axisymmetric_integrals_carry_two_pi():
    mesh = box2d()
    n = len(mesh.coords)
    source = fake(mesh, axisymmetric=True, one=np.ones(n), u=np.column_stack([np.ones(n), np.zeros(n)]))
    assert np.isclose(Analysis.measure(source), np.pi)                                      # cylinder r = 1, h = 1
    assert np.isclose(Analysis.boundary_measure(source, lambda r, z: r > 0.99), 2 * np.pi)  # lateral wall
    assert np.isclose(Analysis.flux(source, 'u', lambda r, z: r > 0.99), 2 * np.pi)         # radial outflow
    assert np.isclose(Analysis.integrate(source, 'one'), np.pi)


def test_1d_and_3d():
    mesh = Mesh()
    mesh.Generate_Mesh(1, 2.0, 8, ElementType.line)
    x = mesh.coords[:, 0]
    source = fake(mesh, T=3 * x + 1)
    assert np.isclose(Analysis.sample(source, 'T', [(0.37,)])[0], 3 * 0.37 + 1) and np.isnan(Analysis.sample(source, 'T', [(2.5,)])[0])
    assert np.isclose(Analysis.integrate(source, 'T'), 8.0) and np.isclose(Analysis.measure(source), 2.0)
    assert np.isclose(Analysis.boundary_integral(source, 'T', lambda x: x > 1.99), 7.0)

    for element in (ElementType.hexahedron, ElementType.tetrahedron):
        mesh = Mesh()
        mesh.generate3DMesh((1.0, 1.0, 1.0), (3, 3, 3), element)
        c = mesh.coords
        source = fake(mesh, T=c[:, 0] + 2 * c[:, 1] + 3 * c[:, 2], u=np.tile([0.0, 0.0, 1.0], (len(c), 1)))
        assert np.isclose(Analysis.sample(source, 'T', (0.31, 0.52, 0.77)), 0.31 + 2 * 0.52 + 3 * 0.77)
        assert np.isnan(Analysis.sample(source, 'T', (0.5, 0.5, 1.5)))
        assert np.isclose(Analysis.integrate(source, 'T'), 3.0) and np.isclose(Analysis.measure(source), 1.0)
        assert np.isclose(Analysis.boundary_measure(source), 6.0)
        assert np.isclose(Analysis.flux(source, 'u', lambda x, y, z: z > 0.99), 1.0)
        assert np.isclose(Analysis.flux(source, 'u'), 0.0)
        s, values = Analysis.line(source, 'T', (0.1, 0.1, 0.1), (0.9, 0.9, 0.9), n=5)
        assert np.allclose(values, 6 * np.linspace(0.1, 0.9, 5))


def test_history_of_a_transient_model_and_its_figures():
    mesh = box2d()
    model = Model(name='placa', dim=2, mesh=mesh, mat=material('X', k=1.0, rho=1.0, Cp=1.0), psc=ht)
    model.physics.Convection = False
    model.physics.F_const = 10.0
    model.physics.addBC_TemperatureEdges(mesh.boundary_edges(), 0.0)
    model.physics.initField('T', 0.0)
    model.solverConfiguration(Study='transient', timeScheme='BDF2', timeStep=0.05, totalTime=0.2)
    model.solve()

    t, values = model.post.history('T', (0.5, 0.5))
    assert len(t) == len(model.timeVector) == len(values) and values[-1] > values[0]
    assert np.allclose(values, [model.post.sample('T', (0.5, 0.5), step=i) for i in range(len(t))])
    node = int(np.argmin(np.linalg.norm(mesh.coords - 0.5, axis=1)))
    assert np.isclose(values[-1], model.sol['T'][node, -1])                                 # (0.5, 0.5) is a node

    assert model.post.result is model.post.result and model.post is model.post             # geometry is built once
    assert model.post.integrate('T') > 0 and model.post.integrate('T', step=0) == 0.0
    plt.close(model.post.plot_history('T', [(0.5, 0.5), (0.25, 0.25)]))
    plt.close(model.post.plot_line('T', (0, 0.5), (1, 0.5), step=[0, -1]))

    try:
        model.post.history('T', (3.0, 3.0))
    except ValueError:
        pass
    else:
        raise AssertionError("a point outside the mesh has no history")

    first = model.post.result
    model.solve()                                                                           # a new solution: a fresh result
    assert model.post.result is not first


if __name__ == "__main__":
    tests = [test_sample_and_line_are_exact_for_a_linear_field, test_quadratic_elements_are_sampled_and_integrated,
             test_integrals_averages_measure_and_regions, test_boundary_integral_and_flux, test_axisymmetric_integrals_carry_two_pi,
             test_1d_and_3d, test_history_of_a_transient_model_and_its_figures]
    failed = 0
    for t in tests:
        try:
            t()
            print("PASS ", t.__name__)
        except Exception as e:
            traceback.print_exc()
            failed += 1
            print("FAIL ", t.__name__, repr(e))
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
