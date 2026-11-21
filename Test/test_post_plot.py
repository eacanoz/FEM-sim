"""Post-processing, phase 1: Result (uniform view of a solution) and plot() / model.post for 1D, 2D (Q4, T3, axisymmetric), vectors,
transient solutions and, with pyvista, 3D.

Run from the project root:  python Test/test_post_plot.py
"""

import os
import sys
import tempfile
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
from Source.Post_processing import Viewer
from Source.Post_processing.Plot import plot
from Source.Post_processing.Result import Result
from Source.enums import ElementType


def plate(element=ElementType.quadrilateral, transient=False, axisymmetric=False):
    mesh = Mesh()
    mesh.generate2DMesh((1.0, 1.0), (6, 6), element)
    model = Model(name='placa', dim=2, mesh=mesh, mat=material('X', k=1.0, rho=1.0, Cp=1.0), psc=ht, axisymmetric=axisymmetric)
    model.physics.Convection = False
    model.physics.F_const = 10.0
    model.physics.addBC_TemperatureEdges(mesh.boundary_edges(), 0.0)
    model.physics.initField('T', 0.0)
    if transient:
        model.solverConfiguration(Study='transient', timeScheme='BDF2', timeStep=0.05, totalTime=0.2)
    model.solve()
    return model


def fake(mesh, **arrays):
    return SimpleNamespace(sol=arrays, mesh=mesh, timeVector=None, axisymmetric=False)


def test_result_steady_and_transient_fields():
    steady = Result(plate())
    assert steady.fields == ['T'] and steady.n_steps == 1 and steady.times is None and steady.dimension == 2
    assert steady.field('T').shape == (49,) and steady.time_of() is None and steady.is_planar

    moving = Result(plate(transient=True))
    assert moving.n_steps == len(moving.times) > 2
    first, last = moving.field('T', 0), moving.field('T')
    assert np.allclose(last, moving.field('T', -1)) and np.allclose(last, moving.field('T', moving.n_steps - 1))
    assert last.max() > first.max()
    low, high = moving.value_range('T')
    assert low <= first.min() and high >= last.max() and np.isclose(high, max(moving.field('T', i).max() for i in range(moving.n_steps)))
    try:
        moving.field('T', 999)
    except IndexError:
        pass
    else:
        raise AssertionError("step out of range")
    try:
        moving.field('nada')
    except KeyError:
        pass
    else:
        raise AssertionError("unknown field")


def test_vectors_give_magnitude_component_or_the_vector():
    mesh = Mesh()
    mesh.generate2DMesh((1.0, 1.0), (3, 3), ElementType.quadrilateral)
    n = mesh.getNoN()
    u = np.column_stack([np.full(n, 3.0), np.full(n, 4.0)])
    result = Result(fake(mesh, u=u, T=np.arange(float(n))))
    assert result.is_vector('u') and not result.is_vector('T')
    assert np.allclose(result.field('u'), 5.0) and np.allclose(result.field('u', component=1), 4.0)
    assert result.field('u', component=None).shape == (n, 2)

    series = np.stack([u, 2 * u], axis=-1)                            # (nodes, 2, 2 times)
    moving = Result(SimpleNamespace(sol={'u': series}, mesh=mesh, timeVector=np.array([0.0, 1.0]), axisymmetric=False))
    assert np.allclose(moving.field('u', 0), 5.0) and np.allclose(moving.field('u'), 10.0) and moving.value_range('u') == (5.0, 10.0)


def test_plot_2d_every_element_type_and_options():
    for element in (ElementType.quadrilateral, ElementType.triangle):
        figure = plot(plate(element), 'T', show_mesh=True)
        assert len(figure.axes) == 2                                  # the axes and the color bar
        plt.close(figure)

    figure = plot(plate(axisymmetric=True), 'T')
    assert figure.axes[0].get_xlabel() == 'r [m]'
    plt.close(figure)

    moving = plate(transient=True)
    figure = plot(moving, 'T', step=0, vmin=0.0, vmax=1.0, levels=8)
    assert 't = 0' in figure.axes[0].get_title()
    plt.close(figure)

    fig, ax = plt.subplots()
    assert plot(moving, ax=ax) is fig                                # default field, drawn on the given axes
    plt.close(fig)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'T.png')
        plt.close(plot(moving, 'T', save=path))
        assert os.path.getsize(path) > 1000

    for bad in (lambda: plot(moving, 'nada'), lambda: plot(moving, 'T', component=0), lambda: plot(moving, 'T', step=[0, 1])):
        try:
            bad()
        except (KeyError, ValueError):
            pass
        else:
            raise AssertionError("invalid call accepted")


def test_plot_uniform_field_and_vector_component():
    mesh = Mesh()
    mesh.generate2DMesh((1.0, 1.0), (3, 3), ElementType.triangle)
    n = mesh.getNoN()
    source = fake(mesh, uniform=np.full(n, 7.0), u=np.column_stack([np.arange(float(n)), np.ones(n)]))
    plt.close(plot(source, 'uniform'))                               # no contour range: must not fail
    plt.close(plot(source, 'u'))
    figure = plot(source, 'u', component=0)
    assert 'comp. 0' in figure.axes[1].get_ylabel()
    plt.close(figure)


def test_plot_1d_curve_and_several_steps():
    mesh = Mesh()
    mesh.Generate_Mesh(1, 1.0, 10, ElementType.line)
    n = mesh.getNoN()
    x = mesh.coords[:, 0]
    series = np.stack([x, 2 * x, 3 * x], axis=-1)
    source = SimpleNamespace(sol={'T': series}, mesh=mesh, timeVector=np.array([0.0, 1.0, 2.0]), axisymmetric=False)

    figure = plot(source, 'T')
    assert len(figure.axes[0].lines) == 1 and np.isclose(figure.axes[0].lines[0].get_ydata().max(), 3.0)
    plt.close(figure)

    figure = plot(source, 'T', step=[0, 1, -1])
    assert len(figure.axes[0].lines) == 3 and figure.axes[0].get_legend() is not None
    plt.close(figure)


def test_post_property_of_the_model():
    model = plate(transient=True)
    assert model.post.fields == ['T']
    rows = model.post.summary(print_table=False)
    assert rows[0]['campo'] == 'T' and rows[0]['min'] <= rows[0]['media'] <= rows[0]['max']
    plt.close(model.post.plot('T'))

    unsolved = Model(name='x', dim=2, mesh=model.mesh, mat=material('X', k=1.0, rho=1.0, Cp=1.0), psc=ht)
    try:
        unsolved.post.fields
    except RuntimeError:
        pass
    else:
        raise AssertionError("an unsolved model has no post-processing")


def test_plot_3d_with_pyvista_or_a_clear_error():
    mesh = Mesh()
    mesh.generate3DMesh((1.0, 1.0, 1.0), (3, 3, 3))
    source = fake(mesh, T=mesh.coords[:, 0].copy())
    assert Result(source).dimension == 3 and not Result(source).is_planar

    if not Viewer.available():
        try:
            plot(source, 'T')
        except ImportError:
            return
        raise AssertionError("3D without pyvista must say how to install it")

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'T.png')
        plot(source, 'T', save=path)
        assert os.path.getsize(path) > 1000


if __name__ == "__main__":
    tests = [test_result_steady_and_transient_fields, test_vectors_give_magnitude_component_or_the_vector,
             test_plot_2d_every_element_type_and_options, test_plot_uniform_field_and_vector_component,
             test_plot_1d_curve_and_several_steps, test_post_property_of_the_model, test_plot_3d_with_pyvista_or_a_clear_error]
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
