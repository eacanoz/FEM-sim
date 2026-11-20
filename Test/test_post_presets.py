"""Post-processing, phase 4: field names and color maps, fields derived from the velocity (vorticity, divergence, shear rate), the flow
overview with streamlines, and the injection views (overview, filling front animation).

Run from the project root:  python Test/test_post_presets.py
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
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from Source.Applications import InjectionCase
from Source.Pre_processing.Mesh import Mesh
from Source.Post_processing import Analysis, Fields, Viewer
from Source.Post_processing.Animation import animate_filling
from Source.Post_processing.Plot import plot
from Source.Post_processing.Presets import flow, injection, streamlines
from Source.Post_processing.Result import Result
from Source.enums import ElementType
from test_stokes import poiseuille

MELT = 'POLYFORT_FPP30GFC_K1079'


def box(n=6, element=ElementType.quadrilateral):
    mesh = Mesh()
    mesh.generate2DMesh((1.0, 1.0), (n, n), element)
    return mesh


def fake(mesh, axisymmetric=False, **arrays):
    return SimpleNamespace(sol=arrays, mesh=mesh, timeVector=None, axisymmetric=axisymmetric)


def test_field_registry():
    assert Fields.label('T') == 'T [°C]' and Fields.label('desconocido') == 'desconocido'
    assert Fields.label('u', 0) == 'velocidad [m/s] (comp. 0)'
    assert Fields.colormap('vorticity') == 'coolwarm' and Fields.colormap('nada') == Fields.DEFAULT_CMAP
    assert Fields.is_symmetric('vorticity') and not Fields.is_symmetric('T')


def test_derived_fields_of_known_velocity_fields():
    for element in (ElementType.quadrilateral, ElementType.triangle):
        mesh = box(element=element)
        x, y = mesh.coords[:, 0], mesh.coords[:, 1]
        rotation = Result(fake(mesh, u=np.column_stack([-y, x])))                          # rigid rotation: vorticity 2, no strain
        assert rotation.has('vorticity') and rotation.has('divergence') and rotation.has('shear_rate') and not rotation.has('nada')
        assert np.allclose(rotation.field('vorticity'), 2.0) and np.allclose(rotation.field('divergence'), 0.0, atol=1e-12)
        assert np.allclose(rotation.field('shear_rate'), 0.0, atol=1e-12)

        shear = Result(fake(mesh, u=np.column_stack([y, 0 * y])))                          # simple shear u = y
        assert np.allclose(shear.field('vorticity'), -1.0) and np.allclose(shear.field('shear_rate'), 1.0)

    mesh = box()
    r = mesh.coords[:, 0]
    radial = Result(fake(mesh, axisymmetric=True, u=np.column_stack([r, 0 * r])))          # u_r = r: du_r/dr + u_r/r = 2
    away = r > 1e-9
    assert np.allclose(radial.field('divergence')[away], 2.0)

    cube = Mesh()
    cube.generate3DMesh((1.0, 1.0, 1.0), (3, 3, 3))
    c = cube.coords
    spin = Result(fake(cube, u=np.column_stack([-c[:, 1], c[:, 0], 0 * c[:, 0]])))
    assert np.allclose(spin.field('vorticity', component=None), [0.0, 0.0, 2.0]) and np.allclose(spin.field('vorticity'), 2.0)
    assert not Result(fake(box(), T=np.zeros(49))).has('vorticity')                        # no velocity, nothing to derive from
    try:
        Result(fake(box(), T=np.zeros(49))).field('vorticity')
    except KeyError as error:
        assert 'disponibles' in str(error)
    else:
        raise AssertionError("a derived field needs a velocity")


def test_poiseuille_flow_overview():
    model, mesh, error, _ = poiseuille(8)
    result = Result(model)
    exact = -4.0 * (1.0 - 2.0 * mesh.coords[:, 1])                                          # d v/d x - d u/d y for u = 4 y (1 - y)
    interior = (mesh.coords[:, 0] > 0.5) & (mesh.coords[:, 0] < 3.5)
    assert np.abs(result.field('vorticity')[interior] - exact[interior]).max() < 0.25 * 4.0
    assert np.abs(result.field('divergence')[interior]).max() < 0.5
    assert np.allclose(result._derive('shear_rate', None), result.field('shear_rate'))     # the derivation is the one the solver stores
    assert np.isclose(Analysis.flux(model, 'u', lambda x, y: x > 3.99), 2.0 / 3.0, rtol=0.02)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'flow.png')
        figure = flow(model, save=path)
        assert os.path.getsize(path) > 5000 and len(figure.axes) >= 8                       # 4 panels and their color bars
        plt.close(figure)

    figure = streamlines(model)
    assert len(figure.axes[0].patches) > 10                                                 # arrow heads of the lines
    plt.close(figure)
    figure = streamlines(model, background=False, n=30)
    assert len(figure.axes) == 1
    plt.close(figure)
    plt.close(plot(model, 'vorticity'))                                                     # a derived field plots like any other
    plt.close(model.post.flow())

    for bad, error in ((lambda: streamlines(model, 'p'), ValueError), (lambda: flow(model, field='nada'), ValueError)):
        try:
            bad()
        except error:
            pass
        else:
            raise AssertionError("invalid call accepted")


def test_nan_nodes_are_left_blank_and_3d_flow_is_refused():
    mesh = box()
    values = mesh.coords[:, 0].copy()
    values[mesh.coords[:, 0] > 0.6] = np.nan                                                # a filling that has not reached them
    figure = plot(fake(mesh, T=values), 'T')
    assert figure.axes[1].get_ylabel() == 'T [°C]'
    plt.close(figure)
    assert np.isclose(Result(fake(mesh, T=values)).value_range('T')[1], values[np.isfinite(values)].max())

    cube = Mesh()
    cube.generate3DMesh((1.0, 1.0, 1.0), (2, 2, 2))
    c = cube.coords
    try:
        flow(fake(cube, u=np.column_stack([c[:, 0], 0 * c[:, 0], 0 * c[:, 0]])))
    except NotImplementedError:
        pass
    else:
        raise AssertionError("flow() is 2D")


def test_3d_derived_field_plot_with_pyvista():
    if not Viewer.available():
        return
    cube = Mesh()
    cube.generate3DMesh((1.0, 1.0, 1.0), (3, 3, 3))
    c = cube.coords
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'w.png')
        plot(fake(cube, u=np.column_stack([-c[:, 1], c[:, 0], 0 * c[:, 0]])), 'vorticity', save=path)
        assert os.path.getsize(path) > 1000


def test_injection_overview_and_front_animation():
    case = InjectionCase.plate(MELT, element_size=8e-3, fill_time=1.0)
    case.run()
    result = Result(case)
    assert {'fill_time', 'p', 'T', 'frozen_fraction'} <= set(result.fields) and result.has('fill_time')
    assert np.nanmax(result.field('fill_time')) > 0.9 and 50.0 <= np.nanmin(result.field('T')) and np.nanmax(result.field('T')) <= 260.0

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'inj.png')
        figure = injection(case, save=path)
        assert os.path.getsize(path) > 5000 and len(figure.axes) >= 8                       # 4 maps and their bars, 2 curves
        plt.close(figure)
        plt.close(case.post.injection())
        plt.close(case.filling.post.injection())                                            # the filling alone: no clamp curve
        plt.close(case.post.plot('p'))
        assert case.post.summary(print_table=False)

        gif = case.post.animate_filling(os.path.join(tmp, 'front.gif'), n_frames=6, dpi=50)
        with Image.open(gif) as image:
            assert image.n_frames == 6

        for bad, error in ((lambda: animate_filling(fake(box(), T=np.zeros(49)), os.path.join(tmp, 'x.gif')), TypeError),
                           (lambda: injection(fake(box(), T=np.zeros(49))), TypeError),
                           (lambda: case.post.animate_filling(os.path.join(tmp, 'x.gif'), field='nada'), KeyError)):
            try:
                bad()
            except error:
                pass
            else:
                raise AssertionError("invalid call accepted")


if __name__ == "__main__":
    tests = [test_field_registry, test_derived_fields_of_known_velocity_fields, test_poiseuille_flow_overview,
             test_nan_nodes_are_left_blank_and_3d_flow_is_refused, test_3d_derived_field_plot_with_pyvista,
             test_injection_overview_and_front_animation]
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
