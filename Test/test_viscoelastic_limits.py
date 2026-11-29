"""Block 6 of docs/PLAN_LIMITACIONES.md: an inflow that is not developed, the report of the effect of the artificial diffusion and the range of the
Giesekus parameter.

Run from the project root:  python Test/test_viscoelastic_limits.py
"""

import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(__file__))

from Source.core import Model
from Source.Material import material
from Source.Physics.FluidFlow import ff
from Source.Physics.Viscoelastic import ve
from Source.enums import ElementType, StudyType, ProblemType
from test_viscoelastic import mesh2, xy_of, steady, channel


def developing(lam, nx, ny, mu_p=0.2, mu_s=1.0, Lx=2.0):

    """A melt that enters at rest into a channel whose velocity is Poiseuille everywhere (imposed, so only b is unknown): the stress develops
    along the channel. The Oldroyd-B stress of each streamline is that of a start-up of simple shear for the time x / U(y)."""

    mesh = mesh2((Lx, 1.0), (nx, ny), ElementType.quadrilateral)
    model = Model(name='developing', dim=2, mesh=mesh, mat=material('X', miu=mu_s, rho=1.0), psc=[ff, ve])
    flow, polymer = model.physics.fluid, model.physics.viscoelastic
    polymer.setModes([(mu_p, lam, 0.0)])
    xy = xy_of(mesh)
    U = lambda y: 4 * y * (1 - y)

    for k, node in enumerate(mesh.NL):
        node.BC['u'] = flow.setDirichletBC([U(xy[k, 1]), 0.0])
    for k in {n for element in mesh.EL for n in element.getNodesId()[:4]}:
        mesh.NL[k].BC['p'] = flow.setDirichletBC(0.0)
    flow.var['u'].updateField(np.c_[U(xy[:, 1]), np.zeros(len(xy))])

    polymer.addBC_InflowEdges(mesh.boundary_edges(lambda x, y: x < 1e-9), values=lambda x, y: polymer.developed([[0.0, 0.0], [0.0, 0.0]]))
    polymer.addBC_OutletEdges(mesh.boundary_edges(lambda x, y: x > Lx - 1e-9))
    model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.nonlinear)
    model.solve()
    assert model.nonlinear_converged

    return model, xy


def test_an_inflow_at_rest_develops_as_the_start_up_of_shear():

    """tau_xy = mu_p gamma_dot (1 - exp(-t / lam)), N1 = 2 mu_p lam gamma_dot^2 (1 - (1 + t / lam) exp(-t / lam)) with t = x / U(y) along the line
    y = 1/4 (gamma_dot = 2, U = 3/4): the error falls at second order with the mesh."""

    lam, mu_p, y0 = 0.5, 0.2, 0.25
    rate, speed = 4 * (1 - 2 * y0), 4 * y0 * (1 - y0)
    errors = []

    for nx, ny in ((20, 4), (40, 8), (80, 16)):
        model, xy = developing(lam, nx, ny, mu_p)
        stress = model.physics.viscoelastic.stress(0)
        column = np.flatnonzero(np.abs(xy[:, 1] - y0) < 1e-9)
        column = column[np.argsort(xy[column, 0])]
        t = xy[column, 0] / speed
        exact_xy = mu_p * rate * (1 - np.exp(-t / lam))
        exact_n1 = 2 * mu_p * lam * rate ** 2 * (1 - (1 + t / lam) * np.exp(-t / lam))
        errors.append((np.max(np.abs(stress[column, 1] - exact_xy)) / np.max(exact_xy),
                       np.max(np.abs(stress[column, 0] - stress[column, 2] - exact_n1)) / np.max(exact_n1)))

    errors = np.array(errors)
    rates = np.log2(errors[:-1] / errors[1:])
    print(f"   errores de tau_xy y N1 con 20x4, 40x8, 80x16: {errors[:, 0].round(4)}, {errors[:, 1].round(4)}; ordenes {rates.round(2).tolist()}")
    assert np.all(rates > 1.7) and errors[-1, 0] < 6e-3 and errors[-1, 1] < 1.5e-2


def test_explicit_inflow_values_are_the_developed_state_when_they_are():

    """addBC_InflowEdges(values=...) with the developed state gives the same solution as the gradient, and its shape is checked."""

    solutions = []
    for explicit in (False, True):
        model, mesh, gamma = channel(ElementType.quadrilateral, 6, 0.4)
        polymer = model.physics.viscoelastic
        if explicit:
            left = mesh.boundary_edges(lambda x, y: x < 1e-9)
            polymer.addBC_InflowEdges(left, values=lambda x, y: polymer.developed([[0.0, gamma(y)], [0.0, 0.0]]))
        steady(model)
        solutions.append(np.array(model.sol['b0']))

    assert np.max(np.abs(solutions[0] - solutions[1])) < 1e-12

    model, mesh, gamma = channel(ElementType.quadrilateral, 6, 0.4)
    polymer = model.physics.viscoelastic
    left = mesh.boundary_edges(lambda x, y: x < 1e-9)
    for options, error in (({'values': lambda x, y: np.zeros(2)}, ValueError), ({'gradient': lambda x, y: np.zeros((2, 2)),
                                                                                'values': lambda x, y: np.zeros(3)}, ValueError), ({}, ValueError)):
        try:
            polymer.addBC_InflowEdges(left, **options)
            raise AssertionError(options)
        except error:
            pass


def test_diffusion_effect_report():

    """diffusionEffect solves again with c = 0 and gives what changed: the same as two separate models, and the model keeps its solution with the
    diffusion."""

    def pressure_drop(model):
        return float(model.sol['p'][np.unique(np.ravel(model.physics.fluid.facet_bcs[0]['facets']))].mean())

    def build(c):
        model, mesh, gamma = channel(ElementType.quadrilateral, 8, 0.6)
        if c:
            model.physics.viscoelastic.setDiffusion(c)
        steady(model)
        return model

    with_c, without = build(1.0), build(0.0)
    expected = abs(pressure_drop(with_c) - pressure_drop(without)) / abs(pressure_drop(without))

    before = {name: np.array(var.values) for name, var in with_c.physics.var.items()}
    report = with_c.physics.viscoelastic.diffusionEffect(pressure_drop)
    print(f"   efecto de la difusion c = 1 en la caida de presion: {report['relative']:.3e} (dos modelos: {expected:.3e})")

    assert report['converged'] and abs(report['without'] - pressure_drop(without)) < 1e-9
    assert abs(report['with'] - pressure_drop(with_c)) < 1e-12
    assert abs(report['relative'] - expected) < 1e-9
    assert with_c.physics.viscoelastic.diffusion == 1.0
    assert all(np.max(np.abs(np.array(var.values) - before[name])) == 0.0 for name, var in with_c.physics.var.items())

    try:
        build(0.0).physics.viscoelastic.diffusionEffect(pressure_drop)
        raise AssertionError("sin difusion debia rechazarse")
    except ValueError:
        pass


def test_mode_parameters_are_checked():

    model, _, _ = channel(ElementType.quadrilateral, 4, 0.4)
    polymer = model.physics.viscoelastic

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        polymer.setModes([(1.0, 0.5, 0.3)])
        polymer.setModes([(1.0, 0.5, 0.5)])
        polymer.setModes([(1.0, 0.5, 0.0)])
    assert not caught, [str(c.message) for c in caught]

    for alpha in (0.6, -0.1):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            polymer.setModes([(1.0, 0.5, alpha)])
        assert len(caught) == 1 and 'Giesekus' in str(caught[0].message) and '1/2' in str(caught[0].message), alpha

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        polymer.setModes([(1.0, 0.5, -0.1)], constitutive='ptt-linear')
    assert len(caught) == 1 and 'PTT' in str(caught[0].message)

    for mode in ((1.0, 0.0, 0.0), (-1.0, 0.5, 0.0)):
        try:
            polymer.setModes([mode])
            raise AssertionError(mode)
        except ValueError:
            pass


if __name__ == "__main__":
    tests = [test_an_inflow_at_rest_develops_as_the_start_up_of_shear, test_explicit_inflow_values_are_the_developed_state_when_they_are,
             test_diffusion_effect_report, test_mode_parameters_are_checked]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}", flush=True)
        except Exception as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}", flush=True)
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
