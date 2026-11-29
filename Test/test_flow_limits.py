"""Block 4 of docs/PLAN_LIMITACIONES.md: what was measured about the limits of the flow physics, kept as checks.

The compressible flow in axisymmetric form is tested in Test/test_compressible.py (pipe against lubrication, packing against the pressure
diffusion, tangent, constant density = grad-div).

Run from the project root:  python Test/test_flow_limits.py
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.Mesh import Mesh
from Source.core import Model
from Source.Material import material
from Source.Physics.FluidFlow import ff
from Source.enums import ElementType, StudyType, ProblemType


def cavity(Re, element, order):
    mesh = Mesh()
    mesh.generate2DMesh((1.0, 1.0), (16, 16), element, order=order)
    model = Model(name='cavity', dim=2, mesh=mesh, mat=material('X', miu=1.0 / Re, rho=1.0), psc=ff)
    model.physics.setInertia(True)
    model.physics.addBC_VelocityEdges(mesh.boundary_edges(lambda x, y: y > 1 - 1e-9), (1.0, 0.0))
    model.physics.addBC_NoSlipEdges(mesh.boundary_edges(lambda x, y: y < 1e-9 or x < 1e-9 or x > 1 - 1e-9))
    model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.nonlinear)
    return model


def test_newton_with_frozen_tau_converges_fast_from_rest():

    """The tau of SUPG/PSPG is kept constant in the tangent. Measured on the lid-driven cavity from rest with plain Newton (no
    globalization), 16 x 16, equal order and Taylor-Hood, quadrilaterals and triangles: 4, 6 and 9 to 10 iterations at Re = 10, 100 and 400,
    so the frozen tau is not a limit worth a full tangent."""

    limits = {10.0: 5, 100.0: 8, 400.0: 12}
    counts = {}

    for order in (1, 2):
        for element in (ElementType.quadrilateral, ElementType.triangle):
            for Re, limit in limits.items():
                model = cavity(Re, element, order)
                model.solve()
                counts[(order, element.name, Re)] = model.newton_iterations
                assert model.nonlinear_converged and model.newton_iterations <= limit, (order, element, Re, model.newton_iterations)

    print("   iteraciones de Newton (Re 10, 100, 400): "
          + "; ".join(f"{'Taylor-Hood' if o == 2 else 'igual orden'} {e}: " + ", ".join(str(counts[(o, e, Re)]) for Re in limits)
                      for o in (1, 2) for e in ('quadrilateral', 'triangle')))


def test_error_messages_say_what_to_do():

    mesh = Mesh()
    mesh.generate2DMesh((1.0, 1.0), (2, 2), ElementType.quadrilateral)
    model = Model(name='msg', dim=2, mesh=mesh, mat=material('X', miu=1.0), psc=ff)

    try:
        model.physics.setVelocity((1.0, 0.0))
        raise AssertionError("setVelocity de ff debia rechazarse")
    except AttributeError as e:
        assert 'addBC_Velocity' in str(e) and "heat.setVelocity('u')" in str(e), str(e)

    try:
        model.physics.setInertia(True)
        raise AssertionError("la inercia sin densidad debia rechazarse")
    except ValueError as e:
        assert 'rho = 0' in str(e) and 'material(' in str(e) and 'setDensity' in str(e), str(e)

    model.physics.setDensity(2.0)
    model.physics.setInertia(True)                               # with a density it is accepted


if __name__ == "__main__":
    tests = [test_newton_with_frozen_tau_converges_fast_from_rest, test_error_messages_say_what_to_do]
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
