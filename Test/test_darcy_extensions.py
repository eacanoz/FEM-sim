"""Block 2 of docs/PLAN_LIMITACIONES.md: Darcy flow with quadratic pressure (T6, Q9) and permeability kappa(p).

Run from the project root:  python Test/test_darcy_extensions.py
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")

import numpy as np

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(__file__))

from Source.Pre_processing.Mesh import Mesh
from Source.core import Model
from Source.Material import material
from Source.Physics.Darcy import darcy
from Source.enums import ElementType, ProblemType
from test_fluids_foundation import configure, xy_of


def rectangle(n, element, order=1, size=(1.0, 1.0), ny=None):
    mesh = Mesh()
    mesh.generate2DMesh(size, (n, n if ny is None else ny), element, order=order)
    return mesh


def test_quadratic_pressure_gains_one_order():

    """-K lap(p) = Q with p = sin(pi x) sinh(y): the pressure error drops as h^2 (T3, Q4) and h^3 (T6, Q9); the Gauss-point
    velocity as h and h^2."""

    K = 2.0
    p_exact = lambda x, y: np.sin(np.pi * x) * np.sinh(y)
    grad_exact = lambda x, y: np.stack([np.pi * np.cos(np.pi * x) * np.sinh(y), np.sin(np.pi * x) * np.cosh(y)], axis=-1)
    source = lambda x, y: -K * (1.0 - np.pi ** 2) * np.sin(np.pi * x) * np.sinh(y)

    for element in (ElementType.triangle, ElementType.quadrilateral):
        for order in (1, 2):
            err_p, err_u = [], []

            for n in (4, 8, 16):
                mesh = rectangle(n, element, order)
                model = Model(name='dq', dim=2, mesh=mesh, mat=material('s', kappa=K, miu=1.0), psc=darcy)
                model.physics.setSource(source)
                model.physics.addBC_PressureEdges(mesh.boundary_edges(), p_exact)
                configure(model)
                model.solve()

                xy = xy_of(mesh)
                err_p.append(np.max(np.abs(model.sol['p'] - p_exact(xy[:, 0], xy[:, 1]))))

                disc = model.geometry
                u_gp = model.physics.velocity()
                u_ex = -K * grad_exact(disc.x_gp[..., 0], disc.x_gp[..., 1])
                err_u.append(np.sqrt(np.sum(disc.detJw[..., None] * (u_gp - u_ex) ** 2)))

            rates_p = np.log2(np.array(err_p[:-1]) / np.array(err_p[1:]))
            rates_u = np.log2(np.array(err_u[:-1]) / np.array(err_u[1:]))
            print(f"   {element.name} orden {order}: errores p {err_p[0]:.2e} {err_p[1]:.2e} {err_p[2]:.2e}, ordenes {rates_p.round(2)}; "
                  f"velocidad L2 ordenes {rates_u.round(2)}")

            assert rates_p[-1] > 1.8 + 1.0 * (order - 1), (element, order, rates_p)
            assert rates_u[-1] > 0.9 + 1.0 * (order - 1), (element, order, rates_u)


def kirchhoff(k0, a, mu, U, L, p_L):

    """kappa = k0 exp(a p): Theta(p) = k0 (exp(a p) - 1) / a is linear in x for a uniform injection U through x = 0 and p = p_L at
    x = L, Theta(x) = Theta(L) + mu U (L - x); exact pressure p = ln(1 + a Theta / k0) / a."""

    def pressure(x):
        theta = k0 / a * np.expm1(a * p_L) + mu * U * (L - x)
        return np.log1p(a * theta / k0) / a

    return pressure


def test_permeability_law_against_the_exact_1d_solution():

    k0, a, mu, U, L, p_L = 0.5, 0.8, 2.0, 0.3, 3.0, 0.2
    exact = kirchhoff(k0, a, mu, U, L, p_L)

    for element in (ElementType.triangle, ElementType.quadrilateral):
        errors = []

        for n in (6, 12, 24):
            mesh = rectangle(n, element, size=(L, 1.0), ny=n // 3)
            model = Model(name='kp', dim=2, mesh=mesh, mat=material('s', kappa=1.0, miu=mu), psc=darcy)
            model.physics.setPermeabilityLaw(lambda p: k0 * jnp.exp(a * p))
            model.physics.addBC_NormalVelocityEdges(mesh.boundary_edges(lambda x, y: x < 1e-9), -U)
            model.physics.addBC_PressureEdges(mesh.boundary_edges(lambda x, y: x > L - 1e-9), p_L)
            configure(model, kind=ProblemType.nonlinear)
            model.solve()

            errors.append(np.max(np.abs(model.sol['p'] - exact(xy_of(mesh)[:, 0]))))

        rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
        print(f"   {element.name}: errores {errors[0]:.2e} {errors[1]:.2e} {errors[2]:.2e}, ordenes {rates.round(2)}")
        assert rates[-1] > 1.5 and errors[-1] < 3e-4, (element, errors)   # the max norm at the injection corners approaches 2 from below


def test_permeability_law_in_a_hydrostatic_column_and_with_a_constant_law():

    # Closed column with p fixed on top: p = p0 + rho g (H - y) and no flow whatever kappa(p) is (the body force enters the flux)
    rho, H, g = 1000.0, 2.0, 9.81
    mesh = rectangle(4, ElementType.triangle, size=(1.0, H))
    model = Model(name='hydro', dim=2, mesh=mesh, mat=material('water', kappa=1e-3, miu=1e-3, rho=rho), psc=darcy)
    model.physics.setPermeabilityLaw(lambda p: 1e-3 * (1.0 + 1e-5 * p))
    model.physics.setGravity((0.0, -g))
    model.physics.addBC_PressureEdges(mesh.boundary_edges(lambda x, y: y > H - 1e-9), 1e5)
    configure(model, kind=ProblemType.nonlinear)
    model.solve()

    xy = xy_of(mesh)
    assert np.max(np.abs(model.sol['p'] - (1e5 + rho * g * (H - xy[:, 1])))) < 1e-6
    assert np.max(np.abs(model.physics.velocity())) < 1e-6

    # A constant law is the plain Darcy problem (source, gravity and a boundary pressure that varies)
    solutions = []

    for law in (None, lambda p: 2.0 + 0.0 * p):
        mesh = rectangle(6, ElementType.quadrilateral, order=2)
        model = Model(name='same', dim=2, mesh=mesh, mat=material('s', kappa=2.0, miu=0.8, rho=1.2), psc=darcy)
        model.physics.setPermeabilityLaw(law)
        model.physics.setGravity((0.3, -9.81))
        model.physics.setSource(lambda x, y: 1.0 + x * y)
        model.physics.addBC_PressureEdges(mesh.boundary_edges(lambda x, y: x < 1e-9), 3.0)
        model.physics.addBC_NormalVelocityEdges(mesh.boundary_edges(lambda x, y: x > 1 - 1e-9), 0.4)
        configure(model, kind=ProblemType.linear if law is None else ProblemType.nonlinear)
        model.solve()
        solutions.append((model.sol['p'].copy(), model.physics.velocity()))

    assert np.max(np.abs(solutions[0][0] - solutions[1][0])) < 1e-9
    assert np.max(np.abs(solutions[0][1] - solutions[1][1])) < 1e-9


def test_outflow_is_conservative_where_the_nodal_velocity_is_not():

    """Injection U through x = 0 of a bar with a variable permeability, p = 0 at x = L: the whole flow U H leaves through x = L.
    outflow() gives it to round-off on any element; the trapezoid of the projected nodal velocity along x = L does not."""

    U, Lx, H = 0.3, 2.0, 1.0
    cases = ((ElementType.triangle, 1), (ElementType.triangle, 2), (ElementType.quadrilateral, 1), (ElementType.quadrilateral, 2))
    worst_nodal = 0.0

    for element, order in cases:
        mesh = rectangle(8, element, order, size=(Lx, H), ny=4)
        model = Model(name='cons', dim=2, mesh=mesh, mat=material('s', kappa=1.0, miu=1.0), psc=darcy)
        model.physics.setPermeability(lambda x, y: 1.0 + 4.0 * y * x ** 2 * np.sin(3.0 * y))
        model.physics.addBC_NormalVelocityEdges(mesh.boundary_edges(lambda x, y: x < 1e-9), -U)
        outlet = mesh.boundary_edges(lambda x, y: x > Lx - 1e-9)
        model.physics.addBC_PressureEdges(outlet, 0.0)
        configure(model)
        model.solve()

        flow = model.physics.outflow(outlet)
        xy = xy_of(mesh)
        nodes = np.flatnonzero(xy[:, 0] > Lx - 1e-9)
        nodes = nodes[np.argsort(xy[nodes, 1])]
        nodal = np.trapezoid(model.sol['u'][nodes, 0], xy[nodes, 1])
        worst_nodal = max(worst_nodal, abs(nodal - U * H) / (U * H))
        print(f"   {element.name} orden {order}: outflow {flow:.15f}, trapecio de la velocidad nodal {nodal:.6f}")

        assert abs(flow - U * H) < 1e-12, (element, order, flow)

    assert worst_nodal > 1e-3        # the nodal velocity does lose mass: that is why outflow exists

    # With a source: the flows through the pressure boundaries add up to the injected volume
    mesh = rectangle(6, ElementType.triangle, order=2)
    model = Model(name='src', dim=2, mesh=mesh, mat=material('s', kappa=1.5, miu=1.0), psc=darcy)
    model.physics.setSource(lambda x, y: 1.0 + x)
    model.physics.addBC_PressureEdges(mesh.boundary_edges(), 0.0)
    configure(model)
    model.solve()
    assert abs(model.physics.outflow(mesh.boundary_edges()) - 1.5) < 1e-12        # integral of 1 + x over the unit square


def test_permeability_law_refusals():

    mesh = rectangle(2, ElementType.triangle)
    model = Model(name='r', dim=2, mesh=mesh, mat=material('s', kappa=1.0, miu=1.0), psc=darcy)

    try:
        model.physics.setPermeabilityLaw(3.0)
        raise AssertionError("una ley que no es funcion debia rechazarse")
    except TypeError:
        pass

    model.physics.setPermeability(np.array([[2.0, 0.5], [0.5, 1.0]]))
    model.physics.setPermeabilityLaw(lambda p: 1.0 + p)
    model.physics.addBC_PressureEdges(mesh.boundary_edges(lambda x, y: x < 1e-9), 1.0)
    configure(model, kind=ProblemType.nonlinear)

    try:
        model.solve()
        raise AssertionError("kappa(p) con un tensor debia rechazarse")
    except NotImplementedError:
        pass


if __name__ == "__main__":
    tests = [test_quadratic_pressure_gains_one_order, test_permeability_law_against_the_exact_1d_solution,
             test_permeability_law_in_a_hydrostatic_column_and_with_a_constant_law,
             test_outflow_is_conservative_where_the_nodal_velocity_is_not, test_permeability_law_refusals]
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
