"""Block 1 of the limitations plan: anisotropic species diffusion, smooth reaction floor, rho Cp(T).

Run from the project root:  python Test/test_transport_extensions.py
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")

import numpy as np
from scipy.integrate import solve_bvp, solve_ivp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.Mesh import Mesh
from Source.core import Model
from Source.Material import material
from Source.Physics.HeatTransfer import ht
from Source.Physics.MassTransfer import mt, build_reaction_law
from Source.Simulation.Discretization import Discretization
from Source.enums import ElementType, ShapeFunctionType, StudyType, ProblemType, SolverType, DirectSolvers

TENSOR = np.array([[2.0, 0.5], [0.5, 1.0]])


# ---------------------------------------------------------------------------------------------
# Anisotropic diffusion of a species
# ---------------------------------------------------------------------------------------------

def species_2d(n, D, exact=None, source=None):

    mesh = Mesh()
    mesh.generate2DMesh((1.0, 1.0), (n, n), ElementType.quadrilateral)
    model = Model(name='aniso', dim=2, mesh=mesh, mat=material('X', k=1.0, rho=1.0, Cp=1.0), psc=mt)
    model.physics.Convection = False
    model.physics.setChemSpecies('A', 'A')
    model.physics.setDiffusivity('A', D)
    if source is not None:
        model.physics.setSource('A', source)
    model.physics.addBC_ConcentrationEdges(mesh.boundary_edges(lambda x, y: True), 'A', 0.0 if exact is None else exact)
    model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.linear, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    model.solve()

    return model, mesh


def l2_error(n):

    exact = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    # -div(D grad c) = pi^2 (D11 + D22) c - 2 D12 pi^2 cos cos
    source = lambda x, y: (np.pi ** 2 * (TENSOR[0, 0] + TENSOR[1, 1]) * exact(x, y)
                           - 2 * TENSOR[0, 1] * np.pi ** 2 * np.cos(np.pi * x) * np.cos(np.pi * y))
    model, mesh = species_2d(n, TENSOR, source=source)

    geo = Discretization(mesh)
    c = np.asarray(model.sol['A'])
    cg = np.einsum('gi,ei->eg', geo.N, c[geo.conn])

    return np.sqrt(np.sum(geo.detJw * (cg - exact(geo.x_gp[..., 0], geo.x_gp[..., 1])) ** 2))


def test_tensor_diffusion_manufactured_order_two():
    sizes = [4, 8, 16, 32]
    errors = [l2_error(n) for n in sizes]
    rates = [np.log(errors[i] / errors[i + 1]) / np.log(2) for i in range(len(sizes) - 1)]
    print("   L2 errors:", ["%.3e" % e for e in errors], "rates:", ["%.2f" % r for r in rates])
    assert all(r > 1.9 for r in rates[1:]), rates


def test_isotropic_tensor_equals_the_number():
    source = lambda x, y: 2.0 * x * (1 - x) + 2.0 * y * (1 - y)
    a, _ = species_2d(6, 1.0, source=source)
    b, _ = species_2d(6, 1.0 * np.eye(2), source=source)
    assert np.allclose(a.sol['A'], b.sol['A'], atol=1e-13)


def test_tensor_is_validated():
    mesh = Mesh()
    mesh.generate2DMesh((1.0, 1.0), (2, 2), ElementType.quadrilateral)
    model = Model(name='x', dim=2, mesh=mesh, mat=material('X', k=1.0, rho=1.0, Cp=1.0), psc=mt)
    model.physics.setChemSpecies('A', 'A')
    for bad in (np.array([[1.0, 2.0], [0.0, 1.0]]), np.array([[1.0, 2.0], [2.0, 1.0]]), np.ones((2, 3))):
        try:
            model.physics.setDiffusivity('A', bad)
        except ValueError:
            continue
        raise AssertionError("expected ValueError for an invalid tensor")


def test_tensor_diffusion_follows_the_principal_direction():
    """A strong diffusivity along (1, 1) spreads a point-like Dirichlet patch along that diagonal: the isolines are not symmetric in x and y,
    and swapping the tensor to the other diagonal mirrors the result."""
    D1 = np.array([[1.0, 0.9], [0.9, 1.0]])
    D2 = np.array([[1.0, -0.9], [-0.9, 1.0]])
    source = lambda x, y: np.exp(-80 * ((x - 0.5) ** 2 + (y - 0.5) ** 2))
    a, mesh = species_2d(16, D1, source=source)
    b, _ = species_2d(16, D2, source=source)
    n = 17
    A = np.asarray(a.sol['A']).reshape(n, n)
    B = np.asarray(b.sol['A']).reshape(n, n)
    assert np.allclose(A, B[:, ::-1], atol=1e-10)                       # mirror in x
    assert np.allclose(A, A.T, atol=1e-10)                              # D1 is symmetric under x <-> y
    assert abs(A - B).max() > 1e-3 * A.max()                            # and the two tensors really differ


# ---------------------------------------------------------------------------------------------
# Smooth floor of the reaction
# ---------------------------------------------------------------------------------------------

def reaction(order):
    return build_reaction_law(['A', 'C'], [{'stoich': {'A': -1.0, 'C': 1.0}, 'order': {'A': order}, 'k0': 2.0, 'E_R': 0.0, 'T': 300.0, 'dH': None}])


def test_reaction_floor_keeps_the_tangent_and_matches_far_from_zero():
    law, inputs, outputs = reaction(1.0)

    for c in (1e-3, 0.5, 3.0):
        values, derivatives = law(np.array([[c, 0.0]]))
        assert np.isclose(float(values[0, 0]), -2.0 * c, rtol=1e-9), (c, values)
        assert np.isclose(float(derivatives[0, 0, 0]), -2.0, rtol=1e-6), (c, derivatives)

    # A depleted reactant (even slightly negative) keeps a nonzero derivative; the hard clamp had zero
    for c in (0.0, -1e-12):
        values, derivatives = law(np.array([[c, 0.0]]))
        assert abs(float(derivatives[0, 0, 0])) > 0.1, (c, derivatives)
        assert float(values[0, 0]) <= 0.0 and float(values[0, 1]) >= 0.0
    assert float(law(np.array([[-1e-9, 0.0]]))[1][0, 0, 0]) != 0.0


def test_reaction_floor_tangent_matches_finite_differences_at_zero():
    law, _, _ = reaction(1.5)
    for c in (0.0, 1e-12, 1e-6):
        u = np.array([[c, 0.0]])
        h = max(1e-9, 1e-3 * abs(c)) if c > 1e-8 else 1e-13
        fd = (float(law(np.array([[c + h, 0.0]]))[0][0, 0]) - float(law(np.array([[c - h, 0.0]]))[0][0, 0])) / (2 * h)
        assert np.isclose(float(law(u)[1][0, 0, 0]), fd, rtol=1e-3), (c, float(law(u)[1][0, 0, 0]), fd)


# ---------------------------------------------------------------------------------------------
# rho Cp(T)
# ---------------------------------------------------------------------------------------------

def model_1d(n, k=1.0, rho_cp=1.0, L=1.0):
    mesh = Mesh()
    mesh.Generate_Mesh(1, L, n, ElementType.line)
    mesh.setElementShapeFunction(ShapeFunctionType.linear)
    model = Model(name='cap', dim=1, mesh=mesh, mat=material('X', k=k, rho=rho_cp, Cp=1.0), psc=ht)
    model.physics.Convection = False
    return model, mesh


def solve_transient(n, law, dt, total, scheme='theta', T_left=100.0):
    model, _ = model_1d(n)
    if law is not None:
        model.physics.setHeatCapacityLaw(law)
    model.physics.initField('T', 0.0)
    model.physics.addBC_Temperature(0, T_left)
    model.physics.addBC_Temperature(n, 0.0)
    model.solverConfiguration(Study=StudyType.transient, Type=ProblemType.nonlinear, Method=SolverType.direct, Solver=DirectSolvers.PARDISO,
                              timeDisc=1.0, timeStep=dt, totalTime=total, timeScheme=scheme)
    model.solve()
    T = np.asarray(model.sol['T'])
    return T[:, -1] if T.ndim == 2 else T


def test_constant_capacity_law_equals_the_constant_capacity():
    a = solve_transient(20, None, 0.01, 0.1)
    b = solve_transient(20, lambda T: 1.0 + 0.0 * T, 0.01, 0.1)
    assert np.allclose(a, b, atol=1e-9), np.max(np.abs(a - b))


def test_temperature_dependent_capacity_transient_against_a_line_method():

    """rho Cp(T) T_t = T_xx with rho Cp = 1 + 0.02 T, against the method of lines of a fine finite-difference grid."""

    law = lambda T: 1.0 + 0.02 * T
    total, n_ref = 0.05, 400
    h = 1.0 / n_ref

    def rhs(t, T):
        full = np.concatenate([[100.0], T, [0.0]])
        return (full[2:] - 2 * full[1:-1] + full[:-2]) / h ** 2 / law(T)

    ref = solve_ivp(rhs, (0, total), np.zeros(n_ref - 1), method='BDF', rtol=1e-9, atol=1e-9).y[:, -1]
    x_ref = np.linspace(0, 1, n_ref + 1)[1:-1]

    errors = []
    for dt in (0.004, 0.002):
        T = solve_transient(40, law, dt, total, scheme='BDF2')
        errors.append(np.max(np.abs(np.interp(x_ref, np.linspace(0, 1, 41), T) - ref)))

    print("   max error vs line method:", ["%.3e" % e for e in errors])
    assert errors[1] < 0.25 and errors[1] < errors[0] * 0.8, errors
    # the capacity matters: a constant capacity equal to the initial value gives a clearly different answer
    other = solve_transient(40, lambda T: 1.0 + 0.0 * T, 0.002, total, scheme='BDF2')
    assert np.max(np.abs(np.interp(x_ref, np.linspace(0, 1, 41), other) - ref)) > 2.0


def test_temperature_dependent_capacity_steady_convection_against_bvp():

    """rho Cp(T) v T_x = k T_xx, T(0) = 0, T(1) = 100, against scipy's solve_bvp."""

    law = lambda T: 1.0 + 0.02 * T
    v, k, n = 3.0, 1.0, 200

    sol = solve_bvp(lambda x, y: np.vstack([y[1], law(y[0]) * v * y[1] / k]), lambda a, b: np.array([a[0], b[0] - 100.0]),
                    np.linspace(0, 1, 50), np.vstack([100 * np.linspace(0, 1, 50), 100 * np.ones(50)]), tol=1e-10)

    model, mesh = model_1d(n, k=k)
    model.physics.setHeatCapacityLaw(law)
    model.physics.setVelocity(v)
    model.physics.initField('T', 0.0)
    model.physics.addBC_Temperature(0, 0.0)
    model.physics.addBC_Temperature(n, 100.0)
    model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.nonlinear, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    model.solve()

    x = np.linspace(0, 1, n + 1)
    error = np.max(np.abs(np.asarray(model.sol['T']) - sol.sol(x)[0]))
    print("   steady convection error:", "%.3e" % error)
    assert error < 0.2, error


def test_heat_capacity_tangent_matches_finite_differences():
    model, _ = model_1d(6)
    model.physics.setHeatCapacityLaw(lambda T: 1.0 + 0.02 * T + 1e-4 * T ** 2)
    model.physics.setVelocity(2.0)
    model.physics.initField('T', 0.0)
    model.physics.addBC_Temperature(0, 100.0)
    model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.nonlinear, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    system = model._system()

    x = 10.0 + 40.0 * np.random.default_rng(3).random(model.layout.ndof)
    J, R = system.residual_and_tangent(x)
    eps = 1e-6
    J_fd = np.zeros(J.shape)
    for j in range(len(x)):
        xp = x.copy()
        xp[j] += eps
        J_fd[:, j] = (system.residual_and_tangent(xp)[1] - R) / eps

    assert np.allclose(J.toarray(), J_fd, rtol=1e-4, atol=1e-4), np.max(np.abs(J.toarray() - J_fd))


def test_heat_capacity_law_limits_are_refused():
    model, _ = model_1d(4)
    model.physics.setHeatCapacityLaw(lambda T: 1.0 + 0.0 * T)
    model.physics.setVelocity('u')
    model.physics.initField('T', 0.0)
    model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.nonlinear, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    try:
        model._system()
    except (NotImplementedError, ValueError):
        pass
    else:
        raise AssertionError("expected a refusal for a flow-field velocity")


if __name__ == "__main__":
    tests = [test_tensor_diffusion_manufactured_order_two, test_isotropic_tensor_equals_the_number, test_tensor_is_validated,
             test_tensor_diffusion_follows_the_principal_direction, test_reaction_floor_keeps_the_tangent_and_matches_far_from_zero,
             test_reaction_floor_tangent_matches_finite_differences_at_zero, test_constant_capacity_law_equals_the_constant_capacity,
             test_temperature_dependent_capacity_transient_against_a_line_method,
             test_temperature_dependent_capacity_steady_convection_against_bvp, test_heat_capacity_tangent_matches_finite_differences,
             test_heat_capacity_law_limits_are_refused]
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
