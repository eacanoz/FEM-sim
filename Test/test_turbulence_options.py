"""Block 5 of docs/PLAN_LIMITACIONES.md: constants of the turbulence models as parameters, the warning of a model that is not coupled to the
flow, the wall distance on curved quadratic edges and the turbulent transport of heat and species (Pr_t, Sc_t) with its validation: a heated
turbulent channel against Kader's law of the wall for the temperature.

Run from the project root:  python Test/test_turbulence_options.py
"""

import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(__file__))

from Source.Pre_processing.Mesh import Mesh
from Source.core import Model
from Source.Material import material
from Source.Physics.FluidFlow import ff
from Source.Physics.HeatTransfer import ht
from Source.Physics.MassTransfer import mt
from Source.Physics.Turbulence import sa, sst, wall_distance, SAViscosity, SSTViscosity, sa_law, SA_DEFAULTS, SST_DEFAULTS
from Source.enums import ElementType
from Source.enums import StudyType, ProblemType, SolverType, DirectSolvers
from test_turbulence import reichardt
from test_sst import guess as sst_guess


def configure(model, model_class=sa):

    """Steady nonlinear solve; k-omega SST needs the pseudo-transient march (Newton alone diverges)."""

    model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.nonlinear, Method=SolverType.direct,
                              Solver=DirectSolvers.PARDISO, globalization='pseudo-transient' if model_class is sst else 'newton')


def clustered(ny, beta, element=ElementType.quadrilateral):

    """Half channel 0 < y < 1 (wall at y = 0, symmetry at y = 1), x-independent, with tanh clustering at the wall."""

    mesh = Mesh()
    mesh.generate2DMesh((0.1, 1.0), (2, ny), element)
    for node in mesh.NL:
        x, e = node.coor
        node.coor = (x, 1.0 + np.tanh(beta * (e - 1.0)) / np.tanh(beta))
    return mesh


def channel(model_class, re_tau, ny, beta, extra=(), constants=None, k_over_pr=None, couple=True):

    """The turbulent channel (u_tau = 1, nu = 1 / Re_tau: u is u+ and y Re_tau is y+) with the turbulence model `model_class` (sa or sst)
    and any extra physics; returns the model, the mesh and the pieces."""

    mesh = clustered(ny, beta)
    xy = np.array([n.coor for n in mesh.NL])
    material_data = dict(miu=1.0 / re_tau, rho=1.0)
    if k_over_pr is not None:
        material_data.update(k=k_over_pr, Cp=1.0, D=1.0)
    model = Model(name='channel', dim=2, mesh=mesh, mat=material('X', **material_data), psc=[ff, model_class, *extra])
    fluid, turbulence = model.physics.fluid, model.physics.turbulence
    fluid.setInertia(True)
    fluid.setBodyForce((1.0, 0.0))
    wall = mesh.boundary_edges(lambda x, y: y < 1e-9)
    fluid.addBC_NoSlipEdges(wall)
    fluid.addBC_SymmetryEdges(mesh.boundary_edges(lambda x, y: y > 1 - 1e-9))
    fluid.addBC_OutletEdges(mesh.boundary_edges(lambda x, y: x < 1e-9))
    fluid.addBC_OutletEdges(mesh.boundary_edges(lambda x, y: x > 0.1 - 1e-9))
    turbulence.setWalls(wall)
    if constants:
        turbulence.setConstants(**constants)
    if couple:
        turbulence.coupleFlow()
    if model_class is sa:
        fluid.var['u'].updateField(np.c_[reichardt(xy[:, 1] * re_tau), np.zeros(len(xy))])
        turbulence.var['nut'].updateField(0.41 * xy[:, 1] * (1 - xy[:, 1]) + 1e-3)
    else:
        u, k, g = sst_guess(xy[:, 1], re_tau)
        fluid.var['u'].updateField(np.c_[u, np.zeros(len(u))])
        turbulence.var['k'].updateField(k)
        turbulence.var['ln_omega'].updateField(g)
    return model, mesh, xy


def centre_column(mesh):
    xy = np.array([n.coor for n in mesh.NL])
    column = np.flatnonzero(np.abs(xy[:, 0]) < 1e-12)
    return column[np.argsort(xy[column, 1])], xy


# ----- constants -----

def test_constants_are_parameters():

    # an unknown name is refused, and the defaults are the models as they were
    mesh = clustered(8, 2.0)
    model = Model(name='c', dim=2, mesh=mesh, mat=material('X', miu=0.01, rho=1.0), psc=[ff, sa])
    try:
        model.physics.turbulence.setConstants(kapa=0.4)
        raise AssertionError("una constante desconocida debia rechazarse")
    except ValueError as e:
        assert 'kapa' in str(e) and 'kappa' in str(e)

    w = np.random.default_rng(3).uniform(0.1, 1.0, 1 + 2 + 2 + 4 + 1)
    base, explicit = sa_law(0.01, 2), sa_law(0.01, 2, dict(SA_DEFAULTS))
    assert np.max(np.abs(np.asarray(base(w)) - np.asarray(explicit(w)))) == 0.0
    changed = np.asarray(sa_law(0.01, 2, {'kappa': 0.38})(w))
    assert np.max(np.abs(changed - np.asarray(base(w)))) > 1e-4

    # cv1 enters the eddy viscosity of the flow: mu + rho nu~ chi^3 / (chi^3 + cv1^3)
    nut, nu = 0.05, 0.01
    for cv1 in (7.1, 5.0):
        value = float(SAViscosity(nu, 1.0, cv1)(0.0, nut))
        chi = nut / nu
        assert abs(value - (nu + nut * chi ** 3 / (chi ** 3 + cv1 ** 3))) < 1e-14

    # SST: the same defaults, and beta1 sets the wall value of omega, 60 nu / (beta1 dy^2)
    assert float(SSTViscosity(nu, 1.0)(4.0, 0.3, 1.0, 0.1)) == float(SSTViscosity(nu, 1.0, dict(SST_DEFAULTS))(4.0, 0.3, 1.0, 0.1))
    values = []
    for constants in ({}, {'beta1': 0.15}):
        model, mesh, _ = channel(sst, 180.0, 8, 2.0, constants=constants)
        turbulence = model.physics.turbulence
        d = wall_distance(mesh, turbulence.walls)
        values.append(turbulence._wall_omega(mesh, d)[1])
    assert np.allclose(values[1] / values[0], 0.075 / 0.15, rtol=1e-12)


def centre_velocity(re_tau, constants, ny=64, beta=3.0):
    model, mesh, xy = channel(sa, re_tau, ny, beta, constants=constants)
    configure(model)
    model.solve()
    column, _ = centre_column(mesh)
    return model.sol['u'][column, 0].max()


def test_sa_kappa_moves_the_centreline_velocity_as_the_log_law_says():

    """In the log layer u+ = ln(y+) / kappa + B, so lowering kappa from 0.41 to 0.37 raises the centreline velocity of the channel by about
    ln(Re_tau) (1 / 0.37 - 1 / 0.41) = 1.6 at Re_tau = 395 (B and the wake change a little). The constant reaches the solution and moves
    it by that order, in that direction."""

    base, lower = centre_velocity(395.0, None), centre_velocity(395.0, {'kappa': 0.37})
    expected = np.log(395.0) * (1 / 0.37 - 1 / 0.41)
    print(f"   U_c+ con kappa = 0.41: {base:.2f}; con 0.37: {lower:.2f}; aumento {lower - base:.2f} (la ley logaritmica da {expected:.2f})")
    assert 0.5 * expected < lower - base < 1.5 * expected


# ----- warning -----

def test_warning_of_a_turbulence_model_that_is_not_coupled():

    for model_class in (sa, sst):
        model, _, _ = channel(model_class, 180.0, 8, 2.0, couple=False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model._system()
        assert any('coupleFlow' in str(c.message) for c in caught), model_class

        model, _, _ = channel(model_class, 180.0, 8, 2.0, couple=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model._system()
        assert not any('coupleFlow' in str(c.message) for c in caught), model_class


# ----- wall distance -----

def test_wall_distance_follows_a_curved_quadratic_wall():

    """The inner circle of an annulus meshed with quadratic triangles: the distance to the true circle against the chords of the
    edges (the old 2 segments per edge) and against the parabola of each edge sampled in 8."""

    import gmsh
    errors = {}

    for size in (0.3, 0.15):
        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)
        try:
            occ = gmsh.model.occ
            surface, _ = occ.cut([(2, occ.addDisk(0, 0, 0, 1.0, 1.0))], [(2, occ.addDisk(0, 0, 0, 0.2, 0.2))])
            occ.synchronize()
            inner = [t for _, t in gmsh.model.getBoundary(surface, oriented=False)
                     if np.hypot(*occ.getCenterOfMass(1, t)[:2]) < 1e-6 and occ.getMass(1, t) < 2]
            gmsh.model.addPhysicalGroup(1, inner, name='inner')
            gmsh.option.setNumber('Mesh.MeshSizeMax', size)
            gmsh.option.setNumber('Mesh.ElementOrder', 2)
            gmsh.model.mesh.generate(2)
            disk = Mesh.from_gmsh_model()
        finally:
            gmsh.finalize()

        xy = np.array([n.coor[:2] for n in disk.NL])
        edges = disk.boundary_edges('inner')
        true = np.hypot(xy[:, 0], xy[:, 1]) - 0.2
        errors[size] = [np.max(np.abs(wall_distance(disk, edges, samples) - true)) for samples in (2, 8)]
        print(f"   h = {size}: error de la distancia con 2 segmentos por arista {errors[size][0]:.1e}, con la parabola en 8: {errors[size][1]:.1e}")
        assert errors[size][1] < errors[size][0] / 5.0

    assert errors[0.15][1] < errors[0.3][1] / 1.8                      # and it falls with the mesh


# ----- turbulent transport -----

def kader(y_plus, Pr, y_over_delta):

    """Kader (1981): T+ = (T_w - T) rho Cp u_tau / q_w of a heated turbulent pipe or channel."""

    g = 0.01 * (Pr * y_plus) ** 4 / (1 + 5 * Pr ** 3 * y_plus)
    beta = (3.85 * Pr ** (1 / 3) - 1.3) ** 2 + 2.12 * np.log(Pr)
    return (Pr * y_plus * np.exp(-g)
            + (2.12 * np.log((1 + y_plus) * 1.5 * (2 - y_over_delta) / (1 + 2 * (1 - y_over_delta) ** 2)) + beta) * np.exp(-1 / g))


def heated_channel(model_class, re_tau, ny, beta, Pr, Pr_t=0.85, with_species=False):

    """Fully developed turbulent channel with a uniform wall heat flux. With T = T_b(x) + theta(y) and dT_b / dx = Gamma, the heat
    equation is d/dy((alpha + alpha_t) dtheta/dy) = Gamma u(y); Gamma = 1 / U_b gives q_w = 1 and, with rho Cp = 1 and u_tau = 1, T+ = -theta.
    The flow is solved first and its profile and eddy viscosity are the data of the second model (the flow does not feel the temperature)."""

    flow, mesh, xy = channel(model_class, re_tau, ny, beta)
    configure(flow, model_class)
    flow.solve()
    column, _ = centre_column(mesh)
    y, u = xy[column, 1], flow.sol['u'][column, 0]
    gamma = 1.0 / np.trapezoid(u, y)

    extra = [ht] + ([mt] if with_species else [])
    model, mesh2, _ = channel(model_class, re_tau, ny, beta, extra=extra, k_over_pr=1.0 / (re_tau * Pr))
    heat = model.physics.heat
    wall = mesh2.boundary_edges(lambda x, yy: yy < 1e-9)
    heat.addBC_TemperatureEdges(wall, 0.0)
    heat.setSource(lambda x, yy: -gamma * np.interp(yy, y, u))
    turbulence = model.physics.turbulence
    if with_species:
        mass = model.physics.mass
        mass.setChemSpecies('A', 'A')
        mass.setDiffusivity('A', 1.0 / (re_tau * Pr))
        mass.addBC_ConcentrationEdges(wall, 'A', 0.0)
        mass.setSource('A', lambda x, yy: -gamma * np.interp(yy, y, u))
        turbulence.setTurbulentTransport(Pr_t=Pr_t, Sc_t=Pr_t, species=['A'])
    else:
        turbulence.setTurbulentTransport(Pr_t=Pr_t)
    model.physics.fluid.var['u'].updateField(flow.sol['u'])
    for name in model.physics.turbulence.var:
        if name != 'wall_distance':
            turbulence.var[name].updateField(flow.sol[name])
    # Pseudo-transient for every model: from T = 0, Newton with line search crawled at the smallest step for ~80 iterations at
    # Re_tau = 395 and escaped only by round-off (106 iterations; 200 without converging after a change of round-off in the
    # tangent, 2026-12-10). The march gives the same T+ in 24 iterations, in half the time.
    model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.nonlinear, Method=SolverType.direct,
                              Solver=DirectSolvers.PARDISO, globalization='pseudo-transient')
    model.solve()

    column2, xy2 = centre_column(mesh2)
    return xy2[column2, 1], -model.sol['T'][column2], (-model.sol['A'][column2] if with_species else None), flow.sol['u'][column, 0], y, model


def check_heated_channel(model_class, re_tau, ny, beta, Pr, centre_tol):
    y, T_plus, _, u, y_flow, model = heated_channel(model_class, re_tau, ny, beta, Pr)
    y_plus = y * re_tau
    sublayer = (y_plus > 0) & (y_plus < 1.5)
    ref = kader(np.maximum(y_plus, 1e-6), Pr, y)
    outer = y_plus > 30
    deviation = np.max(np.abs(T_plus[outer] / ref[outer] - 1))
    centre = T_plus[-1] / ref[-1] - 1
    print(f"   {model_class.__name__}, Re_tau = {re_tau:.0f}, Pr = {Pr}: T+ en la subcapa / (Pr y+) {np.max(np.abs(T_plus[sublayer] / (Pr * y_plus[sublayer]) - 1)):.1e}, "
          f"fuera de la zona amortiguadora (y+ > 30) {deviation:.1%} de Kader, centro {T_plus[-1]:.2f} (Kader {ref[-1]:.2f}, {centre:+.1%})")
    assert np.max(np.abs(T_plus[sublayer] / (Pr * y_plus[sublayer]) - 1)) < 0.02          # the sublayer is conduction: T+ = Pr y+
    assert deviation < centre_tol and abs(centre) < centre_tol


def test_heated_channel_against_kader_with_sa():

    check_heated_channel(sa, 180.0, 48, 2.5, 0.71, 0.12)
    check_heated_channel(sa, 395.0, 64, 3.0, 0.71, 0.12)
    check_heated_channel(sa, 180.0, 48, 2.5, 7.0, 0.14)


def test_heated_channel_against_kader_with_sst():

    check_heated_channel(sst, 395.0, 64, 3.0, 0.71, 0.14)


def test_turbulent_schmidt_equals_prandtl_for_a_passive_species():

    """A species with D = nu / Sc and Sc_t = Pr_t, with the same source and wall value, obeys the same equation as the temperature with
    Pr = Sc: the two profiles are identical."""

    y, T_plus, A_plus, *_ = heated_channel(sa, 180.0, 48, 2.5, 0.71, with_species=True)
    print(f"   |T+ - A+| = {np.max(np.abs(T_plus - A_plus)):.1e} (T+ en el centro {T_plus[-1]:.2f})")
    assert np.max(np.abs(T_plus - A_plus)) < 1e-6 * T_plus[-1]


def test_transport_options_are_checked():

    model, mesh, _ = channel(sa, 180.0, 8, 2.0)
    turbulence = model.physics.turbulence
    for options in (dict(Pr_t=0.0), dict(Pr_t=-1.0), dict(species=['A']), dict(species=['A'], Sc_t=0.0)):
        try:
            turbulence.setTurbulentTransport(**options)
            raise AssertionError(f"{options} debia rechazarse")
        except ValueError:
            pass

    turbulence.setTurbulentTransport(Pr_t=0.85)                        # without a heat physics: the field does not exist
    try:
        model._system()
        raise AssertionError("un transporte turbulento sin campo de temperatura debia rechazarse")
    except ValueError as e:
        assert "'T'" in str(e)


if __name__ == "__main__":
    tests = [test_constants_are_parameters, test_sa_kappa_moves_the_centreline_velocity_as_the_log_law_says, test_warning_of_a_turbulence_model_that_is_not_coupled,
             test_wall_distance_follows_a_curved_quadratic_wall, test_heated_channel_against_kader_with_sa,
             test_heated_channel_against_kader_with_sst, test_turbulent_schmidt_equals_prandtl_for_a_passive_species,
             test_transport_options_are_checked]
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
