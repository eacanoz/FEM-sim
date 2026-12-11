"""Phase B.4 of docs/PLAN_RENDIMIENTO_GPU_ML.md: the structured, compiled contractions of GradientLawTerm (LawKernel) against
the dense basis W of numpy, in every term that uses it: the viscoelastic conformation, the turbulence models, the compressible
flow and a generic law.

Run from the project root:  python Test/test_law_kernel.py
"""

import os
import sys
import time

import matplotlib
matplotlib.use("Agg")

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.Mesh import Mesh
from Source.core import Model
from Source.Material import material
from Source.Physics.FluidFlow import ff
from Source.Physics.HeatTransfer import ht
from Source.Simulation.PointwiseLaw import PointwiseLaw
from Source.Simulation.System import GradientLawTerm
from Source.enums import ElementType, StudyType, ProblemType

QUAD, TRI, HEX, TET = ElementType.quadrilateral, ElementType.triangle, ElementType.hexahedron, ElementType.tetrahedron


def mesh_2d(element=QUAD, order=1, n=3):
    mesh = Mesh()
    mesh.generate2DMesh((1.0, 1.0), (n, n), element, **({'order': 2} if order == 2 else {}))
    for node in mesh.NL:                                          # away from the axis, for the axisymmetric cases
        node.coor = (node.coor[0] + 0.5, node.coor[1])
    return mesh


def mesh_3d(element=HEX, order=1, n=2):
    mesh = Mesh()
    mesh.generate3DMesh((1.0, 1.0, 1.0), (n, n, n), element, **({'order': 2} if order == 2 else {}))
    return mesh


def law_terms(model):
    """(term to evaluate, GradientLawTerm whose flag selects the path): the GradientLawTerm of the system, and the terms that hold one
    and give it its Gauss-point data (the compressible flow)."""
    terms = []
    for term in model._system()._terms:
        if isinstance(term, GradientLawTerm):
            terms.append((term, term))
        elif isinstance(getattr(term, 'term', None), GradientLawTerm):
            terms.append((term, term.term))
    return terms


def compiled_matches(model, x=None, seed=7, tol=1e-12):

    """Residual and tangent of every GradientLawTerm with the structured kernel against the dense basis: steady and in a time
    step (BDF2 and Euler), and with the residual alone."""

    system = model._system()
    terms = law_terms(model)
    assert terms, "the model has no GradientLawTerm"
    rng = np.random.default_rng(seed)
    if x is None:
        x = rng.normal(scale=0.3, size=system.layout.ndof)
    old = x + rng.normal(scale=0.01, size=system.layout.ndof)

    contexts = (None, {'alpha': 15.0, 'beta': -15.0 * old, 'theta': 1.0, 'x_old': old, 'dt': 0.1})
    try:
        for context in contexts:
            system.time = context
            for term, holder in terms:
                where = (type(term).__name__, context is not None)
                holder.compiled = False
                R_ref, J_ref = term.contribution(x)
                R_alone_ref = term.contribution(x, tangent=False)[0]
                holder.compiled = True
                R, J = term.contribution(x)
                R_alone = term.contribution(x, tangent=False)[0]

                size_R = max(1.0, np.max(np.abs(R_ref)))
                size_J = max(1.0, abs(J_ref).max())
                assert np.max(np.abs(R_ref)) > 0.0 and abs(J_ref).max() > 0.0, where
                assert np.max(np.abs(R - R_ref)) <= tol * size_R, (where, np.max(np.abs(R - R_ref)) / size_R)
                assert np.max(np.abs(R_alone - R_alone_ref)) <= tol * size_R, where
                assert abs(J - J_ref).max() <= tol * size_J, (where, abs(J - J_ref).max() / size_J)
    finally:
        system.time = None
        for _, holder in terms:
            holder.compiled = True


def viscoelastic(mesh, dim=2, constitutive='giesekus', devss=False, heat=False, axisymmetric=False, modes=1, diffusion=0.0):

    from Source.Physics.Viscoelastic import ve

    model = Model(name='ve', dim=dim, mesh=mesh, mat=material('X', miu=0.2, rho=1.0, k=1.0, Cp=1.0),
                  psc=[ff, ve, ht] if heat else [ff, ve], axisymmetric=axisymmetric)
    model.physics.fluid.setInertia(True)
    polymer = model.physics.viscoelastic
    spectrum = [(0.8, 0.5, 0.2), (0.3, 0.1, 0.1)][:modes]
    polymer.setModes(spectrum, constitutive)
    if devss:
        polymer.setDEVSS(1.0)
    if diffusion:
        polymer.setDiffusion(diffusion)
    if heat:
        polymer.setTemperatureShift(lambda T: jnp.exp(-0.01 * (T - 1.0)))
        polymer.setViscousHeating(True)
    return model


def positive_state(model, seed=3):

    """A state where every conformation root b is near the identity (the laws take sqrt and logs of it)."""

    rng = np.random.default_rng(seed)
    layout = model.layout
    x = rng.normal(scale=0.3, size=layout.ndof)
    dim = model.geometry.dim
    diagonal = (0, 2) if dim == 2 else (0, 3, 5)
    for name in layout.names:
        if name.startswith('b'):
            dofs = layout.dofs(name)
            x[dofs.ravel()] = rng.normal(scale=0.05, size=dofs.size)
            for c in diagonal:
                if c < dofs.shape[1]:
                    x[dofs[:, c]] += 1.0
    return x


# ----- tests -----

def test_generic_law_with_several_fields():

    """A law of a vector and a scalar field with outputs on both, every block of the derivative nonzero."""

    mesh = mesh_2d(TRI)
    model = Model(name='laws', dim=2, mesh=mesh, mat=material('X', miu=1.0, rho=1.0, k=1.0, Cp=1.0), psc=[ff, ht])
    system = model._system()

    def law(w):                       # inputs: u (2), grad u (4), T (1), grad T (2); outputs: u (2 + 4), T (1 + 2)
        u, gu, T, gT = w[0:2], w[2:6], w[6], w[7:9]
        return jnp.concatenate([u * T + jnp.sin(gu[:2]), gu * (1.0 + T ** 2) + u[0] * gu[::-1],
                                jnp.array([T * u[1] + gT @ u]), gT * (1.0 + jnp.sum(gu ** 2)) + u])

    system.add_gradient_law(PointwiseLaw(law), ['u', 'T'], ['u', 'T'])
    compiled_matches(model)

    mesh = mesh_3d(TET)
    model = Model(name='laws', dim=3, mesh=mesh, mat=material('X', miu=1.0, rho=1.0, k=1.0, Cp=1.0), psc=[ff, ht])
    system = model._system()

    def law3(w):                      # inputs: u (3), grad u (9), T (1), grad T (3)
        u, gu, T, gT = w[0:3], w[3:12], w[12], w[13:16]
        return jnp.concatenate([u * T, gu * (1.0 + T ** 2) + jnp.repeat(u, 3), jnp.array([T * u[1] + gT @ u]), gT * T + u])

    system.add_gradient_law(PointwiseLaw(law3), ['u', 'T'], ['u', 'T'])
    compiled_matches(model)


def test_viscoelastic_conformation():

    for element in (QUAD, TRI):                                 # Taylor-Hood: the viscoelastic flow needs quadratic meshes
        model = viscoelastic(mesh_2d(element, 2, n=2))
        compiled_matches(model, positive_state(model))
    model = viscoelastic(mesh_2d(QUAD, 2, n=2), constitutive='ptt-exp', devss=True, modes=2, diffusion=0.1)
    compiled_matches(model, positive_state(model))
    model = viscoelastic(mesh_2d(TRI, 2, n=2), heat=True, axisymmetric=True)
    compiled_matches(model, positive_state(model))


def test_viscoelastic_conformation_in_3d():

    for element in (HEX, TET):
        model = viscoelastic(mesh_3d(element, 2, n=1), dim=3, devss=True)
        compiled_matches(model, positive_state(model))


def test_turbulence_laws():

    from Source.Physics.Turbulence import sa, sst

    for kind in (sa, sst):
        for element, order in ((QUAD, 1), (TRI, 2)):
            mesh = mesh_2d(element, order)
            model = Model(name='t', dim=2, mesh=mesh, mat=material('X', miu=0.05, rho=1.0), psc=[ff, kind])
            model.physics.fluid.setInertia(True)
            model.physics.turbulence.setWalls(mesh.boundary_edges(lambda x, y: y < 1e-9))
            model.physics.turbulence.coupleFlow()
            x = np.random.default_rng(1).normal(scale=0.3, size=model.layout.ndof)
            for name in model.layout.names:
                if name not in ('u', 'p'):
                    dofs = model.layout.dofs(name).ravel()
                    x[dofs] = np.abs(x[dofs]) + 0.1                  # positive turbulence fields
            if 'wall_distance' in model.layout.names:
                x[model.layout.dofs('wall_distance')[:, 0]] = model.physics.turbulence.var['wall_distance'].values
            compiled_matches(model, x)


def test_compressible_flow():

    from Source.Physics.Rheology import TaitPVT

    for axisymmetric in (False, True):
        model = Model(name='c', dim=2, mesh=mesh_2d(QUAD, 2, n=2), mat=material('X', miu=1.0, rho=900.0, k=0.2, Cp=2000.0),
                      psc=[ff, ht], axisymmetric=axisymmetric)
        tait = TaitPVT(b1m=1.1e-3, b2m=7e-7, b3m=1.0e8, b4m=4e-3, b1s=1.05e-3, b2s=3e-7, b3s=2.5e8, b4s=3e-3,
                       b5=440.0, b6=1e-7, b7=0.0, b8=0.0, b9=0.0)
        model.physics.fluid.setDensityLaw(tait, compression_heating=True)
        model.solverConfiguration(Study=StudyType.transient, Type=ProblemType.nonlinear, timeScheme='BDF2')
        layout = model.layout
        x = np.random.default_rng(2).normal(scale=0.1, size=layout.ndof)
        x[layout.dofs('p')[:, 0]] = 1e7 * (1.0 + 0.1 * x[layout.dofs('p')[:, 0]])
        x[layout.dofs('T')[:, 0]] = 200.0 + 10.0 * x[layout.dofs('T')[:, 0]]
        compiled_matches(model, x)


def test_viscoelastic_solve_is_the_same():

    """A channel with Giesekus at Wi ~ 1 solved with both paths: the same solution. On a mesh this small the compilation of the
    structured kernel costs more than it saves (it is printed, not tested)."""

    from Source.Physics.Viscoelastic import ve

    def solve(compiled):
        mesh = Mesh()
        mesh.generate2DMesh((4.0, 1.0), (24, 8), QUAD, order=2)
        model = Model(name='ch', dim=2, mesh=mesh, mat=material('X', miu=0.1), psc=[ff, ve])
        flow, polymer = model.physics.fluid, model.physics.viscoelastic
        polymer.setModes([(0.9, 1.0, 0.2)], 'giesekus')
        inlet = mesh.boundary_edges(lambda x, y: x < 1e-9)
        flow.addBC_VelocityEdges(inlet, lambda x, y: (6.0 * y * (1.0 - y), 0.0))
        flow.addBC_NoSlipEdges(mesh.boundary_edges(lambda x, y: y < 1e-9 or y > 1 - 1e-9))
        flow.addBC_OutletEdges(mesh.boundary_edges(lambda x, y: x > 4 - 1e-9), 0.0)
        polymer.addBC_InflowEdges(inlet, lambda x, y: np.array([[0.0, 6.0 * (1.0 - 2.0 * y)], [0.0, 0.0]]))
        GradientLawTerm.compiled = compiled
        try:
            start = time.perf_counter()
            model.solverConfiguration(Type=ProblemType.nonlinear)
            model.solve()
            return model, time.perf_counter() - start
        finally:
            GradientLawTerm.compiled = True

    fast, t_fast = solve(True)
    slow, t_slow = solve(False)
    print(f"   Giesekus channel, {fast.layout.ndof} unknowns: dense {t_slow:.1f} s, structured {t_fast:.1f} s; "
          f"Newton {slow.newton_iterations} and {fast.newton_iterations}")
    assert fast.nonlinear_converged and slow.nonlinear_converged
    for name in ('u', 'p'):
        a, b = np.asarray(fast.sol[name]), np.asarray(slow.sol[name])
        assert np.max(np.abs(a - b)) <= 1e-7 * np.max(np.abs(b)), (name, np.max(np.abs(a - b)))


if __name__ == "__main__":
    tests = [test_generic_law_with_several_fields, test_viscoelastic_conformation, test_viscoelastic_conformation_in_3d,
             test_turbulence_laws, test_compressible_flow, test_viscoelastic_solve_is_the_same]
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
