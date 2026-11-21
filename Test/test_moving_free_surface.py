"""Surface tension and the transient free surface (ff.addBC_FreeSurfaceEdges, Source/Physics/MovingFreeSurface.py): static drops against the
Laplace pressure, and a standing wave against the linear dispersion relation of gravity and capillary waves.

Run from the project root:  python -u Test/test_moving_free_surface.py
"""

import logging
import os
import sys
import time
import traceback

import matplotlib
matplotlib.use("Agg")

import gmsh
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.Mesh import Mesh
from Source.core import Model
from Source.Material import material
from Source.Physics.FluidFlow import ff
from Source.Physics.MovingFreeSurface import MovingFreeSurface
from Source.enums import ElementType, StudyType, ProblemType, SolverType, DirectSolvers
from Source.logger_config import sim_logger

sim_logger.setLevel(logging.WARNING)
START = time.perf_counter()


def note(text):
    print(f"   [{time.perf_counter() - START:6.1f} s] {text}", flush=True)


def quarter_disc(size, R=1.0):

    """Quarter of a disc of radius R (x >= 0, y >= 0), quadratic triangles: groups 'bottom' (y = 0), 'surface' (the arc), 'axis' (x = 0)."""

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        geo = gmsh.model.geo
        o, a, b = geo.addPoint(0, 0, 0, size), geo.addPoint(R, 0, 0, size), geo.addPoint(0, R, 0, size)
        bottom, arc, axis = geo.addLine(o, a), geo.addCircleArc(a, o, b), geo.addLine(b, o)
        geo.addPlaneSurface([geo.addCurveLoop([bottom, arc, axis])])
        geo.synchronize()
        for name, line in (('bottom', bottom), ('surface', arc), ('axis', axis)):
            gmsh.model.addPhysicalGroup(1, [line], name=name)
        gmsh.model.mesh.generate(2)
        gmsh.model.mesh.setOrder(2)
        return Mesh.from_gmsh_model()
    finally:
        gmsh.finalize()


def test_static_drop_has_the_laplace_pressure():

    """A drop (a cylinder in the plane, a sphere if axisymmetric) of radius 1 at rest: the pressure is gamma / R (plane) or 2 gamma / R (sphere) all
    over, and the spurious velocity of the discrete curvature is small and falls with the mesh."""

    previous = {}
    for axisymmetric, exact in ((False, 1.0), (True, 2.0)):
        for size in (0.25, 0.1):
            mesh = quarter_disc(size)
            model = Model(name='drop', dim=2, mesh=mesh, mat=material('X', miu=1.0, rho=1.0), psc=ff, axisymmetric=axisymmetric)
            flow = model.physics
            flow.addBC_FreeSurfaceEdges(mesh.boundary_edges('surface'), 1.0)
            flow.addBC_SymmetryEdges(mesh.boundary_edges('bottom'))
            flow.addBC_SymmetryEdges(mesh.boundary_edges('axis'))
            model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.linear)
            model.solve()
            vertices = np.unique(mesh.conn[:, :3])
            p = np.array(model.sol['p'])[vertices]
            spurious = np.abs(np.array(model.sol['u'])).max()
            note(f"{'sphere' if axisymmetric else 'cylinder'} h = {size}: p {p.mean():.5f} (exact {exact}), range {np.ptp(p):.1e}, |u| {spurious:.1e}")
            assert abs(p.mean() / exact - 1) < 1e-3 and np.ptp(p) < 2e-3 * exact
            assert spurious < 1e-3
            if axisymmetric in previous:
                assert spurious < previous[axisymmetric]
            previous[axisymmetric] = spurious


def test_surface_tension_is_a_force_towards_the_inside():

    """The force of the membrane on the nodes of a convex arc points inward at every node that is not an end of the arc, and the forces add up to
    zero: div_s of a constant field is zero, and the force that the ends of the arc would add (the contact line term, gamma times the tangent) is the
    part that is left out."""

    mesh = quarter_disc(0.1)
    model = Model(name='f', dim=2, mesh=mesh, mat=material('X', miu=1.0, rho=1.0), psc=ff)
    disc, layout = model.geometry, model.layout
    force = model.physics._surface_tension_force(disc, layout, mesh.boundary_edges('surface'), 2.0)
    F = force[layout.dofs('u')]                                                  # (n_nodes, 2)
    nodes = np.unique(np.concatenate([np.ravel(e) for e in mesh.boundary_edges('surface')]))
    xy = np.array(mesh.coords[:, :2])
    ends = nodes[(np.abs(xy[nodes, 0]) < 1e-9) | (np.abs(xy[nodes, 1]) < 1e-9)]
    inside = np.setdiff1d(nodes, ends)
    radial = np.sum(F[inside] * xy[inside], axis=1) / np.linalg.norm(xy[inside], axis=1)
    assert np.all(radial < 0) and np.allclose(F[nodes].sum(axis=0), 0.0, atol=1e-10)
    assert np.allclose(F[np.setdiff1d(np.arange(len(xy)), nodes)], 0.0)             # nothing off the surface


def standing_wave(n=10, dt=0.01, T=4.5, gamma=0.05, mu=0.01, amplitude=0.02, steps=None):

    """Standing wave in the half of a tank [0, 1] x [0, 1] (symmetry planes at x = 0, 1 and the bottom y = 0), surface y = 1 + a cos(pi x)."""

    mesh = Mesh()
    mesh.generate2DMesh((1.0, 1.0), (n, n), ElementType.quadrilateral, order=2)
    model = Model(name='wave', dim=2, mesh=mesh, mat=material('X', miu=mu, rho=1.0), psc=ff)
    flow = model.physics
    surface = mesh.boundary_edges(lambda x, y: y > 1 - 1e-9)
    flow.addBC_FreeSurfaceEdges(surface, gamma)
    for selector in (lambda x, y: x < 1e-9, lambda x, y: x > 1 - 1e-9, lambda x, y: y < 1e-9):
        flow.addBC_SymmetryEdges(mesh.boundary_edges(selector))
    flow.setInertia(True)
    flow.setGravity((0.0, -1.0))
    model.solverConfiguration(Study=StudyType.transient, Type=ProblemType.nonlinear, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    free = MovingFreeSurface(model, surface, planes=[(0, 0.0), (0, 1.0), (1, 0.0)])
    x = free.motion.reference[free.nodes, 0]
    model.moveNodes(free.motion.move(free.nodes, amplitude * np.cos(np.pi * x), components=1))        # the perturbed surface, at rest
    return model, free, mesh


def test_standing_wave_frequency():

    """A standing gravity-capillary wave of wavelength 2 on water of depth 1 (g = 1, gamma = 0.05, rho = 1): the period of the surface elevation at
    the wall against the linear dispersion relation omega^2 = (g k + gamma k^3 / rho) tanh(k H) within 3 %, the volume conserved to 1e-3 and no
    inverted element. The viscous damping (mu = 0.01) shifts the frequency by 0.3 %."""

    model, free, mesh = standing_wave()
    k, g, gamma, H = np.pi, 1.0, 0.05, 1.0
    omega = np.sqrt((g * k + gamma * k ** 3) * np.tanh(k * H))
    corner = free.nodes[np.argmin(np.abs(free.motion.reference[free.nodes, 0]) + np.abs(free.motion.reference[free.nodes, 1] - 1.0))]
    dt = 0.01
    run = free.march(dt, 450)
    eta = run['coords'][:, corner, 1] - 1.0
    t = run['times']
    crossings = [t[i] - eta[i] * (t[i + 1] - t[i]) / (eta[i + 1] - eta[i]) for i in range(len(t) - 1) if eta[i] * eta[i + 1] < 0]
    half = np.diff(crossings)
    measured = np.pi / half.mean()
    volumes = np.array([v for _, v in free.history])
    quality = free.motion.quality(run['coords'][-1])
    note(f"standing wave: {len(crossings)} zero crossings, omega {measured:.4f} (linear theory {omega:.4f}), amplitude {eta[0]:.3f} -> "
         f"{np.abs(eta[-60:]).max():.3f}, volume drift {abs(volumes[-1] / volumes[0] - 1):.1e}, smallest Jacobian ratio {quality[0]:.2f}")
    assert len(crossings) >= 3
    assert abs(measured / omega - 1) < 0.03
    assert abs(volumes[-1] / volumes[0] - 1) < 1e-3 and quality[2] == 0


def oscillating_drop(axisymmetric, size=0.1, mu=0.01, eps=0.03, gamma=1.0):

    """A quarter of a drop of radius 1 (cylinder in the plane, sphere if axisymmetric) at rest, its surface r = 1 + eps P2(cos theta) (the sphere) or
    1 + eps cos 2 theta (the cylinder), theta from the y axis; the planes x = 0 and y = 0 are symmetry planes."""

    mesh = quarter_disc(size)
    model = Model(name='drop', dim=2, mesh=mesh, mat=material('X', miu=mu, rho=1.0), psc=ff, axisymmetric=axisymmetric)
    flow = model.physics
    surface = mesh.boundary_edges('surface')
    flow.addBC_FreeSurfaceEdges(surface, gamma)
    flow.addBC_SymmetryEdges(mesh.boundary_edges('bottom'))
    flow.addBC_SymmetryEdges(mesh.boundary_edges('axis'))
    flow.setInertia(True)
    model.solverConfiguration(Study=StudyType.transient, Type=ProblemType.nonlinear, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    free = MovingFreeSurface(model, surface, planes=[(0, 0.0), (1, 0.0)])
    xy = free.motion.reference[free.nodes]
    cosine = xy[:, 1] / np.linalg.norm(xy, axis=1)
    mode = (3 * cosine ** 2 - 1) / 2 if axisymmetric else np.cos(2 * np.arccos(cosine))
    shift = eps * mode[:, None] * xy / np.linalg.norm(xy, axis=1, keepdims=True)
    model.moveNodes(free.motion.move(free.nodes, shift, steps='auto'))
    top = free.nodes[np.argmin(np.abs(free.motion.reference[free.nodes, 0]) + np.abs(free.motion.reference[free.nodes, 1] - 1.0))]
    return model, free, top


def crossings_of(t, signal):
    return [t[i] - signal[i] * (t[i + 1] - t[i]) / (signal[i + 1] - signal[i]) for i in range(len(t) - 1) if signal[i] * signal[i + 1] < 0]


def test_rayleigh_oscillation_of_a_drop():

    """The n = 2 oscillation of a drop of radius 1 (gamma = rho = 1, mu = 0.01) against the inviscid frequencies of Rayleigh: omega^2 = n (n^2 - 1)
    gamma / (rho R^3) for the cylinder (6) and n (n - 1) (n + 2) gamma / (rho R^3) for the sphere (8), within 1.5 % (0.3 % in the run), the volume
    conserved to 1e-3. This puts the curvature force, its hoop term, the kinematic condition and the ALE step against an independent result."""

    for axisymmetric, omega in ((False, np.sqrt(6.0)), (True, np.sqrt(8.0))):
        model, free, top = oscillating_drop(axisymmetric)
        run = free.march(0.01, 350)
        z = run['coords'][:, top, 1] - 1.0
        crossings = crossings_of(run['times'], z)
        measured = np.pi / np.diff(crossings).mean()
        volumes = np.array([v for _, v in free.history])
        note(f"{'sphere' if axisymmetric else 'cylinder'}: omega {measured:.4f} (Rayleigh {omega:.4f}), {len(crossings)} crossings, "
             f"volume drift {abs(volumes[-1] / volumes[0] - 1):.1e}")
        assert len(crossings) >= 3 and abs(measured / omega - 1) < 0.015
        assert abs(volumes[-1] / volumes[0] - 1) < 1e-3


def test_semi_implicit_surface_tension_is_stable_beyond_the_capillary_step():

    """The standing wave with dt = 0.05, almost twice the capillary step sqrt(rho h^3 / (pi gamma)) = 0.028 of the surface elements (h = 0.05): the
    semi-implicit surface tension keeps the frequency within 4 % of the linear theory (2 crossings in the run), while the explicit one, even at
    dt = 0.02, fills the signal with spurious crossings (10, against 2 of the wave)."""

    k, g, gamma = np.pi, 1.0, 0.05
    omega = np.sqrt((g * k + gamma * k ** 3) * np.tanh(k))
    results = {}
    for semi, dt in ((True, 0.05), (False, 0.02)):
        model, free, mesh = standing_wave(n=10)
        free.semi_implicit = semi
        corner = free.nodes[np.argmin(np.abs(free.motion.reference[free.nodes, 0]) + np.abs(free.motion.reference[free.nodes, 1] - 1.0))]
        run = free.march(dt, int(round(3.5 / dt)))
        crossings = crossings_of(run['times'], run['coords'][:, corner, 1] - 1.0)
        results[semi] = (len(crossings), np.pi / np.diff(crossings).mean() if len(crossings) > 1 else np.nan)
    note(f"dt = 0.05 semi-implicit: omega {results[True][1]:.4f} (theory {omega:.4f}), {results[True][0]} crossings; "
         f"dt = 0.02 explicit: {results[False][0]} crossings")
    assert results[True][0] <= 5 and abs(results[True][1] / omega - 1) < 0.04
    assert results[False][0] >= 6


def cap_mesh(radius, angle, size):

    """The liquid of a sessile cap of surface radius `radius` that meets the wall y = 0 at the contact angle `angle` (degrees), the half cut by the
    symmetry plane x = 0: quadratic triangles; groups 'bottom' (the wall), 'surface' (the arc) and 'axis'."""

    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        geo = gmsh.model.geo
        o, corner = geo.addPoint(0, 0, 0, size), geo.addPoint(radius * s, 0, 0, size)
        top, centre = geo.addPoint(0, radius * (1 - c), 0, size), geo.addPoint(0, -radius * c, 0, size)
        bottom, arc, axis = geo.addLine(o, corner), geo.addCircleArc(corner, centre, top), geo.addLine(top, o)
        geo.addPlaneSurface([geo.addCurveLoop([bottom, arc, axis])])
        geo.synchronize()
        for name, line in (('bottom', bottom), ('surface', arc), ('axis', axis)):
            gmsh.model.addPhysicalGroup(1, [line], name=name)
        gmsh.model.mesh.generate(2)
        gmsh.model.mesh.setOrder(2)
        return Mesh.from_gmsh_model()
    finally:
        gmsh.finalize()


def wall_drop(mesh, axisymmetric, angle, mu=0.3, gamma=1.0):

    """A drop on a free-slip wall y = 0 (symmetry plane x = 0), with the contact angle `angle`, to run as a transient."""

    model = Model(name='wall drop', dim=2, mesh=mesh, mat=material('X', miu=mu, rho=1.0), psc=ff, axisymmetric=axisymmetric)
    flow = model.physics
    surface = mesh.boundary_edges('surface')
    flow.addBC_FreeSurfaceEdges(surface, gamma)
    flow.addBC_SymmetryEdges(mesh.boundary_edges('bottom'))
    flow.addBC_SymmetryEdges(mesh.boundary_edges('axis'))
    flow.setInertia(True)
    model.solverConfiguration(Study=StudyType.transient, Type=ProblemType.nonlinear, Method=SolverType.direct, Solver=DirectSolvers.PARDISO)
    free = MovingFreeSurface(model, surface, planes=[(0, 0.0), (1, 0.0)], contact=[(1, 0.0, angle, gamma)])
    return model, free


def test_a_cap_at_its_contact_angle_is_an_equilibrium():

    """A spherical cap (a circular one in the plane) whose surface meets the wall at the contact angle is the equilibrium of the surface tension and
    the force of the contact line: the fluid at rest with the pressure gamma / R (plane) or 2 gamma / R, whatever the angle (60, 90 and 120 degrees,
    plane and axisymmetric: the velocity of the discrete problem below 5e-5). With the force of another angle it is not (velocity of order one)."""

    for axisymmetric, exact in ((False, 1.0), (True, 2.0)):
        for angle in (60.0, 90.0, 120.0):
            mesh = cap_mesh(1.0, angle, 0.1)
            model, free = wall_drop(mesh, axisymmetric, angle)
            model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.linear)
            model.solve()
            speed = np.abs(np.array(model.sol['u'])).max()
            p = np.array(model.sol['p'])[np.unique(mesh.conn[:, :3])]
            note(f"{'axisymmetric' if axisymmetric else 'plane'} cap at {angle:.0f} degrees: |u| {speed:.1e}, p {p.mean():.5f} (exact {exact}), range {np.ptp(p):.1e}")
            assert speed < 5e-5 and abs(p.mean() / exact - 1) < 1e-3 and np.ptp(p) < 2e-4 * exact
        mesh = cap_mesh(1.0, 120.0, 0.1)                                              # a 120 degree cap with the force of 60 degrees
        model, free = wall_drop(mesh, axisymmetric, 60.0)
        model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.linear)
        model.solve()
        assert np.abs(np.array(model.sol['u'])).max() > 0.02


def test_a_drop_spreads_to_the_contact_angle():

    """A drop that starts as a hemisphere (a half disc in the plane) on a free-slip wall with the contact angle 60 degrees spreads until its surface is
    the spherical (circular) cap of that angle with the same volume: the radius of the contact line and the height within 0.5 % of the exact cap
    (0.1 % in the run) and the volume within 5e-3 (the volume of the hemisphere: the cap of the same volume has a radius of the contact line of
    1.276 in the axisymmetric case and 1.385 in the plane)."""

    angle = np.radians(60.0)
    for axisymmetric in (True, False):
        mesh = quarter_disc(0.1)
        model, free = wall_drop(mesh, axisymmetric, 60.0)
        coords = np.array(mesh.coords[:, :2])
        corner = [n for n in free.nodes if abs(coords[n, 1]) < 1e-9 and coords[n, 0] > 0.9][0]
        top = [n for n in free.nodes if abs(coords[n, 0]) < 1e-9 and coords[n, 1] > 0.9][0]
        run = free.march(0.04 if not axisymmetric else 0.02, 200 if not axisymmetric else 400)
        final = run['coords'][-1]
        if axisymmetric:
            radius = ((2.0 / 3.0) / ((1 - np.cos(angle)) * (3 * np.sin(angle) ** 2 + (1 - np.cos(angle)) ** 2) / 6)) ** (1 / 3)
        else:
            radius = np.sqrt((np.pi / 4) / ((angle - np.sin(angle) * np.cos(angle)) / 2))
        a_exact, h_exact = radius * np.sin(angle), radius * (1 - np.cos(angle))
        volumes = np.array([v for _, v in free.history])
        note(f"{'axisymmetric' if axisymmetric else 'plane'}: contact radius {final[corner, 0]:.4f} (exact {a_exact:.4f}), height {final[top, 1]:.4f} "
             f"(exact {h_exact:.4f}), volume drift {abs(volumes[-1] / volumes[0] - 1):.1e}, smallest angle sin {scaled_jacobian_min(model.mesh):.2f}")
        assert abs(final[corner, 0] / a_exact - 1) < 5e-3 and abs(final[top, 1] / h_exact - 1) < 5e-3
        assert abs(volumes[-1] / volumes[0] - 1) < 5e-3


def scaled_jacobian_min(mesh):
    from Source.Pre_processing.Remesh import scaled_jacobian
    return float(scaled_jacobian(mesh).min())


def test_a_contact_line_in_3d_is_refused():

    mesh = Mesh()
    mesh.generate3DMesh((1.0, 1.0, 1.0), (2, 2, 2), ElementType.hexahedron)
    model = Model(name='3d', dim=3, mesh=mesh, mat=material('X', miu=1.0, rho=1.0), psc=ff)
    try:
        model.physics.addBC_ContactLine([0], 1.0, 60.0, (1.0, 0.0, 0.0))
    except NotImplementedError as e:
        assert '3D' in str(e)
    else:
        raise AssertionError("a 3D contact line was accepted")


def test_without_gravity_or_surface_tension_a_flat_surface_stays():

    """The flat surface at rest does not move: no spurious motion from the free surface, the mesh velocity or the kinematic condition."""

    model, free, mesh = standing_wave(n=6, amplitude=0.0)
    run = free.march(0.02, 10)
    moved = np.abs(run['coords'][-1] - run['coords'][0]).max()
    speed = np.abs(run['fields']['u']).max()
    note(f"flat surface at rest: displacement {moved:.1e}, velocity {speed:.1e}")
    assert moved < 1e-9 and speed < 1e-9


if __name__ == "__main__":
    tests = [test_static_drop_has_the_laplace_pressure, test_surface_tension_is_a_force_towards_the_inside,
             test_without_gravity_or_surface_tension_a_flat_surface_stays, test_standing_wave_frequency, test_rayleigh_oscillation_of_a_drop,
             test_semi_implicit_surface_tension_is_stable_beyond_the_capillary_step, test_a_cap_at_its_contact_angle_is_an_equilibrium,
             test_a_contact_line_in_3d_is_refused, test_a_drop_spreads_to_the_contact_angle]
    failed = 0
    for t in tests:
        note(f"start {t.__name__}")
        try:
            t()
            print(f"PASS  {t.__name__}", flush=True)
        except Exception as e:
            traceback.print_exc()
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__} {e}", flush=True)
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
