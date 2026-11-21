"""Free surface of a 3D extrudate (Source/Physics/FreeSurface3D.py): the streamline method on a mesh extruded along the flow, with progress
output. A quarter of the die (symmetry planes y = 0 and z = 0), hex27, flow along x, lip at x = 0.

Run from the project root:  python -u Test/test_free_surface_3d.py
"""

import logging
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.ExtrudedDie import extruded_die_mesh
from Source.core import Model
from Source.Material import material
from Source.Physics.FluidFlow import ff
from Source.Physics.FreeSurface3D import FreeSurface3D
from Source.enums import StudyType, ProblemType
from Source.logger_config import sim_logger

sim_logger.setLevel(logging.WARNING)
START = time.perf_counter()


def note(text):
    print(f"   [{time.perf_counter() - START:6.1f} s] {text}", flush=True)


def swell_case(section, size, slip=False, motion=None, **kw):

    """Newtonian creeping flow (mu = 1) driven by the pressure 1 at the inlet and 0 at the outlet (the swell does not depend on the level),
    in the quarter die of extruded_die_mesh; returns the surface, whether it converged, the mesh and the model."""

    mesh = extruded_die_mesh(section, size, **kw)
    model = Model(name='swell3d', dim=3, mesh=mesh, mat=material('X', miu=1.0, rho=1.0), psc=ff)
    flow = model.physics
    walls = ['wall'] if section == 'circle' else ['wall_side_y', 'wall_side_z']
    surfaces = ['surface'] if section == 'circle' else ['surface_side_y', 'surface_side_z']
    if slip:                                                       # plug flow in a die without friction: nothing to swell
        for g in walls:
            flow.addBC_SymmetryEdges(mesh.boundary_faces(g))
    else:
        for g in walls:
            flow.addBC_NoSlipEdges(mesh.boundary_faces(g))
    flow.addBC_SymmetryEdges(mesh.boundary_faces('sym_y'))
    flow.addBC_SymmetryEdges(mesh.boundary_faces('sym_z'))
    if slip:                                                       # the pressure drop of a plug flow is zero: the inlet carries the velocity
        flow.addBC_VelocityEdges(mesh.boundary_faces('inlet'), (1.0, 0.0, 0.0))
    else:
        flow.addBC_OutletEdges(mesh.boundary_faces('inlet'), 1.0)
    flow.addBC_OutletEdges(mesh.boundary_faces('outlet'), 0.0)
    model.solverConfiguration(Study=StudyType.steady_state, Type=ProblemType.linear)
    faces = [f for g in surfaces for f in mesh.boundary_faces(g)]
    surface = FreeSurface3D(model, faces, lip=0.0, along=0, motion=motion)
    return surface, mesh, model


def leak_of(model, mesh, surfaces):
    flow = model.physics
    return flow.flowRate([f for g in surfaces for f in mesh.boundary_faces(g)]) / -flow.flowRate(mesh.boundary_faces('inlet'))


COARSE = dict(n=2, n_up=5, n_down=10, L1=3.0, L2=6.0)


def test_plug_flow_does_not_swell():

    """A die without friction carries a plug flow, which leaves it unchanged: the surface stays at its place to round-off (rectangular
    sections: the slip wall of the code is aligned with the axes)."""

    for section, size in (('rect', (1.0, 0.6)), ('rect', (1.0, 1.0))):
        surface, mesh, model = swell_case(section, size, slip=True, n=2, n_up=3, n_down=4, L1=2.0, L2=3.0)
        converged = surface.solve(max_iterations=10, tol=1e-9, progress=False)
        moved = max(np.max(np.abs(d)) for d in surface.displacement())
        note(f"{section} {size} plug flow: area swell {surface.swell():.12f}, largest displacement {moved:.1e}")
        assert converged and moved < 1e-9 and abs(surface.swell() - 1.0) < 1e-9


def test_round_die_against_the_axisymmetric_swell():

    """Quarter of a round die (hex27, 5917 nodes), Newtonian: the swell of the radius within 2 % of the axisymmetric value 1.127 (as quoted
    from Mitsoulis et al. 2012; the same reference as the 2D test of the code), equal along y and z to 0.3 %, converged in fewer than
    15 iterations, and what leaves through the surface below 3e-3 of the flow. The finer meshes of Test/manual/die_swell_3d.py give
    1.134 and 1.132 (8k and 34k nodes)."""

    surface, mesh, model = swell_case('circle', 1.0, **COARSE)
    converged = surface.solve(max_iterations=30, tol=1e-4, progress=False)
    by, bz = surface.extents()
    leak = leak_of(model, mesh, ['surface'])
    note(f"round die: {mesh.getNoN()} nodes, extents {by:.4f} {bz:.4f}, sqrt(area ratio) {surface.swell() ** 0.5:.4f} (axisymmetric 1.127), "
         f"{len(surface.history)} iterations, through the surface {leak:+.1e} Q")
    assert converged and len(surface.history) < 15
    assert abs(0.5 * (by + bz) / 1.127 - 1) < 0.02 and abs(by / bz - 1) < 3e-3
    assert abs(surface.swell() ** 0.5 / 1.127 - 1) < 0.02
    assert abs(leak) < 3e-3


def test_square_die_is_symmetric_in_the_two_axes():

    """The square die: the swell along y and along z equal to round-off (the mesh and the flow have the symmetry), area ratio between that of
    the round die and the extent squared, and the flow through the surface below 3e-3 of the total."""

    surface, mesh, model = swell_case('rect', (1.0, 1.0), n=2, n_up=4, n_down=8, L1=3.0, L2=5.0)
    converged = surface.solve(max_iterations=30, tol=1e-4, progress=False)
    by, bz = surface.extents()
    leak = leak_of(model, mesh, ['surface_side_y', 'surface_side_z'])
    note(f"square die: {mesh.getNoN()} nodes, extents {by:.6f} {bz:.6f}, area ratio {surface.swell():.4f}, through the surface {leak:+.1e} Q")
    assert converged and abs(by / bz - 1) < 1e-6
    assert 1.0 < surface.swell() < by * bz and abs(leak) < 3e-3


def test_mesh_motion_gives_the_same_swell_with_a_valid_mesh():

    """The square die with the interior moved by a pseudo-solid solve instead of the proportional map: the same area swell within 1 %, the
    swell along y and z equal, and no element of the quarter extrudate inverted."""

    kw = dict(n=2, n_up=4, n_down=8, L1=3.0, L2=5.0)
    base = swell_case('rect', (1.0, 1.0), **kw)[0]
    base.solve(max_iterations=30, tol=1e-4, progress=False)
    surface, mesh, model = swell_case('rect', (1.0, 1.0), motion='elastic', **kw)
    converged = surface.solve(max_iterations=30, tol=1e-4, progress=False)
    by, bz = surface.extents()
    low, mean, bad = surface.motion.quality(np.array(mesh.coords))
    note(f"elastic motion: area ratio {surface.swell():.4f} (proportional {base.swell():.4f}), extents {by:.5f} {bz:.5f}, "
         f"smallest Jacobian ratio {low:.3f}, inverted {bad}")
    assert converged and bad == 0 and low > 0
    assert abs(surface.swell() / base.swell() - 1) < 0.01 and abs(by / bz - 1) < 1e-6


def test_the_surface_must_start_straight_at_the_lip():

    surface, mesh, model = swell_case('circle', 1.0, n=2, n_up=3, n_down=4, L1=2.0, L2=3.0)
    faces = [f for f in mesh.boundary_faces('surface')]
    for lip in (0.5, -0.5):
        try:
            FreeSurface3D(model, faces, lip=lip)
        except ValueError:
            continue
        raise AssertionError(f"lip = {lip} accepted")


if __name__ == "__main__":
    tests = [test_plug_flow_does_not_swell, test_round_die_against_the_axisymmetric_swell, test_square_die_is_symmetric_in_the_two_axes,
             test_mesh_motion_gives_the_same_swell_with_a_valid_mesh, test_the_surface_must_start_straight_at_the_lip]
    if len(sys.argv) > 1 and sys.argv[1] in ('circle', 'rect'):
        which = sys.argv[1]
        size = 1.0 if which == 'circle' else (1.0, float(sys.argv[2]) if len(sys.argv) > 2 else 1.0)
        surface, mesh, model = swell_case(which, size)
        note(f"{mesh.getNoN()} nodes, {mesh.getNoE()} elements, {len(surface.columns)} columns")
        ok = surface.solve(max_iterations=30, tol=1e-5)
        note(f"converged {ok}: area swell {surface.swell():.5f}, extents {surface.extents()}")
        sys.exit(0)
    failed = 0
    for t in tests:
        note(f"start {t.__name__}")
        try:
            t()
            print(f"PASS  {t.__name__}", flush=True)
        except Exception as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__} {e}", flush=True)
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
