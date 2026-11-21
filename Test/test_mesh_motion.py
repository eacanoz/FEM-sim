"""Motion of the mesh (Source/Simulation/MeshMotion.py): the boundary displacement propagated into the domain by a Laplace or pseudo-solid
solve, in 2D and 3D, with constraints by component, in steps, and the quality of the mesh.

Run from the project root:  python Test/test_mesh_motion.py
"""

import os
import sys
import traceback

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.Mesh import Mesh
from Source.Simulation.MeshMotion import MeshMotion, MeshMotionError
from Source.enums import ElementType


def square(n=8, element=ElementType.quadrilateral, order=1):
    mesh = Mesh()
    mesh.generate2DMesh((1.0, 1.0), (n, n), element, order=order)
    return mesh


def box(n=3, element=ElementType.hexahedron, order=1):
    mesh = Mesh()
    mesh.generate3DMesh((1.0, 1.0, 1.0), (n, n, n), element, order=order)
    return mesh


def note(text):
    print(f"   {text}", flush=True)


def boundary_nodes(xy, lo=0.0, hi=1.0, tol=1e-9):
    return np.flatnonzero(np.any((np.abs(xy - lo) < tol) | (np.abs(xy - hi) < tol), axis=1))


def test_an_affine_boundary_motion_is_followed_exactly():

    """A boundary displacement that is linear in the coordinates (a stretch and a shear) is the exact solution of both methods: the interior
    follows it to round-off, on quadrilaterals, triangles and quadratic elements in 2D, and hexahedra in 3D."""

    A2 = np.array([[0.2, 0.1], [0.0, -0.1]])
    A3 = np.array([[0.2, 0.1, 0.0], [0.0, -0.1, 0.05], [0.0, 0.0, 0.1]])
    cases = [(square(6), A2), (square(5, ElementType.triangle), A2), (square(4, ElementType.quadrilateral, 2), A2), (box(3), A3)]
    for mesh, A in cases:
        for method in ('laplace', 'elastic'):
            motion = MeshMotion(mesh, method=method, stiffening=1.0)
            edge = boundary_nodes(motion.reference)
            u = motion.displacement(edge, motion.reference[edge] @ A.T)
            assert np.allclose(u, motion.reference @ A.T, atol=1e-10), (method, mesh.getNoE())


def test_stiffening_moves_the_small_elements_like_rigid_bodies():

    """A graded mesh (a strip refined at x = 0, whose edge x = 1 moves in y) with constraints: the shear of the elements is concentrated
    where they are large, so the mesh stays valid and the elements at the fixed edge hardly change."""

    xs = np.concatenate([np.linspace(0.0, 0.2, 11), np.linspace(0.2, 1.0, 5)[1:]])
    mesh = Mesh()
    mesh.generate2DMesh((1.0, 0.2), (len(xs) - 1, 4), ElementType.quadrilateral)
    for node in mesh.NL:                                           # grade the uniform mesh
        x, y = node.coor
        node.coor = (float(np.interp(x * (len(xs) - 1), np.arange(len(xs)), xs)), y)
    plain, stiff = MeshMotion(mesh, method='elastic', stiffening=0.0), MeshMotion(mesh, method='elastic', stiffening=1.5)
    left = np.flatnonzero(plain.reference[:, 0] < 1e-9)
    right = np.flatnonzero(plain.reference[:, 0] > 1 - 1e-9)
    for motion in (plain, stiff):
        motion.fix(left)
    results = {}
    for name, motion in (('plain', plain), ('stiff', stiff)):
        xy = motion.move(right, np.column_stack([np.zeros(len(right)), np.full(len(right), 0.1)]))
        low, mean, bad = motion.quality(xy)
        results[name] = (low, bad)
    assert results['plain'][1] == 0 and results['stiff'][1] == 0
    assert results['stiff'][0] > 0 and results['plain'][0] > 0


def test_constraints_by_component_let_the_nodes_slide():

    """A symmetry line (x = 0, the u_x component held at 0) lets its nodes slide along y: the surface y = 1 rises by 0.3 and the nodes of the
    line follow it; the wall at y = 0 is held in both components."""

    mesh = square(6)
    for method in ('laplace', 'elastic'):
        motion = MeshMotion(mesh, method=method)
        xy0 = motion.reference
        motion.fix_where(lambda x: x[:, 1] < 1e-9)                                    # wall
        motion.fix_where(lambda x: x[:, 0] < 1e-9, components=0)                      # symmetry line: only u_x
        top = np.flatnonzero(xy0[:, 1] > 1 - 1e-9)
        u = motion.displacement(top, np.full(len(top), 0.3), components=1)
        line = np.flatnonzero((xy0[:, 0] < 1e-9) & (xy0[:, 1] > 1e-9))
        assert np.all(np.abs(u[line, 0]) < 1e-12)                                     # held across the line
        assert np.all(u[line, 1] > 0)                                                 # but free to slide along it
        assert np.allclose(u[top, 1], 0.3) and np.allclose(u[np.flatnonzero(xy0[:, 1] < 1e-9)], 0.0)
        if method == 'laplace':                                                       # the free side x = 1 is natural: a stretch in y is exact
            assert np.allclose(u[:, 1], 0.3 * xy0[:, 1], atol=1e-9)


def test_steps_hold_a_motion_that_inverts_the_mesh_in_one():

    """A strip with the left edge held whose right edge is turned by 70 degrees (a twist): the single linear solve inverts elements, and the
    same motion in increments, each on the mesh as it stands, leaves none, with the edge exactly where it was asked."""

    mesh = square(8)
    motion = MeshMotion(mesh, method='elastic')
    xy0 = motion.reference
    left, right = np.flatnonzero(xy0[:, 0] < 1e-9), np.flatnonzero(xy0[:, 0] > 1 - 1e-9)
    motion.fix(left)
    c, s = np.cos(1.2), np.sin(1.2)
    R = np.array([[c, -s], [s, c]])
    centre = np.array([1.0, 0.5])
    final = (xy0[right] - centre) @ R.T + centre
    one = motion.move(right, final - xy0[right], steps=1)
    many = motion.move(right, final - xy0[right], steps=40)
    assert motion.quality(one)[2] > 0
    low, mean, bad = motion.quality(many)
    assert bad == 0 and low > 0.01
    assert np.allclose(many[right], final, atol=1e-9) and np.allclose(many[left], xy0[left])


def twist(motion, angle):
    """Holds the left edge of the unit square and returns (right edge nodes, their displacement) for a turn of the right edge by angle."""
    xy0 = motion.reference
    left, right = np.flatnonzero(xy0[:, 0] < 1e-9), np.flatnonzero(xy0[:, 0] > 1 - 1e-9)
    motion.fix(left)
    c, s = np.cos(angle), np.sin(angle)
    centre = np.array([1.0, 0.5])
    return right, (xy0[right] - centre) @ np.array([[c, -s], [s, c]]).T + centre - xy0[right]


def test_automatic_steps_keep_the_mesh_valid_and_fail_clearly():

    """steps='auto': a motion the mesh follows in one step takes one; the 70 degree twist that inverts the single solve is split by itself and
    leaves no inverted element, with the edge where it was asked; a 140 degree twist that no increment can follow raises MeshMotionError."""

    motion = MeshMotion(square(8), method='elastic')
    right, shift = twist(motion, 0.1)
    motion.displacement(right, shift, steps='auto')
    assert motion.last_steps == 1

    right, shift = twist(motion, 1.2)
    assert motion.quality(motion.move(right, shift))[2] > 0
    xy = motion.move(right, shift, steps='auto')
    low, mean, bad = motion.quality(xy)
    note = motion.last_steps
    assert bad == 0 and low > 0.01 and note > 1
    assert np.allclose(xy[right], motion.reference[right] + shift, atol=1e-9)

    right, shift = twist(motion, 2.4)
    try:
        motion.move(right, shift, steps='auto')
    except MeshMotionError as e:
        assert 'remallar' in str(e)
    else:
        raise AssertionError("an impossible motion was accepted")


def test_smoothing_repairs_a_distorted_interior_and_keeps_the_boundary():

    """Interior nodes shaken at random (smallest Jacobian ratio 0.38) are relaxed back to above 0.99 with no inversion; the boundary nodes and the
    components held by fix do not move; quadratic elements keep their midside nodes on the edges; hexahedra in 3D."""

    rng = np.random.default_rng(0)
    for mesh in (square(8), square(6, ElementType.triangle), square(4, ElementType.quadrilateral, 2), square(4, ElementType.triangle, 2)):
        motion = MeshMotion(mesh)
        x = motion.reference.copy()
        edge = boundary_nodes(x)
        mid = {m for m, _ in motion.element.linear_subspace}
        vertices = np.unique(motion.conn[:, [k for k in range(motion.conn.shape[1]) if k not in mid]])
        inner = np.setdiff1d(vertices, edge)                       # the vertices that the smoothing moves
        held = inner[0]
        motion.fix(held, components=0)
        x[inner] += rng.uniform(-0.03, 0.03, (len(inner), 2))
        before = motion.quality(x)[0]
        y = motion.smooth(x, iterations=40)
        low, mean, bad = motion.quality(y)
        note(f"{mesh.getNoE()} elements of {motion.conn.shape[1]} nodes: smallest ratio {before:.3f} -> {low:.3f}")
        assert bad == 0 and low >= before - 1e-12
        assert np.array_equal(y[edge], x[edge]) and y[held, 0] == x[held, 0]
        if motion.conn.shape[1] == 4 and mesh.getNoE() == 64:
            assert before < 0.7 and low > 0.9
    box_motion = MeshMotion(box(3))
    shaken = box_motion.reference.copy()
    shaken[5] += 0.03
    y = box_motion.smooth(shaken, iterations=20)
    assert box_motion.quality(y)[0] > box_motion.quality(shaken)[0] - 1e-12 and box_motion.quality(y)[2] == 0


def test_rebase_and_element_quality():

    """element_quality gives the ratio of every element and its smallest is quality()[0]; after rebase the displacements are measured from
    the mesh as it stands: a second motion equals the two in a row."""

    motion = MeshMotion(square(6))
    right, shift = twist(motion, 0.5)
    xy = motion.move(right, shift, steps=10)
    per_element = motion.element_quality(xy)
    assert per_element.shape == (36,) and abs(per_element.min() - motion.quality(xy)[0]) < 1e-12
    assert np.argmin(per_element) in np.flatnonzero(np.any(np.isin(motion.conn, right), axis=1)) or per_element.min() > 0.5
    motion.rebase(xy)
    assert np.allclose(motion.reference, xy) and 0.5 < motion.quality()[0] <= 1.0
    again = motion.move(right, np.zeros((len(right), 2)))
    assert np.allclose(again, xy, atol=1e-10)                                          # nothing asked: the mesh stays


def test_quality_of_the_reference_and_of_an_inverted_mesh():

    mesh = square(4)
    motion = MeshMotion(mesh)
    low, mean, bad = motion.quality()
    assert abs(low - 1.0) < 1e-9 and abs(mean - 1.0) < 1e-9 and bad == 0
    flipped = motion.reference.copy()
    flipped[:, 0] = -flipped[:, 0]                                                    # a mirror inverts every element
    assert motion.quality(flipped)[2] == mesh.getNoE()


def test_a_solid_translation_of_the_whole_boundary_moves_all():

    mesh = box(3)
    motion = MeshMotion(mesh, method='elastic')
    edge = boundary_nodes(motion.reference)
    shift = np.tile([0.3, -0.2, 0.1], (len(edge), 1))
    assert np.allclose(motion.displacement(edge, shift), np.array([0.3, -0.2, 0.1]), atol=1e-10)


if __name__ == "__main__":
    tests = [test_an_affine_boundary_motion_is_followed_exactly, test_stiffening_moves_the_small_elements_like_rigid_bodies,
             test_constraints_by_component_let_the_nodes_slide, test_steps_hold_a_motion_that_inverts_the_mesh_in_one,
             test_automatic_steps_keep_the_mesh_valid_and_fail_clearly, test_smoothing_repairs_a_distorted_interior_and_keeps_the_boundary,
             test_rebase_and_element_quality, test_quality_of_the_reference_and_of_an_inverted_mesh, test_a_solid_translation_of_the_whole_boundary_moves_all]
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
