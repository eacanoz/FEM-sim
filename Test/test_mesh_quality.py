"""Shape quality of the elements (Source/Pre_processing/Quality.py): the scaled Jacobian and the aspect ratio, 2D and 3D, against the values of
elementary geometry, against the 2D measure of Remesh, and what the Jacobian ratio of MeshMotion does not see.

Run from the project root:  python Test/test_mesh_quality.py
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.Mesh import Mesh
from Source.Pre_processing.Quality import shape_quality
from Source.Pre_processing.Remesh import scaled_jacobian
from Source.Simulation.MeshMotion import MeshMotion
from Source.enums import ElementType


def transformed(mesh, matrix):
    for node in mesh.NL:
        node.coor = tuple(np.asarray(matrix) @ np.asarray(node.coor, dtype=float))
    return mesh


def box(n, element, size=(1.0, 1.0, 1.0), order=1):
    mesh = Mesh()
    mesh.generate3DMesh(size, n, element, order)
    return mesh


def plane(n, element, size=(1.0, 1.0), order=1):
    mesh = Mesh()
    mesh.generate2DMesh(size, n, element, order=order)
    return mesh


def test_two_dimensional_measure_agrees_with_the_one_of_remesh():

    """On distorted triangles and quadrilaterals (linear and quadratic) the smallest sine of the vertex angles of Remesh.scaled_jacobian."""

    rng = np.random.default_rng(1)
    for element in (ElementType.triangle, ElementType.quadrilateral):
        for order in (1, 2):
            mesh = plane((6, 5), element, (2.0, 1.0), order)
            for node in mesh.NL:
                node.coor = tuple(np.array(node.coor[:2]) + 0.06 * rng.uniform(-1, 1, 2))
            ours = shape_quality(mesh)['scaled_jacobian']
            reference = scaled_jacobian(mesh)
            assert np.max(np.abs(ours - reference)) < 1e-13, (element, order)


def test_values_of_elementary_geometry():

    # unit square and cube: 1, and the aspect ratio of a box is its longest side over its shortest
    for element, n in ((ElementType.quadrilateral, (2, 2)), ):
        q = shape_quality(plane(n, element))
        assert np.allclose(q['scaled_jacobian'], 1.0) and np.allclose(q['aspect_ratio'], 1.0)
    q = shape_quality(box((2, 2, 2), ElementType.hexahedron))
    assert np.allclose(q['scaled_jacobian'], 1.0) and np.allclose(q['aspect_ratio'], 1.0)
    q = shape_quality(box((1, 1, 1), ElementType.hexahedron, (1.0, 2.0, 4.0)))
    assert np.allclose(q['aspect_ratio'], 4.0) and np.allclose(q['scaled_jacobian'], 1.0)

    # a regular tetrahedron: sqrt(1 - 3 c^2 + 2 c^3) with c = cos 60 degrees = 1/2 at each vertex, 1 / sqrt(2); an equilateral triangle: sin 60
    regular = np.array([[1.0, 1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, -1.0], [-1.0, -1.0, 1.0]])      # right-handed
    one = Mesh()
    one.generate3DMesh((1.0, 1.0, 1.0), (1, 1, 1), ElementType.tetrahedron, 1)
    conn = np.array(one.conn)
    first = conn[0]
    for k, node_id in enumerate(first):
        one.NL[int(node_id)].coor = tuple(regular[k])
    quality = shape_quality(one, np.array([n.coor for n in one.NL]))
    assert abs(quality['scaled_jacobian'][0] - np.sqrt(0.5)) < 1e-14 and abs(quality['aspect_ratio'][0] - 1.0) < 1e-14

    # a quadrilateral sheared by an angle theta: sin(theta); a hexahedron too
    theta = np.radians(50.0)
    shear = np.array([[1.0, np.cos(theta), 0.0], [0.0, np.sin(theta), 0.0], [0.0, 0.0, 1.0]])
    q = shape_quality(transformed(box((2, 2, 2), ElementType.hexahedron), shear))
    assert np.allclose(q['scaled_jacobian'], np.sin(theta))
    q = shape_quality(transformed(plane((3, 3), ElementType.quadrilateral), shear[:2, :2]))
    assert np.allclose(q['scaled_jacobian'], np.sin(theta))


def test_quadratic_elements_give_the_values_of_their_vertices():

    for element, n in ((ElementType.hexahedron, (2, 2, 2)), (ElementType.tetrahedron, (2, 2, 2))):
        shear = np.array([[1.0, 0.4, 0.0], [0.0, 1.0, 0.2], [0.0, 0.0, 1.0]])
        linear = shape_quality(transformed(box(n, element, order=1), shear))
        quadratic = shape_quality(transformed(box(n, element, order=2), shear))
        assert np.allclose(np.sort(linear['scaled_jacobian']), np.sort(quadratic['scaled_jacobian']))
        assert np.allclose(np.sort(linear['aspect_ratio']), np.sort(quadratic['aspect_ratio']))


def test_inverted_and_degenerate_elements():

    mesh = plane((1, 1), ElementType.quadrilateral)
    transformed(mesh, np.diag([1.0, -1.0]))                       # a mirror inverts the orientation
    assert shape_quality(mesh)['scaled_jacobian'][0] < -0.99
    mesh = plane((1, 1), ElementType.quadrilateral)
    transformed(mesh, np.diag([1.0, 0.0]))                        # flat
    assert abs(shape_quality(mesh)['scaled_jacobian'][0]) < 1e-12 and not np.isfinite(shape_quality(mesh)['aspect_ratio'][0])


def test_a_shear_keeps_the_jacobian_ratio_and_closes_the_angles():

    """The affine shear x -> x + s y keeps every element's Jacobian (ratio 1, mesh 'perfect' for MeshMotion.quality) and takes the angles to
    atan(1 / s): the shape measure sees what the ratio does not."""

    mesh = plane((4, 4), ElementType.quadrilateral)
    motion = MeshMotion(mesh)
    s = 8.0
    sheared = np.array([[n.coor[0] + s * n.coor[1], n.coor[1]] for n in mesh.NL])
    smallest, mean, inverted = motion.quality(sheared)
    shape = shape_quality(mesh, sheared)
    expected = np.sin(np.arctan2(1.0, s))
    print(f"   cizalla s = 8: razon del jacobiano {smallest:.3f}, jacobiano escalado {shape['scaled_jacobian'].min():.4f} "
          f"(sen del angulo {expected:.4f}), razon de aspecto {shape['aspect_ratio'].max():.2f}")
    assert abs(smallest - 1.0) < 1e-12 and inverted == 0
    assert abs(shape['scaled_jacobian'].min() - expected) < 1e-12 and shape['scaled_jacobian'].min() < 0.13

    report = motion.shape_quality(sheared)
    assert abs(report['scaled_jacobian'].min() - expected) < 1e-12


def test_the_stiffness_of_the_mesh_motion_is_assembled_by_blocks():

    """The element matrices of a hex27 are 81 x 81 (52 kB): all at once, a mesh of 20 000 elements needs a gigabyte for them alone. By blocks
    the matrix is the same and the peak memory follows the block."""

    import tracemalloc
    mesh = box((8, 8, 8), ElementType.hexahedron, (1.0, 1.0, 1.0), order=2)
    for node in mesh.NL:                                                      # a mild distortion, so that the elements differ
        x, y, z = node.coor
        node.coor = (x + 0.05 * np.sin(3 * y), y + 0.05 * np.sin(3 * z), z + 0.05 * np.sin(3 * x))
    coords = np.array([n.coor for n in mesh.NL])
    peaks = {}
    matrices = {}

    for method in ('elastic', 'laplace'):
        motion = MeshMotion(mesh, method=method)
        for chunk in (len(mesh.conn), 64):
            tracemalloc.start()
            matrices[chunk] = motion._stiffness(coords, chunk=chunk)
            peaks[(method, chunk)] = tracemalloc.get_traced_memory()[1] / 2 ** 20
            tracemalloc.stop()
        assert abs(matrices[len(mesh.conn)] - matrices[64]).max() < 1e-12 * abs(matrices[64]).max(), method

    print(f"   pico de memoria (MB) con todos los elementos de una vez y por bloques de 64: "
          + ", ".join(f"{m}: {peaks[(m, len(mesh.conn))]:.0f} -> {peaks[(m, 64)]:.0f}" for m in ('elastic', 'laplace')))
    for method in ('elastic', 'laplace'):
        assert peaks[(method, 64)] < peaks[(method, len(mesh.conn))] / 3.0, method


if __name__ == "__main__":
    tests = [test_two_dimensional_measure_agrees_with_the_one_of_remesh, test_values_of_elementary_geometry,
             test_quadratic_elements_give_the_values_of_their_vertices, test_inverted_and_degenerate_elements,
             test_a_shear_keeps_the_jacobian_ratio_and_closes_the_angles, test_the_stiffness_of_the_mesh_motion_is_assembled_by_blocks]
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
