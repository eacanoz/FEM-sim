"""CAD import (STEP, IGES, BREP, STL, msh) meshed with gmsh: Source/Pre_processing/CAD.py.

Run from the project root:  python Test/test_cad_import.py
"""

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.Mesh import Mesh
from Source.Pre_processing.CAD import CADGeometry, gmsh_session

TMP = tempfile.mkdtemp()
V_BLOCK = 20.0 * 10.0 * 5.0 - np.pi * 2.0 ** 2 * 5.0        # block with a through hole (mm3)


def make_files():
    paths = {}
    with gmsh_session() as gmsh:
        occ = gmsh.model.occ
        box = occ.addBox(0, 0, 0, 20, 10, 5)
        hole = occ.addCylinder(10, 5, -1, 0, 0, 7, 2)
        occ.cut([(3, box)], [(3, hole)])
        occ.synchronize()
        for ext in ('step', 'iges', 'brep'):
            paths[ext] = os.path.join(TMP, f'block.{ext}')
            gmsh.write(paths[ext])
        gmsh.model.mesh.generate(2)
        paths['stl'] = os.path.join(TMP, 'block.stl')
        gmsh.write(paths['stl'])
    with gmsh_session() as gmsh:
        a = gmsh.model.occ.addBox(0, 0, 0, 10, 10, 10)
        b = gmsh.model.occ.addBox(10, 0, 0, 10, 10, 10)
        gmsh.model.occ.synchronize()
        paths['assembly'] = os.path.join(TMP, 'assembly.step')
        gmsh.write(paths['assembly'])
    return paths


PATHS = make_files()


def volume(mesh):
    xyz = np.array([n.coor for n in mesh.NL])
    total = 0.0
    for e in mesh.EL:
        p = xyz[[n.id for n in e.nodes[:4]]]
        total += abs(np.linalg.det(p[1:] - p[0])) / 6.0
    return total


def test_step_iges_brep_give_the_same_solid():
    for ext in ('step', 'iges', 'brep'):
        cad = CADGeometry(PATHS[ext])
        assert cad.dimension == 3 and len(cad.entities(3)) == 1
        mesh = cad.mesh(size=1.0, curvature=24)
        assert mesh.PD == 3 and mesh.element_type == 'tet4'
        assert abs(volume(mesh) - V_BLOCK) / V_BLOCK < 0.02, (ext, volume(mesh))


def test_groups_by_selector_tags_and_scale():
    cad = CADGeometry(PATHS['step'])
    groups = {'left': lambda x, y, z: x < 1e-9, 'right': lambda x, y, z: x > 20 - 1e-9}
    top = [e['tag'] for e in cad.entities(2) if abs(e['center'][2] - 5) < 1e-9]
    mesh = cad.mesh(size=1.5, groups={'left': groups['left'], 'right': groups['right'], 'top': top}, scale=1e-3)
    xyz = np.array([n.coor for n in mesh.NL])
    assert xyz[:, 0].max() < 20.0001e-3 and xyz[:, 0].max() > 19.99e-3          # mm -> m
    for name, plane in (('left', lambda p: abs(p[:, 0]) < 1e-12), ('right', lambda p: abs(p[:, 0] - 20e-3) < 1e-12),
                        ('top', lambda p: abs(p[:, 2] - 5e-3) < 1e-12)):
        faces = mesh.groups[name]
        assert len(faces) > 0
        assert all(plane(xyz[list(f)]).all() for f in faces), name
    assert len(mesh.boundary_faces('left')) == len(mesh.groups['left'])


def test_empty_group_and_unknown_tag_are_errors():
    cad = CADGeometry(PATHS['step'])
    for bad in ({'nada': lambda x, y, z: x > 1e6}, {'mal': [999]}):
        try:
            cad.mesh(size=2.0, groups=bad)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")


def test_surface_mesh_and_quadratic_order():
    cad = CADGeometry(PATHS['step'])
    surf = cad.mesh(size=2.0, dim=2)
    assert surf.PD == 2 and surf.element_type == 'tri3' and np.array([n.coor for n in surf.NL]).shape[1] == 3
    quad = cad.mesh(size=3.0, order=2)
    assert quad.element_type == 'tet10'


def test_stl_is_remeshed_into_a_volume_and_kept_as_is():
    cad = CADGeometry(PATHS['stl'])
    assert cad.kind == 'stl'
    mesh = cad.mesh(size=1.5, dim=3)
    assert mesh.element_type == 'tet4' and abs(volume(mesh) - V_BLOCK) / V_BLOCK < 0.05, volume(mesh)
    kept = CADGeometry(PATHS['stl'], remesh=False).mesh(dim=2)
    assert kept.element_type == 'tri3' and kept.NoE > 100


def test_assembly_is_fragmented_conformally_and_msh_round_trip():
    cad = CADGeometry(PATHS['assembly'])
    assert len(cad.entities(3)) == 2
    out = os.path.join(TMP, 'assembly.msh')
    mesh = cad.mesh(size=4.0, groups={'interface': lambda x, y, z: abs(x - 10) < 1e-9}, write=out)
    assert abs(volume(mesh) - 2000.0) < 1e-6
    # shared interface: nodes of the interface face are not duplicated (one conformal mesh)
    xyz = np.array([n.coor for n in mesh.NL])
    rounded = {tuple(np.round(p, 9)) for p in xyz}
    assert len(rounded) == len(xyz)
    again = Mesh.from_cad(out)
    assert again.NoE == mesh.NoE and 'interface' in again.groups


def test_unsupported_and_missing_files():
    for name, exc in (('pieza.sldprt', ValueError), ('pieza.xyz', ValueError), ('nope.step', FileNotFoundError)):
        try:
            CADGeometry(os.path.join(TMP, name))
        except exc:
            pass
        else:
            raise AssertionError(name)


if __name__ == "__main__":
    tests = [test_step_iges_brep_give_the_same_solid, test_groups_by_selector_tags_and_scale,
             test_empty_group_and_unknown_tag_are_errors, test_surface_mesh_and_quadratic_order,
             test_stl_is_remeshed_into_a_volume_and_kept_as_is, test_assembly_is_fragmented_conformally_and_msh_round_trip,
             test_unsupported_and_missing_files]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:
            import traceback
            traceback.print_exc()
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
