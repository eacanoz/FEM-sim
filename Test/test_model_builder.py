"""Models described as data (Source/ModelBuilder.py, case type 'model'): shapes meshed with gmsh and their named boundaries, heat (steady and
transient) and flow against analytic solutions, the checks of a case before solving, .msh files, and the case type inside Cases and the CLI.

Run from the project root:  python Test/test_model_builder.py
"""

import json
import os
import sys
import tempfile
import traceback

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source import Cases, ModelBuilder
from Source.cli import main


def case(geometry, physics='heat', bc=(), study=None, material=None, settings=None, **extra):
    data = {'type': 'model', 'geometry': geometry, 'physics': {'kind': physics, **(settings or {})}, 'bc': list(bc), 'output': {'vtk': False}}
    if material:
        data['material'] = material
    if study:
        data['study'] = study
    data.update(extra)
    return data


def solve(data):
    """(model, mesh) of a case dictionary, solved."""
    _, params, _ = Cases.resolve(data)
    model, mesh, _ = ModelBuilder.build(params)
    model.solve()
    return model, mesh


def xy(mesh):
    return np.array([n.coor for n in mesh.NL])


def fails(data, *words):
    try:
        Cases.run_case(data, dry_run=True)
    except ValueError as error:
        for word in words:
            assert word in str(error), (word, str(error))
    else:
        raise AssertionError(f"debia fallar: {data}")


def test_shapes_and_their_boundaries():
    expected = {
        'rectangle': ({'width': 2.0, 'height': 1.0}, 2.0, ['left', 'right', 'bottom', 'top']),
        'rectangle_with_hole': ({'width': 2.0, 'height': 1.0, 'hole_radius': 0.25}, 2.0 - np.pi * 0.25 ** 2, ['bottom', 'hole', 'left', 'right', 'top']),
        'annulus': ({'inner_radius': 0.5, 'outer_radius': 1.0}, np.pi * (1.0 - 0.25), ['inner', 'outer']),
        'disk': ({'radius': 0.5}, np.pi * 0.25, ['wall']),
    }
    for shape, (params, area, groups) in expected.items():
        mesh = ModelBuilder.make_mesh({**ModelBuilder.geometry_defaults(), 'shape': shape, 'mesh_size': 0.05, **params})
        assert sorted(mesh.groups) == sorted(groups), (shape, sorted(mesh.groups))
        assert sorted(ModelBuilder.boundaries_of({'shape': shape})) == sorted(groups)
        x = xy(mesh)
        total = 0.0
        for element in mesh.EL:
            p = np.array([n.coor for n in element.nodes])
            total += abs(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])) / 2
        assert abs(total - area) < 0.01 * area, (shape, total, area)             # the polygon of a circle is a little smaller
        for name, edges in mesh.groups.items():
            assert len(edges) > 0, (shape, name)

    # the sides are where they should be
    mesh = ModelBuilder.make_mesh({**ModelBuilder.geometry_defaults(), 'shape': 'rectangle', 'width': 2.0, 'height': 1.0})
    x = xy(mesh)
    for name, test in (('left', lambda p: abs(p[0]) < 1e-9), ('right', lambda p: abs(p[0] - 2) < 1e-9),
                       ('bottom', lambda p: abs(p[1]) < 1e-9), ('top', lambda p: abs(p[1] - 1) < 1e-9)):
        assert all(test(x[i]) for edge in mesh.groups[name] for i in edge), name

    quads = ModelBuilder.make_mesh({**ModelBuilder.geometry_defaults(), 'shape': 'rectangle', 'elements': 'quadrilaterals', 'mesh_size': 0.1})
    assert quads.element_type == 'quad4' and len(quads.groups['left']) > 0


def test_quadrilateral_meshes_are_always_of_one_element_type():
    # a coarse size in a thin gap leaves triangles after the recombination: the mesh is rebuilt by subdivision, always pure quadrilaterals
    for geometry in ({'shape': 'rectangle', 'width': 20e-3, 'height': 1e-3, 'mesh_size': 4e-4},
                     {'shape': 'rectangle', 'width': 1.0, 'height': 0.1, 'mesh_size': 0.08},
                     {'shape': 'disk', 'radius': 0.5, 'mesh_size': 0.4},
                     {'shape': 'rectangle_with_hole', 'width': 1.0, 'height': 1.0, 'hole_radius': 0.3, 'mesh_size': 0.3}):
        mesh = ModelBuilder.make_mesh({**ModelBuilder.geometry_defaults(), 'elements': 'quadrilaterals', **geometry})
        assert mesh.element_type == 'quad4', geometry
        assert all(len(e.nodes) == 4 for e in mesh.EL) and mesh.getNoE() > 4, geometry
        assert all(len(edges) > 0 for edges in mesh.groups.values()), geometry


def test_heat_in_a_bar_is_linear():
    data = case({'shape': 'rectangle', 'width': 2.0, 'height': 0.5, 'mesh_size': 0.2},
                bc=[{'boundary': 'left', 'type': 'temperature', 'value': 100.0}, {'boundary': 'right', 'type': 'temperature', 'value': 20.0}])
    model, mesh = solve(data)
    T = np.asarray(model.sol['T'])
    assert np.max(np.abs(T - (100.0 - 40.0 * xy(mesh)[:, 0]))) < 1e-8             # insulated top and bottom: only x varies


def test_heat_in_an_annulus_is_logarithmic():
    data = case({'shape': 'annulus', 'inner_radius': 0.5, 'outer_radius': 1.0, 'mesh_size': 0.04},
                bc=[{'boundary': 'inner', 'type': 'temperature', 'value': 100.0}, {'boundary': 'outer', 'type': 'temperature', 'value': 20.0}])
    model, mesh = solve(data)
    r = np.hypot(*xy(mesh).T)
    exact = 100.0 + (20.0 - 100.0) * np.log(r / 0.5) / np.log(2.0)
    assert np.max(np.abs(np.asarray(model.sol['T']) - exact)) < 1.0, np.max(np.abs(np.asarray(model.sol['T']) - exact))


def test_heat_flux_source_and_convection_balance():
    # a bar with a source Q, one end at T0 and the other insulated: T = T0 + Q (2 L x - x^2) / (2 k); the error of the triangles falls as h^2
    L, Q, k = 1.0, 500.0, 2.0
    errors = {}
    for size in (0.1, 0.025):
        data = case({'shape': 'rectangle', 'width': L, 'height': 0.2, 'mesh_size': size}, material={'k': k},
                    settings={'source': Q}, bc=[{'boundary': 'left', 'type': 'temperature', 'value': 30.0}])
        model, mesh = solve(data)
        x = xy(mesh)[:, 0]
        errors[size] = np.max(np.abs(np.asarray(model.sol['T']) - (30.0 + Q * (2 * L * x - x ** 2) / (2 * k))))
    assert errors[0.1] < 0.15 and errors[0.025] < errors[0.1] / 4, errors

    # flux and convection: the outgoing flux h (T - T_ext) at the right end equals the flux that goes in on the left (q = -k dT/dx = -qin)
    data = case({'shape': 'rectangle', 'width': 1.0, 'height': 0.2, 'mesh_size': 0.1}, material={'k': 4.0},
                bc=[{'boundary': 'left', 'type': 'flux', 'value': -200.0},
                    {'boundary': 'right', 'type': 'convection', 'h': 50.0, 'T_ext': 20.0}])
    model, mesh = solve(data)
    T = np.asarray(model.sol['T'])
    right = xy(mesh)[:, 0] > 1 - 1e-9
    assert abs(50.0 * (T[right].mean() - 20.0) - 200.0) < 1e-6                     # 200 W/m2 in, 200 W/m2 out


def test_a_plate_with_a_hole_runs_and_is_bounded():
    data = case({'shape': 'rectangle_with_hole', 'width': 2.0, 'height': 2.0, 'hole_radius': 0.4, 'mesh_size': 0.1},
                bc=[{'boundary': 'hole', 'type': 'temperature', 'value': 150.0},
                    {'boundary': 'left', 'type': 'convection', 'h': 10.0, 'T_ext': 25.0},
                    {'boundary': 'right', 'type': 'radiation', 'emissivity': 0.8, 'T_ext': 25.0}])
    model, _ = solve(data)
    T = np.asarray(model.sol['T'])
    assert 25.0 - 1e-6 <= T.min() and T.max() <= 150.0 + 1e-6 and T.max() > 149.0


def test_transient_heat_reaches_the_steady_state():
    data = case({'shape': 'rectangle', 'width': 1.0, 'height': 0.2, 'mesh_size': 0.1}, material={'k': 1.0, 'rho': 1.0, 'Cp': 1.0},
                settings={'initial': 0.0}, study={'kind': 'transient', 'total_time': 4.0, 'time_step': 0.05},
                bc=[{'boundary': 'left', 'type': 'temperature', 'value': 100.0}, {'boundary': 'right', 'type': 'temperature', 'value': 0.0}])
    model, mesh = solve(data)
    T = np.asarray(model.sol['T'])
    assert T.shape[1] == len(model.timeVector) and abs(model.timeVector[-1] - 4.0) < 1e-9
    x = xy(mesh)[:, 0]
    assert np.max(np.abs(T[:, -1] - 100.0 * (1 - x))) < 1e-3                        # diffusion time L^2 / (pi^2 alpha) = 0.1
    assert np.max(np.abs(T[:, 0])) == 100.0 or np.all(T[x > 0.5, 0] == 0)            # it starts from the initial state
    assert np.all(np.diff(T[x == x[np.argmin(np.abs(x - 0.5))], :].mean(axis=0)) >= -1e-9)    # the middle only warms up


def test_flow_in_a_channel_conserves_the_flow_rate():
    H, L, U = 0.5, 4.0, 1.0
    data = case({'shape': 'rectangle', 'width': L, 'height': H, 'mesh_size': 0.06}, physics='flow', material={'mu': 2.0},
                bc=[{'boundary': 'left', 'type': 'velocity', 'ux': U, 'uy': 0.0}, {'boundary': 'right', 'type': 'outlet', 'p': 0.0},
                    {'boundary': 'bottom', 'type': 'no_slip'}, {'boundary': 'top', 'type': 'no_slip'}])
    model, mesh = solve(data)
    q_in = -model.physics.flowRate(mesh.boundary_edges('left'))
    q_out = model.physics.flowRate(mesh.boundary_edges('right'))
    # the corners of the inlet touch the walls and keep u = 0: the discrete inlet profile is a trapezoid, a bit below U H
    assert 0.85 * U * H < q_in <= U * H and abs(q_out - q_in) < 5e-3 * q_in, (q_in, q_out)
    x, y = xy(mesh).T
    p = np.asarray(model.sol['p'])
    u = np.asarray(model.sol['u'])
    mean = q_out / H
    assert abs(u[x > L - 1e-9, 0].max() / mean - 1.5) < 0.03                      # developed Poiseuille: u_max = 1.5 times the mean
    # pressure gradient of the developed flow, dp/dx = -12 mu (mean) / H^2, plus the entrance region (5 % measured)
    assert abs(p[x < 1e-9].mean() / L / (12 * 2.0 * mean / H ** 2) - 1.0) < 0.1
    assert p[x < 1e-9].mean() > 0 and abs(p[x > L - 1e-9].mean()) < 0.01 * p[x < 1e-9].mean()    # the outlet at p = 0 is a weak condition: 0.2 % measured


def test_checks_name_the_condition():
    geometry = {'shape': 'rectangle', 'width': 1.0, 'height': 1.0}
    base = [{'boundary': 'left', 'type': 'temperature', 'value': 1.0}]
    fails(case(geometry, bc=[{'boundary': 'izquierda', 'type': 'temperature', 'value': 1.0}]), 'bc[0]', "'izquierda'", 'left')
    fails(case(geometry, bc=[{'boundary': 'left', 'type': 'magia', 'value': 1.0}]), 'bc[0]', 'magia', 'temperature')
    fails(case(geometry, bc=[{'boundary': 'left', 'type': 'convection', 'h': 5.0}]), 'bc[0]', 'T_ext')
    fails(case(geometry, bc=[{'boundary': 'left', 'type': 'temperature', 'value': 1.0, 'h': 5.0}]), 'bc[0]', "'h'")
    fails(case(geometry, bc=[{'boundary': 'left', 'type': 'temperature', 'value': 'caliente'}]), 'bc[0]', 'value', 'número')
    fails(case(geometry, bc=[{'boundary': 'left', 'type': 'temperature', 'value': 1.0, 'color': 3}]), 'bc[0].color')
    fails(case(geometry, bc=[{'type': 'temperature', 'value': 1.0}]), 'bc[0].boundary')
    fails(case(geometry, bc=[{'boundary': 'left', 'type': 'flux', 'value': 5.0}]), 'no tiene ninguna condición', 'temperatura')
    fails(case(geometry, bc=[{'boundary': 'left', 'type': 'no_slip'}]), 'bc[0]', 'no_slip', 'heat')
    fails(case(geometry, bc=base, study={'kind': 'transient', 'total_time': 1.0, 'time_step': 2.0}), 'time_step')
    fails(case(geometry, bc=base, study={'kind': 'estacionario'}), 'study.kind')
    fails(case(geometry, physics='flow', bc=[{'boundary': 'left', 'type': 'no_slip'}], study={'kind': 'transient'}), 'solo admite estudio estacionario')
    fails(case(geometry, physics='plasma', bc=base), "physics.kind 'plasma'")
    fails(case({**geometry, 'shape': 'hexagono'}, bc=base), "'hexagono'")
    fails(case({**geometry, 'shape': 'rectangle', 'width': -1.0}, bc=base), 'width')
    fails(case({'shape': 'rectangle_with_hole', 'width': 1.0, 'height': 1.0, 'hole_radius': 0.6}, bc=base), 'orificio')
    fails(case({'shape': 'annulus', 'inner_radius': 2.0, 'outer_radius': 1.0}, bc=base), 'inner_radius')
    fails(case({**geometry, 'mesh_size': 0.0}, bc=base), 'mesh_size')
    fails(case({'shape': 'file'}, bc=base), 'geometry.file')

    ok = Cases.run_case(case(geometry, bc=base + [{'boundary': 'right', 'type': 'convection', 'h': 5.0, 'T_ext': 20.0}]), dry_run=True)
    assert [b['type'] for b in ok[0]['params']['bc']] == ['temperature', 'convection']
    flow = Cases.run_case(case(geometry, physics='flow', bc=[{'boundary': 'right', 'type': 'outlet'}]), dry_run=True)
    assert flow[0]['params']['bc'][0]['p'] == 0.0                                  # the default of the outlet pressure


def test_msh_files_are_read_with_their_groups():
    import gmsh
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'cuadrado.msh')
        gmsh.initialize()
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.model.add('c')
        surface = gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
        gmsh.model.occ.synchronize()
        lines = [tag for _, tag in gmsh.model.getBoundary([(2, surface)], oriented=False)]
        gmsh.model.addPhysicalGroup(1, lines[:2], name='frio')
        gmsh.model.addPhysicalGroup(1, lines[2:], name='caliente')
        gmsh.model.addPhysicalGroup(2, [surface], name='dominio')
        gmsh.option.setNumber('Mesh.MeshSizeMax', 0.2)
        gmsh.model.mesh.generate(2)
        gmsh.write(path)
        gmsh.finalize()

        data = case({'shape': 'file', 'file': path},
                    bc=[{'boundary': 'frio', 'type': 'temperature', 'value': 0.0}, {'boundary': 'caliente', 'type': 'temperature', 'value': 10.0}])
        model, mesh = solve(data)
        assert sorted(mesh.groups) == ['caliente', 'frio']
        T = np.asarray(model.sol['T'])
        assert T.min() >= -1e-9 and T.max() <= 10.0 + 1e-9

        # a file by its name in the folder of uploads, and a boundary that the file does not have
        os.environ['FEMSIM_UPLOADS'] = tmp
        try:
            _, params, _ = Cases.resolve(case({'shape': 'file', 'file': 'cuadrado.msh'},
                                              bc=[{'boundary': 'frio', 'type': 'temperature', 'value': 0.0}]))
            model, _, _ = ModelBuilder.build(params)
            _, params, _ = Cases.resolve(case({'shape': 'file', 'file': 'cuadrado.msh'}, bc=[{'boundary': 'nada', 'type': 'temperature', 'value': 0.0}]))
            try:
                ModelBuilder.build(params)
            except ValueError as error:
                assert "'nada'" in str(error) and 'frio' in str(error), str(error)
            else:
                raise AssertionError("un borde que el archivo no tiene")
            try:
                ModelBuilder.read_file('falta.msh')
            except ValueError as error:
                assert 'falta.msh' in str(error)
            else:
                raise AssertionError("archivo inexistente")
        finally:
            del os.environ['FEMSIM_UPLOADS']


def test_case_type_end_to_end_and_command_line():
    with tempfile.TemporaryDirectory() as tmp:
        text = """
type = "model"
name = "barra"
[geometry]
shape = "rectangle"
width = 2.0
height = 0.5
mesh_size = 0.25
[physics]
kind = "heat"
[[bc]]
boundary = "left"
type = "temperature"
value = 100.0
[[bc]]
boundary = "right"
type = "temperature"
value = 20.0
[output]
vtk = true
"""
        path = os.path.join(tmp, 'barra.toml')
        open(path, 'w', encoding='utf-8').write(text)
        out = os.path.join(tmp, 'res')
        assert main([path, '-q', '-o', out]) == 0

        saved = json.load(open(os.path.join(out, 'barra_results.json'), encoding='utf-8'))
        results = saved['results']
        assert results['physics'] == 'heat' and results['nodes'] > 10 and results['element_type'] == 'tri3'
        assert abs(results['T_max'] - 100.0) < 1e-8 and abs(results['T_min'] - 20.0) < 1e-8
        assert saved['params']['bc'][1]['value'] == 20.0 and os.path.exists(os.path.join(out, 'barra.vtu'))

        # the VTU is what the viewer of the interface reads
        from femsim.server import meshview
        view = meshview.mesh_json(os.path.join(out, 'barra.vtu'))
        assert view['dim'] == 2 and [f['name'] for f in view['fields']] == ['T']

        assert main([path, '--dry-run']) == 0
        assert main([path, '--dry-run', '--set', 'geometry.mesh_size=-1']) == 2

        types = Cases.CASE_TYPES['model']
        assert types.builder == 'model' and 'bc' in types.lists


def test_describe_is_plain_data():
    description = ModelBuilder.describe()
    json.dumps(description)
    assert [s['name'] for s in description['shapes']] == ['rectangle', 'rectangle_with_hole', 'annulus', 'disk']
    heat = next(p for p in description['physics'] if p['name'] == 'heat')
    assert [t['name'] for t in heat['bc_types']] == ['temperature', 'flux', 'convection', 'radiation'] and heat['transient']
    assert next(t for t in heat['bc_types'] if t['name'] == 'convection')['params'] == {'h': None, 'T_ext': None}
    assert description['study']['kind'] == 'steady'


if __name__ == "__main__":
    tests = [test_shapes_and_their_boundaries, test_quadrilateral_meshes_are_always_of_one_element_type, test_heat_in_a_bar_is_linear, test_heat_in_an_annulus_is_logarithmic,
             test_heat_flux_source_and_convection_balance, test_a_plate_with_a_hole_runs_and_is_bounded, test_transient_heat_reaches_the_steady_state,
             test_flow_in_a_channel_conserves_the_flow_rate, test_checks_name_the_condition, test_msh_files_are_read_with_their_groups,
             test_case_type_end_to_end_and_command_line, test_describe_is_plain_data]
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
