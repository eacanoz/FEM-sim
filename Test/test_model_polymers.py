"""Polymer processing in the model builder (Source/ModelBuilder.py, phase 6): library materials with a viscosity law, the coupled physics
'flow_heat' (viscous heating, heat carried by the flow), the inlet with a flow rate and axisymmetric geometries, against the established
application (SlitDie) and against analytic solutions.

Run from the project root:  python Test/test_model_polymers.py
"""

import json
import os
import sys
import tempfile
import traceback

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source import Cases, ModelBuilder

POLYMER = 'POLYFORT_FPP30GFC_K1079'


def case(geometry, physics, bc, material=None, settings=None, study=None, **extra):
    data = {'type': 'model', 'geometry': geometry, 'physics': {'kind': physics, **(settings or {})}, 'bc': list(bc), 'output': {'vtk': False}}
    if material:
        data['material'] = material
    if study:
        data['study'] = study
    data.update(extra)
    return data


def solve(data):
    """(results, model, mesh) of a case dictionary, run as Cases does."""
    _, params, _ = Cases.resolve(data)
    model, mesh, ctx = ModelBuilder.build(params)
    ModelBuilder.PHYSICS[ctx.kind]['solve'](model, ctx)
    results = ModelBuilder.PHYSICS[ctx.kind]['outputs'](model, ctx)
    return results, model, mesh


def fails(data, *words):
    try:
        Cases.run_case(data, dry_run=True)
    except ValueError as error:
        for word in words:
            assert word in str(error), (word, str(error))
    else:
        raise AssertionError(f"debia fallar: {data}")


def test_flow_with_heat_matches_the_slit_die():
    from Source.Applications import SlitDie

    q, T_in = 1.0e-4, 230.0
    reference = SlitDie(POLYMER, half_aperture=1.0e-3, length=20.0e-3, nx=60, ny=12, T_inlet=T_in, viscous_heating=True).solve(q)
    assert reference['converged']

    data = case({'shape': 'rectangle', 'width': 20.0e-3, 'height': 1.0e-3, 'mesh_size': 1.2e-4, 'elements': 'quadrilaterals'}, 'flow_heat',
                material={'file': POLYMER}, settings={'initial': T_in},
                bc=[{'boundary': 'left', 'type': 'inlet_flow', 'q': q}, {'boundary': 'left', 'type': 'temperature', 'value': T_in},
                    {'boundary': 'bottom', 'type': 'symmetry'}, {'boundary': 'top', 'type': 'no_slip'},
                    {'boundary': 'top', 'type': 'temperature', 'value': T_in}, {'boundary': 'right', 'type': 'outlet', 'p': 0.0}])
    results, model, _ = solve(data)

    assert model.nonlinear_converged
    # another mesh (gmsh quadrilaterals, finer across the gap than the structured one) and the same physics: the numbers agree
    assert abs(results['pressure_drop'] / reference['pressure_drop'] - 1.0) < 0.03, (results['pressure_drop'], reference['pressure_drop'])
    assert abs(float(np.max(model.sol['T'])) - reference['T_max']) < 1.0, (np.max(model.sol['T']), reference['T_max'])
    assert abs(results['flow_in_left'] / q - 1.0) < 0.02 and abs(results['flow_out_right'] / q - 1.0) < 0.02, results
    assert float(np.max(model.sol['T'])) > T_in + 0.5                              # the viscous heating warms the melt

    # without the heating the melt stays at the inlet temperature and the pressure drop is higher (it is more viscous)
    cold = case(data['geometry'], 'flow_heat', material={'file': POLYMER}, settings={'initial': T_in, 'viscous_heating': False}, bc=data['bc'])
    cold_results, cold_model, _ = solve(cold)
    assert float(np.max(cold_model.sol['T'])) < T_in + 1e-3
    assert cold_results['pressure_drop'] > results['pressure_drop']


def test_a_library_law_reaches_the_newtonian_limit():
    from Source.Material import material
    from Source.Physics.Rheology import AtTemperature

    H, L, q = 1.0e-3, 20.0e-3, 1.0e-9
    mu0 = AtTemperature(material.from_file(POLYMER).viscosity_law, 230.0).law.zero_shear(230.0)
    data = case({'shape': 'rectangle', 'width': L, 'height': H, 'mesh_size': 1.0e-4}, 'flow', material={'file': POLYMER}, settings={'temperature': 230.0},
                bc=[{'boundary': 'left', 'type': 'inlet_flow', 'q': q}, {'boundary': 'bottom', 'type': 'symmetry'},
                    {'boundary': 'top', 'type': 'no_slip'}, {'boundary': 'right', 'type': 'outlet'}])
    results, model, _ = solve(data)
    assert abs(results['pressure_drop'] / (3 * mu0 * q * L / H ** 3) - 1.0) < 0.03, (results['pressure_drop'], 3 * mu0 * q * L / H ** 3)

    # a fixed viscosity overrides the law: the Newtonian answer of that viscosity, whatever the flow rate
    fixed = case(data['geometry'], 'flow', material={'file': POLYMER, 'mu': 100.0}, bc=data['bc'][:1] + data['bc'][1:])
    fixed['bc'][0] = {'boundary': 'left', 'type': 'inlet_flow', 'q': 1.0e-4}
    results, _, _ = solve(fixed)
    assert abs(results['pressure_drop'] / (3 * 100.0 * 1.0e-4 * L / H ** 3) - 1.0) < 0.03


def test_axisymmetric_pipe_follows_poiseuille():
    R, L, Q, mu = 0.5, 3.0, 0.1, 2.0
    data = case({'shape': 'rectangle', 'width': R, 'height': L, 'mesh_size': 0.06, 'axisymmetric': True}, 'flow', material={'mu': mu},
                bc=[{'boundary': 'left', 'type': 'symmetry'}, {'boundary': 'bottom', 'type': 'inlet_flow', 'q': Q},
                    {'boundary': 'top', 'type': 'outlet'}, {'boundary': 'right', 'type': 'no_slip'}])
    results, model, mesh = solve(data)
    assert abs(results['pressure_drop'] / (8 * mu * L * Q / (np.pi * R ** 4)) - 1.0) < 0.02, results['pressure_drop']
    assert abs(results['flow_in_bottom'] / Q - 1.0) < 0.02 and abs(results['flow_out_top'] / Q - 1.0) < 0.02, results
    # the centre line velocity is twice the mean
    x, y = mesh.coords[:, 0], mesh.coords[:, 1]
    u = np.asarray(model.sol['u'])
    mean = Q / (np.pi * R ** 2)
    assert abs(u[(x < 1e-9) & (y > L - 1e-9), 1][0] / mean - 2.0) < 0.05


def test_a_channel_between_walls_has_a_symmetric_profile():
    H, L, q, mu = 0.5, 4.0, 0.4, 2.0
    data = case({'shape': 'rectangle', 'width': L, 'height': H, 'mesh_size': 0.05}, 'flow', material={'mu': mu},
                bc=[{'boundary': 'left', 'type': 'inlet_flow', 'q': q}, {'boundary': 'right', 'type': 'outlet'},
                    {'boundary': 'bottom', 'type': 'no_slip'}, {'boundary': 'top', 'type': 'no_slip'}])
    results, model, mesh = solve(data)
    assert abs(results['flow_in_left'] / q - 1.0) < 0.02 and abs(results['flow_out_right'] / q - 1.0) < 0.02, results
    assert abs(results['pressure_drop'] / (12 * mu * q * L / H ** 3) - 1.0) < 0.02, results['pressure_drop']
    x, y = mesh.coords[:, 0], mesh.coords[:, 1]
    u = np.asarray(model.sol['u'])
    inlet = x < 1e-9
    order = np.argsort(y[inlet])
    profile = u[inlet, 0][order]
    assert abs(profile[0]) < 1e-12 and abs(profile[-1]) < 1e-12 and np.allclose(profile, profile[::-1], atol=1e-9)    # zero at both walls, symmetric
    assert abs(profile.max() / (1.5 * q / H) - 1.0) < 0.02                                                              # peak = 1.5 times the mean


def test_the_material_of_a_case():
    def props(**material):
        _, params, _ = Cases.resolve(case({'shape': 'rectangle'}, 'flow_heat', material=material, bc=[{'boundary': 'left', 'type': 'temperature', 'value': 1.0}]))
        return ModelBuilder.resolve_material(params)

    properties, law, name = props(file=POLYMER)
    assert law is not None and name.startswith('POLYFORT') and properties['rho'] == 970.0 and properties['k'] == 0.22 and properties['Cp'] == 2000.0
    assert properties['mu'] > 100.0                                                       # the viscosity at rest of the law, at the initial temperature

    properties, law, _ = props(file=POLYMER, k=0.5)                                       # a property of the case wins over the file
    assert properties['k'] == 0.5 and properties['rho'] == 970.0 and law is not None

    properties, law, name = props(file=POLYMER, mu=500.0)                                 # a fixed viscosity removes the law
    assert law is None and properties['mu'] == 500.0

    properties, law, name = props()                                                       # no file: the defaults of the physics
    assert law is None and name == 'modelo' and properties == {'mu': 1.0, 'rho': 1000.0, 'Cp': 1000.0, 'k': 1.0}

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'sin_ley.json')
        json.dump({'name': 'sin ley', 'properties': {'rho': 900.0, 'k': 0.3, 'Cp': 1500.0}}, open(path, 'w'))
        try:
            props(file=path)
        except ValueError as error:
            assert 'sin ley' in str(error) and 'material.mu' in str(error), str(error)
        else:
            raise AssertionError("un material sin ley de viscosidad necesita mu")
        assert props(file=path, mu=10.0)[0] == {'mu': 10.0, 'rho': 900.0, 'Cp': 1500.0, 'k': 0.3}


def test_checks_of_the_new_features():
    channel = {'shape': 'rectangle', 'width': 1.0, 'height': 0.2}
    flow_bc = [{'boundary': 'left', 'type': 'inlet_flow', 'q': 1e-3}, {'boundary': 'right', 'type': 'outlet'}]

    fails(case(channel, 'flow', [{'boundary': 'left', 'type': 'inlet_flow'}]), 'bc[0]', 'falta q')
    fails(case(channel, 'flow', [{'boundary': 'left', 'type': 'inlet_flow', 'q': -1.0}]), 'bc[0]', 'positivo')
    fails(case(channel, 'flow', [{'boundary': 'left', 'type': 'inlet_flow', 'q': 1.0, 'p': 3.0}]), 'bc[0]', "'p'")
    fails(case(channel, 'heat', [{'boundary': 'left', 'type': 'inlet_flow', 'q': 1.0}]), 'bc[0]', 'inlet_flow', 'temperature')
    fails(case(channel, 'flow_heat', flow_bc), 'no tiene ninguna condición', 'temperatura')                 # the heat part needs a temperature
    fails(case(channel, 'flow_heat', flow_bc + [{'boundary': 'left', 'type': 'temperature', 'value': 230.0}], study={'kind': 'transient'}),
          'solo admite estudio estacionario')
    fails(case(channel, 'flow', flow_bc, material={'file': 'no_existe'}), 'material.file', 'no_existe')
    fails(case(channel, 'flow', flow_bc, material={'mu': -1.0}), 'material.mu', 'positivo')
    fails(case(channel, 'flow', flow_bc, settings={'inertia': 'si'}), 'physics.inertia', 'verdadero')
    fails(case(channel, 'heat', [{'boundary': 'left', 'type': 'temperature', 'value': 1.0}], settings={'source': 'mucho'}), 'physics.source', 'número')
    fails(case({'shape': 'disk', 'radius': 1.0, 'axisymmetric': True}, 'flow', [{'boundary': 'wall', 'type': 'no_slip'}]), 'axisymmetric', 'disk')
    fails(case({**channel, 'axisymmetric': True}, 'flow', flow_bc), "'left'", 'eje', 'symmetry')

    ok = Cases.run_case(case({**channel, 'axisymmetric': True}, 'flow', flow_bc + [{'boundary': 'left', 'type': 'symmetry'}]), dry_run=True)
    assert ok[0]['params']['geometry']['axisymmetric'] is True
    ok = Cases.run_case(case(channel, 'flow_heat', flow_bc + [{'boundary': 'left', 'type': 'temperature', 'value': 230.0}], material={'file': POLYMER}), dry_run=True)
    assert ok[0]['params']['physics']['kind'] == 'flow_heat' and ok[0]['params']['physics']['viscous_heating'] is None   # the default of its physics

    # the inlet needs a straight boundary: a circle is not
    _, params, _ = Cases.resolve(case({'shape': 'disk', 'radius': 0.5, 'mesh_size': 0.1}, 'flow',
                                      [{'boundary': 'wall', 'type': 'inlet_flow', 'q': 1.0}], material={'mu': 1.0}))
    try:
        ModelBuilder.build(params)
    except ValueError as error:
        assert 'recto' in str(error) and 'inlet_flow' in str(error), str(error)
    else:
        raise AssertionError("un borde circular no es una entrada recta")


def test_the_polymer_examples_run():
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'examples', 'casos')
    with tempfile.TemporaryDirectory() as tmp:
        die = Cases.run_case(os.path.join(root, 'dado_fundido.toml'), output=tmp)[0]['results']
        assert die['converged'] and die['material'].startswith('POLYFORT') and die['element_type'] == 'quad4'
        assert abs(die['pressure_drop'] / 1.252e6 - 1.0) < 0.03                         # the one of the slit die case of the same material and flow
        assert abs(die['flow_in_left'] / 1.0e-4 - 1.0) < 0.01 and 230.5 < die['T_max'] < 232.0
        assert os.path.exists(os.path.join(tmp, 'dado_fundido.vtu'))

        capillary = Cases.run_case(os.path.join(root, 'capilar_axisimetrico.toml'), output=tmp)[0]['results']
        assert capillary['converged'] and abs(capillary['flow_in_bottom'] / 5.9e-8 - 1.0) < 0.03
        assert abs(capillary['flow_out_top'] / capillary['flow_in_bottom'] - 1.0) < 0.01
        # the wall stress from the pressure gradient, tau_w = (R / 2) dp / L, is the viscosity of the wall times its shear rate: the order of magnitude
        tau_wall = 0.5e-3 / 2 * capillary['pressure_drop'] / 16e-3
        assert 5e4 < tau_wall < 1.2e5, tau_wall
        assert capillary['shear_rate_max'] > 600.0                                     # the wall rate is above the apparent one (shear thinning)


def test_the_new_options_are_described():
    description = ModelBuilder.describe()
    json.dumps(description)
    physics = {p['name']: p for p in description['physics']}
    assert set(physics) == {'heat', 'flow', 'flow_heat'}
    assert physics['flow_heat']['uses_law'] and physics['flow']['uses_law'] and not physics['heat']['uses_law']
    both = {t['name'] for t in physics['flow_heat']['bc_types']}
    assert both == {t['name'] for t in physics['flow']['bc_types']} | {t['name'] for t in physics['heat']['bc_types']}
    assert next(t for t in physics['flow']['bc_types'] if t['name'] == 'inlet_flow')['params'] == {'q': None}
    assert physics['flow_heat']['settings']['initial'] == 230.0 and physics['heat']['settings']['initial'] == 20.0     # each physics has its own default
    shapes = {s['name']: s for s in description['shapes']}
    assert shapes['rectangle']['axisymmetric'] and not shapes['disk']['axisymmetric']
    defaults = Cases.CASE_TYPES['model'].defaults
    assert defaults['material']['file'] is None and defaults['geometry']['axisymmetric'] is False
    assert all(value is None for key, value in defaults['physics'].items() if key != 'kind')


if __name__ == "__main__":
    tests = [test_flow_with_heat_matches_the_slit_die, test_a_library_law_reaches_the_newtonian_limit, test_axisymmetric_pipe_follows_poiseuille,
             test_a_channel_between_walls_has_a_symmetric_profile, test_the_material_of_a_case, test_checks_of_the_new_features,
             test_the_polymer_examples_run, test_the_new_options_are_described]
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
