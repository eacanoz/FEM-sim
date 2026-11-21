"""Post-processing, phase 5: the report of a model built from the same pieces as the plots (Result, Plot, Presets), with the sections its
physics needs: views in 1D/2D/3D, flow overview, evolution of a transient solution, the injection overview; model.post.report().

Run from the project root:  python Test/test_post_report.py
"""

import os
import re
import sys
import tempfile
import traceback

import matplotlib
matplotlib.use("Agg")

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from Source.Applications import InjectionCase
from Source.Pre_processing.Mesh import Mesh
from Source.core import Model
from Source.Material import material
from Source.Physics.HeatTransfer import ht
from Source.Post_processing import Viewer
from Source.Post_processing.Report import Report
from Source.enums import ElementType
from test_stokes import poiseuille

MELT = 'POLYFORT_FPP30GFC_K1079'


def heat(dim, transient=False):
    mesh = Mesh()
    if dim == 1:
        mesh.Generate_Mesh(1, 1.0, 20, ElementType.line)
    elif dim == 2:
        mesh.generate2DMesh((1.0, 1.0), (6, 6), ElementType.quadrilateral)
    else:
        mesh.generate3DMesh((1.0, 1.0, 1.0), (4, 4, 4))
    model = Model(name=f'calor{dim}d', dim=dim, mesh=mesh, mat=material('X', k=1.0, rho=1.0, Cp=1.0), psc=ht)
    model.physics.Convection = False
    model.physics.F_const = 10.0
    if dim == 1:
        model.physics.addBC_Temperature(0, 0.0)
        model.physics.addBC_Temperature(20, 0.0)
    else:
        model.physics.addBC_TemperatureEdges(mesh.boundary_edges(), 0.0)
    model.physics.initField('T', 0.0)
    if transient:
        model.solverConfiguration(Study='transient', timeScheme='BDF2', timeStep=0.05, totalTime=0.2)
    model.solve()
    return model


def headings(text):
    return re.findall(r'<h2>(.*?)</h2>', text)


def images(text):
    return text.count('data:image/png;base64,')


def test_report_of_steady_and_transient_models_in_every_dimension():
    for dim in (1, 2):
        model = heat(dim)
        with tempfile.TemporaryDirectory() as tmp:
            path = model.post.report(os.path.join(tmp, 'r.html'))
            text = open(path, encoding='utf-8').read()
        assert 'Campos en la malla' in headings(text) and 'Flujo' not in headings(text) and 'Evolucion en el tiempo' not in headings(text)
        assert images(text) == 1 and 'medida del dominio' in text and f'calor{dim}d' in text
        assert not re.search(r'(src|href)="https?://', text)

    model = heat(2, transient=True)
    with tempfile.TemporaryDirectory() as tmp:
        text = open(model.post.report(os.path.join(tmp, 'r.html'), title='Placa', subtitle='transitorio'), encoding='utf-8').read()
    assert 'Evolucion en el tiempo' in headings(text) and '<title>Placa</title>' in text and 'transitorio' in text and 'pasos' in text


def test_default_path_and_unsolved_model():
    model = heat(2)
    folder = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            path = model.post.report()
            assert os.path.basename(path) == 'calor2d_report.html' and os.path.exists(os.path.join(tmp, path))
        finally:
            os.chdir(folder)

    try:
        Report('x').add_model(Model(name='x', dim=2, mesh=model.mesh, mat=material('X', k=1.0, rho=1.0, Cp=1.0), psc=ht))
    except RuntimeError as error:
        assert 'solve' in str(error)
    else:
        raise AssertionError("an unsolved model got a report")


def test_flow_report_has_the_flow_overview_unless_fields_are_chosen():
    model, *_ = poiseuille(6)
    with tempfile.TemporaryDirectory() as tmp:
        text = open(model.post.report(os.path.join(tmp, 'a.html')), encoding='utf-8').read()
        chosen = open(model.post.report(os.path.join(tmp, 'b.html'), fields=['p']), encoding='utf-8').read()
    assert 'Flujo' in headings(text) and 'vorticidad' in text and 'Campos en la malla' not in headings(text) and images(text) == 1
    assert 'Flujo' not in headings(chosen) and 'Campos en la malla' in headings(chosen)


def test_3d_report_with_pyvista():
    if not Viewer.available():
        return
    model = heat(3)
    with tempfile.TemporaryDirectory() as tmp:
        text = open(model.post.report(os.path.join(tmp, 'r.html')), encoding='utf-8').read()
    assert 'Campo T' in headings(text) and images(text) == 1


def test_injection_report_from_the_case_and_from_the_filling():
    case = InjectionCase.plate(MELT, element_size=8e-3, fill_time=1.0)
    case.run()
    with tempfile.TemporaryDirectory() as tmp:
        text = open(case.post.report(os.path.join(tmp, 'a.html')), encoding='utf-8').read()
        alone = open(case.filling.post.report(os.path.join(tmp, 'b.html')), encoding='utf-8').read()
        report = Report('x')
        try:
            report.add_injection(heat(2))
        except TypeError:
            pass
        else:
            raise AssertionError("a model is not an injection")

    for body in (text, alone):
        assert headings(body) == ['Campos', 'Isocronas del llenado'] and images(body) == 1
        assert 'fill_time' in body and 'frozen_fraction' in body and 'fuerza de cierre' in body


if __name__ == "__main__":
    tests = [test_report_of_steady_and_transient_models_in_every_dimension, test_default_path_and_unsolved_model,
             test_flow_report_has_the_flow_overview_unless_fields_are_chosen, test_3d_report_with_pyvista,
             test_injection_report_from_the_case_and_from_the_filling]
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
