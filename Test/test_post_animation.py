"""Post-processing, phase 3: GIF/MP4 animation of transient solutions in 1D, 2D (Q4, axisymmetric) and 3D (pyvista).

Run from the project root:  python Test/test_post_animation.py
"""

import os
import sys
import tempfile
import traceback
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Pre_processing.Mesh import Mesh
from Source.core import Model
from Source.Material import material
from Source.Physics.HeatTransfer import ht
from Source.Post_processing import Viewer
from Source.Post_processing.Animation import animate, write_frames
from Source.enums import ElementType


def transient(mesh, scalar=True, axisymmetric=False, times=(0.0, 1.0, 2.0, 3.0)):
    n = len(mesh.coords)
    base = mesh.coords[:, 0] + 0.1
    series = np.stack([k * base for k in range(1, len(times) + 1)], axis=-1)            # (nodes, steps), growing with time
    if not scalar:
        series = np.stack([series, 0.5 * series], axis=1)                                 # (nodes, 2, steps)
    return SimpleNamespace(sol={'T': series}, mesh=mesh, timeVector=np.array(times), axisymmetric=axisymmetric)


def box(element=ElementType.quadrilateral):
    mesh = Mesh()
    mesh.generate2DMesh((1.0, 1.0), (5, 5), element)
    return mesh


def gif_info(path):
    with Image.open(path) as image:
        return image.n_frames, image.size, image.info.get('duration')


def test_gif_2d_has_one_frame_per_step_and_the_requested_speed():
    source = transient(box())
    with tempfile.TemporaryDirectory() as tmp:
        path = animate(source, 'T', os.path.join(tmp, 'a', 'T.gif'), fps=5)               # the folder is created
        frames, size, duration = gif_info(path)
        assert frames == 4 and size == (600, 450) and duration == 200

        assert gif_info(animate(source, 'T', os.path.join(tmp, 'b.gif'), every=2))[0] == 2
        assert gif_info(animate(source, 'T', os.path.join(tmp, 'c.gif'), steps=[0, -1], title='t = {t:.1f} ({step})'))[0] == 2
        assert gif_info(animate(transient(box(), axisymmetric=True), 'T', os.path.join(tmp, 'd.gif')))[0] == 4
        assert gif_info(animate(transient(box(ElementType.triangle), scalar=False), 'T', os.path.join(tmp, 'e.gif'),
                                component=0))[0] == 4                                     # a vector component


def test_fixed_range_keeps_the_same_scale_in_every_frame():
    source = transient(box())
    with tempfile.TemporaryDirectory() as tmp:
        fixed, free = os.path.join(tmp, 'f.gif'), os.path.join(tmp, 'g.gif')
        animate(source, 'T', fixed, steps=[0, -1], dpi=50)
        animate(source, 'T', free, steps=[0, -1], dpi=50, fixed_range=False)

        def first_frame(path):
            with Image.open(path) as image:
                image.seek(0)
                return np.asarray(image.convert('RGB'), dtype=int)

        # the first frame is the dim one: with the common scale it is low on the color map; scaled by itself it spans all of it
        assert np.abs(first_frame(fixed) - first_frame(free)).sum() > 0


def test_gif_1d():
    mesh = Mesh()
    mesh.Generate_Mesh(1, 1.0, 10, ElementType.line)
    with tempfile.TemporaryDirectory() as tmp:
        assert gif_info(animate(transient(mesh), 'T', os.path.join(tmp, 'x.gif')))[0] == 4


def test_errors():
    source = transient(box())
    steady = SimpleNamespace(sol={'T': source.sol['T'][:, 0]}, mesh=source.mesh, timeVector=None, axisymmetric=False)
    with tempfile.TemporaryDirectory() as tmp:
        gif = os.path.join(tmp, 'x.gif')
        for call, error in ((lambda: animate(steady, 'T', gif), ValueError),
                            (lambda: animate(source, 'nada', gif), KeyError),
                            (lambda: animate(source, 'T', gif, component=0), ValueError),
                            (lambda: animate(source, 'T', os.path.join(tmp, 'x.webm')), ValueError),
                            (lambda: animate(source, 'T', gif, steps=[]), ValueError),
                            (lambda: animate(source, 'T', gif, steps=[99]), IndexError)):
            try:
                call()
            except error:
                pass
            else:
                raise AssertionError("invalid animation accepted")
        assert not os.path.exists(gif)


def test_mp4_writes_a_file_or_says_how_to_install_the_codec():
    frames = [np.full((33, 47, 3), 40 * k, dtype=np.uint8) for k in range(4)]            # odd sizes are cropped to even ones
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'v.mp4')
        try:
            write_frames(path, frames, fps=4)
        except ImportError as error:
            assert 'imageio-ffmpeg' in str(error)
        else:
            assert os.path.getsize(path) > 100


def test_gif_3d_with_pyvista():
    if not Viewer.available():
        return
    mesh = Mesh()
    mesh.generate3DMesh((1.0, 1.0, 1.0), (3, 3, 3))
    with tempfile.TemporaryDirectory() as tmp:
        frames, size, _ = gif_info(animate(transient(mesh, times=(0.0, 1.0, 2.0)), 'T', os.path.join(tmp, 'c.gif')))
        assert frames == 3 and size[0] > 100


def test_model_post_animate_from_a_solved_model():
    mesh = box()
    model = Model(name='placa', dim=2, mesh=mesh, mat=material('X', k=1.0, rho=1.0, Cp=1.0), psc=ht)
    model.physics.Convection = False
    model.physics.F_const = 10.0
    model.physics.addBC_TemperatureEdges(mesh.boundary_edges(), 0.0)
    model.physics.initField('T', 0.0)
    model.solverConfiguration(Study='transient', timeScheme='BDF2', timeStep=0.05, totalTime=0.2)
    model.solve()
    with tempfile.TemporaryDirectory() as tmp:
        assert gif_info(model.post.animate('T', os.path.join(tmp, 'T.gif'), dpi=60))[0] == len(model.timeVector)


if __name__ == "__main__":
    tests = [test_gif_2d_has_one_frame_per_step_and_the_requested_speed, test_fixed_range_keeps_the_same_scale_in_every_frame,
             test_gif_1d, test_errors, test_mp4_writes_a_file_or_says_how_to_install_the_codec, test_gif_3d_with_pyvista,
             test_model_post_animate_from_a_solved_model]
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
