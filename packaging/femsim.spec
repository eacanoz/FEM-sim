# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec of the desktop application (see docs/PLAN_GUI.md). From the project root, with the interface built (cd frontend && npm run build):
#
#     .venv/Scripts/python.exe -m PyInstaller packaging/femsim.spec --noconfirm --distpath packaging/dist --workpath packaging/build
#
# Output: packaging/dist/femsim/ with femsim.exe (windowed: the application) and femsim-console.exe (the same with a console, for --check and
# for seeing the messages). The folder is the application: copy it whole.

import os
import sys

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, '..'))

if not os.path.isdir(os.path.join(ROOT, 'frontend', 'dist')):
    raise SystemExit("Falta frontend/dist: cd frontend && npm install && npm run build")

# Intel MKL (PARDISO): the runtime and what it loads by itself, without the MPI parts (BLACS, ScaLAPACK, cluster FFT)
mkl_dir = os.path.join(sys.prefix, 'Library', 'bin')
mkl = []
if os.path.isdir(mkl_dir):
    for name in sorted(os.listdir(mkl_dir)):
        low = name.lower()
        if low.endswith('.dll') and low.startswith(('mkl_', 'libiomp', 'libimalloc', 'tbb', 'svml', 'libhwloc', 'intel_')) \
                and not any(skip in low for skip in ('blacs', 'scalapack', 'cdft')):
            mkl.append((os.path.join(mkl_dir, name), 'Library/bin'))

datas = [
    (os.path.join(ROOT, 'frontend', 'dist'), 'frontend/dist'),
    (os.path.join(ROOT, 'Source', 'data', 'materials'), 'Source/data/materials'),
    (os.path.join(ROOT, 'examples', 'casos'), 'examples/casos'),
]

# The cases import the applications when they run, so the analysis does not see them: all of Source and of the server go in.
hidden = collect_submodules('Source') + collect_submodules('femsim') + collect_submodules('uvicorn') + collect_submodules('webview')

# Not needed by the application: the viewers of pyvista and ParaView (the interface has its own) and notebooks. gmsh does go in: the model
# builder meshes its shapes with it.
excludes = ['pyvista', 'vtk', 'vtkmodules', 'tkinter', 'IPython', 'notebook', 'jupyter', 'pytest', 'sympy', 'numdifftools']

a = Analysis(
    [os.path.join(SPECPATH, 'launch.py')],
    pathex=[ROOT],
    binaries=mkl,
    datas=datas,
    hiddenimports=hidden,
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

app = EXE(pyz, a.scripts, [], exclude_binaries=True, name='femsim', console=False)
console = EXE(pyz, a.scripts, [], exclude_binaries=True, name='femsim-console', console=True)

COLLECT(app, console, a.binaries, a.datas, strip=False, upx=False, name='femsim')
