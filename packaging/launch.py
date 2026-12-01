"""Entry point of the packaged desktop application (PyInstaller: packaging/femsim.spec). In the packaged app:

- there may be no console (the windowed executable): stdout and stderr go to ~/.femsim/femsim.log, which uvicorn and the solvers need to exist;
- the MKL libraries that PARDISO loads travel in <bundle>/Library/bin, and pypardiso is told where (PYPARDISO_MKL_RT);
- the processes of the runs (multiprocessing 'spawn') start this same executable: freeze_support() makes them run their task.
"""

import multiprocessing
import os
import sys


def _frozen_setup():

    base = getattr(sys, '_MEIPASS', None)
    if base is None:
        return

    if sys.stdout is None or sys.stderr is None:
        folder = os.path.join(os.path.expanduser('~'), '.femsim')
        os.makedirs(folder, exist_ok=True)
        log = open(os.path.join(folder, 'femsim.log'), 'a', buffering=1, encoding='utf-8')
        sys.stdout = sys.stdout or log
        sys.stderr = sys.stderr or log

    mkl = os.path.join(base, 'Library', 'bin')
    if os.path.isdir(mkl):
        os.add_dll_directory(mkl)
        os.environ['PATH'] = mkl + os.pathsep + os.environ.get('PATH', '')
        runtime = os.path.join(mkl, 'mkl_rt.2.dll')
        if os.path.isfile(runtime):
            os.environ.setdefault('PYPARDISO_MKL_RT', runtime)


_frozen_setup()

if __name__ == '__main__':
    multiprocessing.freeze_support()
    from femsim.desktop import main
    sys.exit(main())
