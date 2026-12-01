"""The runs of the server: one process per run, one folder per run, everything on disk.

    <workspace>/<run id>/.run.json        state of the run (status, case, times, error)
    <workspace>/<run id>/.events.jsonl    every event of the run, one JSON per line (log lines, result, error)
    <workspace>/<run id>/<files>          what the case writes (results JSON, sweep CSV, VTU, PNG, HTML)

The server keeps no other state, so it can restart (or be replaced by another one on the same workspace) and the runs are still there;
a run that was running when the server stopped is marked 'interrupted'.
"""

import json
import multiprocessing
import os
import shutil
import threading
import time
import uuid
from queue import Empty

from . import worker

STATUSES = ('queued', 'running', 'done', 'failed', 'cancelled', 'interrupted')
FINAL = ('done', 'failed', 'cancelled', 'interrupted')


def default_workspace():

    return os.environ.get('FEMSIM_WORKSPACE') or os.path.join(os.path.expanduser('~'), '.femsim', 'runs')


def _write_json(path, data):

    temporary = path + '.tmp'
    with open(temporary, 'w', encoding='utf-8') as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
    os.replace(temporary, path)


class Run:

    def __init__(self, directory, info):

        self.directory = directory
        self.info = info
        self.events = []                 # the events of this run (also in .events.jsonl)
        self.process = None
        self.lock = threading.Lock()

    @property
    def id(self):
        return self.info['id']

    @property
    def status(self):
        return self.info['status']

    def summary(self):

        return {key: self.info.get(key) for key in ('id', 'name', 'type', 'status', 'created', 'started', 'finished', 'error', 'runs')}

    def detail(self):

        return {**self.summary(), 'case': self.info.get('case'), 'overrides': self.info.get('overrides', []),
                'records': self.info.get('records')}

    def save(self):
        _write_json(os.path.join(self.directory, '.run.json'), self.info)

    def add_event(self, event):

        event = {**event, 'time': round(time.time(), 3)}
        with self.lock:
            self.events.append(event)
            with open(os.path.join(self.directory, '.events.jsonl'), 'a', encoding='utf-8') as file:
                file.write(json.dumps(event, ensure_ascii=False) + '\n')

    def set_status(self, status, **extra):

        self.info.update(extra, status=status)
        self.save()
        self.add_event({'type': 'status', 'status': status})

    def files(self):

        """[{'path', 'size'}] of the files of the run (relative paths with '/'), without the internal ones."""

        found = []
        for root, folders, names in os.walk(self.directory):
            folders[:] = [f for f in folders if not f.startswith('.')]
            for name in names:
                if not name.startswith('.'):
                    full = os.path.join(root, name)
                    found.append({'path': os.path.relpath(full, self.directory).replace(os.sep, '/'), 'size': os.path.getsize(full)})

        return sorted(found, key=lambda f: f['path'])

    def file_path(self, relative):

        """Absolute path of a file of the run, or None if it does not exist or is not inside the run folder."""

        full = os.path.realpath(os.path.join(self.directory, relative))
        root = os.path.realpath(self.directory)
        inside = os.path.commonpath([full, root]) == root
        hidden = any(part.startswith('.') for part in os.path.relpath(full, root).split(os.sep))

        return full if inside and not hidden and os.path.isfile(full) else None


class RunManager:

    def __init__(self, workspace=None, max_parallel=1):

        self.workspace = os.path.abspath(workspace or default_workspace())
        os.makedirs(self.workspace, exist_ok=True)
        self.uploads = os.path.join(self.workspace, '_uploads')          # files of the user (.msh), not a run: it has no .run.json
        os.makedirs(self.uploads, exist_ok=True)
        self.max_parallel = max_parallel
        self.context = multiprocessing.get_context('spawn')
        self.runs = {}
        self.lock = threading.RLock()
        self._load()

    # ----- the runs of the workspace -----

    def _load(self):

        for name in sorted(os.listdir(self.workspace)):
            directory = os.path.join(self.workspace, name)
            path = os.path.join(directory, '.run.json')
            if not os.path.isfile(path):
                continue
            try:
                with open(path, encoding='utf-8') as file:
                    info = json.load(file)
            except (OSError, ValueError):
                continue

            run = Run(directory, info)
            events = os.path.join(directory, '.events.jsonl')
            if os.path.isfile(events):
                with open(events, encoding='utf-8') as file:
                    run.events = [json.loads(line) for line in file if line.strip()]
            if info['status'] not in FINAL:
                run.set_status('interrupted', finished=time.time(), error='El servidor se detuvo durante la ejecucion.')
            self.runs[run.id] = run

    def get(self, run_id):

        return self.runs.get(run_id)

    def list(self):

        return sorted((run.summary() for run in self.runs.values()), key=lambda s: s['created'], reverse=True)

    # ----- start, finish, cancel, delete -----

    def start(self, case, overrides=(), name=None, case_type=None, runs=1):

        """Creates the run and queues it. `case` is the checked dictionary of the case (the caller has already done a dry run)."""

        run_id = time.strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:6]
        directory = os.path.join(self.workspace, run_id)
        os.makedirs(directory)

        info = {'id': run_id, 'name': name, 'type': case_type, 'status': 'queued', 'created': time.time(), 'started': None,
                'finished': None, 'error': None, 'case': case, 'overrides': list(overrides), 'records': None, 'runs': runs}
        run = Run(directory, info)
        run.set_status('queued')

        with self.lock:
            self.runs[run_id] = run
        threading.Thread(target=self._supervise, args=(run,), daemon=True, name=f"run-{run_id}").start()

        return run

    def _running(self):

        return sum(1 for run in self.runs.values() if run.status == 'running')

    def _supervise(self, run):

        # waits its turn (max_parallel runs at a time), then follows the process until it ends
        while True:
            with self.lock:
                if run.status == 'cancelled':
                    return
                if self._running() < self.max_parallel:
                    run.set_status('running', started=time.time())
                    break
            time.sleep(0.2)

        queue = self.context.Queue()
        process = self.context.Process(target=worker.run, args=(run.info['case'], run.info['overrides'], run.directory, queue, self.uploads), daemon=True)
        run.process = process
        process.start()

        failure = None
        while True:
            try:
                event = queue.get(timeout=0.2)
            except Empty:                                             # nothing yet: look at the process
                if not process.is_alive():
                    break
                continue
            failure = self._handle(run, event) or failure

        while not queue.empty():                                      # what the process wrote before it ended
            failure = self._handle(run, queue.get()) or failure

        process.join()
        if run.status == 'cancelled':
            return

        if failure is None and process.exitcode == 0 and run.info.get('records') is not None:
            run.set_status('done', finished=time.time())
        else:
            if failure is None:                                       # it died without telling (out of memory, a crash in a library)
                failure = f"El proceso termino con codigo {process.exitcode} sin dar resultado."
                run.add_event({'type': 'error', 'message': failure})
            run.set_status('failed', finished=time.time(), error=failure)

    def _handle(self, run, event):

        """Stores an event of the worker; returns the error message if it was the error of the run."""

        if event['type'] == 'result':
            run.info['records'] = event['records']
            run.save()
            run.add_event({'type': 'result', 'count': len(event['records'])})
            return None

        run.add_event(event)
        return event.get('message') if event['type'] == 'error' else None

    def cancel(self, run_id):

        run = self.runs[run_id]
        with self.lock:
            if run.status in FINAL:
                return run
            run.set_status('cancelled', finished=time.time())

        if run.process is not None and run.process.is_alive():
            run.process.terminate()

        return run

    def delete(self, run_id):

        run = self.runs[run_id]
        if run.status not in FINAL:
            raise ValueError("La ejecucion no ha terminado: cancelela antes de borrarla.")

        with self.lock:
            del self.runs[run_id]
        shutil.rmtree(run.directory, ignore_errors=True)

    def shutdown(self):

        for run in list(self.runs.values()):
            if run.status not in FINAL:
                self.cancel(run.id)
