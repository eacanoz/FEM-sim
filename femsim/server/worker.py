"""Process that solves one case for the server: it turns what the solver prints and logs into events on a queue.

The server starts it with the 'spawn' method (a clean interpreter: JAX and the solvers do not survive a fork) and stops it with
terminate() to cancel, so nothing here needs to be interruptible.

Events are dictionaries: {'type': 'log', 'text'}, {'type': 'result', 'records'} or {'type': 'error', 'message'}.
"""

import json
import logging
import os
import sys
import traceback


class _QueueStream:

    """File-like object that sends every complete line written to it as a log event."""

    def __init__(self, queue, prefix=''):
        self.queue, self.prefix, self.buffer = queue, prefix, ''

    def write(self, text):
        self.buffer += text
        while '\n' in self.buffer:
            line, self.buffer = self.buffer.split('\n', 1)
            if line.strip():
                self.queue.put({'type': 'log', 'text': self.prefix + line.rstrip()})
        return len(text)

    def flush(self):
        pass

    def isatty(self):
        return False


class _QueueHandler(logging.Handler):

    def __init__(self, queue):
        super().__init__(logging.INFO)
        self.queue = queue

    def emit(self, record):
        self.queue.put({'type': 'log', 'text': f"[{record.levelname}] {record.getMessage()}", 'level': record.levelname})


def run(case, overrides, directory, queue, uploads=None):

    """Solves `case` (dictionary) writing its files in `directory`; puts the events on `queue`. `uploads`: folder of the files the user
    uploaded (the .msh of a model), found by name through FEMSIM_UPLOADS."""

    if uploads:
        os.environ['FEMSIM_UPLOADS'] = uploads

    sys.stdout = _QueueStream(queue)
    sys.stderr = _QueueStream(queue, prefix='[stderr] ')

    try:
        from Source import Cases
        from Source.logger_config import LOGGER_NAME, setup_logger

        logger = setup_logger(LOGGER_NAME, log_dir=None, console_level=None)
        logger.addHandler(_QueueHandler(queue))

        Cases.PROGRESS = True
        records = Cases.run_case(case, overrides=overrides, output=directory)
        records = json.loads(json.dumps(records, default=Cases._json_default))

        queue.put({'type': 'result', 'records': records})

    except BaseException as error:                                    # the server shows any failure, it never loses it
        queue.put({'type': 'error', 'message': f"{type(error).__name__}: {error}", 'traceback': traceback.format_exc()})
        raise SystemExit(1) from None
