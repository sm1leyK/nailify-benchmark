"""Fixtures for testing the worker process, never used as benchmarks."""
import subprocess
import sys
from time import sleep

import numpy as np


def slow(source, targets, config):
    sleep(5)


def invalid(source, targets, config):
    return np.zeros((len(targets), source.shape[0] * source.shape[1]), dtype=int)


def crash(source, targets, config):
    raise RuntimeError("intentional solver failure")


def change_input(source, targets, config):
    source[:] = 255
    targets[:] = 255
    return np.tile(np.arange(source.shape[0] * source.shape[1]), (len(targets), 1))


def child_memory(source, targets, config):
    child = subprocess.Popen([
        sys.executable, "-c",
        "from time import sleep; data=bytearray(96*1024**2); sleep(3)",
    ])
    try:
        sleep(2)
    finally:
        child.terminate()
        child.wait()
    return change_input(source, targets, config)


def _spawn_tree():
    import os
    from pathlib import Path
    marker = Path(os.environ["NAILIFY_TEST_PID_PATH"])
    # The marker is written by the child after it starts a grandchild.
    subprocess.Popen([
        sys.executable, "-c",
        "import os,subprocess,sys,time; from pathlib import Path; "
        "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(45)']); "
        "path=Path(sys.argv[1]); tmp=path.with_suffix('.tmp'); "
        "tmp.write_text(f'{os.getpid()} {p.pid}', encoding='utf-8'); tmp.replace(path); "
        "time.sleep(45)",
        str(marker),
    ])
    for _ in range(250):
        if marker.exists():
            sleep(0.15)
            return
        sleep(0.02)
    raise RuntimeError("test process tree did not start")


def leave_children(source, targets, config):
    _spawn_tree()
    return change_input(source, targets, config)


def crash_with_children(source, targets, config):
    import os
    _spawn_tree()
    os._exit(7)


def timeout_with_children(source, targets, config):
    _spawn_tree()
    sleep(45)
