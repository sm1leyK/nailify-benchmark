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
