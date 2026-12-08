"""Time and sample the memory of a solver subprocess on Windows and Unix."""
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import numpy as np
import PIL
import psutil
import scipy


MIB = 1024 ** 2
SAMPLE_SECONDS = 0.02
STARTUP_LIMIT = 30
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def environment(threads):
    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        try:
            cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    elif Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    return {"os": platform.platform(), "cpu": cpu, "architecture": platform.machine(),
            "logical_cpus": psutil.cpu_count(), "physical_cpus": psutil.cpu_count(logical=False),
            "ram_bytes": psutil.virtual_memory().total, "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__, "pillow": PIL.__version__,
            "psutil": psutil.__version__, "requested_threads": threads,
            "rss_sample_interval_seconds": SAMPLE_SECONDS}


def snapshot(root, known):
    """Track discovered descendants after reparenting while they are still alive."""
    for process in (root, *tuple(known.values())):
        try:
            for child in process.children(recursive=True):
                known.setdefault(child.pid, child)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    root_rss = 0
    child_rss = 0
    thread_count = 0
    for process in (root, *tuple(known.values())):
        try:
            with process.oneshot():
                rss = process.memory_info().rss
                thread_count += process.num_threads()
            if process.pid == root.pid:
                root_rss += rss
            else:
                child_rss += rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return root_rss, child_rss, thread_count


def manage_worker(process, directory, result):
    if sys.platform != "win32":
        result["process_tree_backend"] = "posix_process_group"
        return None
    from benchmark.windows_job import WindowsJob
    try:
        job = WindowsJob(process.pid)
    except OSError as error:
        result["process_tree_backend"] = "psutil_fallback"
        result["process_tree_note"] = str(error)
        job = None
    else:
        result["process_tree_backend"] = "windows_job_object"
    try:
        (directory / "ready").touch()
    except OSError:
        if job is not None:
            job.close()
        raise
    return job


def stop_tree(process, known, job):
    if job is not None:
        job.close()
    elif sys.platform != "win32":
        # Also covers descendants in the original group that sampling missed.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    # Kill any sampled child that escaped the group, or was tracked in fallback.
    for child in known.values():
        try:
            child.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    if process.poll() is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass
    process.wait()
    if sys.platform == "win32" and known:
        # Wait for open file handles to close before cleaning the temp directory.
        psutil.wait_procs(known.values(), timeout=2)


def run_solver(source, targets, algorithm, config, timeout_seconds, memory_limit_bytes, threads):
    count = source.shape[0] * source.shape[1]
    result = {
        "status": "ok", "failure_reason": None, "solve_seconds": None,
        "peak_rss_bytes": None, "sampled_tree_peak_rss_bytes": None,
        "sampled_descendant_peak_rss_bytes": None, "worker_peak_rss_bytes": None,
        "reaped_child_peak_rss_bytes": None, "sampled_peak_threads": None,
        "observed_descendants": None, "child_wall_seconds": None,
        "process_tree_backend": None, "process_tree_note": None,
    }
    # One native double matrix alone exceeding the cap is already infeasible.
    if algorithm in ("exact", "sequential-exact") and 8 * count ** 2 >= memory_limit_bytes:
        result.update(status="memory_preflight", failure_reason="dense cost matrix alone meets or exceeds RSS budget")
        return result, None
    env = os.environ | {key: str(threads) for key in THREAD_VARS}
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONHASHSEED"] = str(config.seed % (2 ** 32))
    with TemporaryDirectory(prefix="nailify-worker-") as tmp:
        directory = Path(tmp)
        np.save(directory / "source.npy", source, allow_pickle=False)
        np.save(directory / "targets.npy", targets, allow_pickle=False)
        command = [sys.executable, "-m", "benchmark.worker", tmp, algorithm,
                   str(config.proximity), str(config.seed)]
        with (directory / "worker.log").open("wb") as log:
            launch_options = {} if sys.platform == "win32" else {"start_new_session": True}
            process = subprocess.Popen(command, env=env, stdout=log, stderr=log, **launch_options)
            launched = perf_counter()
            known = {}
            tree_peak = child_peak = thread_peak = 0
            started = finished = finished_seen = None
            job = None
            try:
                job = manage_worker(process, directory, result)
                root = psutil.Process(process.pid)
                while True:
                    root_rss, child_rss, sample_threads = snapshot(root, known)
                    tree_peak = max(tree_peak, root_rss + child_rss)
                    child_peak = max(child_peak, child_rss)
                    thread_peak = max(thread_peak, sample_threads)
                    if started is None and (directory / "started.json").exists():
                        started = json.loads((directory / "started.json").read_text(encoding="utf-8"))
                    if finished is None and (directory / "finished.json").exists():
                        finished = json.loads((directory / "finished.json").read_text(encoding="utf-8"))
                        finished_seen = perf_counter()
                    now = perf_counter()
                    if tree_peak > memory_limit_bytes:
                        result.update(status="memory_limit", failure_reason="sampled process-tree RSS exceeded budget")
                        break
                    if ((finished is not None and finished > timeout_seconds)
                            or (started is not None and finished is None and now - started > timeout_seconds)):
                        result.update(status="timeout", failure_reason="solve wall-clock budget exceeded")
                        break
                    if process.poll() is not None:
                        break
                    if ((started is None and now - launched > STARTUP_LIMIT)
                            or (finished_seen is not None and now - finished_seen > STARTUP_LIMIT)):
                        result.update(status="worker_timeout", failure_reason="worker startup or output exceeded 30 s")
                        break
                    sleep(SAMPLE_SECONDS)
            except psutil.NoSuchProcess:
                # A very early worker exit is classified from its report or exit code below.
                pass
            finally:
                stop_tree(process, known, job)

        report_path = directory / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
        if result["status"] == "ok":
            if report:
                result.update(report)
            else:
                with (directory / "worker.log").open("rb") as log:
                    log.seek(max(0, log.seek(0, os.SEEK_END) - 1500))
                    tail = log.read().decode("utf-8", errors="replace").strip()
                result.update(status="algorithm_error",
                              failure_reason=f"worker exited with code {process.returncode}: {tail}")
        result["solve_seconds"] = report.get("solve_seconds", finished)
        result["worker_peak_rss_bytes"] = report.get("worker_peak_rss_bytes")
        result["reaped_child_peak_rss_bytes"] = report.get("reaped_child_peak_rss_bytes")
        result["peak_rss_bytes"] = max(tree_peak, result["worker_peak_rss_bytes"] or 0,
                                       result["reaped_child_peak_rss_bytes"] or 0) or None
        result["sampled_tree_peak_rss_bytes"] = tree_peak or None
        result["sampled_descendant_peak_rss_bytes"] = child_peak
        result["sampled_peak_threads"] = thread_peak
        result["observed_descendants"] = len(known)
        result["child_wall_seconds"] = perf_counter() - launched
        if result["status"] == "ok" and (result["peak_rss_bytes"] or 0) > memory_limit_bytes:
            result.update(status="memory_limit", failure_reason="reported RSS high-water mark exceeded budget")
        assignment = (np.load(directory / "assignments.npy", allow_pickle=False)
                      if result["status"] == "ok" else None)
        return result, assignment
