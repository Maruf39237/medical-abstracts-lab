
import os
import sys
import json
import time
import threading
import subprocess
import tempfile
from pathlib import Path
import psutil
from utils.common import ROOT, available

_LOCK = threading.Lock()


def worker_processes(child):
    # A Windows venv launcher may spawn the actual Python worker.
    try:
        return [child, *child.children(recursive=True)]
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return [child]


def worker_rss(processes):
    rss = 0
    for process in processes:
        try:
            rss += process.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return rss


def memory_guard(parent, child=None, sampled_worker_rss=None):
    rss = parent.memory_info().rss

    if child is not None:
        rss += (
            worker_rss(worker_processes(child))
            if sampled_worker_rss is None
            else sampled_worker_rss
        )

    limit = float(os.getenv('APP_MAX_TOTAL_RSS_MB', '0'))

    if limit > 0 and rss / 1024**2 > limit:
        return 'Configured RAM budget exceeded.'

    try:
        base = Path('/sys/fs/cgroup')
        cap = (base / 'memory.max').read_text().strip()
        used = int((base / 'memory.current').read_text())

        stats = {}

        try:
            for line in (base / 'memory.stat').read_text().splitlines():
                key, value = line.split()
                stats[key] = int(value)
        except (OSError, ValueError):
            pass

        cache = stats.get('inactive_file', 0)
        working_set = max(0, used - cache)

        if cap != 'max':
            capacity = int(cap)
            remaining = capacity - working_set

            if child is None or remaining < 64 * 1024**2:
                print(
                    f'[RAM] Limit={capacity / 1024**2:.1f} MiB | '
                    f'Used={used / 1024**2:.1f} MiB | '
                    f'Inactive cache={cache / 1024**2:.1f} MiB | '
                    f'Working set={working_set / 1024**2:.1f} MiB | '
                    f'Headroom={remaining / 1024**2:.1f} MiB',
                    flush=True
                )

            if remaining < 64 * 1024**2:
                return 'Hosting memory limit is near; try a smaller model or a larger host.'

    except (OSError, ValueError):
        pass

    return None


def one(row, text):
    parent = psutil.Process()

    if reason := memory_guard(parent):
        return {'ok': False, 'error': reason}

    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES='',
        OMP_NUM_THREADS='2',
        MKL_NUM_THREADS='2',
        TOKENIZERS_PARALLELISM='false',
        HF_HUB_DISABLE_XET='1'
    )

    timeout = float(env.get('APP_PREDICT_TIMEOUT_SECONDS', '600'))
    start = time.monotonic()
    peak = 0

    with tempfile.TemporaryDirectory(prefix='abstract-worker-') as remote_temp, \
            tempfile.TemporaryFile() as stdout, \
            tempfile.TemporaryFile() as stderr:

        env['APP_REMOTE_TEMP'] = remote_temp

        proc = subprocess.Popen(
            [sys.executable, '-m', 'utils.worker'],
            cwd=ROOT,
            env=env,
            stdin=subprocess.PIPE,
            stdout=stdout,
            stderr=stderr
        )

        descendants = set()
        child = None

        try:
            payload = json.dumps({
                'model': row,
                'text': text
            }).encode('utf-8')

            try:
                proc.stdin.write(payload)
                proc.stdin.close()
            except BrokenPipeError:
                pass

            child = psutil.Process(proc.pid)

            while proc.poll() is None:
                processes = worker_processes(child)
                descendants.update(processes[1:])

                rss = worker_rss(processes)
                peak = max(peak, rss / 1024**2)

                reason = memory_guard(
                    parent,
                    child,
                    sampled_worker_rss=rss
                )

                if reason or time.monotonic() - start > timeout:
                    return {
                        'ok': False,
                        'error': reason or 'Prediction timed out.'
                    }

                time.sleep(.1)

            stdout.seek(0)

            data = stdout.read(1024 * 1024).decode(
                'utf-8',
                errors='replace'
            ).strip().splitlines()

            try:
                result = json.loads(data[-1])
            except (IndexError, json.JSONDecodeError):
                return {
                    'ok': False,
                    'error': (
                        f'Worker stopped (exit {proc.returncode}); '
                        'check dependencies and memory budget.'
                    )
                }

            result['worker_peak_rss_mb'] = round(peak, 1)
            result['total_seconds'] = round(
                time.monotonic() - start, 2
            )

            return result

        finally:
            # Keep track of descendants even if the launcher has already exited.
            if child is not None:
                descendants.update(worker_processes(child)[1:])

            try:
                for process in descendants:
                    try:
                        process.kill()
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass

            finally:
                if proc.poll() is None:
                    proc.kill()

                proc.wait()

            if descendants:
                psutil.wait_procs(list(descendants), timeout=3)


def predict_many(rows, text, progress=None):
    if not text.strip() or len(text) > 16000:
        raise ValueError('Enter 1-16,000 characters of abstract text.')

    if len(rows) > 42:
        raise ValueError('Too many variants.')

    if not _LOCK.acquire(blocking=False):
        raise RuntimeError(
            'Another prediction is running. Please try again when it completes.'
        )

    results = []

    try:
        for i, row in enumerate(rows):
            if progress:
                progress(i, len(rows), row['id'])

            try:
                result = (
                    one(row, text)
                    if available(row)
                    else {'ok': False, 'error': 'Model files unavailable.'}
                )
            except Exception as error:
                result = {
                    'ok': False,
                    'error': str(error)[:500]
                }

            results.append({
                'id': row['id'],
                **result
            })

        return results

    finally:
        _LOCK.release()
