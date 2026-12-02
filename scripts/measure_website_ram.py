"""Measure the actual Streamlit server process tree; run from project root."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

MIB = 1024 ** 2


def cgroup_memory():
    if sys.platform != 'linux':
        return None, None
    try:
        rel = next(x.split(':', 2)[2] for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
        base = Path('/sys/fs/cgroup') / rel.lstrip('/')
        if not (base / 'memory.current').is_file():
            base = Path('/sys/fs/cgroup')
        current = int((base / 'memory.current').read_text().strip()) / MIB
        limit = (base / 'memory.max').read_text().strip()
        return current, None if limit == 'max' else int(limit) / MIB
    except (OSError, ValueError, StopIteration):
        return None, None


def sample(parent):
    try:
        children = parent.children(recursive=True)
        parent_rss = parent.memory_info().rss / MIB
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return None
    # Classify worker trees, not individual Python launchers. Count each
    # inference tree once, including its actual Python worker on Windows.
    rss_by_pid = {}
    parent_by_pid = {}
    worker_pids = set()
    for child in children:
        try:
            rss_by_pid[child.pid] = child.memory_info().rss / MIB
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        try:
            parent_by_pid[child.pid] = child.ppid()
            if 'utils.worker' in child.cmdline():
                worker_pids.add(child.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    def worker_ancestors(pid):
        found = set()
        seen = {pid}
        ancestor = parent_by_pid.get(pid)
        while ancestor is not None and ancestor not in seen:
            seen.add(ancestor)
            if ancestor in worker_pids:
                found.add(ancestor)
            ancestor = parent_by_pid.get(ancestor)
        return found

    worker_members = {pid for pid in rss_by_pid
                      if pid in worker_pids or worker_ancestors(pid)}
    workers = sum(not worker_ancestors(pid) for pid in worker_pids)
    child_rss = sum(rss_by_pid.values())
    worker_rss = sum(rss_by_pid[pid] for pid in worker_members)
    app_rss = parent_rss + sum(rss for pid, rss in rss_by_pid.items()
                              if pid not in worker_members)
    cg, cap = cgroup_memory()
    vm = psutil.virtual_memory()
    return dict(app_rss_mib=app_rss, children_rss_mib=child_rss,
                worker_rss_mib=worker_rss, workers=workers,
                tree_rss_mib=parent_rss + child_rss,
                cgroup_used_mib=cg, cgroup_limit_mib=cap,
                host_available_mib=vm.available / MIB)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', type=int, default=8502)
    p.add_argument('--budget-gb', type=float, default=3.0, help='Decimal GB, not GiB')
    p.add_argument('--interval', type=float, default=0.1)
    args = p.parse_args()
    if args.budget_gb <= 0 or args.interval <= 0:
        p.error('Budget and interval must be positive')
    root = Path(__file__).resolve().parents[1]
    if not (root / 'app.py').is_file():
        sys.exit('Project root or app.py not found.')
    budget = args.budget_gb * 1e9 / MIB
    out = root / 'Results/Reports/website_ram_measurements.csv'
    print(f'RAM budget: {budget:.1f} MiB ({args.budget_gb:g} decimal GB)')
    print(f'Open http://localhost:{args.port} after startup. Stop with Ctrl+C after the full browser test.', flush=True)
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0
    proc = subprocess.Popen([sys.executable, '-m', 'streamlit', 'run', 'app.py',
                             '--server.headless=true', f'--server.port={args.port}'],
                            cwd=root, creationflags=flags, start_new_session=os.name != 'nt')
    parent = psutil.Process(proc.pid)
    start = time.monotonic()
    peak = {}
    n = 0
    active_samples = 0
    last_print = 0.0
    interrupted = False
    fields = ['elapsed_s', 'app_rss_mib', 'children_rss_mib', 'worker_rss_mib',
              'workers', 'tree_rss_mib', 'cgroup_used_mib', 'cgroup_limit_mib',
              'host_available_mib']
    try:
        with out.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            while proc.poll() is None:
                s = sample(parent)
                if s is not None:
                    elapsed = time.monotonic() - start
                    for k, v in s.items():
                        if v is not None and k not in ('host_available_mib', 'cgroup_limit_mib'):
                            peak[k] = max(peak.get(k, 0), v)
                    if s['workers']:
                        active_samples += 1
                    else:
                        peak['idle_tree'] = max(peak.get('idle_tree', 0), s['tree_rss_mib'])
                    writer.writerow({'elapsed_s': round(elapsed, 2), **{k: round(v, 2) if v is not None else '' for k, v in s.items()}})
                    n += 1
                    if elapsed - last_print >= 5:
                        f.flush()
                        print(f"[RAM] App={s['app_rss_mib']:.1f} | Worker={s['worker_rss_mib']:.1f} | Tree={s['tree_rss_mib']:.1f} | Peak={peak['tree_rss_mib']:.1f} MiB | Workers={s['workers']}", flush=True)
                        last_print = elapsed
                time.sleep(args.interval)
    except KeyboardInterrupt:
        interrupted = True
    finally:
        try:
            children = parent.children(recursive=True)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            children = []
        for child in reversed(children):
            try:
                child.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        _, alive = psutil.wait_procs(children, timeout=3)
        for child in alive:
            try:
                child.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    print('\n=== WEBSITE RAM SUMMARY ===')
    print(f'Samples: {n}; samples with inference worker: {active_samples}')
    if n:
        for k in ('app_rss_mib', 'worker_rss_mib', 'tree_rss_mib', 'idle_tree'):
            print(f'Peak {k}: {peak.get(k, 0):.1f} MiB')
        print(f'Max simultaneous workers: {peak.get("workers", 0)}')
        if 'cgroup_used_mib' in peak:
            print(f'Sampled cgroup memory peak: {peak["cgroup_used_mib"]:.1f} MiB (may include other processes and file cache)')
        print(f'Process-tree RSS budget headroom: {budget - peak["tree_rss_mib"]:.1f} MiB')
        if not active_samples:
            print('INCOMPLETE: no inference worker observed.')
        elif not interrupted:
            print('INCOMPLETE: server exited; review errors and test coverage.')
        elif peak['tree_rss_mib'] > budget:
            print('OVER BUDGET: sampled process-tree RSS exceeded target.')
        elif peak['tree_rss_mib'] > budget * 0.8:
            print('LOW HEADROOM: sampled RSS is under target but above 80%.')
        else:
            print('UNDER 80% OF BUDGET in observed workload; not a deployment guarantee.')
    print(f'CSV: {out}')
    print('App RSS includes the server and non-worker descendants. Children RSS covers all descendants and overlaps with App/Worker RSS; use Tree RSS for the total.')
    print('Worker count groups launcher and worker descendants into one inference tree.')
    print('RSS can double-count shared pages; polling can miss short spikes. Browser RAM is excluded. Verify all selected predictions actually succeeded and repeat on the target host.')


if __name__ == '__main__':
    main()
