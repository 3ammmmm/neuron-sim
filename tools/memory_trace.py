"""Trace one Linux command. Add -p tools.memory_trace to pytest for test boundaries.

python -m tools.memory_trace --tmp DIR -- python -m pytest -p tools.memory_trace NODE
The command inherits stderr; its stdout also goes there. stdout is a JSON record.
"""

import argparse
import json
import math
import os
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def directory_bytes(path, exclude=None):
    """Logical regular-file bytes; never follow symlinks or count a hard link twice."""
    seen = {exclude}

    def visit(folder):
        total = 0
        with os.scandir(folder) as entries:
            for entry in entries:
                info = entry.stat(follow_symlinks=False)
                key = info.st_dev, info.st_ino
                if stat.S_ISDIR(info.st_mode):
                    total += visit(entry.path)
                elif stat.S_ISREG(info.st_mode) and key not in seen:
                    seen.add(key)
                    total += info.st_size
        return total

    try:
        return visit(path)
    except OSError:
        return None


def _process(pid):
    folder = Path(f'/proc/{pid}')
    text = (folder / 'stat').read_bytes()
    fields = text.rsplit(b') ', 1)[1].split()
    if fields[0] in (b'Z', b'X'):
        return None
    rss = int(fields[21]) * os.sysconf('SC_PAGE_SIZE')
    if not rss:
        try:
            lines = (folder / 'smaps_rollup').read_bytes().splitlines()
            rss = next((int(line.split()[1]) * 1024 for line in lines if line.startswith(b'Rss:')), None)
        except OSError:
            rss = None
    return dict(pid=pid, parent=int(fields[1]), session=int(fields[3]), start=int(fields[19]), rss=rss)


def _snapshot(root):
    rows = []
    missing = []
    for name in os.listdir('/proc'):
        if not name.isdecimal():
            continue
        pid = int(name)
        try:
            if os.getsid(pid) != root:
                continue
        except (ProcessLookupError, PermissionError):
            continue
        try:
            row = _process(pid)
        except OSError:
            missing.append(pid)
        else:
            if row and row['session'] == root:
                rows.append(row)
    return dict(at=time.monotonic_ns(), rows=rows, missing=missing)


def pytest_configure(config):
    """Opt-in plugin, local to the traced pytest command, including its workers."""
    path = os.environ.get('REGRESSION_TRACE_EVENTS')
    if not path:
        return
    import pytest

    def record(kind, node):
        event = dict(at=time.monotonic_ns(), kind=kind, node=node, **_process(os.getpid()))
        with open(path, 'a') as stream:
            stream.write(json.dumps(event) + '\n')

    class Boundaries:
        @pytest.hookimpl(wrapper=True, tryfirst=True)
        def pytest_runtest_protocol(self, item):
            record('begin', item.nodeid)
            try:
                return (yield)
            finally:
                record('end', item.nodeid)

    config.pluginmanager.register(Boundaries())


def _peak(previous, value):
    if value is None:
        return previous
    return value if previous is None else max(previous, value)


def _delta(value, baseline):
    return None if value is None or baseline is None else value - baseline


def _history(trace):
    processes = {}
    active = {}
    tests = []
    last_at = -1
    last_frame = None
    for event in trace['events']:
        at = event['at']
        frame = 'rows' in event
        if at < last_at or (frame and at == last_frame):
            raise ValueError('duplicate or unordered frame')
        last_at = at
        if frame:
            last_frame = at
        elif event['kind'] not in ('begin', 'end'):
            raise ValueError('unknown boundary')
        rows = event['rows'] if frame else [event]
        members = {}
        for row in rows:
            pid, rss = row['pid'], row['rss']
            key = f"{pid}:{row['start']}"
            if row['session'] != trace['pid']:
                raise ValueError('foreign session')
            if pid in members:
                raise ValueError('duplicate pid')
            members[pid] = key
            process = processes.setdefault(key, dict(first=at, peak=None))
            process.update(last=at, peak=_peak(process['peak'], rss))
            if not frame and event['kind'] == 'begin':
                if key in active:
                    raise ValueError('overlapping tests in one process')
                process.setdefault('baseline', rss)
                active[key] = dict(node=event['node'], process=key, begin=at, end=None, peak=None,
                                   before=rss, retained=None, cumulative=None, missing=False)
                tests.append(active[key])
            if key in active:
                test = active[key]
                test['peak'] = _peak(test['peak'], rss)
                test['missing'] |= rss is None
            if not frame and event['kind'] == 'end':
                if key not in active or active[key]['node'] != event['node']:
                    raise ValueError('wrong test owner or node')
                active.pop(key).update(end=at, retained=rss, cumulative=_delta(rss, process['baseline']))
        if frame:
            for key in active.keys() - members.values():
                active[key]['missing'] = True
    for test in active.values():
        test['missing'] = True
    return processes, tests


def summarize(trace):
    """Replay a command record. Windows span first through last observed frame, not inferred lifetimes."""
    processes, tests = _history(trace)
    root = trace['pid']
    windows = []
    gaps = []
    tree_peak = child_peak = None
    baseline, final = trace['tmp_before'], trace['tmp_after']
    tmp_peak = final
    tmp_missing = baseline is None or final is None
    previous = None
    for event in trace['events']:
        if 'rows' not in event:
            continue
        at, rows = event['at'], event['rows']
        tmp_peak = _peak(tmp_peak, event['tmp'])
        tmp_missing |= event['tmp'] is None
        workers = [row for row in rows if row['pid'] != root]
        children = sorted(f"{row['pid']}:{row['start']}" for row in workers)
        incomplete = bool(event['missing']) or any(row['rss'] is None for row in rows)
        total = subtotal = None
        if incomplete or len(rows) == len(workers):
            gaps.append(at)
        else:
            total = sum(row['rss'] for row in rows)
            tree_peak = _peak(tree_peak, total)
        if len(children) >= 2 and not event['missing']:
            if all(row['rss'] is not None for row in workers):
                subtotal = sum(row['rss'] for row in workers)
                child_peak = _peak(child_peak, subtotal)
            if previous != children:
                windows.append(dict(children=children, first=at, peak=None, tree_peak=None))
            window = windows[-1]
            window.update(last=at, peak=_peak(window['peak'], subtotal), tree_peak=_peak(window['tree_peak'], total))
        previous = None if event['missing'] else children
    code = trace['returncode']
    failures = [] if code == 0 else [dict(argv=trace['argv'], pid=root, returncode=code)]
    missing = bool(gaps or trace['errors'] or tree_peak is None or any(test['missing'] for test in tests)
                   or code is None)
    return dict(processes=processes, tests=tests, tree_peak=tree_peak, concurrent_children_peak=child_peak,
                windows=windows, failures=failures, gaps=gaps, missing=missing, tmp_growth=_delta(final, baseline),
                tmp_peak_growth=_delta(_peak(baseline, tmp_peak), baseline) if tmp_peak is not None else None,
                tmp_missing=tmp_missing)


def run(argv, folder, interval):
    trace = dict(argv=argv, pid=None, tmp_before=directory_bytes(folder), events=[], errors=[], returncode=None,
                 tmp_dir=str(folder.resolve()), interval_s=interval)
    with tempfile.NamedTemporaryFile() as stream:
        info = os.fstat(stream.fileno())
        env = dict(os.environ, REGRESSION_TRACE_EVENTS=stream.name, TMPDIR=trace['tmp_dir'])
        try:
            child = subprocess.Popen(argv, start_new_session=True, stdout=sys.stderr, env=env)
        except OSError as error:
            trace['errors'].append(str(error))
        else:
            trace.update(pid=child.pid, launched=time.monotonic_ns())
            try:
                while child.poll() is None:
                    frame = _snapshot(child.pid)
                    frame['tmp'] = directory_bytes(folder, (info.st_dev, info.st_ino))
                    trace['events'].append(frame)
                    try:
                        child.wait(timeout=interval)
                    except subprocess.TimeoutExpired:
                        continue
            except KeyboardInterrupt:
                trace['errors'].append('interrupted')
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            except OSError as error:
                trace['errors'].append(str(error))
            trace.update(returncode=child.wait(), exited=time.monotonic_ns())
        stream.seek(0)
        for line in stream:
            try:
                trace['events'].append(json.loads(line))
            except json.JSONDecodeError:
                trace['errors'].append('incomplete boundary')
    trace['events'].sort(key=lambda event: event['at'])
    trace['tmp_after'] = directory_bytes(folder)
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--tmp', type=Path, help='existing directory to measure and set as TMPDIR')
    source.add_argument('--replay', type=Path, help='recompute JSON trace; check saved summary if present')
    parser.add_argument('--interval', type=float, default=0.1, help='seconds between scans')
    parser.add_argument('argv', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    argv = args.argv[1:] if args.argv[:1] == ['--'] else args.argv
    if args.replay:
        if argv:
            parser.error('replay does not launch commands')
        try:
            data = json.loads(args.replay.read_text())
            summary = summarize(data['trace'])
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(str(error))
        if 'summary' in data and data['summary'] != summary:
            parser.error('summary disagrees with trace')
        print(json.dumps(summary))
        return 0
    if not argv or not args.tmp.is_dir() or not math.isfinite(args.interval) or args.interval <= 0:
        parser.error('need a command, an existing directory and a positive finite interval')
    trace = run(argv, args.tmp, args.interval)
    print(json.dumps(dict(trace=trace, summary=summarize(trace))))
    code = trace['returncode']
    if code is None:
        return 127
    return 128 - code if code < 0 else code


if __name__ == '__main__':
    sys.exit(main())
