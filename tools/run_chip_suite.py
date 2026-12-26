"""Run the complete chip suite serially, with pytest and NRT confined to children.

    python3 tools/run_chip_suite.py [pytest arguments]

Run on a Trainium instance. ``--chip`` is added when it is not given. The suite is every test under
``tests/`` that carries the ``chip`` marker: all of ``tests/chip`` (marked by tests/conftest.py) and the
``chip`` parameters of tests elsewhere, such as the trainium run of every example. Each shard runs in a
child process started in the repository root.
"""

import json
import os
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
SUITE = 'tests'
MARKER = 'chip'


class Journal:
    def __init__(self, stream, marker=''):
        self.stream = stream
        self.marker = marker
        self.discovered = Counter()

    def emit(self, *event):
        print(json.dumps(event), file=self.stream, flush=True)

    def pytest_collectreport(self, report):
        if not report.passed:
            self.emit('collection-error', report.nodeid, report.outcome)

    def pytest_keyboard_interrupt(self, excinfo):
        self.emit('interrupted', str(excinfo.value))

    def pytest_internalerror(self, excrepr):
        self.emit('internal-error', str(excrepr))

    def pytest_deselected(self, items):
        for item in items:
            self.emit('deselected', item.nodeid)

    def pytest_itemcollected(self, item):
        self.discovered[item.nodeid] += 1

    def pytest_collection_finish(self, session):
        nodes = [item.nodeid for item in session.items]
        selected = Counter(nodes)
        if self.discovered != selected:
            self.emit('collection-drift', self.discovered - selected, selected - self.discovered)
        if self.marker:
            # Filtered here, after every conftest has added its markers, rather than with -m: a -m
            # deselection would break the check above that the whole tree was collected.
            nodes = [item.nodeid for item in session.items if item.get_closest_marker(self.marker) is not None]
        self.emit('collected', nodes)

    def pytest_runtest_logstart(self, nodeid, location):
        self.emit('start', nodeid)

    def pytest_runtest_logreport(self, report):
        outcome = 'xfail/xpass' if hasattr(report, 'wasxfail') else report.outcome
        self.emit('report', report.nodeid, report.when, outcome)

    def pytest_runtest_logfinish(self, nodeid, location):
        self.emit('end', nodeid)

    def pytest_sessionfinish(self, session, exitstatus):
        self.emit('finish', int(exitstatus))


def limit_host_threads():
    """Keep compiler thread pools within the container's CPU quota."""
    quota_file = Path('/sys/fs/cgroup/cpu.max')
    if not quota_file.is_file() or not hasattr(os, 'sched_getaffinity'):
        return
    quota, period = quota_file.read_text().split()
    if quota == 'max':
        return
    count = max(1, int(quota) // int(period))
    cpus = sorted(os.sched_getaffinity(0))
    if count < len(cpus):
        start = os.getppid() % len(cpus)
        os.sched_setaffinity(0, (cpus + cpus)[start:start + count])
    for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
                     'BLIS_NUM_THREADS'):
        os.environ.setdefault(variable, '1')


def worker():
    limit_host_threads()
    import pytest

    class WorkerJournal(Journal):
        def pytest_configure(self, config):
            if config.getoption('numprocesses', None) or config.getoption('dist', 'no') != 'no':
                raise pytest.UsageError('chip suite requires serial execution; disable pytest-xdist workers')
            if config.option.ignore or config.option.ignore_glob:
                raise pytest.UsageError('full chip inventory required; remove --ignore and --ignore-glob')

        @pytest.hookimpl(wrapper=True, tryfirst=True)
        def pytest_runtest_makereport(self, item, call):
            self.emit('phase', item.nodeid, call.when, 'error' if call.excinfo else 'passed')
            return (yield)

    with open(sys.argv[1], 'x', encoding='utf-8') as stream:
        journal = WorkerJournal(stream, sys.argv[2])
        status = pytest.main(sys.argv[3:], plugins=[journal])
        journal.emit('returned', int(status))
        return status


def invoke(root, directory, label, args, marker=''):
    """Run pytest with ``args`` in a child. With ``marker``, the journal lists only the collected tests
    that carry it."""
    started = monotonic()
    journal = directory / f'{label}.jsonl'
    command = [sys.executable, '-u', '-c', 'from tools.run_chip_suite import worker; raise SystemExit(worker())',
               str(journal), marker, *args]
    print(f'[{label}] pytest {" ".join(args)}', flush=True)
    with (directory / f'{label}.log').open('xb', buffering=0) as log, subprocess.Popen(
        command, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    ) as child:
        while chunk := child.stdout.read1(65536):
            log.write(chunk)
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
    (directory / f'{label}.exit').write_text(f'{child.returncode}\n')
    print(f'[{label}] exit={child.returncode} elapsed={monotonic() - started:.2f}s log={log.name}', flush=True)
    if child.returncode:
        return child.returncode, []
    try:
        events = [json.loads(line) for line in journal.read_text().splitlines()]
    except (OSError, ValueError) as error:
        print(f'[{label}] invalid journal: {error}', flush=True)
        return 1, []
    return 0, events


def shards(nodes):
    groups = defaultdict(list)
    for node in nodes:
        filename = node.partition('::')[0]
        heavy = ('humanoid', 'quadruped', 'capacity', 'large', 'big_model', 'test_candidate_block_boundary')
        isolated = any(key in node.lower() for key in heavy)
        groups[node if isolated else filename].append(node)
    yield from groups.values()


def verify(events, expected=None):
    if events[-2:] != [['finish', 0], ['returned', 0]] or events[0][0] != 'collected':
        raise ValueError(f'incomplete session or collection error: {events[:1]} ... {events[-2:]}')
    nodes = events[0][1]
    if not nodes or len(set(nodes)) != len(nodes):
        raise ValueError(f'empty or duplicate collection: {Counter(nodes).most_common(1)}')
    required = []
    if expected is not None:
        if Counter(nodes) != Counter(expected):
            raise ValueError(f'collection mismatch: missing={Counter(expected) - Counter(nodes)}, '
                             f'unexpected={Counter(nodes) - Counter(expected)}')
        for node in nodes:
            required.append(['start', node])
            for phase in ('setup', 'call', 'teardown'):
                required.append(['phase', node, phase, 'passed'])
                required.append(['report', node, phase, 'passed'])
            required.append(['end', node])
    observed = events[1:-2]
    for wanted, recorded in zip_longest(required, observed):
        if recorded != wanted:
            raise ValueError(f'execution mismatch: expected {wanted}, got {recorded}')
    if expected is None:
        return nodes
    return [event[1] for event in observed if event[0] == 'report' and event[2] == 'call']


def _part(value):
    """``CHIP_SUITE_PART`` as (index from 0, count); empty means the whole run."""
    if not value:
        return 0, 1
    index, _, count = value.partition('/')
    index, count = int(index), int(count)
    if not 1 <= index <= count:
        raise SystemExit(f'CHIP_SUITE_PART must be i/n with 1 <= i <= n, not {value!r}')
    return index - 1, count


def run(root, args):
    if '--chip' not in args:
        args = ['--chip', *args]
    directory = Path(tempfile.mkdtemp(prefix='chip-suite-'))
    print(f'Logs and node journals: {directory}', flush=True)
    status, events = invoke(root, directory, 'collect', [*args, '--collect-only', SUITE], MARKER)
    if status:
        return status
    try:
        baseline = verify(events)
    except ValueError as error:
        print(error, flush=True)
        return 1
    completed = Counter()
    groups = list(shards(baseline))
    print(f'collected={len(baseline)} shards={len(groups)}', flush=True)
    part, parts = _part(os.environ.get('CHIP_SUITE_PART', ''))
    if parts > 1:
        # One part of a run split over several chips: shards part, part + parts, ...; the numbers stay global so
        # the journals of all parts can share one folder.
        baseline = [node for number, group in enumerate(groups, 1) if (number - 1) % parts == part for node in group]
        print(f'part {part + 1} of {parts}: {len(baseline)} tests', flush=True)
    for number, group in enumerate(groups, 1):
        if (number - 1) % parts != part:
            continue
        code, events = invoke(root, directory, str(number), [*args, *group])
        if not code:
            try:
                completed.update(verify(events, group))
            except ValueError as error:
                print(f'[{number}] {error}', flush=True)
                code = 1
        status = status or code
    missing = Counter(baseline) - completed
    extra = completed - Counter(baseline)
    print(f'collected={len(baseline)} verified={completed.total()} missing={missing.total()} extra={extra.total()}')
    if missing or extra:
        print(f'Unverified: {list(missing.elements())}\nUnexpected: {list(extra.elements())}')
        return status or 1
    return status


if __name__ == '__main__':
    result = run(ROOT, sys.argv[1:])
    raise SystemExit(result if result >= 0 else 128 - result)
