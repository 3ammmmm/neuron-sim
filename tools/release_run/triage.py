"""Triage of pytest JUnit XML files: failures grouped by area, exception type and first ``neuron_sim/`` frame.

    python3 -B tools/release_run/triage.py JUNIT [JUNIT ...] --output FILE.md [--json FILE.json]
            [--failed-list FILE.txt] [--title TEXT] [--top 20] [--root DIR] [--chip-journals DIR]
            [--require-pass]

``JUNIT`` are files or folders (folders are searched for ``*.xml``). The Markdown report has nine sections:
totals, areas, exception types, first ``neuron_sim/`` frames, the most common causes, collection errors, skip
reasons, the slowest tests and, with ``--chip-journals``, the chip shards whose process crashed. ``--json``
writes the same numbers; ``--failed-list`` writes the failing node ids, one per line, so that
``python -m pytest $(cat FILE.txt)`` reruns them.

Exit status: 0; 2 when no JUnit file is found or a file is not valid XML; with ``--require-pass``, 1 unless at
least one case was read and every case passed (a skip counts as not passed). A file that is not valid XML is
listed in the report and the other files are still read; with ``--chip-journals`` the report is written even when
no JUnit file is found, so that the crashed shards are reported. The rerun list (``--failed-list``) also holds the
tests of crashed shards that never finished.

Tracebacks are parsed in the ``--tb=short`` form (``path:line: in function``). Standard library only; this file
never imports ``neuron_sim``. It runs as ``python3 -B tools/release_run/triage.py`` and as
``python -m tools.release_run.triage``.
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    from tools.release_run import junit
except ImportError:
    # Started as a script: the script's own folder is on sys.path, the repository root is not. Put the root
    # (two levels above this file) first and import the sibling module through its package name.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.release_run import junit

ROOT = Path(__file__).resolve().parents[2]
TOP = 20
SKIP_TOP = 15
SLOW_TOP = 20
NO_FRAME = '(none)'

_ASSERT = re.compile(r'^assert(\s|$)')
_NAME = re.compile(r'^([A-Za-z_][\w.]*)(: |$)')
_E_LINE = re.compile(r'^E\s+([A-Za-z_][\w.]*)(:|$)')
_E_TEXT = re.compile(r'^E\s+(.*\S)')
_WORKER_CRASH = re.compile(r"worker '[^']*' crashed")
_SHORT_FRAME = re.compile(r'^(\S+\.py):(\d+): in (\S+)')
_LONG_FRAME = re.compile(r'^(\S+\.py):(\d+): (\w+)$')
_PACKAGE = re.compile(r'(?:^|/)(neuron_sim/)')
_HEX = re.compile(r'0[xX][0-9a-fA-F]+')
_NUMBER = re.compile(r'\b\d+(?:\.\d+)?(?:[eE][-+]?\d+)?\b')
_LONG_QUOTE = re.compile(r"'[^'\n]{41,}'|\"[^\"\n]{41,}\"")
_SPACE = re.compile(r'\s+')
# Result messages that only say where a failure happened; the last ``E`` line of the text says more.
_GENERIC = {'', 'collection failure'}


def _looks_like_class(name):
    return bool(re.match(r'[A-Z]', name.rsplit('.', 1)[-1]))


def _drop_builtins(name):
    return name.removeprefix('builtins.')


def exception_type(case):
    """The exception type of a failed or errored case, read from its message and traceback text.

    In order: pytest-timeout (``Timeout >`` in message or text) -> ``Timeout``; a pytest-xdist worker crash ->
    ``WorkerCrash``; a strict unexpected pass -> ``XPassStrict``; a message starting with ``assert `` ->
    ``AssertionError``; a message that starts with a dotted name holding an upper-case letter followed by ``: ``
    or the end -> that name without ``builtins.``; the last ``E   Name: ...`` line of the text whose name looks
    like a class -> that name; else ``Unknown``.
    """
    message = case.message or ''
    text = case.text or ''
    if 'Timeout >' in message or 'Timeout >' in text:
        return 'Timeout'
    if _WORKER_CRASH.search(message) or _WORKER_CRASH.search(text):
        return 'WorkerCrash'
    if message.startswith('[XPASS(strict)]'):
        return 'XPassStrict'
    first = message.splitlines()[0] if message else ''
    if _ASSERT.match(first):
        return 'AssertionError'
    match = _NAME.match(first)
    if match and re.search(r'[A-Z]', match.group(1)):
        return _drop_builtins(match.group(1))
    found = None
    for line in text.splitlines():
        match = _E_LINE.match(line)
        if match and _looks_like_class(match.group(1)):
            found = match.group(1)
    if found:
        return _drop_builtins(found)
    return 'Unknown'


def _cut(path):
    """Cut a path so it starts at its last ``neuron_sim/`` folder; other paths are returned unchanged."""
    path = path.replace('\\', '/')
    starts = [match.start(1) for match in _PACKAGE.finditer(path)]
    return path[starts[-1]:] if starts else path


def frames(text):
    """Every traceback frame of ``text`` as ``(path, line, function)``, outermost first.

    Reads the short form ``path.py:12: in function`` and the long form ``path.py:12: Word``. A path holding a
    ``neuron_sim/`` folder is cut to start there, so an installed copy and the source tree give the same frame.
    """
    found = []
    for line in (text or '').splitlines():
        match = _SHORT_FRAME.match(line) or _LONG_FRAME.match(line)
        if match:
            found.append((_cut(match.group(1)), int(match.group(2)), match.group(3)))
    return found


def _package_frames(case):
    return [(path, function) for path, _, function in frames(case.text) if path.startswith('neuron_sim/')]


def first_frame(case):
    """The outermost frame inside ``neuron_sim/`` as ``neuron_sim/x/y.py:function``, or ``(none)``."""
    inside = _package_frames(case)
    return f'{inside[0][0]}:{inside[0][1]}' if inside else NO_FRAME


def last_frame(case):
    """The deepest frame inside ``neuron_sim/`` as ``neuron_sim/x/y.py:function``, or ``(none)``."""
    inside = _package_frames(case)
    return f'{inside[-1][0]}:{inside[-1][1]}' if inside else NO_FRAME


def normalise(message):
    """A message reduced so that the same cause gives the same text.

    First line only; hexadecimal numbers -> ``0x?``; numbers -> ``N``; quoted text longer than 40 characters
    -> ``'...'``; whitespace collapsed; cut at 160 characters.
    """
    lines = (message or '').strip().splitlines()
    text = lines[0] if lines else ''
    text = _HEX.sub('0x?', text)
    text = _NUMBER.sub('N', text)
    text = _LONG_QUOTE.sub("'...'", text)
    text = _SPACE.sub(' ', text).strip()
    return text[:160]


def _last_e_line(text):
    found = ''
    for line in (text or '').splitlines():
        match = _E_TEXT.match(line)
        if match:
            found = match.group(1)
    return found


def causes(case):
    """The cause of a failed or errored case: ``(type, first frame, normalised message)``.

    The message is the result message, or the last ``E`` line of the traceback when the message is empty or
    only says ``collection failure``.
    """
    message = case.message if case.message.strip() not in _GENERIC else _last_e_line(case.text)
    return exception_type(case), first_frame(case), normalise(message)


def _failed(case):
    return case.outcome in ('failed', 'error')


def _count(cases):
    counts = Counter(case.outcome for case in cases)
    return {outcome: counts.get(outcome, 0) for outcome in junit.OUTCOMES}


def totals(cases):
    """Counts of every outcome, the number of tests and the total seconds."""
    result = {'tests': len(cases), **_count(cases)}
    result['seconds'] = round(sum(case.seconds for case in cases), 3)
    return result


def area_table(cases):
    """One row per area (``junit.area``): tests and the count of every outcome.

    Sorted by failed plus errors (most first), then by area name.
    """
    groups = defaultdict(list)
    for case in cases:
        groups[junit.area(case.path)].append(case)
    rows = [{'area': name, 'tests': len(members), **_count(members)} for name, members in groups.items()]
    rows.sort(key=lambda row: (-(row['failed'] + row['error']), row['area']))
    return rows


def _most(counter, limit=3):
    return [name for name, _ in sorted(counter.items(), key=lambda item: (-item[1], item[0]))[:limit]]


def exception_table(failed):
    """One row per exception type: count and the three areas with most of them."""
    groups = defaultdict(Counter)
    for case in failed:
        groups[exception_type(case)][junit.area(case.path)] += 1
    rows = [{'type': name, 'count': sum(areas.values()), 'areas': _most(areas)} for name, areas in groups.items()]
    rows.sort(key=lambda row: (-row['count'], row['type']))
    return rows


def frame_table(failed):
    """One row per first ``neuron_sim/`` frame: count and the exception types seen there."""
    groups = defaultdict(Counter)
    for case in failed:
        groups[first_frame(case)][exception_type(case)] += 1
    rows = [{'frame': name, 'count': sum(types.values()), 'types': _most(types, limit=len(types))}
            for name, types in groups.items()]
    rows.sort(key=lambda row: (-row['count'], row['frame']))
    return rows


def cause_table(failed, top=TOP):
    """The ``top`` most common causes, ranked by count (then type, frame and message)."""
    groups = defaultdict(list)
    for case in failed:
        groups[causes(case)].append(case)
    ranked = sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))
    rows = []
    for rank, ((kind, frame, message), members) in enumerate(ranked[:max(top, 0)], 1):
        deepest = Counter(last_frame(case) for case in members)
        rows.append({
            'rank': rank,
            'count': len(members),
            'type': kind,
            'frame': frame,
            'last_frame': _most(deepest, limit=1)[0],
            'message': message,
            'examples': sorted({case.nodeid for case in members})[:3],
        })
    return rows


def _label_key(label):
    return (0, int(label), label) if label.isdigit() else (1, 0, label)


def _last_started(journal):
    """The last node id with a ``start`` event and no ``end`` event after it, or None."""
    try:
        lines = journal.read_text(encoding='utf-8', errors='replace').splitlines()
    except OSError:
        return None
    started = {}
    for index, line in enumerate(lines):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, list) or len(event) < 2 or not isinstance(event[1], str):
            continue
        if event[0] == 'start':
            started[event[1]] = index
        elif event[0] == 'end':
            started.pop(event[1], None)
    if not started:
        return None
    return max(started, key=started.get)


def _events(journal):
    """The well-formed list events of a journal (``[]`` when it cannot be read)."""
    try:
        lines = journal.read_text(encoding='utf-8', errors='replace').splitlines()
    except OSError:
        return []
    events = []
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, list) and event:
            events.append(event)
    return events


def _failed_normally(journal):
    """True when pytest returned 1 (some tests failed) to the shard's worker: the shard finished, its JUnit is whole."""
    return ['returned', 1] in _events(journal)


def unfinished_nodes(journals_dir):
    """Node ids of the crashed shards (see :func:`crashed_shards`) that never reached their ``end`` event.

    These tests have no JUnit record: the test that was running when the shard stopped and the tests of the shard
    that never started. They go into the rerun list next to the failures.
    """
    nodes = set()
    for row in crashed_shards(journals_dir):
        events = _events(Path(journals_dir) / f"{row['shard']}.jsonl")
        collected = next((event[1] for event in events if event[0] == 'collected' and len(event) > 1
                          and isinstance(event[1], list)), [])
        ended = {event[1] for event in events if event[0] == 'end' and len(event) > 1}
        nodes.update(node for node in collected if isinstance(node, str) and node not in ended)
        if row['last_started']:
            nodes.add(row['last_started'])
    return nodes


def crashed_shards(journals_dir):
    """Chip shards whose child process stopped before pytest finished, or exited with an unexpected code.

    Reads every ``<label>.exit`` file of ``journals_dir`` (the label ``collect`` is left out) and, for a
    non-zero code, the ``<label>.jsonl`` journal written by ``tools/run_chip_suite.py`` to find the test that
    was running. A shard that exited 1 after pytest returned 1 only had failing tests (they are in its JUnit file)
    and is not listed. Returns ``[{"shard", "exit", "last_started"}]`` sorted by label; unreadable files and
    lines are skipped.
    """
    folder = Path(journals_dir)
    if not folder.is_dir():
        return []
    rows = []
    for exit_file in sorted(folder.glob('*.exit'), key=lambda path: _label_key(path.stem)):
        label = exit_file.stem
        if label == 'collect':
            continue
        try:
            code = int(exit_file.read_text(encoding='utf-8').strip())
        except (OSError, ValueError):
            continue
        if code and not (code == 1 and _failed_normally(folder / f'{label}.jsonl')):
            rows.append({'shard': label, 'exit': code, 'last_started': _last_started(folder / f'{label}.jsonl')})
    return rows


def build(cases, *, title='Test triage', inputs=(), top=TOP, chip_journals=None):
    """The triage report of ``cases`` as a dict (JSON schema 1)."""
    failed = [case for case in cases if _failed(case)]
    collection = [case for case in failed if case.phase == 'collect']
    skips = Counter(normalise(case.message) for case in cases if case.outcome == 'skipped')
    slowest = sorted(cases, key=lambda case: (-case.seconds, case.nodeid))[:SLOW_TOP]
    return {
        'schema': 1,
        'kind': 'triage',
        'title': title,
        'inputs': [str(item) for item in inputs],
        'totals': totals(cases),
        'areas': area_table(cases),
        'exceptions': exception_table(failed),
        'frames': frame_table(failed),
        'causes': cause_table(failed, top),
        'collection_errors': [{'nodeid': case.nodeid, 'type': exception_type(case), 'message': causes(case)[2]}
                              for case in collection],
        'skips': [{'reason': reason, 'count': count}
                  for reason, count in sorted(skips.items(), key=lambda item: (-item[1], item[0]))[:SKIP_TOP]],
        'slowest': [{'nodeid': case.nodeid, 'seconds': case.seconds} for case in slowest],
        'chip_journals': str(chip_journals) if chip_journals is not None else None,
        'crashed_shards': crashed_shards(chip_journals) if chip_journals is not None else [],
        'failed_nodes': sorted({case.nodeid for case in failed}
                               | (unfinished_nodes(chip_journals) if chip_journals is not None else set())),
    }


class _Markdown(str):
    """Text already formatted for a Markdown table cell."""


def _cell(value):
    """Plain text as one table cell: line breaks become spaces and ``|`` is escaped."""
    text = str(value).replace('\r', ' ').replace('\n', ' ').replace('|', '\\|')
    return text if text.strip() else ' '


def _code(value):
    """``value`` as inline code for a table cell."""
    text = str(value).replace('\r', ' ').replace('\n', ' ')
    if not text or '`' in text:
        return _Markdown(_cell(text))
    return _Markdown('`' + text.replace('|', '\\|') + '`')


def _table(header, rows):
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    for row in rows:
        cells = [value if isinstance(value, _Markdown) else _cell(value) for value in row]
        lines.append('| ' + ' | '.join(cells) + ' |')
    return lines


def render(report):
    """The Markdown text of a report made by :func:`build`."""
    totals_row = report['totals']
    out = [f"# {report['title']}", '']
    out.append('## Totals')
    out.append('')
    if report['inputs']:
        out.append('Inputs: ' + ', '.join(f'`{item}`' for item in report['inputs']))
        out.append('')
    out.extend(_table(['tests', 'passed', 'failed', 'errors', 'skipped', 'xfailed', 'seconds'],
                      [[totals_row['tests'], totals_row['passed'], totals_row['failed'], totals_row['error'],
                        totals_row['skipped'], totals_row['xfailed'], f"{totals_row['seconds']:.1f}"]]))
    out.append('')

    out.extend(['## By area', ''])
    if report['areas']:
        out.extend(_table(['area', 'tests', 'passed', 'failed', 'errors', 'skipped'],
                          [[row['area'], row['tests'], row['passed'], row['failed'], row['error'], row['skipped']]
                           for row in report['areas']]))
    else:
        out.append('No test cases.')
    out.append('')

    out.extend(['## By exception type', ''])
    if report['exceptions']:
        out.extend(_table(['type', 'count', 'areas with most'],
                          [[row['type'], row['count'], ', '.join(row['areas'])] for row in report['exceptions']]))
    else:
        out.append('No failures.')
    out.append('')

    out.extend(['## By first neuron_sim frame', ''])
    if report['frames']:
        out.extend(_table(['frame', 'count', 'exception types'],
                          [[_code(row['frame']), row['count'], ', '.join(row['types'])] for row in report['frames']]))
    else:
        out.append('No failures.')
    out.append('')

    out.extend([f"## Most common causes (top {len(report['causes'])})", ''])
    if report['causes']:
        out.extend(_table(['rank', 'count', 'type', 'first frame', 'deepest frame', 'message', 'examples'],
                          [[row['rank'], row['count'], row['type'], _code(row['frame']), _code(row['last_frame']),
                            row['message'], _Markdown('<br>'.join(_code(node) for node in row['examples']))]
                           for row in report['causes']]))
    else:
        out.append('No failures.')
    out.append('')

    out.extend(['## Collection errors', ''])
    if report['collection_errors']:
        out.extend(_table(['node id', 'type', 'message'],
                          [[_code(row['nodeid']), row['type'], row['message']] for row in report['collection_errors']]))
    else:
        out.append('None.')
    out.append('')

    out.extend(['## Skip reasons', ''])
    if report['skips']:
        out.extend(_table(['reason', 'count'], [[row['reason'], row['count']] for row in report['skips']]))
    else:
        out.append('No skipped tests.')
    out.append('')

    out.extend(['## Slowest tests', ''])
    if report['slowest']:
        out.extend(_table(['node id', 'seconds'],
                          [[_code(row['nodeid']), f"{row['seconds']:.2f}"] for row in report['slowest']]))
    else:
        out.append('No test cases.')
    out.append('')

    if report.get('unreadable'):
        out.extend(['## Unreadable JUnit files', '', 'Their test cases are not counted above:', ''])
        out.extend(f'- `{item}`' for item in report['unreadable'])
        out.append('')

    out.extend(['## Crashed chip shards', ''])
    if report.get('chip_journals') is None:
        out.append('No chip journals were given.')
    elif report['crashed_shards']:
        out.extend(_table(['shard', 'exit', 'test running when it stopped'],
                          [[row['shard'], row['exit'], _code(row['last_started']) if row['last_started'] else NO_FRAME]
                           for row in report['crashed_shards']]))
    else:
        out.append('No shard exited with a non-zero code.')
    out.append('')
    return '\n'.join(out)


def _write(path, text):
    if path == '-':
        sys.stdout.write(text)
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding='utf-8')


def parser():
    result = argparse.ArgumentParser(prog='triage.py', description=__doc__.split('\n\n')[0])
    result.add_argument('junit', nargs='+', metavar='JUNIT', help='JUnit XML files or folders holding them')
    result.add_argument('--output', required=True, help="Markdown report path ('-' for standard output)")
    result.add_argument('--json', help='JSON report path')
    result.add_argument('--failed-list', help='file for the failing node ids, one per line')
    result.add_argument('--title', default='Test triage', help='report title')
    result.add_argument('--top', type=int, default=TOP, help=f'number of causes listed (default {TOP})')
    result.add_argument('--root', default=str(ROOT), help='folder pytest ran in (default: the repository root)')
    result.add_argument('--chip-journals', help='folder of tools/run_chip_suite.py journals and .exit files')
    result.add_argument('--require-pass', action='store_true',
                        help='exit 1 unless at least one case was read and every case passed')
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    found = junit.files(args.junit)
    if not found:
        print(f"triage: no JUnit XML file found in: {' '.join(args.junit)}", file=sys.stderr)
        if args.chip_journals is None:
            return 2
    # One file at a time: a JUnit file cut short (a shard killed while pytest wrote it) must not lose the report of
    # every other file. Unreadable files are listed in the report and make the exit status 2.
    cases, read, unreadable = [], [], []
    for path in found:
        try:
            cases.extend(junit.read([path], root=args.root))
        except ValueError as error:
            print(f'triage: {error}', file=sys.stderr)
            unreadable.append(str(path))
            continue
        read.append(str(path))
    report = build(cases, title=args.title, inputs=read, top=args.top, chip_journals=args.chip_journals)
    report['unreadable'] = unreadable
    _write(args.output, render(report))
    if args.json:
        _write(args.json, json.dumps(report, indent=2) + '\n')
    if args.failed_list:
        _write(args.failed_list, ''.join(node + '\n' for node in report['failed_nodes']))
    totals_row = report['totals']
    print(f"triage: tests={totals_row['tests']} passed={totals_row['passed']} failed={totals_row['failed']} "
          f"errors={totals_row['error']} skipped={totals_row['skipped']} xfailed={totals_row['xfailed']}",
          file=sys.stderr)
    if not found or unreadable:
        return 2
    if args.require_pass and (not cases or totals_row['passed'] != totals_row['tests']):
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
