"""Read pytest JUnit XML files into ``Case`` records that carry pytest node ids.

pytest writes each test as a ``<testcase>`` element. It builds the ``classname`` and ``name`` attributes from the
node id: it splits the node id on ``::``, turns ``/`` into ``.`` and drops ``.py`` in the first part, and keeps the
parameter part (``[...]``) on the last name. :func:`node_id` reverses that, so a failing case can be rerun with
``python -m pytest <nodeid>``.

    from tools.release_run import junit
    cases = junit.read(['results/junit'], root='.')

Standard library only; nothing here imports ``neuron_sim``.
"""

import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

OUTCOMES = ('passed', 'failed', 'error', 'skipped', 'xfailed')

# Most severe first: when a test case has several result elements, the first outcome in this order wins.
_SEVERITY = ('error', 'failed', 'xfailed', 'skipped')

_WRAPPED = re.compile(r'^failed on (setup|teardown) with "(.*)"$', re.DOTALL)
_TEST_PART = re.compile(r'^test_')


@dataclass(frozen=True)
class Case:
    """One ``<testcase>`` element.

    ``nodeid`` is the pytest node id, for example ``tests/rigid/core/test_x.py::TestA::test_b[1-2]``; a
    collection error has the file path as node id. ``path`` is the test file (``''`` when it cannot be told).
    ``outcome`` is one of :data:`OUTCOMES`; ``phase`` is ``call``, ``setup``, ``teardown`` or ``collect``.
    ``message`` and ``text`` are the message attribute and the text of the result element (``''`` when the
    test passed). ``source`` is the XML file the case was read from.
    """

    nodeid: str
    path: str
    name: str
    outcome: str
    phase: str
    message: str
    text: str
    seconds: float
    source: str


def files(paths):
    """Return the XML files named by ``paths``, sorted.

    A file is taken as given (whatever its suffix); a directory is searched recursively for ``*.xml``. Paths
    that do not exist are left out. ``paths`` is one path or an iterable of paths.
    """
    if isinstance(paths, str | os.PathLike):
        paths = [paths]
    found = set()
    for item in paths:
        path = Path(item)
        if path.is_dir():
            found.update(child for child in path.rglob('*.xml') if child.is_file())
        elif path.is_file():
            found.add(path)
    return sorted(found)


def _module_path(parts):
    return '/'.join(parts) + '.py'


def _dotted(file):
    """``tests/a/test_b.py`` -> ``tests.a.test_b``."""
    file = file.replace('\\', '/')
    file = re.sub(r'\.py$', '', file)
    return file.replace('/', '.')


def node_id(classname, name, file=None, root=None):
    """Rebuild the pytest node id from the ``classname`` and ``name`` attributes of a test case.

    Returns ``(nodeid, path)``. ``file`` is the ``file`` attribute that ``junit_family=xunit1`` adds; ``root``
    is the folder pytest ran in, used to find which leading parts of ``classname`` name a module file.

    1. An empty ``classname`` is a collection error: ``name`` is the dotted module (or folder) path.
    2. Otherwise, with ``root``, the longest leading part of ``classname`` whose ``.py`` file exists is the
       module and the rest are classes. When that does not decide, ``file`` is used if its dotted form is a
       leading part of ``classname``; else the module ends at the last part that starts with ``test_``.
    """
    classname = classname or ''
    name = name or ''
    root = Path(root) if root is not None else None
    if file:
        file = file.replace('\\', '/')

    if not classname:
        if file and _dotted(file) == name:
            return file, file
        parts = name.split('.')
        if root is not None:
            candidate = _module_path(parts)
            if not (root / candidate).is_file() and (root / '/'.join(parts)).is_dir():
                folder = '/'.join(parts)
                return folder, folder
        path = _module_path(parts) if name else ''
        return path, path

    parts = classname.split('.')
    split = None
    if root is not None:
        for index in range(len(parts), 0, -1):
            if (root / _module_path(parts[:index])).is_file():
                split = index
                break
    if split is None and file:
        dotted = _dotted(file)
        if classname == dotted or classname.startswith(dotted + '.'):
            split = len(dotted.split('.'))
    if split is None:
        tests = [index for index, part in enumerate(parts) if _TEST_PART.match(part)]
        split = tests[-1] + 1 if tests else len(parts)

    path = _module_path(parts[:split])
    classes = parts[split:]
    nodeid = path + ''.join('::' + part for part in classes) + '::' + name
    return nodeid, path


def area(path):
    """The area of a test file: the top-level folder under ``tests/``.

    ``tests/rigid/core/test_x.py`` -> ``rigid``; ``tests/chip/rigid/test_x.py`` -> ``chip/rigid``;
    ``tests/chip/test_x.py`` -> ``chip``; ``tests/test_x.py`` -> ``tests``; ``''`` -> ``unknown``. A folder
    (the path of a conftest error, ``node_id``) is its own area: ``tests/contact`` -> ``contact``,
    ``tests/chip/rigid`` -> ``chip/rigid``. A path outside ``tests/`` gives its first folder, or ``(root)``
    for a file at the top.
    """
    if not path:
        return 'unknown'
    parts = [part for part in path.replace('\\', '/').split('/') if part and part != '.']
    if not parts:
        return 'unknown'
    if parts[0] != 'tests':
        return parts[0] if len(parts) > 1 else '(root)'
    folders = parts[1:] if not PurePosixPath(parts[-1]).suffix else parts[1:-1]
    if not folders:
        return 'tests'
    if folders[0] == 'chip' and len(folders) > 1:
        return f'chip/{folders[1]}'
    return folders[0]


def _result(element, collect):
    """``(outcome, phase, message, text)`` of one result child, or None for other children."""
    tag = element.tag
    message = element.get('message') or ''
    text = element.text or ''
    if tag == 'failure':
        return 'failed', 'collect' if collect else 'call', message, text
    if tag == 'error':
        wrapped = _WRAPPED.match(message)
        if wrapped:
            return 'error', wrapped.group(1), wrapped.group(2), text
        if collect or message == 'collection failure':
            return 'error', 'collect', message, text
        return 'error', 'call', message, text
    if tag == 'skipped':
        outcome = 'xfailed' if element.get('type') == 'pytest.xfail' else 'skipped'
        return outcome, 'collect' if collect else 'call', message, text
    return None


def _pick(results):
    """The most severe result; a teardown error after a failure keeps the failure."""
    if not results:
        return 'passed', 'call', '', ''
    failures = [result for result in results if result[0] == 'failed']
    errors = [result for result in results if result[0] == 'error']
    if failures and errors and all(result[1] == 'teardown' for result in errors):
        return failures[0]
    for outcome in _SEVERITY:
        for result in results:
            if result[0] == outcome:
                return result
    return results[0]


def _seconds(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _case(element, source, root):
    classname = element.get('classname') or ''
    name = element.get('name') or ''
    collect = not classname
    nodeid, path = node_id(classname, name, element.get('file'), root)
    results = [result for child in element if (result := _result(child, collect)) is not None]
    outcome, phase, message, text = _pick(results)
    if collect and outcome == 'passed':
        phase = 'collect'
    return Case(nodeid=nodeid, path=path, name=name, outcome=outcome, phase=phase, message=message, text=text,
                seconds=_seconds(element.get('time')), source=str(source))


def read(paths, root=None):
    """Every ``<testcase>`` of every file named by ``paths`` (see :func:`files`), in file order.

    Raises ``ValueError`` naming the file when a file is not well-formed XML.
    """
    cases = []
    for file in files(paths):
        try:
            tree = ET.parse(file)
        except (ET.ParseError, OSError) as error:
            raise ValueError(f'{file}: not a readable JUnit XML file: {error}') from error
        cases.extend(_case(element, file, root) for element in tree.getroot().iter('testcase'))
    return cases
