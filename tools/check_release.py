#!/usr/bin/env python3
"""Check that the repository is ready to be released: versions, dependencies, licence files and clean text.

    python3 tools/check_release.py                  every check; exit 1 when anything is found
    python3 tools/check_release.py --release        also the checks that hold only on a release commit
    python3 tools/check_release.py --write-notices  regenerate THIRD_PARTY_NOTICES.md, then run the checks
    python3 tools/check_release.py --words FILE     extra forbidden patterns (one regular expression per line,
                                                    '#' starts a comment, blank lines are ignored);
                                                    default: the file named by $NEURON_SIM_RELEASE_WORDS
    python3 tools/check_release.py --root DIR       work on another checkout (default: the parent of tools/)
    python3 tools/check_release.py --exclude GLOB   leave matching paths out of the content checks (repeatable)
    python3 tools/check_release.py --show N         list at most N findings per check (default 40; 0 lists all)

Standard library only. The script reads files as text, ``pyproject.toml`` with ``tomllib`` and Python sources
with ``ast``; it imports nothing from the package and runs no other program, so it works without NumPy, MuJoCo
or the device toolchain.

Checks (each finding is a line ``path:line: [check] message``; a ``note:`` line is printed but does not fail):

  version       ``neuron_sim/__init__.py`` binds ``__version__`` once, to a string literal that is a public
                PEP 440 version; ``pyproject.toml`` reads the version from it (``dynamic``) and states none of
                its own; the first section of ``CHANGELOG.md`` is ``## [Unreleased]`` or the current version.
                ``--release``: the first section is ``## [<version>] - YYYY-MM-DD`` for the current version,
                and an ``## [Unreleased]`` section above it is empty.
  dependencies  ``requires-python`` has a lower bound and no upper bound; every toolchain package named in an
                extra carries exactly the floor of ``neuron_sim/ops/toolchain.py`` ``PACKAGES``; the runtime
                ``mujoco`` requirement is a range; the ``test`` extra pins ``mujoco`` to the version the
                reference tolerances were measured with (``tests/support/mujoco_reference/mjref.py``).
  licence       ``LICENSE`` and ``THIRD_PARTY_NOTICES.md`` exist and are listed as licence files; the notices
                equal what ``--write-notices`` generates. ``--release``: the classifier that blocks uploads
                is gone (without ``--release`` it is a note).
  headers       Every ``.py`` and ``.xml`` file with an ``Adapted from <url>;`` header names a project of
                ``UPSTREAM``; a ``.py`` file keeps at least one copyright line; every copyright holder belongs
                to one of the file's projects. A header without ``Upstream files:`` is a note.
  paths         No machine-specific path: home folders, ``/etc/*.json``, ``/srv``, ``/mnt``, ``/scratch``,
                IPv4 addresses.
  words         No wording about the history of the code or its verification (built-in list), and none of
                the patterns of the ``--words`` file. The built-in list names no organisation or person.
  secrets       No access key, token or private key.
  size          No file over 2,000,000 bytes.

The content checks (paths, words, secrets) leave out this script and ``tests/test_release.py``, which hold the
patterns, and every path matched by an ``--exclude`` glob.
"""

import argparse
import ast
import collections
import fnmatch
import os
import re
import sys
import tomllib
from pathlib import Path

sys.dont_write_bytecode = True

PACKAGE = 'neuron_sim'
NOTICES = 'THIRD_PARTY_NOTICES.md'
LICENSE = 'LICENSE'
CHANGELOG = 'CHANGELOG.md'
PYPROJECT = 'pyproject.toml'
VERSION_FILE = f'{PACKAGE}/__init__.py'
TOOLCHAIN_FILE = f'{PACKAGE}/ops/toolchain.py'
MJREF_FILE = 'tests/support/mujoco_reference/mjref.py'
ASSETS_README = f'{PACKAGE}/assets/README.md'
PRIVATE_CLASSIFIER = 'Private :: Do Not Upload'
WORDS_VARIABLE = 'NEURON_SIM_RELEASE_WORDS'
SELF_FILES = frozenset(('tools/check_release.py', 'tests/test_release.py'))
SKIP_DIRS = frozenset(('.git', '__pycache__', '.pytest_cache', '.ruff_cache', '.mypy_cache', '.neuron_cache'))
# Build output and environments are skipped at the top only (as in .gitignore), so no source folder is hidden.
ROOT_SKIP_DIRS = frozenset(('build', 'dist', '.venv', 'venv'))
BINARY_SUFFIXES = frozenset(('.png', '.jpg', '.jpeg', '.gif', '.webp', '.stl', '.obj', '.neff', '.npz', '.npy',
                             '.pkl', '.so', '.tgz', '.gz', '.zip', '.bundle'))
SIZE_LIMIT = 2_000_000
CHECKS = ('version', 'dependencies', 'licence', 'headers', 'paths', 'words', 'secrets', 'size')

UPSTREAM = (
    # (name, urls, licence of the upstream project, copyright holders expected in its files, file with the
    # licence text that ships with the package)
    ('MuJoCo (including MJX)', ('https://github.com/google-deepmind/mujoco',), 'Apache License 2.0',
     ('DeepMind Technologies Limited', 'Svetoslav Kolev'), 'LICENSES/Apache-2.0.txt'),
    ('MuJoCo Warp', ('https://github.com/google-deepmind/mujoco_warp',), 'Apache License 2.0',
     ('DeepMind Technologies Limited', 'The Newton Developers'), 'LICENSES/Apache-2.0.txt'),
    ('libccd', ('https://github.com/danfis/libccd',), 'BSD 3-Clause License', ('Daniel Fiser',),
     'LICENSES/BSD-3-Clause-libccd.txt'),
    ('Cycles', ('https://projects.blender.org/blender/cycles', 'https://github.com/blender/cycles'),
     'Apache License 2.0', ('Blender Foundation', 'Blender Authors'), 'LICENSES/Apache-2.0.txt'),
)
PROJECT_OF_URL = {url: name for name, urls, _, _, _ in UPSTREAM for url in urls}
HOLDERS = {name: holders for name, _, _, holders, _ in UPSTREAM}
LICENCE_TEXTS = tuple(dict.fromkeys(text for *_, text in UPSTREAM))

PEP440_PUBLIC = re.compile(r'^\d+(\.\d+)*((a|b|rc)\d+)?(\.post\d+)?(\.dev\d+)?$')
RELEASE_HEADING = re.compile(r'^## \[(?P<version>[^\]]+)\] - (?P<date>\d{4}-\d{2}-\d{2})$')
REQUIREMENT = re.compile(r'^([A-Za-z0-9_.-]+)\s*(\[[^\]]*\])?\s*([^;]*?)\s*(;.*)?$')
ADAPTED = re.compile(r'^Adapted from (\S+?);')
COPYRIGHT = re.compile(r'^Copyright\s+(?:\([cC]\)\s*)?\d{4}(?:\s*[-,]\s*\d{4})*\s*,?\s*(?P<holder>.*)$')
FIELD = re.compile(r'^(Copyright\b|Adapted from |Upstream files?:|Changes:)')

PATH_PATTERNS = (
    (re.compile(r'/home/[A-Za-z0-9_.-]+/'), 'a home folder'),
    (re.compile(r'/Users/[A-Za-z0-9_.-]+/'), 'a home folder'),
    (re.compile(r'[A-Za-z]:\\Users\\'), 'a home folder'),
    (re.compile(r'/etc/[\w.-]+\.json'), 'a machine configuration file'),
    (re.compile(r'/(srv|mnt|scratch)/[\w.-]+'), 'a machine-specific mount'),
)
IPV4 = re.compile(r'(?<![\w.])(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?![\w.])')
WORD_PATTERNS = (
    re.compile(r'\bfirst[- ]version\b', re.IGNORECASE),
    re.compile(r'\bsecond[- ]version\b', re.IGNORECASE),
    re.compile(r'\b(has|have) not been (run|executed)\b', re.IGNORECASE),
    re.compile(r'\bnever been (run|executed)\b', re.IGNORECASE),
    re.compile(r'\bnot been run yet\b', re.IGNORECASE),
    re.compile(r'\bUNVERIFIED\b'),
    re.compile(r'Co-Authored-By:', re.IGNORECASE),
)
SECRET_PATTERNS = (
    (re.compile(r'AKIA[0-9A-Z]{16}'), 'an AWS access key id'),
    (re.compile(r'ghp_[A-Za-z0-9]{30,}'), 'a GitHub token'),
    (re.compile(r'github_pat_[A-Za-z0-9_]{20,}'), 'a GitHub token'),
    (re.compile(r'sk-[A-Za-z]+-[A-Za-z0-9_-]{20,}'), 'an API secret key'),
    (re.compile(r'-----BEGIN [A-Z ]*PRIVATE KEY-----'), 'a private key'),
    (re.compile(r'xox[abp]-[A-Za-z0-9-]{10,}'), 'a chat token'),
)


class Adapted(collections.namedtuple('Adapted', 'path projects copyrights upstream_files changes urls')):
    """One file with an ``Adapted from`` header.

    ``projects`` are the ``UPSTREAM`` names of the known URLs, in ``UPSTREAM`` order; ``copyrights`` the copyright
    lines of the header as written; ``upstream_files`` and ``changes`` the joined text of those fields ('' when
    absent); ``urls`` every URL the header names, known or not, with the line it is on.
    """


class Report:
    """Findings (which fail) and notes (which are printed only), per check."""

    def __init__(self):
        self.findings = collections.defaultdict(list)      # check -> [(path, line, message)]
        self.notes = collections.defaultdict(list)

    def find(self, check, path, line, message):
        self.findings[check].append((path, line, message))

    def note(self, check, path, line, message):
        self.notes[check].append((path, line, message))


# Files ---------------------------------------------------------------------------------------------------------

def walk(root):
    """Every file under ``root`` outside the skipped folders (and not named like one), as sorted repository-relative
    POSIX paths."""
    found = []
    for folder, folders, files in os.walk(root):
        relative = os.path.relpath(folder, root)
        skipped = SKIP_DIRS | ROOT_SKIP_DIRS if relative == '.' else SKIP_DIRS
        folders[:] = sorted(name for name in folders if name not in skipped and not name.endswith('.egg-info'))
        for name in files:
            if name in SKIP_DIRS:                   # a worktree's .git is a file naming the real folder
                continue
            path = name if relative == '.' else f'{Path(relative).as_posix()}/{name}'
            found.append(path)
    return sorted(found)


def is_binary(root, path):
    """True for a file with a binary extension or a NUL byte in its first 8 KB."""
    if os.path.splitext(path)[1].lower() in BINARY_SUFFIXES:
        return True
    try:
        with open(os.path.join(root, path), 'rb') as handle:
            return b'\0' in handle.read(8192)
    except OSError:
        return True


def read_text(root, path):
    """The file as text (UTF-8, undecodable bytes replaced), or None when it cannot be read."""
    try:
        with open(os.path.join(root, path), 'rb') as handle:
            return handle.read().decode('utf-8', errors='replace')
    except OSError:
        return None


def line_of(text, needle, after=None):
    """The 1-based line of the first occurrence of ``needle`` in ``text`` (after the first ``after``, when that
    occurs); 0 when it does not occur."""
    if text is None:
        return 0
    start = text.find(after) if after else -1
    at = text.find(needle, max(start, 0))
    return 0 if at < 0 else text.count('\n', 0, at) + 1


# Headers and notices --------------------------------------------------------------------------------------------

def header_lines(path, text):
    """The lines of the attribution header: (line number, text without the comment marker).

    A ``.py`` header is the leading block of ``#`` comment lines. An ``.xml`` header is the first ``<!-- -->``
    comment of the file. Other files have none.
    """
    lines = text.splitlines()
    if path.endswith('.py'):
        found = []
        for number, line in enumerate(lines, 1):
            if not line.startswith('#'):
                break
            found.append((number, line[1:]))
        return found
    if path.endswith('.xml'):
        start = text.find('<!--')
        if start < 0:
            return []
        end = text.find('-->', start)
        end = len(text) if end < 0 else end
        first = text.count('\n', 0, start) + 1
        body = text[start + 4:end].split('\n')
        return [(first + offset, line) for offset, line in enumerate(body)]
    return []


def parse_header(path, text):
    """The ``Adapted`` record of one file, or None when its header has no ``Adapted from`` line."""
    urls, copyrights = [], []
    fields = {'upstream': [], 'changes': []}
    current = None
    for number, raw in header_lines(path, text):
        line = raw.strip()
        if path.endswith('.py'):
            continued = raw.startswith('   ') and current is not None and line != ''
        else:
            continued = current is not None and line != '' and FIELD.match(line) is None
        if continued:
            fields[current].append(line)
            continue
        current = None
        adapted = ADAPTED.match(line)
        if adapted:
            urls.append((adapted.group(1), number))
        elif line.startswith('Copyright '):
            copyrights.append((line, number))
        elif line.startswith(('Upstream files:', 'Upstream file:')):
            current = 'upstream'
            fields[current].append(line.split(':', 1)[1].strip())
        elif line.startswith('Changes:'):
            current = 'changes'
            fields[current].append(line.split(':', 1)[1].strip())
    if not urls:
        return None
    named = {PROJECT_OF_URL[url] for url, _ in urls if url in PROJECT_OF_URL}
    projects = tuple(name for name, _, _, _, _ in UPSTREAM if name in named)
    return Adapted(path, projects, tuple(copyrights), ' '.join(part for part in fields['upstream'] if part),
                   ' '.join(part for part in fields['changes'] if part), tuple(urls))


def adapted_files(root):
    """Every ``.py`` and ``.xml`` file under ``root`` with an ``Adapted from`` header, sorted by path."""
    found = []
    for path in walk(root):
        if not path.endswith(('.py', '.xml')):
            continue
        text = read_text(root, path)
        if text is None:
            continue
        record = parse_header(path, text)
        if record is not None:
            found.append(record)
    return found


def holder_of(line):
    """The holder named by a copyright line ('Copyright 2021 X' -> 'X'); None when the line has no year."""
    match = COPYRIGHT.match(line)
    return match.group('holder').strip() if match else None


def holder_matches(holder, expected):
    """True when ``holder`` is ``expected``, possibly followed by an e-mail address or more text."""
    return holder == expected or (holder.startswith(expected) and holder[len(expected)] in ' <,')


def project_of_copyright(line, projects):
    """The first of ``projects`` (in ``UPSTREAM`` order) whose holders include the line's holder, or None."""
    holder = holder_of(line)
    if holder is None:
        return None
    for name in projects:
        if any(holder_matches(holder, expected) for expected in HOLDERS[name]):
            return name
    return None


def _cell(text):
    return text.replace('|', '\\|')


def render_notices(root, records=None):
    """The text of ``THIRD_PARTY_NOTICES.md`` generated from the headers of the adapted files.

    Deterministic: projects in ``UPSTREAM`` order (a project without a file is left out), files sorted by path,
    copyright lines sorted and unique, LF line endings, one newline at the end. ``records`` (the result of
    ``adapted_files(root)``) saves a second walk when the caller already has it.
    """
    records = adapted_files(root) if records is None else records
    out = [
        '# Third-party notices',
        '',
        'Draft for review. The terms for neuron_sim itself are in LICENSE; this file does not change them.',
        '',
        'Some files of this repository are adapted from the projects below. Each such file keeps the upstream '
        'copyright',
        'lines at its top and says where it comes from (`Adapted from <url>; upstream terms apply to the original',
        'portions.`). The upstream terms apply to the original portions of those files.',
        '',
        'This file is generated from those headers by `python3 tools/check_release.py --write-notices`. Do not '
        'edit it by hand.',
    ]
    for name, urls, licence, _, text in UPSTREAM:
        files = [record for record in records if name in record.projects]
        if not files:
            continue
        lines = sorted({line for record in files for line, _ in record.copyrights
                        if project_of_copyright(line, record.projects) == name})
        package = sum(1 for record in files if record.path.startswith(f'{PACKAGE}/'))
        tests = sum(1 for record in files if record.path.startswith('tests/'))
        other = len(files) - package - tests
        count = f'{package} in the package, {tests} in the tests'
        if other:
            count += f', {other} elsewhere'
        out += ['', f'## {name}', '', f'- Source: {", ".join(urls)}', f'- Upstream licence: {licence}',
                f'- Licence text: `{text}`']
        if lines:
            out.append('- Copyright lines kept in the adapted files:')
            out += [f'  - {line}' for line in lines]
        out += [f'- Adapted files: {count} (the tests are not part of the installed package)', '',
                '| File | Upstream files |', '|---|---|']
        out += [f'| `{record.path}` | {_cell(record.upstream_files)} |' for record in files]
    out += [
        '',
        '## Model files',
        '',
        f'The model files under `{PACKAGE}/assets/models/` that were copied from MuJoCo without a header of their '
        'own are',
        f'listed, with their upstream paths, in `{ASSETS_README}`.',
    ]
    return '\n'.join(out) + '\n'


def write_notices(root, records=None):
    """Write ``THIRD_PARTY_NOTICES.md`` (LF line endings) and return its path."""
    path = os.path.join(root, NOTICES)
    with open(path, 'w', encoding='utf-8', newline='\n') as handle:
        handle.write(render_notices(root, records))
    return path


# Source facts read without importing anything ----------------------------------------------------------------

def module_assignments(root, path, name):
    """(line, value node) of every module-level assignment to ``name`` in a Python file; None when unreadable."""
    text = read_text(root, path)
    if text is None:
        return None
    try:
        tree = ast.parse(text, filename=path)
    except SyntaxError:
        return None
    found = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
                found.append((node.lineno, node.value))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            found.append((node.lineno, node.value))
    return found


def literal(root, path, name):
    """The literal value bound to ``name`` at module level, or None when absent, unreadable or not a literal."""
    found = module_assignments(root, path, name)
    if not found or found[-1][1] is None:
        return None
    try:
        return ast.literal_eval(found[-1][1])
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None


def load_pyproject(root, report, check):
    """The parsed ``pyproject.toml`` and its text; a finding under ``check`` and ({}, None) when it fails."""
    text = read_text(root, PYPROJECT)
    if text is None:
        report.find(check, PYPROJECT, 0, 'the file does not exist')
        return {}, None
    try:
        return tomllib.loads(text), text
    except tomllib.TOMLDecodeError as error:
        report.find(check, PYPROJECT, 0, f'does not parse: {error}')
        return {}, None


def normal_name(name):
    """A distribution name normalised for comparison (PEP 503)."""
    return re.sub(r'[-_.]+', '-', name).lower()


def requirement(text):
    """(normalised name, [specifiers]) of a requirement string; None when it does not parse."""
    match = REQUIREMENT.match(text.strip())
    if match is None:
        return None
    specifiers = [part.strip().replace(' ', '') for part in match.group(3).split(',') if part.strip()]
    return normal_name(match.group(1)), specifiers


# Checks ----------------------------------------------------------------------------------------------------------

def check_version(root, project, pyproject_text, release, report):
    found = module_assignments(root, VERSION_FILE, '__version__')
    version = None
    if found is None:
        report.find('version', VERSION_FILE, 0, 'the file does not exist or does not parse')
    elif len(found) != 1:
        report.find('version', VERSION_FILE, found[0][0] if found else 0,
                    f'__version__ must be bound exactly once at module level (found {len(found)})')
    else:
        line, node = found[0]
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            report.find('version', VERSION_FILE, line, '__version__ must be a string literal (pyproject.toml reads '
                        'it without importing the package)')
        elif not PEP440_PUBLIC.match(node.value):
            report.find('version', VERSION_FILE, line, f'__version__ {node.value!r} is not a public PEP 440 version')
        else:
            version = node.value
    if pyproject_text is not None:
        table = project.get('project', {})
        if 'version' in table:
            report.find('version', PYPROJECT, line_of(pyproject_text, 'version ='), '[project] states a version; '
                        f'read it from {VERSION_FILE} instead (dynamic = ["version"])')
        if 'version' not in table.get('dynamic', []):
            report.find('version', PYPROJECT, line_of(pyproject_text, '[project]'),
                        '"version" is not in [project] dynamic')
        attr = project.get('tool', {}).get('setuptools', {}).get('dynamic', {}).get('version', {})
        if not isinstance(attr, dict) or attr.get('attr') != f'{PACKAGE}.__version__':
            report.find('version', PYPROJECT, line_of(pyproject_text, '[tool.setuptools.dynamic]'),
                        f'[tool.setuptools.dynamic] version must be {{ attr = "{PACKAGE}.__version__" }}')
    text = read_text(root, CHANGELOG)
    if text is None:
        report.find('version', CHANGELOG, 0, 'the file does not exist')
        return
    lines = text.splitlines()
    sections = [(number, line.rstrip()) for number, line in enumerate(lines, 1) if line.startswith('## ')]
    if not sections:
        report.find('version', CHANGELOG, 0, 'no "## " section heading')
        return
    def is_current(heading):
        match = RELEASE_HEADING.match(heading)
        return match is not None and (version is None or match.group('version') == version)

    shown = version or '<version>'
    number, heading = sections[0]
    if heading != '## [Unreleased]' and not is_current(heading):
        report.find('version', CHANGELOG, number, f'the first section must be "## [Unreleased]" or "## [{shown}] '
                    f'- YYYY-MM-DD", not {heading!r}')
        return
    if not release:
        return
    if heading == '## [Unreleased]':
        end = sections[1][0] - 1 if len(sections) > 1 else len(lines)
        items = [line for line in lines[number:end] if line.lstrip().startswith(('- ', '* '))]
        if items:
            report.find('version', CHANGELOG, number, '## [Unreleased] still lists changes: move them into the '
                        'section of the release')
        if len(sections) < 2:
            report.find('version', CHANGELOG, number, f'no "## [{shown}] - YYYY-MM-DD" section for the release')
            return
        number, heading = sections[1]
    if not is_current(heading):
        report.find('version', CHANGELOG, number, f'the release section must be "## [{shown}] - YYYY-MM-DD", '
                    f'not {heading!r}')


def check_dependencies(root, project, pyproject_text, report):
    if pyproject_text is None:
        return
    table = project.get('project', {})
    python = table.get('requires-python')
    where = line_of(pyproject_text, 'requires-python')
    if not python:
        report.find('dependencies', PYPROJECT, where, 'requires-python is missing')
    else:
        specifiers = [part.strip() for part in python.split(',')]
        if not any(part.startswith(('>=', '>', '~=', '==')) for part in specifiers):
            report.find('dependencies', PYPROJECT, where, f'requires-python {python!r} has no lower bound')
        if any(part.startswith(('<', '~=', '==')) for part in specifiers):
            report.find('dependencies', PYPROJECT, where, f'requires-python {python!r} has an upper bound; it '
                        'stops installs on newer Python and breaks the lock files of projects that depend on this '
                        'one (limit a toolchain extra with an environment marker instead)')
    floors = {}
    packages = literal(root, TOOLCHAIN_FILE, 'PACKAGES')
    if not isinstance(packages, dict):
        report.find('dependencies', TOOLCHAIN_FILE, 0, 'no literal PACKAGES dict (import name -> (distribution, '
                    'minimum version)) to compare the extras with')
    else:
        for module, entry in packages.items():
            if (not isinstance(entry, tuple) or len(entry) != 2
                    or not all(isinstance(part, str) for part in entry)):
                report.find('dependencies', TOOLCHAIN_FILE, 0, f'PACKAGES[{module!r}] is not a (distribution, '
                            'minimum version) pair of strings')
                continue
            floors[normal_name(entry[0])] = entry[1]
    extras = table.get('optional-dependencies', {})
    for extra, requirements in sorted(extras.items()):
        for text in requirements:
            parsed = requirement(text)
            line = line_of(pyproject_text, text, f'{extra} =')
            if parsed is None:
                report.find('dependencies', PYPROJECT, line, f'extra {extra}: cannot read the requirement {text!r}')
                continue
            name, specifiers = parsed
            if name in floors and specifiers != [f'>={floors[name]}']:
                report.find('dependencies', PYPROJECT, line, f'extra {extra}: {text!r} '
                            f'must be exactly "{name}>={floors[name]}" (the floor in {TOOLCHAIN_FILE} PACKAGES)')
    runtime = [(text, requirement(text)) for text in table.get('dependencies', [])]
    mujoco = [(text, parsed) for text, parsed in runtime if parsed and parsed[0] == 'mujoco']
    if not mujoco:
        report.find('dependencies', PYPROJECT, line_of(pyproject_text, 'dependencies'), 'the runtime '
                    'dependencies do not name mujoco')
    for text, (_, specifiers) in mujoco:
        ranged = (any(part.startswith('>=') for part in specifiers) and any(part.startswith('<') for part in specifiers)
                  and not any(part.startswith('==') for part in specifiers))
        if not ranged:
            report.find('dependencies', PYPROJECT, line_of(pyproject_text, text), f'the runtime requirement {text!r} '
                        'must be a range (">=" and "<"); the exact version is pinned by the test extra')
    pinned = literal(root, MJREF_FILE, 'MUJOCO_VERSION')
    if not isinstance(pinned, str):
        report.find('dependencies', MJREF_FILE, 0, 'no string literal MUJOCO_VERSION')
        return
    test = [requirement(text) for text in extras.get('test', [])]
    pins = [parsed[1] for parsed in test if parsed and parsed[0] == 'mujoco']
    if pins != [[f'=={pinned}']]:
        report.find('dependencies', PYPROJECT, line_of(pyproject_text, 'test ='), f'the test extra must pin '
                    f'"mujoco=={pinned}" (MUJOCO_VERSION in {MJREF_FILE})')


def check_licence(root, project, pyproject_text, records, release, report):
    licence = read_text(root, LICENSE)
    if licence is None or not licence.strip():
        report.find('licence', LICENSE, 0, 'the file does not exist or is empty')
    notices = read_text(root, NOTICES)
    if notices is None:
        report.find('licence', NOTICES, 0, 'the file does not exist: run tools/check_release.py --write-notices')
    elif notices != render_notices(root, records):
        report.find('licence', NOTICES, 0, 'out of date: run tools/check_release.py --write-notices')
    if pyproject_text is None:
        return
    listed = set(project.get('tool', {}).get('setuptools', {}).get('license-files', []))
    listed |= set(project.get('project', {}).get('license-files', []))
    for name in (LICENSE, NOTICES, *LICENCE_TEXTS):
        if name in LICENCE_TEXTS and read_text(root, name) is None:
            report.find('licence', name, 0, 'the upstream licence text named in UPSTREAM does not exist')
        if name not in listed:
            report.find('licence', PYPROJECT, line_of(pyproject_text, 'license-files'), f'{name} is not in '
                        'license-files')
    if PRIVATE_CLASSIFIER in project.get('project', {}).get('classifiers', []):
        line = line_of(pyproject_text, PRIVATE_CLASSIFIER)
        if release:
            report.find('licence', PYPROJECT, line, f'the classifier "{PRIVATE_CLASSIFIER}" blocks the upload; '
                        'remove it in the release commit once the licence is decided')
        else:
            report.note('licence', PYPROJECT, line, f'"{PRIVATE_CLASSIFIER}" kept until the licence is decided')


def check_headers(records, report):
    for record in records:
        for url, line in record.urls:
            if url not in PROJECT_OF_URL:
                report.find('headers', record.path, line, f'adapted from an unknown project ({url}): add it to '
                            'UPSTREAM in tools/check_release.py')
        if record.path.endswith('.py') and not record.copyrights:
            report.find('headers', record.path, record.urls[0][1], 'no "# Copyright " line in the header of an '
                        'adapted file')
        for text, line in record.copyrights:
            if project_of_copyright(text, record.projects) is None:
                report.find('headers', record.path, line, f'copyright line of unknown origin: {text!r} matches no '
                            'holder of the projects this file is adapted from')
        if not record.upstream_files:
            report.note('headers', record.path, record.urls[0][1], 'no "Upstream files:" line')


def check_content(path, text, words, report):
    for number, line in enumerate(text.splitlines(), 1):
        for pattern, what in PATH_PATTERNS:
            for match in pattern.finditer(line):
                report.find('paths', path, number, f'machine-specific path ({what}): {match.group(0)!r}')
        for match in IPV4.finditer(line):
            octets = [int(part) for part in match.groups()]
            if all(octet <= 255 for octet in octets) and octets[0] >= 10 and match.group(0) != '127.0.0.1':
                report.find('paths', path, number, f'IPv4 address {match.group(0)!r}')
        for pattern in words:
            for match in pattern.finditer(line):
                report.find('words', path, number, f'forbidden wording {match.group(0)!r}')
        for pattern, what in SECRET_PATTERNS:
            if pattern.search(line):
                report.find('secrets', path, number, f'looks like {what}; remove it and revoke it')


def load_words(path):
    """The compiled patterns of a words file (case-sensitive); raises ValueError naming a bad line."""
    patterns = []
    with open(path, encoding='utf-8') as handle:
        for number, line in enumerate(handle, 1):
            text = line.strip()
            if not text or text.startswith('#'):
                continue
            try:
                patterns.append(re.compile(text))
            except re.error as error:
                raise ValueError(f'{path}:{number}: not a regular expression: {error}') from None
    return patterns


# Command line -------------------------------------------------------------------------------------------------

def parse_arguments(argv):
    parser = argparse.ArgumentParser(description='Static release check of the repository (standard library only).')
    parser.add_argument('--release', action='store_true', help='also the checks that hold only on a release commit')
    parser.add_argument('--write-notices', action='store_true', help=f'regenerate {NOTICES}, then run the checks')
    parser.add_argument('--words', metavar='FILE', default=os.environ.get(WORDS_VARIABLE) or None,
                        help=f'extra forbidden patterns, one per line (default: ${WORDS_VARIABLE} if set)')
    parser.add_argument('--root', metavar='DIR', default=str(Path(__file__).resolve().parents[1]),
                        help='the checkout to check (default: the parent of tools/)')
    parser.add_argument('--exclude', metavar='GLOB', action='append', default=[],
                        help='leave matching paths out of the content checks (repeatable)')
    parser.add_argument('--show', metavar='N', type=int, default=40,
                        help='list at most N findings per check (0 lists all)')
    return parser.parse_args(argv)


def main(argv):
    arguments = parse_arguments(argv)
    root = os.path.abspath(arguments.root)
    if not os.path.isdir(root):
        print(f'{root}: not a folder', file=sys.stderr)
        return 2
    words = list(WORD_PATTERNS)
    if arguments.words:
        try:
            words += load_words(arguments.words)
        except OSError as error:
            print(f'cannot read the words file: {error}', file=sys.stderr)
            return 2
        except ValueError as error:
            print(error, file=sys.stderr)
            return 2
    records = adapted_files(root)
    if arguments.write_notices:
        print(f'wrote {os.path.relpath(write_notices(root, records), root)}')
    report = Report()
    project, pyproject_text = load_pyproject(root, report, 'version')
    check_version(root, project, pyproject_text, arguments.release, report)
    check_dependencies(root, project, pyproject_text, report)
    check_licence(root, project, pyproject_text, records, arguments.release, report)
    check_headers(records, report)
    files = walk(root)
    scanned = 0
    for path in files:
        try:
            size = os.path.getsize(os.path.join(root, path))
        except OSError:
            continue
        if size > SIZE_LIMIT:
            report.find('size', path, 0, f'{size:,} bytes, over the {SIZE_LIMIT:,}-byte limit')
        if is_binary(root, path) or path in SELF_FILES:
            continue
        if any(fnmatch.fnmatch(path, glob) for glob in arguments.exclude):
            continue
        text = read_text(root, path)
        if text is None:
            continue
        scanned += 1
        check_content(path, text, words, report)
    show = arguments.show
    failed = False
    for check in CHECKS:
        found = sorted(set(report.findings[check]))
        notes = sorted(set(report.notes[check]))
        for label, items in (('', found), ('note: ', notes)):
            for path, line, message in items[:show or None]:
                print(f'{path}:{line}: [{check}] {label}{message}')
            if show and len(items) > show:
                print(f'... {len(items) - show} more [{check}] {label.strip(": ") or "findings"}')
        failed = failed or bool(found)
        print(f'{check:13} {"FAIL" if found else "ok":4} findings={len(found)} notes={len(notes)}')
    print(f'files {len(files)}; text files scanned {scanned}; adapted files {len(records)}; extra word patterns '
          f'{len(words) - len(WORD_PATTERNS)}')
    print('RESULT ' + ('FAIL' if failed else 'PASS') + (' (release)' if arguments.release else ''))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
