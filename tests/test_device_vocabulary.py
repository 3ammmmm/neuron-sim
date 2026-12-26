"""The old name of the cpu device appears nowhere in the package, the tests or the tools.

The NumPy device is called ``'cpu'`` in public and ``'reference'`` inside the package. Its older name is still
accepted as an input alias, and only two places may spell it:

- ``neuron_sim/runtime/device_names.py``, on the line of the alias entry (with its comment);
- ``tests/api/test_devices.py``, whose alias tests pass the old name in and check what comes out.

This file is exempt too, although it spells the word with a character class and needs no exemption.

The check reads files only: it imports nothing from ``neuron_sim``. It walks every file under ``neuron_sim/``,
``tests/`` (without ``tests/examples/``) and ``tools/``, skips binary files (a NUL byte in the first 8 KiB, as
``grep -I`` does), byte-code caches and hidden directories, and looks for the word in any letter case, also
inside longer words. A hit fails with ``path:line: text`` for every line found.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCANNED = ('neuron_sim', 'tests', 'tools')
EXCLUDED = ('tests/examples',)
SKIPPED_DIRECTORIES = frozenset({'__pycache__'})
SKIPPED_SUFFIXES = frozenset({'.pyc', '.pyo'})
BINARY_PROBE = 8192

# The old device name, spelled with a character class so that this file does not contain it.
OLD_NAME = re.compile(r'tw[i]n', re.IGNORECASE)
# The one line of device_names.py that may name it: the alias entry of ALIASES, with its comment.
ALIAS_ENTRY = re.compile(r"""^\s*['"]tw[i]n['"]\s*:\s*['"]reference['"]\s*,?\s*(#.*)?$""")
ALIAS_MODULE = 'neuron_sim/runtime/device_names.py'
ALIAS_TESTS = 'tests/api/test_devices.py'
THIS_FILE = Path(__file__).resolve().relative_to(ROOT).as_posix()


def _excluded(relative):
    """Return True when a path relative to the repository root lies in an excluded directory."""
    return any(relative == prefix or relative.startswith(prefix + '/') for prefix in EXCLUDED)


def _files():
    """Yield ``(relative path, path)`` for every scanned text file, sorted by path."""
    for top in SCANNED:
        for path in sorted((ROOT / top).rglob('*')):
            relative = path.relative_to(ROOT).as_posix()
            parts = path.relative_to(ROOT).parts
            if not path.is_file() or _excluded(relative) or path.suffix in SKIPPED_SUFFIXES:
                continue
            if any(part in SKIPPED_DIRECTORIES or part.startswith('.') for part in parts[:-1]):
                continue
            yield relative, path


def _text(path):
    """Return the text of a file, or None for a binary file."""
    data = path.read_bytes()
    if b'\0' in data[:BINARY_PROBE]:
        return None
    return data.decode('utf-8', errors='replace')


def _allowed(relative, line):
    """Return True when a line that names the old device may stay."""
    if relative in (ALIAS_TESTS, THIS_FILE):
        return True
    return relative == ALIAS_MODULE and ALIAS_ENTRY.match(line) is not None


def _hits():
    """Return ``path:line: text`` for every line that names the old device outside the allowed places."""
    found = []
    for relative, path in _files():
        text = _text(path)
        if text is None:
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            if OLD_NAME.search(line) and not _allowed(relative, line):
                found.append(f'{relative}:{number}: {line.strip()}')
    return found


def test_old_device_name_appears_only_in_the_alias_entry_and_its_tests():
    hits = _hits()
    assert not hits, ('the old name of the cpu device is used outside device_names.py and the alias tests; '
                      'write "reference" (internal code, NumPy reference) or "cpu" (public name):\n'
                      + '\n'.join(hits))


def test_scan_covers_the_package_tests_and_tools():
    """A wrong root or an empty walk would make the guard pass without looking; check that it looks."""
    scanned = {relative for relative, _ in _files()}
    for expected in ('neuron_sim/sim.py', ALIAS_MODULE, ALIAS_TESTS, THIS_FILE, 'tools/check_package.py'):
        assert expected in scanned, expected
    assert not any(_excluded(relative) for relative in scanned)
    assert sum(relative.endswith('.py') for relative in scanned) > 1000


def test_alias_entry_is_still_recognised():
    """The exemption for device_names.py matches the alias entry as it is written there, and nothing else."""
    lines = (ROOT / ALIAS_MODULE).read_text(encoding='utf-8').splitlines()
    named = [line for line in lines if OLD_NAME.search(line)]
    assert named, 'device_names.py no longer accepts the old name; remove this exemption with it'
    assert all(ALIAS_ENTRY.match(line) for line in named), named
    assert not ALIAS_ENTRY.match("    'cpu': 'reference',")
