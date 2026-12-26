"""The repository passes the static release check, and the check finds what it is meant to find.

The check reads source only (tools/check_release.py): it needs neither NumPy nor MuJoCo nor the device
toolchain. The planted strings below are built by concatenation, so this file holds none of them literally.
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORDS_VARIABLE = 'NEURON_SIM_RELEASE_WORDS'
COPIED = ('pyproject.toml', 'neuron_sim/ops/toolchain.py', 'tests/support/mujoco_reference/mjref.py',
          'LICENSES/Apache-2.0.txt', 'LICENSES/BSD-3-Clause-libccd.txt')
PRIVATE_CLASSIFIER = 'Private :: Do Not Upload'


def _run(root, *arguments, words=None):
    """Run the check on ``root``; the words variable is set only when ``words`` is given."""
    environment = {key: value for key, value in os.environ.items() if key != WORDS_VARIABLE}
    if words is not None:
        environment[WORDS_VARIABLE] = str(words)
    return subprocess.run([sys.executable, '-B', str(ROOT / 'tools' / 'check_release.py'), '--root', str(root),
                           '--show', '0', *arguments], cwd=ROOT, env=environment, capture_output=True, text=True,
                          check=False)


def _write(root, path, text):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding='utf-8')
    return target


def _output(done):
    return done.stdout[-8000:] + done.stderr[-2000:]


def _finds(done, path, check):
    """True when the run failed and reported a finding of ``check`` in ``path``."""
    pattern = re.compile(rf'^{re.escape(path)}:\d+: \[{check}\] (?!note: )', re.MULTILINE)
    return done.returncode == 1 and pattern.search(done.stdout) is not None


@pytest.fixture
def tree(tmp_path):
    """The smallest tree that passes: the real pyproject, toolchain table, MuJoCo pin and upstream licence
    texts, plus a version, a licence, a changelog and generated notices."""
    for path in COPIED:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, target)
    _write(tmp_path, 'neuron_sim/__init__.py', '"""Test package."""\n\n__version__ = "1.2.3"\n')
    _write(tmp_path, 'LICENSE', 'Terms for the test tree.\n')
    _write(tmp_path, 'CHANGELOG.md', '# Changelog\n\n## [Unreleased]\n')
    done = _run(tmp_path, '--write-notices')
    assert done.returncode == 0, _output(done)
    assert (tmp_path / 'THIRD_PARTY_NOTICES.md').is_file()
    return tmp_path


def _edit_pyproject(root, pattern, replacement):
    path = root / 'pyproject.toml'
    text, count = re.subn(pattern, replacement, path.read_text(encoding='utf-8'), count=1)
    assert count == 1, f'{pattern!r} not found in pyproject.toml'
    path.write_text(text, encoding='utf-8')


def test_repository_passes_the_release_check():
    done = _run(ROOT)
    assert done.returncode == 0, _output(done)


def test_minimal_tree_passes(tree):
    done = _run(tree)
    assert done.returncode == 0, _output(done)
    assert 'RESULT PASS' in done.stdout


def test_machine_path_is_found(tree):
    _write(tree, 'docs/notes.md', 'Data lives in ' + '/ho' + 'me/someone/x' + ' on the build machine.\n')
    done = _run(tree)
    assert _finds(done, 'docs/notes.md', 'paths'), _output(done)


def test_excluded_path_is_not_scanned(tree):
    _write(tree, 'docs/notes.md', 'Data lives in ' + '/ho' + 'me/someone/x' + ' on the build machine.\n')
    done = _run(tree, '--exclude', 'docs/*')
    assert done.returncode == 0, _output(done)


def test_toolchain_floor_must_match_the_table(tree):
    _edit_pyproject(tree, r'"nki>=[0-9.]+"', '"nki>=0.1"')
    done = _run(tree)
    assert _finds(done, 'pyproject.toml', 'dependencies'), _output(done)
    assert 'nki' in done.stdout


def test_requires_python_has_no_upper_bound(tree):
    _edit_pyproject(tree, r'requires-python = "[^"]*"', 'requires-python = ">=3.12,<3.15"')
    done = _run(tree)
    assert _finds(done, 'pyproject.toml', 'dependencies'), _output(done)
    assert 'has an upper bound' in done.stdout


def test_runtime_mujoco_must_be_a_range(tree):
    _edit_pyproject(tree, r'"mujoco>=[^"]*"', '"mujoco==4.1.0"')
    done = _run(tree)
    assert _finds(done, 'pyproject.toml', 'dependencies'), _output(done)
    assert 'must be a range' in done.stdout


def test_stale_notices_are_found(tree):
    url = 'https://github.com/' + 'google-deepmind/mujoco'
    _write(tree, 'neuron_sim/extra.py', '# Copyright 2021 DeepMind Technologies Limited\n'
           f'# Adapted from {url}; upstream terms apply to the original portions.\n'
           '# Upstream files: src/engine/engine_core_smooth.c.\n'
           '"""A newly adapted file."""\n')
    done = _run(tree)
    assert _finds(done, 'THIRD_PARTY_NOTICES.md', 'licence'), _output(done)
    assert 'out of date' in done.stdout
    assert _run(tree, '--write-notices').returncode == 0
    assert '`neuron_sim/extra.py`' in (tree / 'THIRD_PARTY_NOTICES.md').read_text(encoding='utf-8')


def test_missing_upstream_licence_text_is_found(tree):
    (tree / 'LICENSES' / 'BSD-3-Clause-libccd.txt').unlink()
    done = _run(tree)
    assert _finds(done, 'LICENSES/BSD-3-Clause-libccd.txt', 'licence'), _output(done)


def test_unknown_upstream_is_found(tree):
    url = 'https://example.org/' + 'other-engine'
    _write(tree, 'neuron_sim/other.py', '# Copyright 2020 Somebody Else\n'
           f'# Adapted from {url}; upstream terms apply to the original portions.\n'
           '"""Adapted from a project the notices do not know."""\n')
    done = _run(tree, '--write-notices')
    assert _finds(done, 'neuron_sim/other.py', 'headers'), _output(done)
    assert 'unknown project' in done.stdout


@pytest.mark.parametrize('how', ['flag', 'variable'])
def test_words_file_patterns_are_found(tree, tmp_path_factory, how):
    words = tmp_path_factory.mktemp('words') / 'words.txt'
    words.write_text('# private names, one pattern per line\n\n' + r'\bzebra' + r'crossing\b' + '\n',
                     encoding='utf-8')
    _write(tree, 'docs/guide.md', 'Look both ways at the ' + 'zebra' + 'crossing here.\n')
    done = _run(tree, '--words', str(words)) if how == 'flag' else _run(tree, words=words)
    assert _finds(done, 'docs/guide.md', 'words'), _output(done)


def test_built_in_history_wording_is_found(tree):
    _write(tree, 'docs/guide.md', 'This is the ' + 'first' + ' version of the guide.\n')
    done = _run(tree)
    assert _finds(done, 'docs/guide.md', 'words'), _output(done)


def test_secret_is_found_without_printing_it(tree):
    secret = 'AK' + 'IA' + 'ABCDEFGHIJKLMNOP'
    _write(tree, 'docs/setup.md', f'key = {secret}\n')
    done = _run(tree)
    assert _finds(done, 'docs/setup.md', 'secrets'), _output(done)
    assert secret not in done.stdout


def test_release_fails_while_the_private_classifier_is_present(tree):
    path = tree / 'pyproject.toml'
    if PRIVATE_CLASSIFIER not in path.read_text(encoding='utf-8'):
        _edit_pyproject(tree, r'classifiers = \[', f'classifiers = [\n    "{PRIVATE_CLASSIFIER}",')
    assert _run(tree).returncode == 0
    done = _run(tree, '--release')
    assert _finds(done, 'pyproject.toml', 'licence'), _output(done)
    assert PRIVATE_CLASSIFIER in done.stdout


def test_release_needs_a_section_for_the_version(tree):
    _write(tree, 'CHANGELOG.md', '# Changelog\n\n## [Unreleased]\n\n### Added\n\n- Something new.\n')
    done = _run(tree, '--release')
    assert _finds(done, 'CHANGELOG.md', 'version'), _output(done)
    _write(tree, 'CHANGELOG.md', '# Changelog\n\n## [Unreleased]\n\n## [1.2.3] - 2027-01-15\n\n- Something new.\n')
    done = _run(tree, '--release')
    assert not _finds(done, 'CHANGELOG.md', 'version'), _output(done)


def test_version_must_be_a_single_literal(tree):
    _write(tree, 'neuron_sim/__init__.py', '"""Test package."""\n\n__version__ = ".".join(("1", "2", "3"))\n')
    done = _run(tree)
    assert _finds(done, 'neuron_sim/__init__.py', 'version'), _output(done)
