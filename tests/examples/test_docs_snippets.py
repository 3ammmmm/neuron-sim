"""README.md, examples/README.md and the hand-written docs pages show only snippets, names and commands that exist.

Each test runs one check of tests/examples/docs_check.py and expects no finding; a failure lists every finding
as ``path:line: message``. The checks read files only (``ast``, ``json``, ``re``): this module imports neither
``neuron_sim`` nor an example, so the tests carry no marker and run everywhere.

    test_python_blocks_parse      every fenced block tagged ``python`` parses
    test_shipped_assets_exist     every literal ``ns.asset`` name is a model or file of the package's index
    test_device_names_valid       every ``device="x"`` literal is a device name ``ns.Sim`` accepts
    test_query_and_tool_rows      every ``sim.query`` / ``sim.tool`` name has an operator row of that mode
    test_example_commands         every ``python examples/...`` command names a script and only its options
    test_repo_paths_exist         every repository path in a code span, and every README link target, exists
    test_repo_path_*              how a code span becomes the path that test_repo_paths_exist looks up: a pytest
                                  node id gives its file, a line reference and trailing punctuation are dropped,
                                  placeholders and non-paths give none

``python3 -B tests/examples/docs_check.py`` runs the same checks without pytest.
"""

import pytest

from tests.examples import docs_check


def _report(findings):
    """Return the findings of one check as lines ``path:line: message``."""
    return '\n'.join(f'{path}:{line}: {message}' for path, line, message in sorted(findings))


def test_python_blocks_parse():
    findings = docs_check.python_blocks_parse()
    assert not findings, 'python blocks that do not parse:\n' + _report(findings)


def test_shipped_assets_exist():
    findings = docs_check.shipped_assets_exist()
    assert not findings, 'names that are not shipped models:\n' + _report(findings)


def test_device_names_valid():
    findings = docs_check.device_names_valid()
    assert not findings, 'device names that ns.Sim refuses:\n' + _report(findings)


def test_query_and_tool_rows():
    findings = docs_check.query_and_tool_rows()
    assert not findings, 'query or tool names without an operator row of that mode:\n' + _report(findings)


def test_example_commands():
    findings = docs_check.example_commands()
    assert not findings, 'example commands with a missing script, option or device:\n' + _report(findings)


def test_repo_paths_exist():
    findings = docs_check.repo_paths_exist()
    assert not findings, 'paths and link targets that do not exist:\n' + _report(findings)


@pytest.mark.parametrize(('code', 'expected'), [
    ('tests/examples/test_docs_snippets.py::test_repo_paths_exist', 'tests/examples/test_docs_snippets.py'),
    ('tests/examples/test_examples.py::test_example_runs[mpm/jelly_on_ground.py-cpu]',
     'tests/examples/test_examples.py'),
    ('tests/examples/test_docs_snippets.py::', 'tests/examples/test_docs_snippets.py'),
    ('tests/examples/test_docs_snippets.py::test_repo_paths_exist -q', 'tests/examples/test_docs_snippets.py'),
    ('tests/examples/test_docs_snippets.py::TestX::test_y,', 'tests/examples/test_docs_snippets.py'),
])
def test_repo_path_node_id_gives_its_file(code, expected):
    assert docs_check._repo_path(code) == expected


def test_repo_path_node_id_of_a_missing_file_is_still_looked_up():
    token = docs_check._repo_path('tests/examples/test_no_such_file.py::test_z')
    assert token == 'tests/examples/test_no_such_file.py'
    assert not (docs_check.ROOT / token).exists()


@pytest.mark.parametrize(('code', 'expected'), [
    ('tests/examples/docs_check.py:385', 'tests/examples/docs_check.py'),
    ('tests/examples/docs_check.py:385-400', 'tests/examples/docs_check.py'),
    ('tests/examples/docs_check.py.', 'tests/examples/docs_check.py'),
    ('tests/examples/', 'tests/examples/'),
])
def test_repo_path_line_reference_and_punctuation(code, expected):
    assert docs_check._repo_path(code) == expected


@pytest.mark.parametrize('code', [
    'tests/<area>/test_x.py',
    'tests/examples/test_*.py::test_z',
    'tests/examples/...',
    'tests/examples',
    'pytest tests/examples/test_examples.py',
    'neuron_sim',
    '',
])
def test_repo_path_none_for_placeholders_and_non_paths(code):
    assert docs_check._repo_path(code) is None
