"""The static marker audit in tools/release_run/marker_audit.py.

Most tests build a small source tree in ``tmp_path``: a ``neuron_sim`` package whose kernel module imports
``nki`` at module level, an optional import, a ``TYPE_CHECKING`` import, an import cycle, and test files that
hit each finding kind. The audit only parses those files; nothing in them is imported or run.

The last test runs the audit on this repository: no certain finding may remain unallowed.
"""

import json
import textwrap

import pytest

from tools.release_run import marker_audit

PYPROJECT = '''
[project]
name = "fake"

[tool.pytest.ini_options]
markers = [
    "simulator: needs the NKI simulator.",
    "compiled: needs the device compiler.",
    "chip: needs a device.",
]
'''

SOURCES = {
    'neuron_sim/__init__.py': '''
        TYPE_CHECKING = False
        if TYPE_CHECKING:
            from neuron_sim import kernel
    ''',
    'neuron_sim/kernel.py': '''
        import nki
        import nki.language as nl


        def build():
            return nl
    ''',
    'neuron_sim/optional.py': '''
        try:
            import nki
        except ImportError:
            nki = None
    ''',
    'neuron_sim/host.py': '''
        import json
    ''',
    'neuron_sim/cycle_a.py': '''
        from neuron_sim import cycle_b
    ''',
    'neuron_sim/cycle_b.py': '''
        from . import cycle_a
        from .kernel import build
    ''',
    'neuron_sim/compiler.py': '''
        from neuronxcc import driver
    ''',
    'neuron_sim/device.py': '''
        import nrtpy
    ''',
    'tools/__init__.py': '',
    'examples/demo.py': '''
        from neuron_sim import host
    ''',
    'tests/__init__.py': '',
    'tests/support/__init__.py': '',
    'tests/support/compiled.py': '''
        def namespace():
            import neuronxcc
            return {'compile': neuronxcc}
    ''',
    'tests/support/helpers.py': '''
        def run_kernel():
            from neuron_sim import kernel
            return kernel.build()


        def host_only():
            return 1
    ''',
    'tests/conftest.py': '''
        import pytest

        LEVELS = ('simulator', 'compiled', 'chip')
        _PARAM = {name: pytest.param(name, marks=getattr(pytest.mark, name)) for name in LEVELS}


        @pytest.fixture(params=[_PARAM['simulator'], _PARAM['compiled'], _PARAM['chip']])
        def level(request):
            return request.param


        @pytest.fixture
        def kernel_fixture():
            from neuron_sim import kernel
            return kernel


        @pytest.fixture
        def uses_kernel_fixture(kernel_fixture):
            return kernel_fixture
    ''',
    'tests/test_collection.py': '''
        import pytest

        from neuron_sim import kernel


        @pytest.mark.simulator
        def test_marked():
            assert kernel.build()


        def test_unmarked():
            assert True
    ''',
    'tests/test_collection_marked.py': '''
        import pytest

        from neuron_sim import kernel

        pytestmark = pytest.mark.simulator


        def test_marked_by_module():
            assert kernel.build()
    ''',
    'tests/chip/__init__.py': '',
    'tests/chip/test_on_chip.py': '''
        from neuron_sim import device


        def test_on_chip():
            assert device
    ''',
    'tests/test_cases.py': '''
        import pytest

        from tests.support import compiled
        from tests.support.helpers import host_only, run_kernel


        def _deeper():
            from neuron_sim import cycle_a
            return cycle_a


        def _local_helper():
            return _deeper()


        def _branching(fast):
            if fast:
                return 1
            from neuron_sim import compiler
            return compiler


        @pytest.fixture
        def local_kernel():
            from neuron_sim import kernel
            return kernel


        def test_body_import():
            from neuron_sim import kernel
            assert kernel


        @pytest.mark.simulator
        def test_body_marked():
            from neuron_sim import kernel
            assert kernel


        def test_helper():
            assert _local_helper()


        def test_imported_helper():
            assert run_kernel()


        def test_host_helper():
            assert host_only() == 1


        def test_fixture(kernel_fixture):
            assert kernel_fixture


        def test_fixture_chain(uses_kernel_fixture):
            assert uses_kernel_fixture


        def test_local_fixture(local_kernel):
            assert local_kernel


        @pytest.mark.simulator
        def test_too_weak():
            from neuron_sim import compiler
            assert compiler


        @pytest.mark.simulator
        def test_compiled_use():
            assert compiled.namespace()


        @pytest.mark.compiled
        def test_compiled_ok():
            assert compiled.namespace()


        @pytest.mark.compiled
        def test_chip_need():
            from neuron_sim import device
            assert device


        @pytest.mark.simulator
        def test_helper_branch():
            assert _branching(True) == 1


        def test_optional():
            from neuron_sim import optional
            assert optional


        def test_type_checking():
            import neuron_sim
            assert neuron_sim


        def test_guarded_body():
            try:
                from neuron_sim import kernel
            except ImportError:
                pytest.skip('no toolchain')
            assert kernel


        def test_level_fixture(level):
            from neuron_sim import kernel
            assert kernel and level


        @pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
        def test_param_marks(device):
            if device == 'sim':
                from neuron_sim import kernel
                assert kernel


        @pytest.mark.parametrize('device', ['reference', 'sim'])
        def test_param_unmarked(device):
            if device == 'sim':
                from neuron_sim import kernel
                assert kernel


        @pytest.mark.parametrize('name', [pytest.param('a', marks=pytest.mark.simulator),
                                          pytest.param('b', marks=pytest.mark.compiled)])
        def test_param_all_marked(name):
            from neuron_sim import kernel
            assert kernel and name


        def test_device_literal():
            assert make(device='sim')


        def test_parameter_shadows_binding(compiled=False):
            assert not compiled


        @pytest.mark.slowish
        def test_unregistered():
            assert True


        @pytest.mark.skip(reason='built in')
        def test_builtin():
            assert True


        @pytest.mark.simulator
        class TestMarked:
            def test_in_class(self):
                from neuron_sim import kernel
                assert kernel


        class TestPlain:
            pytestmark = pytest.mark.compiled

            def test_class_mark(self):
                from neuron_sim import compiler
                assert compiler


        class TestUnmarked:
            def test_plain(self):
                from neuron_sim import kernel
                assert kernel
    ''',
}

ALLOW = '''
# reviewed findings
body-import tests/test_cases.py::test_param_unmarked  # the sim value checks the host path only
helper-import tests/test_cases.py::test_imported_helper
fixture-import tests/test_cases.py::test_gone  # this test was removed
'''

CLEAN_TESTS = (
    'test_body_marked', 'test_host_helper', 'test_compiled_ok', 'test_helper_branch', 'test_optional',
    'test_type_checking', 'test_guarded_body', 'test_level_fixture', 'test_param_marks', 'test_param_all_marked',
    'test_parameter_shadows_binding', 'test_builtin', 'TestMarked::test_in_class', 'TestPlain::test_class_mark',
)


def _write(root, files):
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text).lstrip('\n'), encoding='utf-8')


def _allow(root, text, name='fake.txt'):
    _write(root, {f'{marker_audit.ALLOW_DIR.as_posix()}/{name}': text})


@pytest.fixture
def tree(tmp_path):
    """The fake source tree, with one allow list."""
    _write(tmp_path, {'pyproject.toml': PYPROJECT, **SOURCES})
    _allow(tmp_path, ALLOW)
    return tmp_path


@pytest.fixture
def clean_tree(tmp_path):
    """A tree whose only test is correctly marked: no finding at all."""
    sources = {path: text for path, text in SOURCES.items() if not path.startswith('tests/')}
    _write(tmp_path, {'pyproject.toml': PYPROJECT, **sources})
    _write(tmp_path, {'tests/__init__.py': '', 'tests/test_ok.py': '''
        import pytest


        @pytest.mark.simulator
        def test_ok():
            from neuron_sim import kernel
            assert kernel
    '''})
    return tmp_path


def _index(findings):
    return {(finding.kind, finding.nodeid): finding for finding in findings}


def _tests_of(auditor, module):
    source = auditor.source(module)
    return source, {nodeid.split('::', 1)[1]: (cls, func) for cls, func, nodeid in source.tests()}


def test_graph_records_module_level_imports(tree):
    graph = marker_audit.build_graph(tree)
    assert 'neuron_sim.kernel' in graph.modules and 'examples.demo' in graph.modules
    assert graph.modules['neuron_sim'].is_package
    assert graph.direct['neuron_sim.kernel']['nki'][0] == 'nki'
    assert set(graph.imports['neuron_sim.cycle_b']) == {'neuron_sim', 'neuron_sim.cycle_a', 'neuron_sim.kernel'}
    assert set(graph.imports['neuron_sim.cycle_a']) == {'neuron_sim', 'neuron_sim.cycle_b'}
    assert graph.direct['neuron_sim.optional'] == {}                # optional import
    assert graph.imports['neuron_sim'] == {}                        # TYPE_CHECKING import
    assert 'neuron_sim.kernel' in graph.imports['tests.test_collection']
    assert graph.direct['neuron_sim.compiler']['neuronxcc'][0] == 'neuronxcc'


def test_reach_follows_cycles_and_keeps_the_chain(tree):
    graph = marker_audit.build_graph(tree)
    steps = marker_audit.reach(graph)
    reaching = {'neuron_sim.kernel', 'neuron_sim.cycle_a', 'neuron_sim.cycle_b', 'tests.test_collection'}
    assert reaching <= set(steps['nki'])
    assert 'neuron_sim' not in steps['nki'] and 'neuron_sim.optional' not in steps['nki']
    assert 'neuron_sim.host' not in steps['nki'] and 'examples.demo' not in steps['nki']
    need, chain = marker_audit.need_of(steps, 'neuron_sim.cycle_a')
    assert need == marker_audit.STRENGTH['simulator']
    assert chain == ['neuron_sim.cycle_a', 'neuron_sim.cycle_b', 'neuron_sim.kernel', 'nki']
    assert marker_audit.need_of(steps, 'neuron_sim.device')[0] == marker_audit.STRENGTH['chip']
    assert marker_audit.need_of(steps, 'neuron_sim.host') == (0, [])


def test_runtime_binding_is_reached_only_by_use(tree):
    graph = marker_audit.build_graph(tree)
    with_use = marker_audit.reach(graph)
    imports_only = marker_audit.reach(graph, runtime=False)
    assert 'tests.support.compiled' in with_use['neuronxcc']
    assert 'tests.support.compiled' not in imports_only['neuronxcc']
    assert 'tests.test_cases' not in with_use['neuronxcc']       # importing the helper module binds nothing


def test_markers_of_a_test(tree):
    auditor = marker_audit.Auditor(tree)
    source, tests = _tests_of(auditor, 'tests.test_cases')

    def level(name, fixtures=True):
        cls, func = tests[name]
        return marker_audit.test_markers(source, func, cls, auditor if fixtures else None)

    assert level('test_body_import').strength == 0
    assert level('test_body_marked').names == {'simulator'}
    assert level('TestMarked::test_in_class').strength == marker_audit.STRENGTH['simulator']
    assert level('TestPlain::test_class_mark').strength == marker_audit.STRENGTH['compiled']
    marks = level('test_param_marks')
    assert (marks.strength, marks.ceiling) == (0, marker_audit.STRENGTH['simulator'])
    assert level('test_param_all_marked').strength == marker_audit.STRENGTH['simulator']
    assert level('test_param_all_marked').ceiling == marker_audit.STRENGTH['compiled']
    assert level('test_level_fixture').handled
    assert not level('test_level_fixture', fixtures=False).handled
    chip_source, chip_tests = _tests_of(auditor, 'tests.chip.test_on_chip')
    cls, func = chip_tests['test_on_chip']
    assert marker_audit.test_markers(chip_source, func, cls).names == {'chip'}


def test_each_finding_kind(tree):
    found = _index(marker_audit.audit(tree))
    path = 'tests/test_cases.py'
    expected = {
        ('collection-import', 'tests/test_collection.py'): 'simulator',
        ('body-import', f'{path}::test_body_import'): 'simulator',
        ('helper-import', f'{path}::test_helper'): 'simulator',
        ('helper-import', f'{path}::test_imported_helper'): 'simulator',
        ('fixture-import', f'{path}::test_fixture'): 'simulator',
        ('fixture-import', f'{path}::test_fixture_chain'): 'simulator',
        ('fixture-import', f'{path}::test_local_fixture'): 'simulator',
        ('marker-too-weak', f'{path}::test_too_weak'): 'compiled',
        ('marker-too-weak', f'{path}::test_compiled_use'): 'compiled',
        ('marker-too-weak', f'{path}::test_chip_need'): 'chip',
        ('body-import', f'{path}::test_param_unmarked'): 'simulator',
        ('body-import', f'{path}::TestUnmarked::test_plain'): 'simulator',
        ('device-literal', f'{path}::test_device_literal'): '-',
        ('unregistered-marker', f'{path}::test_unregistered'): '-',
    }
    for key, needs in expected.items():
        assert key in found, key
        assert found[key].needs == needs, key
    assert found[('helper-import', f'{path}::test_helper')].detail.startswith('via _local_helper > _deeper: ')
    assert found[('helper-import', f'{path}::test_helper')].detail.endswith('neuron_sim.kernel -> nki')
    assert 'fixture uses_kernel_fixture' in found[('fixture-import', f'{path}::test_fixture_chain')].detail
    assert found[('unregistered-marker', f'{path}::test_unregistered')].detail == 'slowish'
    assert found[('device-literal', f'{path}::test_device_literal')].certain is False
    collection = found[('collection-import', 'tests/test_collection.py')]
    assert collection.detail.startswith('tests.test_collection -> neuron_sim.kernel -> nki')
    assert collection.line == 3


def test_correct_tests_have_no_finding(tree):
    findings = marker_audit.audit(tree)
    nodeids = {finding.nodeid for finding in findings}
    for name in CLEAN_TESTS:
        assert f'tests/test_cases.py::{name}' not in nodeids, name
    assert 'tests/test_collection_marked.py' not in nodeids
    assert not any(nodeid.startswith('tests/chip/') for nodeid in nodeids)
    assert not any(nodeid.startswith('tests/test_collection.py::') for nodeid in nodeids)


def test_allow_list(tree):
    found = _index(marker_audit.audit(tree))
    allowed = found[('body-import', 'tests/test_cases.py::test_param_unmarked')]
    assert allowed.allowed and allowed.reason == 'the sim value checks the host path only'
    assert not found[('helper-import', 'tests/test_cases.py::test_imported_helper')].allowed
    problems = [finding for finding in found.values() if finding.kind == 'allow-line']
    assert len(problems) == 1 and 'has no reason' in problems[0].detail and problems[0].certain
    assert problems[0].nodeid.endswith('fake.txt:3')
    stale = found[('stale-allow', 'tests/test_cases.py::test_gone')]
    assert stale.certain and 'fixture-import' in stale.detail


def test_malformed_allow_lines(tree):
    _allow(tree, 'body-import  # no node id\nnot-a-kind tests/test_cases.py::test_helper  # typo\n', 'bad.txt')
    details = [f.detail for f in marker_audit.audit(tree) if f.kind == 'allow-line' and 'bad.txt' in f.path]
    assert len(details) == 2
    assert any('expected' in detail for detail in details) and any('unknown kind' in detail for detail in details)


def test_registered_marker_is_not_reported(tree):
    (tree / 'pyproject.toml').write_text(PYPROJECT.replace('"chip: needs a device.",',
                                                           '"chip: needs a device.",\n    "slowish(x): slow.",'))
    assert 'slowish' in marker_audit.registered_markers(tree)
    assert not any(finding.kind == 'unregistered-marker' for finding in marker_audit.audit(tree))


def test_output_and_strict_exit(tree, capsys):
    assert marker_audit.main(['--root', str(tree)]) == 0
    lines = capsys.readouterr().out.splitlines()
    findings = marker_audit.audit(tree)
    certain, review, allowed = marker_audit.counts(findings)
    assert lines[-1] == f'MARKER-AUDIT certain={certain} review={review} allowed={allowed}'
    assert certain > 0 and review == 1 and allowed == 1
    rows = [line.split('\t') for line in lines[:-1]]
    assert all(len(row) == 4 for row in rows)
    assert len(rows) == certain + review                           # allowed findings are hidden
    assert [row[1] for row in rows] == sorted(row[1] for row in rows)
    assert marker_audit.main(['--root', str(tree), '--strict']) == 1


def test_show_allowed(tree, capsys):
    marker_audit.main(['--root', str(tree), '--show-allowed'])
    lines = capsys.readouterr().out.splitlines()
    shown = [line for line in lines if 'test_param_unmarked' in line]
    assert shown == ['body-import\ttests/test_cases.py::test_param_unmarked\tsimulator\t'
                     'neuron_sim.kernel -> nki\tallowed: the sim value checks the host path only']


def test_strict_passes_on_a_clean_tree(clean_tree, capsys):
    assert marker_audit.main(['--root', str(clean_tree), '--strict']) == 0
    assert capsys.readouterr().out.splitlines() == ['MARKER-AUDIT certain=0 review=0 allowed=0']


def test_paths_limit_the_report(tree, capsys):
    findings = marker_audit.audit(tree, paths=['tests/chip'])
    assert {finding.kind for finding in findings} == {'allow-line'}          # stale check skips other paths
    assert marker_audit.main(['--root', str(tree), '--paths', 'tests/test_collection.py']) == 0
    rows = [line.split('\t') for line in capsys.readouterr().out.splitlines()[:-1]]
    assert ['collection-import', 'tests/test_collection.py'] in [row[:2] for row in rows]
    assert not any(row[1].startswith('tests/test_cases.py') for row in rows)
    (tree / marker_audit.ALLOW_DIR / 'fake.txt').unlink()
    assert marker_audit.main(['--root', str(tree), '--paths', 'tests/chip', '--strict']) == 0
    assert marker_audit.main(['--root', str(tree), '--paths', 'tests/test_collection.py', '--strict']) == 1


def test_json_output(tree, tmp_path_factory):
    target = tmp_path_factory.mktemp('report') / 'audit.json'
    marker_audit.main(['--root', str(tree), '--json', str(target)])
    records = json.loads(target.read_text())
    keys = {'kind', 'nodeid', 'path', 'line', 'needs', 'detail', 'certain', 'allowed', 'reason'}
    assert records and all(set(record) == keys for record in records)
    allowed = [record for record in records if record['allowed']]
    assert len(allowed) == 1 and allowed[0]['reason']
    assert {record['kind'] for record in records if not record['certain']} == {'device-literal'}


def test_missing_tests_folder_is_a_usage_error(tmp_path, capsys):
    assert marker_audit.main(['--root', str(tmp_path)]) == 2
    assert 'no tests folder' in capsys.readouterr().err


def test_repository_has_no_certain_findings():
    findings = marker_audit.audit(marker_audit.ROOT)
    left = [finding.text() for finding in findings if finding.certain and not finding.allowed]
    assert not left, (f'{len(left)} certain marker findings; run python3 -B tools/release_run/marker_audit.py '
                      'and add the marker or an allow line with the reason:\n' + '\n'.join(left[:30]))
