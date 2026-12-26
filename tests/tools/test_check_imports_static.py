"""The static import checker finds what would fail at import or collection time, and nothing else.

Each test writes a tiny source tree under tmp_path and checks it. The checker only reads source, so the trees
are never imported. The last test checks the whole repository (about 30 s); it runs only when
NEURON_SIM_CHECK_IMPORTS=1 is set, because CI runs ``python3 -B tools/check_imports_static.py`` directly.
"""

import importlib.util
import os
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / 'tools' / 'check_imports_static.py'
PATHS = ('neuron_sim', 'tests')


@pytest.fixture(scope='module')
def tool():
    """The checker, loaded from its file. A broken checker fails these tests, not the collection."""
    spec = importlib.util.spec_from_file_location('check_imports_static', TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module                 # dataclasses look up their defining module here
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name, None)


def _source(text):
    """Source text as written to disk: dedented, with the leading blank lines removed, so line 1 is code."""
    return textwrap.dedent(text).lstrip('\n')


def _line(text, marker):
    """The 1-based line of the first line of `text` that contains `marker`."""
    for number, line in enumerate(_source(text).splitlines(), start=1):
        if marker in line:
            return number
    raise AssertionError(f'{marker!r} is not in the source')


def write(root, files):
    """Write a source tree under `root`. Empty neuron_sim and tests packages are added unless given."""
    files = {'neuron_sim/__init__.py': '', 'tests/__init__.py': '', **files}
    for relpath, text in files.items():
        path = Path(root) / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_source(text))
    return Path(root)


def _found(report, kind):
    """The sorted (path, line) pairs of every finding of one kind."""
    return sorted((finding.path, finding.line) for finding in report.findings if finding.kind == kind)


def _of(report, kind):
    """Every finding of one kind."""
    return [finding for finding in report.findings if finding.kind == kind]


def test_missing_module_is_reported_at_module_level_and_inside_functions(tool, tmp_path):
    user = """
        import neuron_sim.nowhere


        def load():
            from neuron_sim.gone import thing
            return thing
        """
    root = write(tmp_path, {'neuron_sim/user.py': user})
    report = tool.check(root, paths=PATHS, kinds=('module',))
    assert _found(report, 'module') == [('neuron_sim/user.py', 1), ('neuron_sim/user.py', _line(user, 'gone'))]


def test_missing_name_is_reported(tool, tmp_path):
    user = """
        from neuron_sim.a import present
        from neuron_sim.a import absent
        """
    root = write(tmp_path, {'neuron_sim/a.py': 'present = 1\n', 'neuron_sim/user.py': user})
    report = tool.check(root, paths=PATHS, kinds=('name',))
    assert _found(report, 'name') == [('neuron_sim/user.py', 2)]
    assert 'absent' in _of(report, 'name')[0].message


def test_names_offered_by_getattr_are_accepted_only_when_listed_in_all(tool, tmp_path):
    topic = """
        __all__ = ['offered']


        def __getattr__(name):
            if name in __all__:
                return name
            raise AttributeError(name)
        """
    user = """
        from neuron_sim.topic import offered
        from neuron_sim.topic import hidden
        """
    root = write(tmp_path, {'neuron_sim/topic/__init__.py': topic, 'neuron_sim/user.py': user})
    report = tool.check(root, paths=PATHS, kinds=('name',))
    assert _found(report, 'name') == [('neuron_sim/user.py', 2)]
    assert 'hidden' in _of(report, 'name')[0].message


def test_lazy_map_entries_must_point_at_real_modules_and_names(tool, tmp_path):
    package = """
        import importlib

        _LAZY = {
            'Present': ('neuron_sim.core', 'Present'),
            'Gone': ('neuron_sim.core', 'Gone'),
            'core': ('neuron_sim.core', None),
            'lost': ('neuron_sim.vanished', None),
        }


        def __getattr__(name):
            module_name, attribute = _LAZY[name]
            module = importlib.import_module(module_name)
            return module if attribute is None else getattr(module, attribute)
        """
    root = write(tmp_path, {'neuron_sim/__init__.py': package, 'neuron_sim/core.py': 'class Present:\n    pass\n'})
    report = tool.check(root, paths=PATHS, kinds=('lazy',))
    lines = [_line(package, "'Gone'"), _line(package, "'lost'")]
    assert _found(report, 'lazy') == [('neuron_sim/__init__.py', line) for line in lines]
    messages = ' '.join(finding.message for finding in _of(report, 'lazy'))
    assert 'Gone' in messages and 'vanished' in messages


def test_circular_import_between_test_modules_fails_both_files(tool, tmp_path):
    one = """
        from tests.test_two import helper_two


        def helper_one():
            return 1


        def test_one():
            assert helper_two() == 2
        """
    two = """
        from tests.test_one import helper_one


        def helper_two():
            return 2


        def test_two():
            assert helper_one() == 1
        """
    root = write(tmp_path, {'tests/test_one.py': one, 'tests/test_two.py': two})
    report = tool.check(root, paths=PATHS, kinds=('import-order', 'cycle', 'collection'))
    pair = {'tests/test_one.py', 'tests/test_two.py'}

    order = _of(report, 'import-order')
    assert order
    assert all(finding.path in pair and finding.line == 1 for finding in order)
    assert all('circular' in finding.message.lower() for finding in order)

    cycles = _of(report, 'cycle')
    assert len(cycles) == 1
    assert cycles[0].path in pair
    assert 'test_one' in cycles[0].message and 'test_two' in cycles[0].message

    assert {path for path, _ in report.collection} == pair
    assert report.counts().get('collection') == len(report.collection)


def test_circular_import_that_works_is_still_reported_as_a_cycle(tool, tmp_path):
    one = """
        def helper_one():
            return 1


        from tests.test_two import helper_two  # noqa: E402


        def test_one():
            assert helper_two() == 2
        """
    two = """
        def helper_two():
            return 2


        from tests.test_one import helper_one  # noqa: E402


        def test_two():
            assert helper_one() == 1
        """
    root = write(tmp_path, {'tests/test_one.py': one, 'tests/test_two.py': two})
    report = tool.check(root, paths=PATHS, kinds=('import-order', 'cycle', 'collection'))
    assert len(_of(report, 'cycle')) == 1
    assert _of(report, 'import-order') == []
    assert report.collection == []


def test_import_guarded_by_import_error_is_not_reported(tool, tmp_path):
    optional = """
        try:
            from neuron_sim.optional import extra
        except ImportError:
            extra = None
        """
    user = """
        from neuron_sim.a import extra


        def test_extra():
            assert extra is None
        """
    root = write(tmp_path, {'neuron_sim/a.py': optional, 'tests/test_extra.py': user})
    report = tool.check(root, paths=PATHS)
    assert report.findings == []
    assert report.collection == []
    assert report.total == 0


def test_type_checking_imports_bind_nothing_at_run_time(tool, tmp_path):
    first = """
        from neuron_sim.b import helper


        class Thing:
            pass
        """
    second = """
        from typing import TYPE_CHECKING

        if TYPE_CHECKING:
            from neuron_sim.a import Thing


        def helper(value: 'Thing'):
            return value


        DEFAULT = Thing
        """
    root = write(tmp_path, {'neuron_sim/a.py': first, 'neuron_sim/b.py': second})
    report = tool.check(root, paths=PATHS)
    assert sorted((f.kind, f.path, f.line) for f in report.findings) == [
        ('import-order', 'neuron_sim/b.py', _line(second, 'DEFAULT'))]
    assert 'Thing' in report.findings[0].message


def test_attribute_checks_follow_scopes_and_branches(tool, tmp_path):
    user = """
        import os

        from neuron_sim.p import reference as impl

        if os.environ.get('FAST'):
            from neuron_sim.p import kernel as backend
        else:
            from neuron_sim.p import reference as backend


        def run_kernel():
            from neuron_sim.p import kernel as impl
            return impl.launch()


        def run_either():
            return backend.launch()


        def run_missing():
            return impl.nowhere()
        """
    root = write(tmp_path, {
        'neuron_sim/p/__init__.py': '',
        'neuron_sim/p/reference.py': 'def solve():\n    return 0\n',
        'neuron_sim/p/kernel.py': 'def solve():\n    return 0\n\n\ndef launch():\n    return 1\n',
        'neuron_sim/user.py': user,
    })
    report = tool.check(root, paths=PATHS, kinds=('attr',))
    assert _found(report, 'attr') == [('neuron_sim/user.py', _line(user, 'impl.nowhere'))]
    assert 'nowhere' in _of(report, 'attr')[0].message


def test_unknown_fixture_is_reported_and_known_ones_are_not(tool, tmp_path):
    conftest = """
        import pytest


        @pytest.fixture
        def shared():
            return 1
        """
    origin = """
        import pytest


        @pytest.fixture
        def origin():
            return 2
        """
    source = """
        import pytest


        @pytest.fixture
        def weld():
            return 3
        """
    tests = """
        import pytest

        from tests import fixture_source
        from tests.test_middle import origin

        dtypes = pytest.mark.parametrize('dtype', ['float32', 'int32'])
        weld = fixture_source.weld


        def test_conftest_fixture(shared):
            assert shared == 1


        @dtypes
        def test_parametrize_variable(dtype):
            assert dtype


        def test_alias(weld):
            assert weld == 3


        def test_imported_twice_over(origin, tmp_path):
            assert origin == 2


        def test_unknown(nowhere):
            assert nowhere
        """
    root = write(tmp_path, {
        'tests/conftest.py': conftest,
        'tests/test_origin.py': origin,
        'tests/test_middle.py': 'from tests.test_origin import origin  # noqa: F401\n',
        'tests/fixture_source.py': source,
        'tests/test_fixtures.py': tests,
    })
    report = tool.check(root, paths=PATHS, kinds=('fixture',))
    assert _found(report, 'fixture') == [('tests/test_fixtures.py', _line(tests, 'def test_unknown'))]
    assert 'nowhere' in _of(report, 'fixture')[0].message


def test_undeclared_module_level_third_party_import_is_reported(tool, tmp_path):
    pyproject = """
        [project]
        name = "demo"
        version = "0"
        dependencies = ["numpy"]
        """
    user = """
        import numpy
        import somethingundeclared


        def load():
            import somethingundeclared
            return numpy, somethingundeclared
        """
    root = write(tmp_path, {'pyproject.toml': pyproject, 'neuron_sim/user.py': user})
    report = tool.check(root, paths=PATHS, kinds=('external',))
    assert _found(report, 'external') == [('neuron_sim/user.py', 2)]
    assert 'somethingundeclared' in _of(report, 'external')[0].message


def test_patch_target_must_resolve(tool, tmp_path):
    tests = """
        from unittest import mock


        def test_present():
            with mock.patch('neuron_sim.a.present', 2):
                pass


        def test_missing():
            with mock.patch('neuron_sim.a.missing', 2):
                pass
        """
    root = write(tmp_path, {'neuron_sim/a.py': 'present = 1\n', 'tests/test_patch.py': tests})
    report = tool.check(root, paths=PATHS, kinds=('string-ref',))
    assert _found(report, 'string-ref') == [('tests/test_patch.py', _line(tests, "mock.patch('neuron_sim.a.missing'"))]


def test_failed_test_file_stays_registered_half_initialised(tool, tmp_path):
    first = """
        EARLY = 1
        BROKEN = not_defined_anywhere
        LATE = 2


        def test_a():
            assert LATE == 2
        """
    late = """
        from tests.a.test_a import LATE


        def test_b():
            assert LATE == 2
        """
    early = """
        from tests.a.test_a import EARLY


        def test_c():
            assert EARLY == 1
        """
    root = write(tmp_path, {
        'tests/a/__init__.py': '',
        'tests/a/test_a.py': first,
        'tests/b/__init__.py': '',
        'tests/b/test_b.py': late,
        'tests/c/__init__.py': '',
        'tests/c/test_c.py': early,
    })
    report = tool.check(root, paths=PATHS, kinds=('import-order', 'collection'))
    failed = dict(report.collection)
    assert set(failed) == {'tests/a/test_a.py', 'tests/b/test_b.py'}
    assert (failed['tests/a/test_a.py'].path, failed['tests/a/test_a.py'].line) == ('tests/a/test_a.py', 2)
    assert 'test_a' in failed['tests/b/test_b.py'].message


def test_main_exit_code_and_summary_line(tool, tmp_path, capsys):
    clean = write(tmp_path / 'clean', {'neuron_sim/a.py': 'import os\n'})
    assert tool.main(['--root', str(clean), '--paths', *PATHS]) == 0
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last.split()[:2] == ['IMPORT-CHECK', '0']

    broken = write(tmp_path / 'broken', {'neuron_sim/a.py': 'import neuron_sim.nowhere\n'})
    assert tool.main(['--root', str(broken), '--paths', *PATHS]) == 1
    out = capsys.readouterr().out.strip().splitlines()
    assert out[-1].startswith('IMPORT-CHECK')
    assert out[-1].split()[1] != '0'
    assert 'module=' in out[-1]
    assert any(line.startswith('neuron_sim/a.py:1: module: ') for line in out)


def test_tools_folder_resolves_like_the_other_top_level_folders(tool, tmp_path):
    user = """
        from tools.bench import bench
        from tools.bench import missing


        def test_bench():
            assert bench() == 0
        """
    root = write(tmp_path, {'tools/bench/__init__.py': 'def bench():\n    return 0\n', 'tests/test_bench.py': user})
    report = tool.check(root, paths=PATHS + ('tools',), kinds=('module', 'name', 'external'))
    assert _found(report, 'name') == [('tests/test_bench.py', _line(user, 'missing'))]
    assert _of(report, 'external') == []
    assert _of(report, 'module') == []


def test_module_not_found_handler_does_not_hide_a_missing_name(tool, tmp_path):
    user = """
        try:
            from neuron_sim.core import absent
        except ModuleNotFoundError:
            absent = None

        try:
            import neuron_sim.optional
        except ModuleNotFoundError:
            pass

        try:
            from neuron_sim.core import hidden
        except ImportError:
            hidden = None
        """
    root = write(tmp_path, {'neuron_sim/core.py': 'PRESENT = 1\n', 'neuron_sim/user.py': user})
    report = tool.check(root, paths=PATHS, kinds=('module', 'name'))
    assert _of(report, 'module') == []
    assert _found(report, 'name') == [('neuron_sim/user.py', _line(user, 'absent'))]


def test_submodule_is_an_attribute_only_after_this_module_imports_it(tool, tmp_path):
    loader = """
        import neuron_sim.p.sub
        """
    user = """
        import neuron_sim

        VALUE = neuron_sim.p.sub.VALUE
        """
    fine = """
        import neuron_sim.p.sub

        VALUE = neuron_sim.p.sub.VALUE
        """
    conftest = """
        import neuron_sim.p.sub
        """
    test_ok = """
        import neuron_sim

        VALUE = neuron_sim.p.sub.VALUE


        def test_value():
            assert VALUE == 1
        """
    root = write(tmp_path, {
        'neuron_sim/p/__init__.py': '',
        'neuron_sim/p/sub.py': 'VALUE = 1\n',
        'neuron_sim/a_loader.py': loader,
        'neuron_sim/user.py': user,
        'neuron_sim/z_fine.py': fine,
        'tests/conftest.py': conftest,
        'tests/test_ok.py': test_ok,
    })
    report = tool.check(root, paths=PATHS, kinds=('import-order', 'collection'))
    assert _found(report, 'import-order') == [('neuron_sim/user.py', _line(user, 'VALUE'))]
    assert 'neuron_sim.p' in _of(report, 'import-order')[0].message
    assert report.collection == []


def test_getattr_serving_a_literal_list_of_names_is_checked(tool, tmp_path):
    listed = """
        _NAMES = ('alpha', 'beta')


        def __getattr__(name):
            if name in _NAMES:
                return name
            raise AttributeError(name)
        """
    opaque = """
        def __getattr__(name):
            return name
        """
    user = """
        import neuron_sim.listed as listed
        from neuron_sim.listed import alpha
        from neuron_sim.listed import gamma
        from neuron_sim.opaque import anything


        def use():
            return alpha, listed.beta, listed.delta
        """
    root = write(tmp_path, {'neuron_sim/listed.py': listed, 'neuron_sim/opaque.py': opaque,
                            'neuron_sim/user.py': user})
    report = tool.check(root, paths=PATHS, kinds=('name', 'attr'))
    assert _found(report, 'name') == [('neuron_sim/user.py', _line(user, 'gamma'))]
    assert _found(report, 'attr') == [('neuron_sim/user.py', _line(user, 'listed.delta'))]
    notes = '\n'.join(report.notes)
    assert 'neuron_sim/opaque.py' in notes
    assert 'neuron_sim/listed.py' not in notes


def test_collection_flag_needs_the_collection_kind(tool, tmp_path, capsys):
    root = write(tmp_path, {'neuron_sim/a.py': 'import os\n'})
    with pytest.raises(SystemExit) as raised:
        tool.main(['--root', str(root), '--paths', *PATHS, '--kinds', 'module,name', '--collection'])
    assert raised.value.code == 2
    assert '--collection' in capsys.readouterr().err


@pytest.mark.skipif(os.environ.get('NEURON_SIM_CHECK_IMPORTS') != '1',
                    reason='scans the whole repository (about 30 s); set NEURON_SIM_CHECK_IMPORTS=1 to run it')
def test_repository_has_no_findings(tool):
    """The repository itself must stay free of findings: every file imports and every test file collects."""
    report = tool.check(ROOT)
    shown = [f'{f.path}:{f.line}: {f.kind}: {f.message}' for f in report.findings[:20]]
    shown += [f'{path}: collection: {f.message}' for path, f in report.collection[:20]]
    assert report.total == 0, '\n'.join(shown)
