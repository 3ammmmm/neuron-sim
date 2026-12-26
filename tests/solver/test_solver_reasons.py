"""The reasons of the topics' operator tables name only modules that exist.

A ``standalone`` row of a topic's ``OPERATORS`` table says in its reason why no step runs the operator. When a
reason names a module of the package as ``runtime.<package>.<module>`` or ``runtime/<package>``, that module
must exist, and no reason may name a runtime unit of the solver or rigid packages that has been removed.

The tables are read from source with ``ast``, so no topic module is imported.
"""

import ast
import importlib.util
import re
from pathlib import Path

import pytest

from neuron_sim.solver.solver import OPERATORS

RUNTIME_NAME = re.compile(r'(?<![\w/.])runtime(?:[./][a-z0-9_]+)+')

TOPICS = ('rigid', 'contact', 'constraint', 'solver', 'actuation', 'mpm', 'sph', 'fem', 'pbd', 'cloth', 'cable',
          'coupling', 'sensors', 'render')

REMOVED = (
    'resident_cg_workspace', 'resident_cg_restart', 'resident_island_factor_binding', 'resident_linesearch_commit',
    'resident_solve_accept', 'resident_newton_curvature', 'resident_newton_operands', 'resident_search_trials',
    'resident_newton_islands', 'resident_newton_scatter', 'resident_newton_unconstrained',
    'resident_solver_row_dispatch', 'resident_linesearch_records', 'resident_solver_ports',
    'resident_solver_initialization', 'resident_postconstraint_sources', 'resident_postconstraint_wrenches',
    'resident_postconstraint_schedule', 'resident_rne_root_boundary',
)

STANDALONE = sorted(name for name, stage in OPERATORS.items() if stage.mode == 'standalone')


def _exists(module):
    """True when ``module`` names a module or package that can be found, without importing it."""
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:                 # a parent package of the name does not exist
        return False


def _module(name):
    """``runtime.a.b`` or ``runtime/a/b`` (a trailing ``.py`` allowed) as a dotted module of ``neuron_sim``."""
    return 'neuron_sim.' + re.sub(r'\.py$', '', name).replace('/', '.')


def _reasons(topic):
    """``{operator: reason}`` of the literal ``reason=`` strings in ``neuron_sim.<topic>.solver.OPERATORS``."""
    path = Path(importlib.util.find_spec('neuron_sim').submodule_search_locations[0]) / topic / 'solver.py'
    tree = ast.parse(path.read_text())
    table = next(node.value for node in tree.body
                 if isinstance(node, ast.Assign) and any(getattr(target, 'id', None) == 'OPERATORS'
                                                         for target in node.targets))
    reasons = {}
    for key, value in zip(table.keys, table.values, strict=True):
        if not isinstance(value, ast.Call):
            continue
        for keyword in value.keywords:
            if keyword.arg == 'reason':
                reasons[ast.literal_eval(key)] = ast.literal_eval(keyword.value)
    return reasons


ROWS = sorted((topic, name, reason) for topic in TOPICS for name, reason in _reasons(topic).items())


def test_the_table_has_standalone_rows():
    assert STANDALONE
    for name in STANDALONE:
        assert OPERATORS[name].reason.strip(), name


def test_the_source_reading_matches_the_table():
    """The ``ast`` reading of the solver table gives the reasons the imported table holds."""
    read = {name: reason for topic, name, reason in ROWS if topic == 'solver'}
    assert read == {name: stage.reason for name, stage in OPERATORS.items() if stage.reason}


@pytest.mark.parametrize('name, module', [
    ('runtime.resident_solver.resident_linesearch_args',
     'neuron_sim.runtime.resident_solver.resident_linesearch_args'),
    ('runtime/resident_rigid', 'neuron_sim.runtime.resident_rigid'),
    ('runtime/resident_rigid/resident_rk4_effects.py', 'neuron_sim.runtime.resident_rigid.resident_rk4_effects'),
])
def test_a_named_module_is_found(name, module):
    """The pattern finds both spellings, and a module that exists is found."""
    assert RUNTIME_NAME.findall(f'imported by {name}; not composed into a step') == [name]
    assert _module(name) == module and _exists(module)


def test_a_missing_module_is_reported():
    assert RUNTIME_NAME.findall('see (runtime/resident_observation)') == ['runtime/resident_observation']
    assert not _exists(_module('runtime/resident_observation'))


@pytest.mark.parametrize('topic, name, reason', [pytest.param(*row, id=f'{row[0]}.{row[1]}') for row in ROWS])
def test_runtime_names_in_a_reason_are_modules(topic, name, reason):
    missing = [found for found in RUNTIME_NAME.findall(reason) if not _exists(_module(found))]
    assert not missing, f'{topic}.{name}: the reason names {missing}, which are not modules of neuron_sim'


def test_no_reason_names_a_removed_unit():
    named = {(topic, name, unit) for topic, name, reason in ROWS for unit in REMOVED
             if re.search(rf'\b{unit}\b', reason)}
    assert not named, sorted(named)


def test_removed_units_are_gone():
    present = [unit for unit in REMOVED
               if _exists(f'neuron_sim.runtime.resident_solver.{unit}')
               or _exists(f'neuron_sim.runtime.resident_rigid.{unit}')]
    assert not present, present
