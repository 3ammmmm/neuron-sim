"""What the sensors operator table and topic page say about when an operator runs.

A sensor family segment runs in the step only when the model has sensors of that family, so its row carries a
reason that names those sensor types, and ``Options(terms=...)`` refuses it with that reason. The queries that
read the body accelerations and forces of the step say, in the module docstring and on the topic page, that they
need an acceleration-stage sensor in the model.
"""

import ast
from pathlib import Path

import pytest

from neuron_sim.runtime import attach, plan
from neuron_sim.sensors import solver
from neuron_sim.sensors.core.touch_sensor import host as touch_sensor

ROOT = Path(__file__).resolve().parents[2]
WIRING = ROOT / 'neuron_sim' / 'sensors' / 'wiring'
FAMILIES = {**plan.SENSOR_FAMILIES, **touch_sensor.FAMILIES}
STEP_ROWS = sorted(name for name, stage in solver.OPERATORS.items() if stage.mode == 'step' and stage.option is None)
CHECKS = ('require_accelerations', 'origin_accelerations')


def _refusal(name):
    with pytest.raises(ValueError) as error:
        attach.resolve('sensors', attach.table('sensors'), (name,))
    return str(error.value)


def _needs_accelerations():
    """Glue modules of ``neuron_sim.sensors.wiring`` whose query calls one of :data:`CHECKS`, read with ``ast``."""
    found = []
    for path in sorted(WIRING.glob('*.py')):
        tree = ast.parse(path.read_text())
        run = next((node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'run'), None)
        if run is None:
            continue
        called = {getattr(node.func, 'attr', getattr(node.func, 'id', None))
                  for node in ast.walk(tree) if isinstance(node, ast.Call)}
        if called.intersection(CHECKS):
            found.append(path.stem)
    return found


def test_every_step_row_without_an_option_has_a_reason():
    assert STEP_ROWS
    for name in STEP_ROWS:
        assert solver.OPERATORS[name].reason.strip(), name


@pytest.mark.parametrize('name', sorted(set(FAMILIES) & set(STEP_ROWS)))
def test_family_reason_names_the_sensor_types_that_add_it(name):
    reason = solver.OPERATORS[name].reason
    assert 'only when the model has' in reason and 'sensors are enabled' in reason
    for sensor in FAMILIES[name][1]:
        assert sensor.name.lower() in reason, (name, sensor.name)


@pytest.mark.parametrize('name', ['sensor_acc_scalar', 'sensor_acc_frame', 'sensor_contact'])
def test_writeback_replaced_rows_say_so(name):
    assert 'Options(writeback=...) replaces it' in solver.OPERATORS[name].reason


def test_terms_refusal_says_when_a_family_runs():
    text = _refusal('sensor_acc_frame')
    assert 'runs inside the step; the step plan adds it only when the model has an accelerometer' in text
    assert 'nothing selects it' not in text and 'every sensors step' not in text


def test_queries_that_need_accelerations_are_documented():
    names = _needs_accelerations()
    assert {'imu_specific_force', 'view_material_points', 'view_wrench_sensor', 'relative_acceleration_view',
            'group_wrench_view'} <= set(names)
    docstring = ' '.join(solver.__doc__.split())
    page = ' '.join((ROOT / 'docs' / 'topics' / 'sensors.md').read_text().split())
    for text in (docstring, page):
        assert 'framelinacc or frameangacc sensor' in text
        for name in names:
            assert name in text, name
