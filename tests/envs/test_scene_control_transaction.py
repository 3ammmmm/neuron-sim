from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest

from neuron_sim.envs.scene import Scene
from neuron_sim.envs.scene_control_transaction import ControlRequest, plan_control_transaction
from neuron_sim.envs.scene_entity_binding import bind_entities
from neuron_sim.runtime.loader import put_model
from tests.support.cases.scene_batch_scenarios import batch_actions, batch_model, named_columns


def _bindings(model, nenv):
    scene = Scene(model, nenv)
    entities = map(scene.get_entity, ('right', 'linkage', 'left'))
    return bind_entities(put_model(model), entities, nenv=nenv)


@pytest.fixture(scope='module')
def bindings():
    return _bindings(batch_model(), 5)


@pytest.mark.parametrize('nenv,reverse', [(1, False), (7, True), (129, False)])
def test_batch_actions(nenv, reverse):
    model = batch_model(reverse)
    bindings = _bindings(model, nenv)
    columns = named_columns(model)
    expected = np.full((nenv, model.nu), -17, np.float32)
    for action in batch_actions(nenv):
        if action.reset:
            expected[list(action.rows)] = 0
        requests = []
        before = expected.copy()
        cells = set()
        for name, update in action.updates.items():
            if 'ctrl' not in update:
                continue
            channels, values = update['ctrl']
            requests.append(ControlRequest(name, values, action.rows, channels))
            for row_index, row in enumerate(action.rows):
                for index, local in enumerate(channels):
                    column = columns[name]['ctrl'][local]
                    cells.add((row, column))
                    expected[row, column] = values[row_index, index]
        for order in permutations(requests):
            ctrl = before.copy()
            plan = plan_control_transaction(bindings, order)
            assert list(zip(*plan.write_set, strict=True)) == sorted(cells)
            plan.commit(ctrl)
            np.testing.assert_array_equal(ctrl, expected, strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shared_joint_disjoint_writers(bindings, dtype):
    model = batch_model()
    yaw, roll = (model.actuator(name).id for name in ('yaw', 'roll'))
    assert model.actuator_trnid[yaw, 0] == model.actuator_trnid[roll, 0]
    requests = [ControlRequest('linkage', [[-2], [3]], [4, 0], [1]),
                ControlRequest('linkage', [[7], [8]], [1, 4], [2]),
                ControlRequest('linkage', [[9]], [1], [1])]
    expected = np.zeros((5, model.nu), dtype)
    expected[4, yaw], expected[0, yaw], expected[1, yaw] = -2, 3, 9
    expected[1, roll], expected[4, roll] = 7, 8
    for order in permutations(requests):
        ctrl = np.zeros_like(expected)
        plan_control_transaction(bindings, order, dtype=dtype).commit(ctrl)
        np.testing.assert_array_equal(ctrl, expected, strict=True)


@pytest.mark.parametrize('rows', [(3, 0), (4, 2)])
def test_alias_across_entities(bindings, rows):
    linkage, = bindings.select('linkage')
    alias = replace(linkage, name='alias', ctrl_indices=(4, 0))
    bindings = replace(bindings, entities=(*bindings.entities, alias))
    first = ControlRequest('linkage', [[1, 2], [3, 4]], [1, 4], [1, 2])
    second = ControlRequest('alias', [[5, 6], [7, 8]], rows, [0, 1])
    for order in permutations([first, second]):
        ctrl = np.zeros((5, 5), np.float32)
        expected = ctrl.copy()
        if 4 in rows:
            with pytest.raises(ValueError, match='conflicting'):
                plan_control_transaction(bindings, order).commit(ctrl)
        else:
            expected[1, 2], expected[1, 4], expected[4, 2], expected[4, 4] = 1, 2, 3, 4
            expected[3, 4], expected[3, 0], expected[0, 4], expected[0, 0] = 5, 6, 7, 8
            plan_control_transaction(bindings, order).commit(ctrl)
        np.testing.assert_array_equal(ctrl, expected, strict=True)


@pytest.mark.parametrize('bad,error', [
    (ControlRequest('left', [[9]], [1]), ValueError),
    (ControlRequest('left', [[-9]], [1]), ValueError),
    (ControlRequest('unknown', [[0]], [2]), KeyError),
    (ControlRequest('right', [[0]], [5]), IndexError),
    (ControlRequest('right', [[0]], [-1]), IndexError),
    (ControlRequest('right', [[0], [1]], [0, 0]), ValueError),
    (ControlRequest('linkage', [[0, 1]], [0], [2, 2]), ValueError),
    (ControlRequest('linkage', [[0]], [0], [3]), IndexError),
    (ControlRequest('linkage', [[0]], [0], [-1]), IndexError),
    (ControlRequest('linkage', [[0]], [0], [True]), ValueError),
    (ControlRequest('linkage', [[0]], [0], [1.0]), ValueError),
    (ControlRequest('right', [0], [0]), ValueError),
    (ControlRequest('right', [[1j]], [0]), TypeError),
    (ControlRequest('right', [[np.nan]], [0]), ValueError),
    (ControlRequest('right', [[1e50]], [0]), ValueError),
    (ControlRequest('right', np.empty((0, 1)), [], [1]), IndexError),
])
def test_invalid_tail_is_atomic(bindings, bad, error):
    ctrl = np.arange(25, dtype=np.float32).reshape(5, 5)
    before = ctrl.copy()
    requests = [ControlRequest('left', [[9]], [1]), ControlRequest('linkage', [[-1]], [4], [0]), bad]
    with pytest.raises(error):
        plan_control_transaction(bindings, iter(requests)).commit(ctrl)
    np.testing.assert_array_equal(ctrl, before, strict=True)


def test_detached_sources_and_late_unclaimed_write(bindings):
    ctrl = np.arange(25, dtype=np.float32).reshape(5, 5)
    before = ctrl.copy()
    requests = [ControlRequest('left', ctrl[:, 1:2]), ControlRequest('right', ctrl[:, 3:4])]
    plan = plan_control_transaction(bindings, requests)
    np.testing.assert_array_equal(ctrl, before)
    ctrl.fill(-1)
    expected = ctrl.copy()
    expected[:, 3], expected[:, 1] = before[:, 1], before[:, 3]
    plan.commit(ctrl)
    np.testing.assert_array_equal(ctrl, expected, strict=True)
    assert all(not array.flags.writeable for array in (*plan.write_set, plan.values))


@pytest.mark.parametrize('nenv', [0, 5])
def test_empty_axes(bindings, nenv):
    bindings = replace(bindings, nenv=nenv)
    ctrl = np.ones((nenv, 5), np.float32)
    requests = [ControlRequest('linkage', np.empty((0, 3)), []),
                ControlRequest('left', np.empty((nenv, 0)), channels=[])]
    plan = plan_control_transaction(bindings, requests)
    assert plan.values.size == 0
    plan.commit(ctrl)
    np.testing.assert_array_equal(ctrl, np.ones_like(ctrl))


@pytest.mark.parametrize('column', [-1, 5])
def test_invalid_physical_column(bindings, column):
    right, = bindings.select('right')
    invalid = replace(right, ctrl_indices=(column,))
    bindings = replace(bindings, entities=(invalid,))
    with pytest.raises(IndexError):
        plan_control_transaction(bindings, [ControlRequest('right', [[1]], [0])])


@pytest.mark.parametrize('shape,dtype', [((4, 5), np.float32), ((5, 5), np.float64)])
def test_wrong_destination(bindings, shape, dtype):
    plan = plan_control_transaction(bindings, [ControlRequest('right', [[7]], [0])])
    ctrl = np.zeros(shape, dtype)
    with pytest.raises(ValueError):
        plan.commit(ctrl)
    np.testing.assert_array_equal(ctrl, np.zeros_like(ctrl))
