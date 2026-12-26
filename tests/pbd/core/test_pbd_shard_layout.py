"""Enumerate physical PBD rows independently of the advance's binding tables."""

from math import prod

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import layout
from neuron_sim.pbd.core import pbd_shard_layout, step_pbd
from neuron_sim.sim import Sim
from neuron_sim.types import make_data_class
from tests.pbd.core.test_pbd_step_state import FRAME, MIXED, edges, scene

XML = '''<mujoco><option timestep="0.5" gravity="0 0 0"/>
<worldbody><body><joint type="slide"/><geom size="0.1" mass="1"/></body></worldbody></mujoco>'''
FAMILIES = ('distance', 'angle', 'area')
OUTPUTS = {
    'pbd_position', 'pbd_velocity', 'pbd_original_position', 'pbd_predicted_position', 'pbd_correction',
    'pbd_history_multiplier', 'pbd_history_compliance', 'pbd_history_valid', 'pbd_history_slot',
    'pbd_history_timestep', 'pbd_claimed_slot', 'pbd_initial_multiplier',
    *(f'pbd_{family}_{suffix}' for family in FAMILIES for suffix in ('multiplier', 'residual')),
}
INPUTS = OUTPUTS | {
    'pbd_acceleration', 'pbd_inv_mass', 'pbd_valid', 'pbd_fixed', 'pbd_dynamic', 'pbd_timestep',
    'pbd_enabled', 'pbd_groups',
    *(f'pbd_{family}_{suffix}' for family in FAMILIES for suffix in ('id', 'rest', 'compliance', 'valid')),
}


def _sim(count, plan=FRAME, dtype=np.float32):
    sim = Sim(XML, count, dtype=dtype)
    inputs = (edges if plan == FRAME else scene)(count, dtype)
    inputs['families']['distance'][0][:] += 2**40
    step_pbd.enable(sim, plan, **inputs)
    return sim


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('plan', [MIXED, FRAME], ids=['mixed', 'frame'])
@pytest.mark.parametrize('count', [1, 7, 131])
def test_every_field_address(count, plan, dtype):
    sim = _sim(count, plan, dtype)
    enabled = np.arange(count) % 3 != 0
    step_pbd.set_activity(sim, enabled=enabled)
    groups = [[], list(reversed(range(count - 1))), [count - 1]]
    desc = pbd_shard_layout.build(sim._model, sim._data, groups)
    assert desc.topology == plan and plan.distance == ((0, 1), (1, 3))
    assert set(desc.inputs) == INPUTS == desc.placement.shapes.keys() == desc.dtypes.keys()
    assert set(desc.outputs) == OUTPUTS
    assert not INPUTS.intersection(layout.table(sim._model))
    assert desc.placement.shapes['pbd_distance_id'] == (2, 2)
    assert desc.placement.shapes['pbd_groups'] == ((2, 3) if plan == MIXED else (0, 0))
    assert desc.rows([]) == ()
    assert len(desc.rows()) == count
    for core, ids in enumerate(groups):
        assert desc.placement.shards[core].padded == ((len(ids) + 127) // 128) * 128
        for local, (env, row) in enumerate(zip(ids, desc.rows(ids), strict=True)):
            assert (row.env, row.shard, row.local) == (env, core, local)
            assert set(row.outputs) == (OUTPUTS if enabled[env] else set())
            assert set(row.old_outputs) == (set() if enabled[env] else OUTPUTS)
            for name in INPUTS:
                source = getattr(sim._data, name)
                assert desc.dtypes[name] == source.dtype
                assert desc.placement.shapes[name] == source.shape[1:]
                width = prod(source.shape[1:])
                address = desc.placement.field(name, env)
                assert address.shard == core
                assert address.global_span == slice(env * width, (env + 1) * width)
                assert address.local_span == slice(local * width, (local + 1) * width)


def _sharded_step(sim, groups):
    data = sim._data
    desc = pbd_shard_layout.build(sim._model, data, groups)
    batch = make_data_class(desc.inputs)
    merged = {name: np.zeros_like(getattr(data, name)) for name in OUTPUTS}
    for ids in groups:
        rows = desc.rows(ids)
        if not rows:
            continue
        local = {name: np.empty((len(ids), *desc.placement.shapes[name]), desc.dtypes[name]) for name in desc.inputs}
        for row in rows:
            for name, values in local.items():
                address = desc.placement.field(name, row.env)
                values.ravel()[address.local_span] = getattr(data, name).ravel()[address.global_span]
        result = step_pbd.run(sim._model, batch(len(ids), data.dtype, **local))
        for row in rows:
            for name in row.outputs:
                merged[name][row.env] = getattr(result, name)[row.local]
            for name in row.old_outputs:
                merged[name][row.env] = local[name][row.local]
    sim._data = data.replace(**merged)


@pytest.mark.parametrize('plan', [MIXED, FRAME], ids=['mixed', 'frame'])
def test_disable_reshard_resume(plan):
    sim = _sim(7, plan)
    whole = _sim(7, plan)
    partitions = ([[6, 3, 2], [1, 0, 5, 4]], [[], [4, 3, 1, 0, 5, 2, 6]], [[0, 6], [5, 4, 1, 2, 3]])
    for turn, groups in enumerate(partitions):
        enabled = np.ones(7, bool)
        if turn == 1:
            enabled[::2] = False
        valid = np.ones((7, 2), bool)
        valid[1, 0] = turn != 1
        schedule = ((('angle',),), (('distance', 'area'),)) if plan == MIXED and turn else None
        for target in (sim, whole):
            step_pbd.set_activity(target, enabled=enabled, distance=valid, schedule=schedule)
        before = sim._data
        _sharded_step(sim, groups)
        whole.step()
        for name in INPUTS:
            actual = getattr(sim._data, name)
            assert_array_equal(actual, getattr(whole._data, name), strict=True)
            assert_array_equal(actual[~enabled], getattr(before, name)[~enabled], strict=True)
        assert_array_equal(sim._data.pbd_position[:, 0], np.zeros((7, 3), np.float32))
        if turn == 1:
            assert np.any(sim._data.pbd_distance_multiplier[::2] != 0)
            if plan == MIXED:
                assert_array_equal(sim._data.pbd_groups[0], [[2, 0, 0], [5, 0, 0]])
            else:
                assert np.any(sim._data.pbd_history_multiplier[::2] != 0)
        if turn == 2 and plan == FRAME:
            assert_array_equal(sim._data.pbd_claimed_slot[::2, 0], 0)
            assert sim._data.pbd_claimed_slot[1, 0] == -1


def test_all_disabled_across_tile_boundary():
    sim = _sim(130, MIXED)
    step_pbd.set_activity(sim, enabled=np.zeros(130, bool))
    old = {}
    for index, name in enumerate(sorted(OUTPUTS), 1):
        field = getattr(sim._data, name)
        tags = np.arange(field.size).reshape(field.shape) + 10000 * index
        old[name] = (tags % 3 != 0 if field.dtype == np.bool_ else tags).astype(field.dtype)
    sim._data = sim._data.replace(**old)
    _sharded_step(sim, [[1], [], [129, 0, *range(128, 1, -1)]])
    for name, expected in old.items():
        assert_array_equal(getattr(sim._data, name), expected, strict=True)


@pytest.mark.parametrize('name', ['pbd_history_multiplier', 'pbd_distance_multiplier', 'pbd_predicted_position'])
def test_truncated_output_rejected_even_when_disabled(name):
    sim = _sim(2)
    step_pbd.set_activity(sim, enabled=np.zeros(2, bool))
    data = sim._data.replace(**{name: getattr(sim._data, name)[:, :-1]})
    with pytest.raises(ValueError, match=name):
        pbd_shard_layout.build(sim._model, data, 1)


@pytest.mark.parametrize('selection', [[0, 0], [-1], [2], [True], [1.0]])
def test_invalid_selection(selection):
    sim = _sim(2)
    desc = pbd_shard_layout.build(sim._model, sim._data, 2)
    with pytest.raises(ValueError):
        desc.rows(selection)


def test_model_local_only():
    sim = _sim(2)
    other = _sim(2)
    with pytest.raises(ValueError, match='bound'):
        pbd_shard_layout.build(sim._model, other._data, 1)
    plain = Sim(XML, 2)
    with pytest.raises(ValueError, match='not enabled'):
        pbd_shard_layout.build(plain._model, plain._data, 1)
