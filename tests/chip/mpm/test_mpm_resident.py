"""Resident PIC through the public rigid-body step, including the partial batch."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import plan
from neuron_sim.mpm.core import step_mpm
from neuron_sim.runtime.step_extension import read_state
from neuron_sim.sim import Sim
from neuron_sim.mpm.core import mpm_step_state as state
from tests.mpm.core.test_step_mpm_behaviour import _frame
from tests.mpm.core.test_mpm_step_entry import _check, _reference
from tests.support.extension_case_runner import measure

pytestmark = pytest.mark.chip

XML = '''<mujoco><option timestep=".0625" gravity="0 0 -1"/>
<custom><numeric name="mpm_nparticle" data="3"/><numeric name="mpm_grid_shape" data="3 2 2"/>
<numeric name="mpm_nneighbor" data="8"/></custom>
<worldbody><body><joint type="slide"/><geom size=".1" mass="1"/></body></worldbody></mujoco>'''
SEGMENT = 'mpm_step_entry'


def _snapshot(sim, layout, expected):
    values = read_state(sim)
    layout.validate(values, layout.axes)
    for name, value in values.items():
        assert_array_equal(value, getattr(expected, name), err_msg=name)
    return expected.replace(**values)


def _commit_pool(sim):
    advance, = plan.declarations(sim._model)
    assert ('extension', SEGMENT) not in sim._data.spare
    return sim._data.spare['extension', advance.binding]


def _step(sim, index):
    data = sim._data
    outputs = _commit_pool(sim).copy()
    previous = data.tensors.copy()
    sample = measure(sim, data.nenv, ['integrate_euler', SEGMENT])
    assert sample['accounting']['host_copies'] == 0
    steps = sample['plan']['steps']
    assert [step['segment'] for step in steps].count(SEGMENT) == 1
    assert steps[-1]['segment'] == SEGMENT
    launches = [event for step in steps for event in step['launches'] if event['kernel'] == SEGMENT]
    assert launches == steps[-1]['launches']
    assert [event['nenv'] for event in launches] == ([128, 1] if data.nenv == 129 else [data.nenv])
    recycled = _commit_pool(sim)
    for name, slots in outputs.items():
        for batch, slot in enumerate(slots):
            assert sim._data.tensors[name][batch] is slot
            assert recycled[name][batch] is previous[name][batch]
    rigid = sim.read('time', 'qvel', 'qpos')
    assert_array_equal(rigid['time'], index * .0625)
    assert_array_equal(rigid['qvel'], -index * .0625)
    assert_array_equal(rigid['qpos'], -index * (index + 1) / 2 * .0625**2)


@pytest.fixture(scope='module', params=[1, 7, 129])
def trajectory(request):
    nenv = request.param
    sim = Sim(XML, nenv, 'trn')
    layout, initial = _frame(sim)
    for name in state.CLEAR:
        getattr(initial, name).fill(7)
    values = {name: getattr(initial, name).copy() for name in layout.shapes}
    step_mpm.enable(sim, values, layout.axes)
    values['particle_mass'].fill(0)
    _snapshot(sim, layout, initial)
    slots = _commit_pool(sim).copy()
    assert slots.keys() == {name for name in layout.binding.writes if getattr(initial, name).size}
    sim.step()
    for name, tensors in slots.items():
        for batch, tensor in enumerate(tensors):
            assert sim._data.tensors[name][batch] is tensor
    sim.reset()
    _snapshot(sim, layout, initial)
    sim.forward()
    previous = _snapshot(sim, layout, initial)
    independent = initial
    frames, references = [], []
    for index in (1, 2):
        if index == 2:
            force = previous.external_force.copy()
            force[-1, :, 1] += .001
            sim.write(env_ids=[nenv - 1], external_force=force[-1:])
            previous = _snapshot(sim, layout, previous.replace(external_force=force))
            independent = independent.replace(external_force=force)
        _step(sim, index)
        snapshot = read_state(sim)
        layout.validate(snapshot, layout.axes)
        for name in layout.read_only:
            assert_array_equal(snapshot[name], getattr(previous, name), err_msg=name)
        actual = previous.replace(**snapshot)
        references.append(_reference(sim._model, layout, previous))
        independent = _reference(sim._model, layout, independent)
        errors = []
        for name in layout.binding.writes:
            target = getattr(independent, name)
            if target.size and target.dtype.kind == 'f':
                target = target.astype(np.float64)
                bound = 16 * np.finfo(np.float32).eps * (abs(target) + 1)
                errors.append((float((abs(snapshot[name] - target) / bound).max()), name))
        frames.append(actual)
        previous = actual
    return layout, frames, references


@pytest.mark.parametrize('index', [0, 1])
def test_frame(trajectory, index):
    layout, frames, references = trajectory
    _check(layout, frames[index], references[index])


def test_shared_and_inactive(trajectory):
    _, (first, second), _ = trajectory
    assert_array_equal(first.node_index[0, 0], first.node_index[0, 1])
    assert first.grid_mass[0].sum() == 2.75
    assert_array_equal(first.grid_mass[:, 8:], 0)
    assert (second.grid_mass[:, 8:] > 0).all()
    for frame in (first, second):
        assert not frame.neighbor_valid[:, 2].any()
        assert_array_equal(frame.slot_force[:, 2], 0)
        if frame.nenv > 1:
            assert not frame.material_valid[1, 1]
            assert_array_equal(frame.grid_mass[1].sum(), frame.particle_mass[1, 0])
    if first.nenv > 1:
        assert (first.grid_mass[1, :4] > 0).all()
        assert_array_equal(second.grid_mass[1, :4], 0)


@pytest.mark.parametrize('field', ['grid_mass', 'grid_force', 'particle_position', 'deformation_gradient'])
def test_stale_commit(trajectory, field):
    layout, (first, second), references = trajectory
    stale = second.replace(**{field: getattr(first, field)})
    with pytest.raises(AssertionError, match=field):
        _check(layout, stale, references[1])


def test_failed_binding(monkeypatch):
    from neuron_sim.mpm.core import mpm_resident
    sim = Sim(XML, 1, 'trn')
    model, data = sim._model, sim._data
    layout, initial = _frame(sim)

    def fail(candidate, batch):
        assert candidate is not model and batch is not data
        assert batch.tensors['particle_position'][0] is not None
        raise RuntimeError('binding failed')

    monkeypatch.setattr(mpm_resident, 'bind', fail)
    with pytest.raises(RuntimeError, match='binding failed'):
        step_mpm.enable(sim, {name: getattr(initial, name) for name in layout.shapes}, layout.axes)
    assert sim._model is model and sim._data is data
    assert not plan.declarations(model) and 'particle_position' not in data.tensors


def test_seven_neighbors():
    sim = Sim(XML.replace('data="8"', 'data="7"'), 1, 'trn')
    with pytest.raises(ValueError, match='eight neighbors'):
        step_mpm.enable(sim, {}, {})
    assert not plan.declarations(sim._model)
