"""Replay public Euler steps from their actual quadratic PIC stage boundaries."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import launcher, step_extension
from neuron_sim.coupling.mpm_rigid import mpm_rigid_ports, mpm_rigid_step
from neuron_sim.sim import Sim
from neuron_sim.mpm.core import mpm_step_state
from tests.support.cases.mpm_exchange_reference import Interval, check_interval
from tests.coupling.mpm_rigid.test_mpm_rigid_ports import _scene

SHAPE = (4, 3, 5)
XML = '''<mujoco><option timestep="0.0625" gravity="0 0 0"/>
<custom><numeric name="mpm_nparticle" data="2"/><numeric name="mpm_grid_shape" data="4 3 5"/>
<numeric name="mpm_nneighbor" data="27"/><numeric name="mpm_nplane" data="2"/></custom>
<worldbody><body pos="1 1 2"><joint type="slide" axis="0 1 0"/>
<inertial pos="0 0 0" mass="4" diaginertia="1 1 1"/></body></worldbody></mujoco>'''


def _sim(device, case, count, dtype=np.float32):
    xml = XML.replace('slide" axis="0 1 0', 'hinge" axis="0 0 1') if case == 'spin' else XML
    sim = Sim(xml, count, device=device, dtype=dtype)
    model, data = _scene(count, dtype)
    data.fixed[:, 1] = False
    data.particle_position[:, :, 0] = 1.4375
    data.particle_velocity[:, :, 0] = 2
    data.particle_mass[:, 0] += np.arange(count) / 256
    data.plastic_ratio[:] = [1.25, .75]
    anchor = np.zeros_like(data.point)
    anchor[:, 0, 0] = .25
    anchor[:, 1] = [1, 1, 3]
    if case == 'empty':
        data.enabled[:] = False
    if case == 'inactive':
        data.particle_valid[:] = False
    if case == 'support':
        data.enabled[:, 1] = True
    if case == 'shared':
        data.enabled[:, 1] = True
        data.boundary_body_id[:, 1] = 14
        anchor[:, 1] = [0, 0, 1]
    if case == 'separating':
        data.particle_velocity[..., 1] = 1
    if case == 'friction':
        data.friction[:] = .125
    values = {spec.name: getattr(data, spec.name) for spec in mpm_rigid_ports.build(model).state}
    sim.write(qvel=np.full((count, 1), .25, dtype), qfrc_applied=np.full((count, 1), .5, dtype))
    mpm_rigid_step.enable(sim, values, mpm_step_state.build(model, count, dtype).axes, local_anchor=anchor)
    return sim


def _record(monkeypatch):
    stages = []
    commit = launcher._commit

    def record(data, batch, result, binding, **kwargs):
        after = commit(data, batch, result, binding, **kwargs)
        if binding in mpm_rigid_ports.STAGES:
            if binding == mpm_rigid_ports.STAGES[0]:
                stages.append(data)
            stages.append(after)
        return after

    monkeypatch.setattr(launcher, '_commit', record)
    return stages


def _close(actual, expected):
    error = abs(actual.astype(float) - expected)
    ratio = error / (16 * np.finfo(actual.dtype).eps * (1 + abs(expected)))
    assert ratio.max(initial=0) <= 1, (actual, expected, ratio.max())


def _replay(sim, stages, case):
    before = sim.read('qpos', 'qvel', 'time')
    stages.clear()
    sim.step()
    entry, grid, response, end = stages
    frame = Interval(entry.time, entry.time + entry.dt, entry.env_id, entry.particle_id, *stages)
    check_interval(frame, SHAPE)
    state = step_extension.read_state(sim)
    after = sim.read('qpos', 'qvel', 'time', 'qfrc_applied')
    assert_array_equal(after['qfrc_applied'], .5)
    assert_array_equal(after['time'], frame.stop)
    assert_array_equal(state['contact_version'], end.particle_version + 1)
    assert_array_equal(state['plastic_ratio'], np.tile([1.25, .75], (entry.nenv, 1)))
    for name in mpm_rigid_ports.build(sim._model).binding.writes:
        assert_array_equal(state[name], getattr(end, name), err_msg=name)
    _close(state['merged_impulse'], response.body_impulse)
    _close(state['merged_moment'], response.angular_impulse)
    _close(state['point_velocity'], response.wall_velocity)
    if case == 'spin':
        angle = before['qpos'][:, 0].astype(float)
        _close(entry.point[:, 0, 1], 1 + .25 * np.sin(angle))
        _close(response.wall_velocity[:, 0, 1], .25 * np.cos(angle) * before['qvel'][:, 0])
    elif case != 'empty':
        _close(entry.point[:, 0, 1], 1 + before['qpos'][:, 0])
        _close(response.wall_velocity[:, 0, 1], before['qvel'][:, 0])
    impulse = response.body_impulse[:, 1, 1:2].astype(float)
    if case in ('empty', 'inactive', 'separating'):
        assert_array_equal(impulse, 0)
    elif not before['time'].any():
        assert (impulse < 0).all()
    if case == 'support':
        assert (response.body_impulse[:, 0, 1] < 0).all()
    if case == 'spin':
        impulse = response.angular_impulse[:, 1, 2:3].astype(float)
    _close(state['qfrc_coupling'], impulse / entry.dt[:, None])
    velocity = before['qvel'] + (impulse + .5 * entry.dt[:, None]) / (1 if case == 'spin' else 4)
    _close(after['qvel'], velocity)
    _close(after['qpos'], before['qpos'] + velocity * entry.dt[:, None])
    return frame


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['reference', 'nki'])
@pytest.mark.parametrize('case', ['moving', 'empty', 'support', 'shared', 'inactive', 'separating', 'friction',
                                  'spin', 'tail'])
def test_step(level, case, monkeypatch):
    count = 129 if case == 'tail' else 1 if case == 'moving' else 3
    sim = _sim('reference' if level == 'reference' else 'sim', case, count)
    stages = _record(monkeypatch)
    if level == 'nki':
        from tests.support.kernel_contract_checks import simulator_only

        with simulator_only():
            first = _replay(sim, stages, case)
        record = launcher.last_run()['steps'][-1]
        assert record['segment'] == 'mpm_rigid_step'
        assert [step['kernel'] for step in record['steps']].count('mpm_rigid_exchange') == (count + 127) // 128
    else:
        first = _replay(sim, stages, case)
    if case in ('moving', 'tail', 'spin'):
        second = _replay(sim, stages, case)
        assert_array_equal(second.entry.particle_position, first.committed.particle_position)
        assert_array_equal(second.entry.particle_velocity, first.committed.particle_velocity)
        assert np.any(second.grid.node_index != first.grid.node_index)


def test_reference_opt_in():
    sim = _sim('reference', 'moving', 1)
    before = step_extension.read_state(sim)
    sim.forward()
    sim.step(0)
    for name, value in step_extension.read_state(sim).items():
        assert_array_equal(value, before[name])
    plain = Sim(XML)
    plain.step()
    assert not step_extension.declarations(plain._model)
    assert launcher.last_run()['steps'][-1]['segment'] == 'integrate_euler'


@pytest.mark.simulator
@pytest.mark.parametrize('factor', [0, 2])
def test_nki_projection_fault(monkeypatch, factor):
    from neuron_sim.runtime import conv as _conv

    original = _conv.Kernel.simulate_batch

    def inject(kernel, *args):
        result = original(kernel, *args)
        if kernel.segment == 'coupling_generalized_load':
            return (result[0] * factor, *result[1:])
        return result

    sim = _sim('sim', 'moving', 1)
    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', inject)
    stages = _record(monkeypatch)
    with pytest.raises(AssertionError):
        _replay(sim, stages, 'moving')
    assert len(stages) == 4


@pytest.mark.parametrize('field', ['grid_version', 'particle_version', 'response_version', 'contact_version'])
def test_reference_stale(field):
    sim = _sim('reference', 'moving', 3)
    getattr(sim._data, field)[-1] += 1
    with pytest.raises(ValueError, match='version'):
        sim.step()
    assert_array_equal(sim.read('time')['time'], 0)


@pytest.mark.parametrize('fault', ['lost', 'duplicate', 'stale', 'gather'])
def test_reference_fault(fault, monkeypatch):
    frame = _replay(_sim('reference', 'moving', 1, np.float64), _record(monkeypatch), 'moving')
    end = frame.committed
    if fault in ('lost', 'duplicate'):
        end = end.replace(body_impulse=end.body_impulse * (0 if fault == 'lost' else 2))
    elif fault == 'stale':
        end = end.replace(particle_version=frame.entry.particle_version)
    else:
        end = end.replace(particle_velocity=frame.entry.particle_velocity)
    with pytest.raises(AssertionError):
        check_interval(replace(frame, committed=end), SHAPE)


@pytest.mark.simulator
@pytest.mark.compiled
def test_trn2_public_step(monkeypatch, tmp_path):
    from tests.support.compiled import compile_trn2

    from neuron_sim.runtime import conv as _conv

    sim = _sim('sim', 'shared', 3)
    stages = _record(monkeypatch)
    original = _conv.Kernel.simulate_batch
    names = []

    def compiled(kernel, *args):
        expected = original(kernel, *args)
        if not names and kernel.segment != 'coupling_point_motion':
            return expected
        folder = tmp_path / str(len(names))
        folder.mkdir()
        with kernel.compilation(folder):
            path, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(path).stat().st_size > 0
        assert kernel.sbuf_allocated <= _conv.CAPACITY
        names.append(kernel.segment)
        for actual, reference in zip(outputs, expected, strict=True):
            assert actual.shape == reference.shape and actual.dtype == reference.dtype
            if actual.dtype == np.float32:
                _close(actual, reference.astype(float))
            else:
                assert_array_equal(actual, reference)
        return outputs

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', compiled)
    _replay(sim, stages, 'shared')
    assert names == ['coupling_point_motion'] * 2 + [stage.segment for stage in mpm_rigid_ports.STAGES] + [
        'coupling_wrench_merge', 'coupling_generalized_load', 'acceleration', 'integrate_euler']
