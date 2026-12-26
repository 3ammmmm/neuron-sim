"""Compare RK4 input bindings with actual forward calls and physical batches."""

from dataclasses import replace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators import rk4_external_inputs as external
from neuron_sim.sim import Sim

MOTOR = '<actuator><motor joint="pivot" ctrlrange="-.5 .5"/></actuator>'
MOCAP = '<body mocap="true" name="target"><site/></body>'
LOADS = ('qfrc_applied', 'xfrc_applied')
RAW = ('mocap_pos', 'mocap_quat', 'ctrl', *LOADS)
GEOMETRY = ('xipos', 'subtree_com', 'cdof')
equal = np.testing.assert_array_equal


def _xml(*, motor=MOTOR, mocap=MOCAP, flags='', extra=''):
    return f'''<mujoco>
      <option integrator="RK4" gravity="0 0 0" timestep=".125"><flag {flags}/></option>
      <worldbody>
        <body><joint name="pivot" axis="0 0 1"/><site name="tip"/>
          <inertial mass="2" pos=".5 .125 0" diaginertia=".25 .375 .5"/></body>
        {mocap}
      </worldbody>{motor}{extra}
    </mujoco>'''


def _model(**kwargs):
    return loader.put_model(mujoco.MjModel.from_xml_string(_xml(**kwargs)))


def _consumers(stage):
    return {item.segment: item for item in stage.consumers}


@pytest.mark.simulator
@pytest.mark.parametrize('motor', [MOTOR, ''])
@pytest.mark.parametrize('mocap', [MOCAP, ''])
def test_stage_sources(motor, mocap):
    model = _model(motor=motor, mocap=mocap)
    description = external.build(model)
    fields = set(LOADS)
    if motor:
        fields.add('ctrl')
    if mocap:
        fields.update(('mocap_pos', 'mocap_quat'))
    assert {item.field for item in description.protected} == fields
    assert [stage.fraction for stage in description.stages] == [0., .5, .5, 1.]
    for index, stage in enumerate(description.stages):
        assert stage.index == index
        ports = _consumers(stage)
        assert ('actuation' in ports) == bool(motor)
        assert ('kinematics' in ports) == bool(mocap)
        reads = [pair for item in stage.consumers for pair in item.inputs if pair[0] in fields]
        assert reads == [(name, name) for name in RAW if name in fields]
        inputs = dict(ports['acceleration'].inputs)
        for name in GEOMETRY:
            assert inputs[name] == f'stage{index}_{name}'
        if motor:
            assert inputs['qfrc_actuator'] == dict(ports['actuation'].outputs)['qfrc_actuator']
            assert dict(ports['actuation'].inputs)['actuator_moment'] == f'stage{index}_actuator_moment'
        for item in stage.consumers:
            for name, target in item.outputs:
                assert name not in fields and target == f'stage{index}_{name}'


@pytest.mark.simulator
def test_disabled_actuation_protects_but_does_not_sample_ctrl():
    description = external.build(_model(flags='actuation="disable"'))
    assert 'ctrl' in {item.field for item in description.protected}
    for stage in description.stages:
        assert 'actuation' not in _consumers(stage)
        assert all(name != 'ctrl' for item in stage.consumers for name, _ in item.inputs)


@pytest.mark.simulator
def test_activation_is_stage_state_not_control():
    motor = '<actuator><general joint="pivot" dyntype="filter" dynprm=".5"/></actuator>'
    for index, stage in enumerate(external.build(_model(motor=motor)).stages):
        drive = _consumers(stage)['actuation']
        assert dict(drive.inputs)['act'] == f'stage{index}_act'
        assert dict(drive.inputs)['ctrl'] == 'ctrl'
        assert dict(drive.outputs)['act_dot'] == f'stage{index}_act_dot'


@pytest.mark.simulator
def test_sensor_force_read_only_on_outer_forward():
    description = external.build(_model(extra='<sensor><accelerometer site="tip"/></sensor>'))
    first, *later = description.stages
    sensor = _consumers(first)['rne_postconstraint']
    assert dict(sensor.inputs)['xfrc_applied'] == 'xfrc_applied'
    assert dict(sensor.outputs)['cfrc_ext'] == 'stage0_cfrc_ext'
    assert all('rne_postconstraint' not in _consumers(stage) for stage in later)


@pytest.mark.simulator
@pytest.mark.parametrize('disabled', [False, True])
def test_equality_mask(disabled):
    model = _model(flags='equality="disable"' if disabled else '', extra='<equality><joint joint1="pivot"/></equality>')
    description = external.build(model)
    assert dict((item.field, item.updates) for item in description.protected)['eq_active'] == ('reset',)
    for stage in description.stages:
        reads = [(item.segment, source) for item in stage.consumers for name, source in item.inputs
                 if name == 'eq_active']
        assert reads == ([] if disabled else [('constraint_assemble', 'eq_active')])


@pytest.mark.simulator
def test_composite_cg_solver():
    xml = _xml(flags='island="disable"', extra='<equality><joint joint1="pivot"/></equality>')
    model = loader.put_model(loader.compile_source(xml.replace('<option ', '<option solver="CG" ')))
    for stage in external.build(model).stages:
        assert dict(_consumers(stage)['constraint_assemble'].inputs)['eq_active'] == 'eq_active'


@pytest.mark.simulator
def test_no_dofs_omits_empty_generalized_force():
    xml = f'<mujoco><option integrator="RK4"/><worldbody>{MOCAP}</worldbody></mujoco>'
    description = external.build(loader.put_model(loader.compile_source(xml)))
    assert {item.field for item in description.protected} == {'mocap_pos', 'mocap_quat', 'xfrc_applied'}
    for stage in description.stages:
        assert 'qfrc_applied' not in dict(_consumers(stage)['acceleration'].inputs)


@pytest.mark.simulator
def test_updates_follow_sim_entry(monkeypatch):
    monkeypatch.setattr(launcher, '_recorder', None)
    key = '<keyframe><key ctrl=".75" mpos="2 3 4" mquat="0 0 1 0"/></keyframe>'
    sim = Sim(_xml(extra=key), nenv=2)
    updates = {item.field: item.updates for item in external.build(sim._model).protected}
    assert set(updates) == set(RAW)
    values = {name: np.ones_like(value) for name, value in sim.read(*RAW).items()}
    sim.write(**values)
    sim.reset(env_ids=[0], keyframe=0)
    keyed = {'ctrl': [.75], 'mocap_pos': [[2, 3, 4]], 'mocap_quat': [[0, 0, 1, 0]]}
    for name, value in sim.read(*RAW).items():
        assert updates[name] == (('write', 'reset', 'reset(keyframe)') if name in keyed else ('write', 'reset'))
        equal(value[0], keyed.get(name, np.zeros_like(value[0])))
        equal(value[1], values[name][1])


def _initial(mjm, model, count, dtype):
    rows = []
    for index in range(count):
        row = mujoco.MjData(mjm)
        row.qpos[:] = .25 + index / 256
        row.qvel[:] = 1.5
        row.ctrl[:] = (1.25, -2., 0.)[index % 3]
        row.qfrc_applied[:] = .75 + index / 128
        row.xfrc_applied[1] = (-2., 3., 0., 0., 0., .25)
        row.mocap_pos[:] = (1., index / 32, -.25)
        row.mocap_quat[:] = (0., 0., 0., 1.)
        rows.append(row)
    return loader.put_data(mjm, rows, model, dtype)


def _check_trace(description, trace, saved):
    expected = [(item.segment, name, source) for stage in description.stages for item in stage.consumers
                for name, source in item.inputs if name in RAW]
    assert [(segment, name) for segment, name, _ in trace] == [(segment, name) for segment, name, _ in expected]
    for (_, name, value), (_, _, source) in zip(trace, expected, strict=True):
        assert source == name
        equal(value, saved[source], strict=True, err_msg=name)


@pytest.mark.simulator
@pytest.mark.parametrize('dtype,count', [(np.float32, 129), (np.float64, 3)])
@pytest.mark.parametrize('clear', [None, *LOADS])
def test_two_reference_steps(dtype, count, clear):
    mjm = mujoco.MjModel.from_xml_string(_xml())
    model = loader.put_model(mjm)
    description = external.build(model)
    data = _initial(mjm, model, count, dtype)
    dispatch = launcher.run_segment
    reads = {'kinematics': RAW[:2], 'actuation': ('ctrl',), 'acceleration': LOADS}

    def observe(model, data, segment, *, device):
        trace.extend((segment, name, getattr(data, name).copy()) for name in reads.get(segment, ()))
        result = dispatch(model, data, segment, device=device)
        if segment == 'acceleration':
            frames.append(result)
        return result

    for iteration in range(2):
        if iteration and clear:
            data = data.replace(**{clear: np.zeros_like(getattr(data, clear))}, ctrl=-data.ctrl)
        saved = {name: getattr(data, name).copy() for name in RAW}
        trace, frames = [], []
        with patch.object(launcher, 'run_segment', observe):
            final = launcher.run_plan(model, data, device='reference')
        _check_trace(description, trace, saved)
        assert len(frames) == 4
        for stage, frame in zip(description.stages, frames, strict=True):
            equal(frame.time, data.time + stage.fraction * mjm.opt.timestep)
            equal(frame.actuator_force, np.clip(saved['ctrl'], -.5, .5))
            reference = mujoco.MjData(mjm)
            for name in RAW:
                getattr(reference, name)[:] = saved[name][-1]
            reference.qpos[:] = frame.qpos[-1]
            reference.qvel[:] = frame.qvel[-1]
            mujoco.mj_forward(mjm, reference)
            testing.assert_fields({'qfrc_smooth': frame.qfrc_smooth[-1]}, {'qfrc_smooth': reference.qfrc_smooth},
                                  'acceleration', dtype=dtype)
        assert not np.array_equal(frames[1].xipos, frames[2].xipos)
        if np.any(saved['xfrc_applied']):
            assert not np.array_equal(frames[1].qfrc_smooth, frames[2].qfrc_smooth)
        for name, value in saved.items():
            equal(getattr(final, name), value, strict=True)
            equal(getattr(data, name), value, strict=True)
        data = final


@pytest.mark.simulator
@pytest.mark.parametrize('motor', [MOTOR, ''])
def test_actual_rk4_batches(motor):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.integrators.integrate_rk4 import kernel as integrate_rk4

    mjm = mujoco.MjModel.from_xml_string(_xml(motor=motor))
    model = loader.put_model(mjm)
    data = _initial(mjm, model, 3, np.float32)
    description = external.build(model)
    assert isinstance(integrate_rk4.build(model), _rk4_plan.Integration)
    simulate = _conv.Kernel.simulate_batch

    def observe(leaf, *args):
        inputs = dict(zip(_rk4_plan._inputs(leaf), args, strict=True))
        for name, value in inputs.items():
            if name in RAW:
                trace.append((leaf.segment, name, value[:3].reshape(saved[name].shape).copy()))
        if leaf.segment == 'acceleration':
            positions.append(inputs['xipos'][:3].copy())
            expected = np.clip(saved['ctrl'], -.5, .5) if motor else np.zeros_like(data.qvel)
            equal(inputs['qfrc_actuator'][:3].reshape(3, 1), expected)
        return simulate(leaf, *args)

    for iteration in range(2):
        if iteration:
            data = data.replace(ctrl=-data.ctrl, qfrc_applied=-data.qfrc_applied, xfrc_applied=-data.xfrc_applied,
                                mocap_pos=-data.mocap_pos)
        saved = {name: getattr(data, name).copy() for name in RAW}
        trace, positions = [], []
        with _testing.simulator_only(), patch.object(_conv.Kernel, 'simulate_batch', observe):
            data = launcher.run_plan(model, data, device='sim')
        _check_trace(description, trace, saved)
        assert len(positions) == 4 and not np.array_equal(positions[1], positions[2])
        for name in RAW:
            equal(getattr(data, name), saved[name], strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('field', [*LOADS, *GEOMETRY])
def test_missing_physical_port(field):
    from neuron_sim.rigid.core.acceleration import kernel as acceleration

    model = _model()
    leaf = acceleration.build(model)
    broken = replace(leaf, input_names=tuple(name for name in leaf.reads if name != field))
    with patch.object(acceleration, 'build', return_value=broken), pytest.raises(ValueError, match=field):
        external.build(model)


@pytest.mark.simulator
@pytest.mark.parametrize('field', RAW)
def test_reject_derived_write_into_root(field):
    from neuron_sim.rigid.core.acceleration import kernel as acceleration

    model = _model()
    broken = replace(acceleration.build(model), output_names=(field, 'qacc_smooth'))
    with patch.object(acceleration, 'build', return_value=broken), pytest.raises(ValueError, match=field):
        external.build(model)
