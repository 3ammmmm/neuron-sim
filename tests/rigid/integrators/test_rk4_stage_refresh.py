"""Check the declared graph and independent physical paths through four RK4 samples."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import launcher, loader, plan
from neuron_sim.rigid.integrators import rk4_stage_refresh as refresh
from neuron_sim.rigid.integrators.integrate_rk4.static import stage_model
from neuron_sim.rigid.integrators.integrate_rk4 import reference as integrate_rk4
from neuron_sim.types import IntegratorType
from tests.rigid.integrators import test_rk4_contact_row_identity as reorder
from tests.rigid.integrators.test_rk4_recompute import _model

DIAGNOSTICS = {'flags', 'overflow_count', 'solver_niter'}
EXTERNAL = {'qfrc_applied', 'xfrc_applied', 'ctrl', 'mocap_pos', 'mocap_quat', 'eq_active', 'qacc_warmstart'}


def _calls(stage):
    return {call.step.name: call for call in stage.calls}


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['plain', 'drive', 'contact', 'cg', 'islands', 'connect', 'tendon', 'disabled'])
def test_declared_forward(case):
    model = _model(case)
    result = refresh.build(model)
    refresh.validate(model, result)
    assert [stage.index for stage in result.stages] == [0, 1, 2, 3]
    assert [stage.fraction for stage in result.stages] == [0., .5, .5, 1.]
    seen, external = set(), set()
    for stage in result.stages:
        dynamics = stage_model(model) if stage.index else model
        steps = [step for step in plan.forward_steps(plan.build_plan(dynamics))
                 if step.group != 'sensors' and step.name not in ('check_state', 'subtree_vel', 'rne_postconstraint')]
        assert [call.step for call in stage.calls] == steps
        assert set(stage.state) == {'qpos', 'qvel', 'time'} | ({'act'} if model.na else set())
        current = stage.state | stage.initialize
        assert seen.isdisjoint(current.values())
        seen.update(current.values())
        produced = {}
        for call in stage.calls:
            if call.step.kind == 'segment':
                binding = ops.locate(call.step.name, 'kernel').BINDING
                assert call.inputs.keys() | call.inactive == set(binding.reads) - DIAGNOSTICS
                absent = set()
                if not model.na:
                    absent.add('act_dot')
                if not model.ntendon:
                    absent.add('ten_velocity')
                if not model.nu:
                    absent.add('actuator_velocity')
                assert call.outputs.keys() == set(binding.writes) - DIAGNOSTICS - absent
            assert call.inactive.isdisjoint(current)
            for field, version in call.inputs.items():
                if field in EXTERNAL or (case == 'disabled' and field == 'act_dot'):
                    assert version == field
                    external.add(field)
                else:
                    assert version == current[field], (call.step.name, field)
            for version in call.outputs.values():
                assert version not in seen
                seen.add(version)
            current.update(call.outputs)
            produced.update(call.outputs)
        assert stage.outputs == produced
        assert stage.invalidate == produced.keys() - ({'qfrc_constraint'} if steps[-1].kind == 'zero' else set())
    assert result.invariants == external


@pytest.mark.parametrize('producer,fields,consumer', [
    ('kinematics', ('geom_xpos', 'geom_xmat'), 'contact_assemble'),
    ('com_pos', ('cinert', 'cdof'), 'crb'),
    ('crb', ('M',), 'factor_m'),
    ('factor_m', ('qLD', 'qLDiagInv'), 'acceleration'),
    ('transmission', ('actuator_moment',), 'velocity'),
    ('velocity', ('actuator_velocity',), 'actuation'),
    ('actuation', ('qfrc_actuator',), 'acceleration'),
    ('contact_assemble', ('contact_geom', 'contact_cand', 'contact_pos', 'contact_frame'), 'constraint_assemble'),
    ('constraint_assemble', ('efc_J', 'efc_D', 'efc_aref', 'efc_active'), 'solve_newton'),
    ('acceleration', ('qacc_smooth', 'qfrc_smooth'), 'solve_newton'),
])
def test_current_producer_and_stale_rejection(producer, fields, consumer):
    model = _model('contact')
    result = refresh.build(model)
    for field in fields:
        for stage in result.stages:
            calls = _calls(stage)
            assert field in stage.invalidate
            assert calls[consumer].inputs[field] == calls[producer].outputs[field]
        previous, current = result.stages[1:3]
        call = _calls(current)[consumer]
        stale = replace(call, inputs=call.inputs | {field: _calls(previous)[producer].outputs[field]})
        damaged = replace(current, calls=tuple(stale if item is call else item for item in current.calls))
        proposal = replace(result, stages=(*result.stages[:2], damaged, result.stages[3]))
        with pytest.raises(ValueError, match=field):
            refresh.validate(model, proposal)


def test_smooth_copy_and_zero():
    for stage in refresh.build(_model('plain')).stages:
        copy, zero = stage.calls[-2:]
        assert copy.inputs == {'qacc_smooth': stage.outputs['qacc_smooth']}
        assert copy.outputs == {'qacc': stage.outputs['qacc']}
        assert not zero.inputs and not zero.dependencies
        assert zero.outputs == {'qfrc_constraint': stage.outputs['qfrc_constraint']}
        assert not stage.initialize
        assert not {'ncon', 'efc_J', 'act_dot'} & stage.invalidate


def test_trial_dependencies_and_local_initialization():
    result = refresh.build(_model('contact'))
    for stage in result.stages:
        calls = _calls(stage)
        for name in ('kinematics', 'factor_m', 'contact_assemble', 'transmission'):
            assert calls[name].dependencies == {'qpos'}
        for name in ('constraint_assemble', 'velocity', 'rne'):
            assert calls[name].dependencies == {'qpos', 'qvel'}
        for name in ('actuation', 'acceleration', 'solve_newton'):
            assert calls[name].dependencies == {'qpos', 'qvel', 'act'}
        assert calls['actuation'].inputs['act'] == stage.state['act']
        assert calls['actuation'].inputs['act_dot'] == stage.initialize['act_dot']
        assert calls['constraint_assemble'].inputs['efc_J'] == stage.initialize['efc_J']
        assert calls['solve_newton'].inputs['qacc_warmstart'] == 'qacc_warmstart'
        assert stage.outputs['act_dot'] != stage.initialize['act_dot']
        assert stage.outputs['efc_J'] != stage.initialize['efc_J']


def test_tendon_bias_updates_the_current_rne_version():
    for stage in refresh.build(_model('tendon')).stages:
        calls = _calls(stage)
        bias = calls['tendon_bias']
        assert bias.inputs['ten_J'] == calls['tendon'].outputs['ten_J']
        assert bias.inputs['qfrc_bias'] == calls['rne'].outputs['qfrc_bias']
        assert bias.inputs['qfrc_bias'] != bias.outputs['qfrc_bias']
        assert calls['acceleration'].inputs['qfrc_bias'] == bias.outputs['qfrc_bias']


def test_disabled_activation_keeps_snapshot_input():
    result = refresh.build(_model('disabled'))
    assert 'act_dot' in result.invariants
    for stage in result.stages:
        assert 'act_dot' not in stage.initialize
        assert _calls(stage)['actuation'].inputs['act_dot'] == 'act_dot'
        assert stage.outputs['act_dot'] != 'act_dot'


@pytest.mark.simulator
def test_declared_dependency_propagates_to_consumers(monkeypatch):
    module = ops.locate('crb', 'kernel')
    monkeypatch.setattr(module, 'BINDING', replace(module.BINDING, reads=(*module.BINDING.reads, 'act')))
    for stage in refresh.build(_model('drive')).stages:
        calls = _calls(stage)
        assert calls['crb'].inputs['act'] == stage.state['act']
        assert calls['factor_m'].dependencies == {'qpos', 'act'}
        assert calls['com_pos'].dependencies == {'qpos'}


def test_early_velocity_for_connect():
    for stage in refresh.build(_model('connect')).stages:
        calls = _calls(stage)
        for field in ('cvel', 'cdof_dot'):
            assert calls['constraint_assemble'].inputs[field] == calls['com_vel'].outputs[field]
        assert 'contact_geom' in calls['constraint_assemble'].inactive


def _trace(mjm, sources):
    model = loader.put_model(mjm).cast(np.float32)
    initial = loader.put_data(mjm, sources, model, np.float32)
    frames = []

    def forward(dynamics, state):
        result = launcher.run_plan(dynamics, state, device='reference', nstep=0)
        frames.append(loader.get_data(dynamics, result))
        return result

    integrate_rk4.run(model, forward(model, initial), forward=forward)
    versions = {}
    stages = refresh.build(model).stages
    for stage, frame in zip(stages, frames, strict=True):
        for field, version in (stage.state | stage.outputs).items():
            if field in frame:
                versions[version] = frame[field]
    return stages, frames, versions


def test_contact_slot_swap_and_reentry():
    mjm = mujoco.MjModel.from_xml_string(reorder.XML)
    sources = [next(reorder._sources(mjm, np.float32, case)) for case in reorder.PATHS]
    stages, frames, versions = _trace(mjm, sources)
    swap = list(reorder.PATHS).index('swap')
    returning = list(reorder.PATHS).index('return')
    assert [frame['ncon'][returning] for frame in frames] == [1, 0, 0, 1]
    first, second = [frame['contact_cand'][swap] for frame in frames[1:3]]
    assert first.size == 2 and first[0] != first[1]
    np.testing.assert_array_equal(first, second[::-1])
    for stage, frame in zip(stages, frames, strict=True):
        calls = _calls(stage)
        for segment, fields in [('constraint_assemble', ('contact_cand', 'contact_geom', 'contact_frame')),
                                ('solve_newton', ('efc_J', 'efc_active', 'efc_aref'))]:
            for field in fields:
                np.testing.assert_array_equal(versions[calls[segment].inputs[field]], frame[field])


def test_equal_time_different_velocity_and_activation():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option integrator="RK4" timestep=".03125"/>
      <worldbody><body><joint type="slide" name="j" damping="1"/><geom size=".1" mass="1"/></body></worldbody>
      <actuator><general joint="j" dyntype="filter" dynprm=".125"/></actuator></mujoco>''')
    source = mujoco.MjData(mjm)
    source.ctrl[:] = 1
    stages, frames, versions = _trace(mjm, [source])
    np.testing.assert_array_equal(frames[1]['time'], frames[2]['time'])
    for field in ('qvel', 'act', 'actuator_velocity'):
        assert not np.array_equal(frames[1][field], frames[2][field])
    for stage, frame in zip(stages, frames, strict=True):
        calls = _calls(stage)
        for segment, field in [('velocity', 'qvel'), ('actuation', 'act'), ('actuation', 'actuator_velocity')]:
            np.testing.assert_array_equal(versions[calls[segment].inputs[field]], frame[field])


@pytest.mark.simulator
def test_missing_mass_producer(monkeypatch):
    module = ops.locate('factor_m', 'kernel')
    monkeypatch.setattr(module, 'BINDING', replace(module.BINDING, writes=('qLD',)))
    with pytest.raises(ValueError, match='qLDiagInv'):
        refresh.build(_model('drive'))


def test_reject_non_rk4():
    model = _model('plain')
    with pytest.raises(ValueError, match='RK4'):
        refresh.build(replace(model, opt=replace(model.opt, integrator=IntegratorType.EULER)))
