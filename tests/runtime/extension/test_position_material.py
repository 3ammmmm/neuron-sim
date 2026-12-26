"""Position and response scheduling with real per-environment parameters."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader, plan
from neuron_sim.runtime.step_extension import StepExtension, enable, read_state, with_extensions
from neuron_sim.runtime.extension.step_physics_hooks import Implementation, body_override, material_response
from neuron_sim.sim import Sim
from neuron_sim.types import Binding
from tests.support.cases.material_step_reference import TABLE, metrics, mjref
from tests.runtime.test_step_extension_physics import CONTACT
from tests.runtime.test_step_extension_behaviour import XML


def bodies(count):
    mass = np.zeros((count, 2), np.float32)
    mass[:, 1] = 2
    position = np.zeros((count, 2, 3), np.float32)
    position[:, 1, 0] = np.arange(count) / 256
    inertia = np.zeros((count, 2, 3, 3), np.float32)
    inertia[:, 1] = np.eye(3) / 64
    return dict(body_mass=mass, body_ipos=position, body_inertia=inertia)


def names():
    return [entry['segment'] for entry in launcher.last_run()['steps']]


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_position(device):
    sim = Sim(XML, 129, device)
    initial = bodies(129)
    enable(sim, body_override(), **initial)
    sim.write(qfrc_applied=np.full((129, 1), 2, np.float32))
    sim.forward()
    assert names()[:3] == ['kinematics', 'body_override_com_pos', 'crb']
    result = sim.read('subtree_com', 'qacc')
    np.testing.assert_array_equal(result['subtree_com'][:, 1], initial['body_ipos'][:, 1])
    np.testing.assert_array_equal(result['qacc'], 1)


@pytest.mark.parametrize('device,dtype', [('reference', np.float32),
                                          pytest.param('sim', np.float32, marks=pytest.mark.simulator),
                                          ('reference', np.float64)])
def test_response(device, dtype):
    source = mjref.round_model_f32(mujoco.MjModel.from_xml_string(CONTACT))
    sim = Sim(source, 7, device, dtype)
    enable(sim, *material_response(), geom_material=np.full((7, 2, 2), .5, dtype))
    for speed in (-2., 1.):
        sim.write(qvel=np.full((7, 1), speed, dtype))
        sim.forward()
        order = names()
        start = order.index('contact_assemble')
        assert order[start:start + 5] == ['contact_assemble', 'com_vel', 'material_response_step',
                                          'constraint_assemble', 'material_response_rows']
        assert order.count('com_vel') == 1
        np.testing.assert_array_equal(read_state(sim)['restitution_target'], max(0., -.5 * speed))
        state = mujoco.MjData(source)
        state.qvel[:] = np.float32(speed)
        mujoco.mj_forward(source, state)
        contacts = mjref.contacts(source, state)
        replay = metrics.replay32_source(source, state.geom_xpos, state.geom_xmat, contacts)
        actual = loader.get_data(sim._model, sim._data)
        match = metrics.match_contacts(source, [contacts] * 7, actual, 'contact_assemble', TABLE,
                                       np.dtype(dtype).name, sim._data.dtype, params=True,
                                       pointwise=dtype == np.float64, replay=[replay] * 7)
        assert match.results
        for report in match.results:
            assert report.ok, report.line()
        expected = max(state.efc_aref[0], 6.) if speed < 0 else state.efc_aref[0]
        ratio = abs(sim.read('efc_aref')['efc_aref'].astype(float) - expected) / (
            16 * np.finfo(dtype).eps * (1 + abs(expected)))
        assert ratio.max() <= 1
        state.efc_aref[0] = expected
        if dtype == np.float32:
            mjref.round_data_f32(state)
        level = 'kernel' if device == 'sim' else np.dtype(dtype).name
        result = sim.read('qacc', 'efc_force', 'qfrc_constraint')
        for lane in range(7):
            reports = metrics.check_solve(source, state, 'solve_newton@training', TABLE, level,
                                          **{name: value[lane] for name, value in result.items()})
            assert len(reports) == len(result)
            for report in reports:
                assert report.ok, report.line()


@pytest.mark.parametrize('phase,field', [('material', 'efc_aref'), ('post_assembly', 'qacc'),
                                        ('replace_com_pos', 'cdof'), ('pre_step', 'cinert'),
                                        ('advance', 'efc_aref'), ('other', 'qpos')])
def test_protected(phase, field):
    with pytest.raises(ValueError):
        with_extensions(Sim(CONTACT)._model, StepExtension(Binding('bad', (), (field,)), phase))


def test_missing_material():
    material, response = material_response()
    with pytest.raises(ValueError, match='same-frame'):
        with_extensions(Sim(CONTACT)._model, StepExtension(Binding('unused', (), ('geom_material',)),
                                                           'advance', material.state), response)


def test_default():
    schedule = plan.build_plan(Sim(XML)._model)
    assert [step.name for step in schedule.steps] == [
        'kinematics', 'com_pos', 'crb', 'factor_m', 'com_vel', 'passive', 'rne', 'acceleration',
        'qacc <- qacc_smooth', 'qfrc_constraint', 'check_state', 'integrate_euler']


@pytest.mark.parametrize('device', [pytest.param('sim', marks=pytest.mark.simulator), 'reference'])
def test_rk4(device):
    sim = Sim(CONTACT.replace('<option', '<option integrator="RK4"'), 1, device)
    initial = bodies(1)
    enable(sim, body_override(), *material_response(), **initial,
           geom_material=np.full((1, 2, 2), .5, np.float32))
    sim.write(qvel=np.array([[-2.]], np.float32))
    sim.step()
    np.testing.assert_array_equal(sim.read('time')['time'], .5)
    np.testing.assert_array_equal(read_state(sim)['body_mass'], initial['body_mass'])
    if device == 'sim':
        leaves = [entry['kernel'] for entry in launcher.last_run()['steps'][-1]['steps']]
        for name in ('body_override_com_pos', 'material_response_step', 'material_response_rows'):
            assert leaves.count(name) == 3


def test_parameter_producer():
    binding = Binding('sample_parameters', ('body_mass', 'geom_material'), ('body_mass', 'geom_material'))
    fields = (*body_override().state, material_response()[0].state[0])

    def sample(model, data):
        return data.replace(body_mass=data.body_mass * 2, geom_material=data.geom_material + .25)

    def unused(model, G=1):
        raise AssertionError('unexpected device')

    producer = StepExtension(binding, 'pre_step', fields, implementation=Implementation(binding, sample, unused))
    sim = Sim(CONTACT.replace('<option', '<option integrator="RK4"'), 7)
    initial = bodies(7)
    table = np.zeros((7, 2, 2), np.float32)
    table[:, :, 0] = np.arange(7)[:, None] / 16
    enable(sim, *material_response(declare=False), body_override(declare=False), producer,
           **initial, geom_material=table)
    sim.write(qvel=np.full((7, 1), -2., np.float32))
    sim.forward()
    np.testing.assert_array_equal(read_state(sim)['restitution_target'], 2 * table[:, :1, 0])
    sim.step()
    state = read_state(sim)
    np.testing.assert_array_equal(state['body_mass'], 2 * initial['body_mass'])
    np.testing.assert_array_equal(state['geom_material'], table + .25)
    np.testing.assert_array_equal(sim.read('M')['M'], 4.)
    with pytest.raises(ValueError, match='before production'):
        with_extensions(Sim(CONTACT)._model, *material_response(declare=False), replace(producer, phase='advance'))


def test_replacement_conflict():
    other = StepExtension(replace(plan.COM_POS, segment='second_com'), 'replace_com_pos')
    with pytest.raises(ValueError, match='conflicting replacements'):
        with_extensions(Sim(XML)._model, body_override(), other)


def test_response_cannot_steal_history():
    material, response = material_response()
    history = replace(material.state[0], name='private_table')
    material = replace(material, state=(*material.state, history))
    invalid = StepExtension(replace(response.binding, writes=('efc_aref', 'private_table')), 'post_assembly')
    with pytest.raises(ValueError, match='protected outputs'):
        with_extensions(Sim(CONTACT)._model, material, invalid)


def test_centre_of_mass_pass_may_publish_the_record_centre_of_mass():
    model = with_extensions(Sim(XML)._model, body_override())
    item, = [item for item in plan.declarations(model) if item.phase == 'replace_com_pos']
    assert 'xipos' in item.binding.writes
    assert plan.forward_outputs(item) == (*plan.COM_POS.writes, 'xipos')


def test_centre_of_mass_pass_still_protects_other_fields():
    item = StepExtension(Binding('bad_com', plan.COM_POS.reads, (*plan.COM_POS.writes, 'qpos')), 'replace_com_pos')
    with pytest.raises(ValueError, match='protected outputs'):
        with_extensions(Sim(XML)._model, item)
