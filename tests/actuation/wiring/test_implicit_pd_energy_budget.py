import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.actuation.wiring import implicit_pd_energy_budget, pd_law
from neuron_sim.primitives.support import reference as support
from neuron_sim.sim import Sim
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case
from tests.actuation.wiring.test_implicit_pd import START, law
from tests.actuation.wiring.test_pd_actuator_allocation import GROUP_OFF

GROUPS = np.array([[0, 2], [1, -1]])


def transmission_start():
    """The state a transmission law sees: ordinary actuation only, after forward, with actuator lengths."""
    sim = case()
    sim.forward()
    slots = np.asarray(sim._model.actuator_outadr)
    state = sim.read(*START, 'actuator_length', 'actuator_velocity')
    return {'M': support.full_m(sim._model, sim._data), **state, 'slots': slots,
            'moment': state['actuator_moment'][:, slots], 'length': state['actuator_length'][:, slots],
            'velocity': state['actuator_velocity'][:, slots]}


def transmission_inputs(name, enabled=True):
    """Per actuator length targets, gains and an enable mask of a transmission law."""
    rng = np.random.default_rng(11)
    return {f'{name}_target_length': rng.uniform(-.3, .3, (NENV, 3)).astype(np.float32),
            f'{name}_target_velocity': rng.uniform(-.5, .5, (NENV, 3)).astype(np.float32),
            f'{name}_kp': rng.uniform(5, 40, (NENV, 3)).astype(np.float32),
            f'{name}_kd': rng.uniform(.5, 4, (NENV, 3)).astype(np.float32),
            f'{name}_enabled': np.broadcast_to(np.asarray(enabled, bool), (NENV, 3)).copy()}


def held_load(before, used):
    """qfrc_applied plus the joint loads of the actuators the law does not drive."""
    held = np.where(used, 0, before['actuator_force'][:, before['slots']])
    return before['qfrc_applied'] + (before['moment'].swapaxes(1, 2) @ held[..., None])[..., 0]


def replaced(before, slots, used, force):
    """actuator_force with the law's force on the driven actuators, qfrc_actuator recomputed to match.

    The model of ``case`` has no gravity compensation and no tendon or joint force limits, so the joint
    loads are the moment-weighted forces.
    """
    actuator_force = before['actuator_force'].copy()
    actuator_force[:, slots] = np.where(used, force, before['actuator_force'][:, slots])
    return {'actuator_force': actuator_force,
            'qfrc_actuator': np.einsum('euv,eu->ev', before['actuator_moment'], actuator_force)}


def test_implicit_pd_energy_budget_rations_group_work_in_step():
    name = 'implicit_pd_energy_budget'
    inputs = transmission_inputs(name, enabled=[True, True, False])
    energy = np.array([[.001, .5], [0, .002], [.3, 0]], np.float32)[:NENV]
    inputs[f'{name}_energy'] = energy
    constants = dict(group_slots=GROUPS, capacity=np.float32(1), regen_limit=np.float32(.01))
    before = transmission_start()
    sim = case(law(name, inputs, **constants))
    sim.step()
    used = inputs[f'{name}_enabled'] & np.isin(np.arange(3), GROUPS[GROUPS >= 0])
    result = ops.reference(name)(
        before['M'], before['moment'], before['length'], before['qvel'], inputs[f'{name}_target_length'],
        inputs[f'{name}_target_velocity'], inputs[f'{name}_kp'], inputs[f'{name}_kd'], TIMESTEP, GROUPS, energy,
        constants['capacity'], constants['regen_limit'], inputs[f'{name}_enabled'], held_load(before, used))
    state = sim.solver('actuation').read()
    for field in ('energy', 'demand', 'scale', 'spent', 'recovered', 'dissipated', 'unlimited_force'):
        assert_array_equal(state[f'{name}_{field}'], getattr(result, field))
    expected = replaced(before, before['slots'], used, result.actuator_force)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected['actuator_force'])
    assert_array_equal(after['qfrc_actuator'], expected['qfrc_actuator'])


def test_implicit_pd_energy_budget_neither_drives_nor_charges_a_disabled_actuator_group():
    """Both motors are enabled in one group; the one in the disabled group is solved, charged and pushed as off."""
    sim = Sim(GROUP_OFF, 2)
    sim.attach(actuation.Options())
    sim.write(ctrl=np.array([[.5, 1], [-.5, -1]], np.float32))
    sim.forward()
    m, d = sim._model, sim._data
    assert_array_equal(pd_law.switched_on(m), [True, False])
    slots = pd_law.outputs(m)
    groups = np.array([[0, 1]])
    energy = np.array([[.5], [.5]], np.float32)
    state = dict(target_length=np.array([[.3, .6], [-.3, -.6]], np.float32),
                 target_velocity=np.zeros((2, 2), np.float32), kp=np.full((2, 2), 10, np.float32),
                 kd=np.ones((2, 2), np.float32), enabled=np.ones((2, 2), bool), energy=energy)
    capacity = np.float32(1)
    outputs, result = implicit_pd_energy_budget.apply(m, d, state, group_slots=groups, capacity=capacity)

    # the law solves and charges only the switched-on motor
    on = np.array([[True, False], [True, False]])
    expected = ops.reference('implicit_pd_energy_budget')(
        pd_law.inertia(m, d), d.actuator_moment[:, slots], d.actuator_length[:, slots], d.qvel,
        state['target_length'], state['target_velocity'], state['kp'], state['kd'], pd_law.timestep(m, d),
        groups, energy, capacity, 0, on, pd_law.actuator_load(m, d, on))
    assert np.all(expected.actuator_force[:, 0] != 0)
    for field in ('energy', 'demand', 'scale', 'spent', 'recovered', 'dissipated', 'unlimited_force'):
        assert_array_equal(result[field], getattr(expected, field))
    assert_array_equal(outputs['actuator_force'][:, slots[1]], 0)
    assert_array_equal(outputs['actuator_force'][:, slots[0]], expected.actuator_force[:, 0])
    assert_array_equal(outputs['qfrc_actuator'],
                       np.einsum('euv,eu->ev', d.actuator_moment, outputs['actuator_force']))
