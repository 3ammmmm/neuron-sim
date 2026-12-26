"""Follow scalar states and paired chamber pressures through four RK4 evaluations."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.actuation.core.general_drive_step.static import with_chambers
from tests.constraint.core.test_efc_jac import compile_program

DRIVES = {
    'push': '<motor name="push" joint="z" gear="2"/>',
    'pull': '<motor name="pull" joint="z" gear="-1"/>',
    'trim': '<motor name="trim" joint="z" gear=".5"/>',
    'lag': '<general name="lag" joint="x" dyntype="filter" dynprm=".0625" gainprm="2"/>',
    'flex': '<muscle name="flex" joint="y" lengthrange="0 .2" force="4" timeconst=".025 .04"/>',
    'left': '<motor name="left" joint="x"/>',
    'right': '<motor name="right" joint="x"/>',
}
ORDERS = (('push', 'lag', 'pull', 'left', 'flex', 'trim', 'right'),
          ('trim', 'flex', 'right', 'push', 'lag', 'left', 'pull'))
FORCES = ('actuator_force', 'qfrc_actuator', 'act_dot')


def _case(order, count):
    source = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option timestep=".015625" integrator="RK4" gravity="0 0 0"/>
      <worldbody><body>
        <joint name="x" type="slide" axis="1 0 0"/>
        <joint name="y" type="slide" axis="0 1 0"/>
        <joint name="z" type="slide" axis="0 0 1"/>
        <inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/>
      </body></worldbody><actuator>{''.join(DRIVES[name] for name in order)}</actuator></mujoco>''')
    ids = np.array([source.actuator(name).id for name in DRIVES])
    model = with_chambers(loader.put_model(source), sorted(ids[-2:]), area=[[1, 1]] * 2, volume0=[[4, 4]] * 2,
                          bulk_modulus=[8, 8], valve_coef=[1, 1], leak_coef=[.25, .25], forcerange=[[-4, 4]] * 2,
                          supply_pressure=2, return_pressure=0).cast(np.float32)
    widths = model.actuator_actnum[ids]
    starts = model.actuator_actadr[ids]
    np.testing.assert_array_equal(widths, [0, 0, 0, 1, 1, 2, 2])
    np.testing.assert_array_equal(starts[:3], -1)
    slots = np.concatenate([np.arange(start, start + size) for start, size in zip(starts, widths, strict=True)])
    np.testing.assert_array_equal(sorted(slots), np.arange(model.na))
    data = loader.make_data(model, count, np.float32)
    group, variant = np.divmod(np.arange(count), 5)
    offset = group[:, None] / 512
    data.time[:] = group.reshape(data.time.shape) / 32
    data.qpos[:] = [.0625, .09375, 0] + offset
    data.qvel[:] = [.125, -.0625, .25] - offset
    ctrl = [.25, -.5, .125, .75, .875, .625, .375] - offset
    for index in range(3):
        ctrl[variant == index + 1, index] += .5
    data.ctrl[:, model.actuator_ctrladr[ids]] = ctrl
    activation = [-.25, .25, .75, .375, .25, .625] + offset
    activation[variant == 4] += [.375, .125, -.25, .125, .25, -.125]
    data.act[:, slots] = activation
    return source, model, data, ids, slots


def _reference(source, data, ids, slots):
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan

    STATE = _rk4_plan.STATE
    step = source.opt.timestep
    initial = {name: getattr(data, name).astype(float) for name in STATE}
    initial['act'] = initial['act'][:, slots]
    point = initial
    stages, rates = [], []
    for fraction in (.5, .5, 1, 0):
        pressure = point['act'][:, 2:].reshape(-1, 2, 2)
        length = point['qpos'][:, :1]
        speed = point['qvel'][:, :1]
        opening = data.ctrl[:, source.actuator_ctrladr[ids[-2:]]]
        side_a, side_b = pressure.transpose(2, 0, 1)
        leakage = .25 * (side_a - side_b)
        rate_a = 8 * (opening * np.sqrt(2 - side_a) - leakage - speed) / (4 + length)
        rate_b = 8 * (-opening * np.sqrt(side_b) + leakage + speed) / (4 - length)
        pair_rate = np.stack((rate_a, rate_b), axis=-1)
        advanced = pressure + step * pair_rate
        force = advanced[:, :, 0] - advanced[:, :, 1]
        rows = []
        for lane in range(data.nenv):
            sample = mujoco.MjData(source)
            sample.qpos[:] = point['qpos'][lane]
            sample.qvel[:] = point['qvel'][lane]
            sample.act[source.actuator_actadr[ids[3:5]]] = point['act'][lane, :2]
            sample.ctrl[:] = data.ctrl[lane]
            sample.ctrl[source.actuator_ctrladr[ids[-2:]]] = force[lane]
            mujoco.mj_forward(source, sample)
            rows.append(sample)
        scalar = np.stack([row.act_dot[source.actuator_actadr[ids[3:5]]] for row in rows])
        derivative = np.column_stack((scalar, pair_rate.reshape(data.nenv, 4)))
        stages.append(dict(point, act_dot=derivative, qfrc_actuator=np.stack([row.qfrc_actuator for row in rows]),
                           actuator_force=np.stack([row.actuator_force[source.actuator_outadr[ids]] for row in rows])))
        rates.append(dict(qpos=point['qvel'], qvel=np.stack([row.qacc for row in rows]), act=derivative,
                          time=np.ones_like(initial['time'])))
        point = {name: initial[name] + step * fraction * rates[-1][name] for name in STATE}
    final = {name: initial[name] + step * np.average([rate[name] for rate in rates], axis=0, weights=[1, 2, 2, 1])
             for name in STATE}
    return [*stages, final]


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    def execute(leaf, *args):
        assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            with _testing.simulator_only():
                return leaf.simulate_batch(*args)
        folder = tmp_path_factory.mktemp(leaf.segment)
        result, _, _ = compile_program(leaf, args, folder)
        return result

    return execute


def _run(case, launch):
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan, rk4_smooth_stage as _rk4_smooth_stage
    from neuron_sim.actuation.core.general_drive_step import kernel as general_drive_step
    from neuron_sim.actuation.core.transmission import kernel as transmission
    from neuron_sim.rigid.core.velocity import kernel as velocity

    STATE = _rk4_plan.STATE
    source, model, initial, ids, slots = case
    expected = _reference(source, initial, ids, slots)
    half, full = (_rk4_smooth_stage._state_kernel(model, 1, model.opt.timestep * scale) for scale in (.5, 1))
    geometry = transmission.build(model), velocity.build(model)
    drive = general_drive_step.build(model)
    finish = _rk4_plan._finish(model, 1)
    history, actual = [], []
    current = initial
    for state in (None, half, half, full):
        if state is not None:
            current = initial.replace(**_rk4_plan._bind(state, initial, launch, **history[-1]))
        for leaf in geometry:
            current = current.replace(**_rk4_plan._bind(leaf, current, launch))
        result = _rk4_plan._bind(drive, current, launch)
        history.append(dict(position_rate=current.qvel, previous_qacc=result['qfrc_actuator'],
                            previous_act_dot=result['act_dot']))
        point = {name: getattr(current, name) for name in STATE}
        point.update({name: result[name] for name in FORCES})
        point['actuator_force'] = point['actuator_force'][:, model.actuator_outadr[ids]]
        point['act_dot'] = point['act_dot'][:, slots]
        actual.append(point)
    ports = {name: np.stack([rate[name] for rate in history], axis=1) for name in _rk4_plan.RATES}
    actual.append(_rk4_plan._bind(finish, initial, launch, **ports))
    for point in actual:
        point['act'] = point['act'][:, slots]
    return actual, expected, finish, initial, ports, slots


@pytest.fixture(scope='module')
def single(launch):
    return [_run(_case(order, 1), launch) for order in ORDERS]


def _check(actual, expected, fields, segment):
    from tests.support import kernel_contract_checks as _testing

    _testing.assert_kernel_fields(segment, '*', actual, {name: expected[name].astype(np.float32) for name in fields})


@pytest.mark.simulator
@pytest.mark.parametrize('stage', range(5))
def test_physical_order(single, tail, stage):
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan

    STATE = _rk4_plan.STATE
    for chains in (single, tail):
        for actual, expected, *_ in chains:
            for reference in (expected[stage], chains[0][0][stage]):
                _check(actual[stage], reference, STATE, 'integrate_rk4')
                if stage < 4:
                    _check(actual[stage], reference, FORCES, 'actuation')


@pytest.mark.parametrize('motor', range(3))
def test_stateless_control(motor, tail):
    for actual, *_ in tail:
        for point in actual:
            for name in ('act', 'act_dot') if 'act_dot' in point else ('act',):
                np.testing.assert_array_equal(point[name][motor + 1::5], point[name][::5])
            if 'actuator_force' in point:
                force = point['actuator_force']
                delta = force[motor + 1::5] - force[::5]
                np.testing.assert_array_equal(delta, np.broadcast_to(.5 * np.eye(7)[motor], delta.shape))


@pytest.fixture(scope='module')
def tail(launch):
    return [_run(_case(order, 135), launch) for order in ORDERS]


def test_initial_activation(tail):
    for actual, *_ in tail:
        for point in actual:
            assert np.all(point['act'][4::5] != point['act'][::5])


@pytest.mark.simulator
def test_reject_actuator_index(tail, launch):
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan

    for order, (actual, expected, finish, initial, ports, slots) in zip(ORDERS, tail, strict=True):
        wrong = ports['previous_act_dot'].copy()
        index = order.index('lag')
        address = slots[0]
        assert address != index < len(slots)
        wrong[-1, :, address] = wrong[-1, :, index]
        bad = _rk4_plan._bind(finish, initial, launch, **dict(ports, previous_act_dot=wrong))
        _check(actual[-1], expected[-1], ('act',), 'integrate_rk4')
        with pytest.raises(AssertionError, match='^act:'):
            _check({'act': bad['act'][:, slots]}, expected[-1], ('act',), 'integrate_rk4')
