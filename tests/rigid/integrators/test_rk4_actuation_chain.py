"""Exercise RK4 activation handoffs across physical batches on both kernel backends."""

from contextlib import nullcontext
from copy import copy
from functools import cache

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.rigid.integrators.integrate_rk4.static import advance_tables
from tests.constraint.core.test_efc_jac import compile_program

FORCES = ('act_dot', 'actuator_force', 'qfrc_actuator')
STATE = ('act', 'qpos', 'qvel', 'time')
XML = '''<mujoco>
  <option integrator="RK4" timestep=".03125" gravity="0 0 0"/>
  <worldbody><body>
    <joint name="slide" type="slide"/>
    <inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/>
  </body></worldbody>
  <actuator>
    <motor joint="slide" gear="-2"/>
    <general joint="slide" dyntype="filter" dynprm=".0625" actearly="true"
             actlimited="true" actrange="-.5 .5" gainprm="2"/>
    <motor joint="slide" gear=".5"/>
    <general joint="slide" dyntype="filter" dynprm=".125" gear="-1"
             actlimited="true" actrange="-.75 .75"/>
  </actuator>
</mujoco>'''


def _case(count):
    mjm = mujoco.MjModel.from_xml_string(XML)
    model = loader.put_model(mjm).cast(np.float32)
    np.testing.assert_array_equal(model.actuator_actadr, [-1, 0, -1, 1])
    sources = []
    for lane in range(count):
        source = mujoco.MjData(mjm)
        offset = lane / 1024
        source.ctrl[:] = [.25 + offset, .625 - offset, -.5 - offset, -.375 + offset]
        source.act[:] = [-.25 + offset, .375 + offset]
        if lane in (1, 2):
            sign = 1 if lane == 1 else -1
            source.act[:] = [.5 * sign, -.75 * sign]
            source.ctrl[[1, 3]] = [sign, -sign]
        elif lane == 3:
            source.ctrl[:] = 0
            source.act[:] = 0
        elif lane == 4:
            source.act[:] = source.ctrl[[1, 3]] = [.25, -.125]
        mujoco.mj_fwdPosition(mjm, source)
        sources.append(source)
    return mjm, model, sources, loader.put_data(mjm, sources, model, np.float32)


def _reference(mjm, sources):
    initial = np.stack([source.act for source in sources])
    ctrl = np.stack([source.ctrl for source in sources])
    step = mjm.opt.timestep
    stages = []
    activation = initial
    for fraction in (.5, .5, 1, 0):
        derivative = (ctrl[:, [1, 3]] - activation) / [.0625, .125]
        force = ctrl.copy()
        force[:, 1] = 2 * np.clip(activation[:, 0] + step * derivative[:, 0], -.5, .5)
        force[:, 3] = activation[:, 1]
        stages.append(dict(act=activation, act_dot=derivative, actuator_force=force,
                           qfrc_actuator=force @ mjm.actuator_gear[:, :1]))
        activation = initial + fraction * step * derivative
    weighted = np.average([stage['act_dot'] for stage in stages], axis=0, weights=[1, 2, 2, 1])
    final = np.clip(initial + step * weighted, [-.5, -.75], [.5, .75])
    ends = [copy(source) for source in sources]
    for end in ends:
        mujoco.mj_step(mjm, end)
    return stages, final, {name: np.stack([getattr(end, name) for end in ends]) for name in STATE}


def _check(segment, actual, expected, fields):
    from tests.support import kernel_contract_checks as _testing

    _testing.assert_kernel_fields(segment, '*', actual, {name: expected[name].astype(np.float32) for name in fields})


def _execute(leaf, args, directory):
    if directory is None:
        return leaf.simulate_batch(*args)
    directory.mkdir()
    result, _, _ = compile_program(leaf, args, directory)
    return result


def _run(model, initial, directory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan, rk4_smooth_stage as _rk4_smooth_stage
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.core.actuation import kernel as actuation

    start, controls = initial.act.copy(), initial.ctrl.copy()
    half, full = (_rk4_smooth_stage._state_kernel(model, 1, model.opt.timestep * fraction) for fraction in (.5, 1))
    drive = actuation.build(model)
    scalar, projection = advance_tables(model)
    assert projection is None
    finish = _rk4_plan._finish(scalar, 1)
    launches = []
    tail = {}
    batches = (initial.nenv + 127) // 128

    def launch(leaf, *args):
        assert leaf.sbuf_peak <= _conv.CAPACITY
        launches.append(leaf.segment)
        inputs = dict(zip(_rk4_plan._inputs(leaf), args, strict=True))
        saved = {name: inputs[name].copy() for name in ('act', 'ctrl') if name in inputs}
        first = ((len(launches) - 1) % batches) * 128
        rows = slice(first, first + 128)
        valid = len(start[rows])
        activation = current.act if leaf is drive else start
        np.testing.assert_array_equal(inputs['act'].reshape(128, 2)[:valid], activation[rows])
        if leaf is drive:
            np.testing.assert_array_equal(inputs['ctrl'].reshape(128, 4)[:valid], controls[rows])
        else:
            previous = inputs['previous_act_dot'].reshape(128, -1, 2)[:valid]
            expected = stages if leaf is finish else stages[-1:]
            np.testing.assert_array_equal(previous, np.stack([point['act_dot'][rows] for point in expected], axis=1))
        if first == 128 and (leaf is finish or (leaf is drive and len(stages) == 2)):
            tail[leaf.segment] = leaf, tuple(arg.copy() for arg in args)
        folder = directory / f'{len(launches)}-{leaf.segment}' if directory else None
        result = _execute(leaf, args, folder)
        for name, value in saved.items():
            np.testing.assert_array_equal(inputs[name], value)
        return result

    current = initial
    history = []
    stages = []
    with _testing.simulator_only() if directory is None else nullcontext():
        for state in (None, half, half, full):
            if state is not None:
                rates = dict(zip(_rk4_plan.RATES, history[-1], strict=True))
                current = initial.replace(**_rk4_plan._bind(state, initial, launch, **rates))
            values = _rk4_plan._bind(drive, current, launch)
            stages.append(dict(act=current.act.copy(), ctrl=current.ctrl.copy(), **values))
            history.append((current.qvel, values['qfrc_actuator'], values['act_dot']))
        rates = {name: np.stack(rows, axis=1)
                 for name, rows in zip(_rk4_plan.RATES, zip(*history, strict=True), strict=True)}
        final = _rk4_plan._bind(finish, initial, launch, **rates)
    assert launches == (['actuation'] * batches + (['rk4_stage_state'] * batches + ['actuation'] * batches) * 3
                        + ['rk4_finish'] * batches)
    np.testing.assert_array_equal(initial.ctrl, controls)
    np.testing.assert_array_equal(initial.act, start)
    for stage in stages:
        np.testing.assert_array_equal(stage['ctrl'], controls)
    return stages, final, tail


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def backend(request):
    return request.param


@pytest.fixture(scope='module')
def chain(backend, tmp_path_factory):
    @cache
    def run(count):
        mjm, model, sources, initial = _case(count)
        expected = _reference(mjm, sources)
        directory = tmp_path_factory.mktemp('chain') if backend == 'trn2' else None
        return _run(model, initial, directory), expected

    return run


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('stage', range(4))
def test_stage(chain, count, stage):
    (actual, _, _), (reference, _, _) = chain(count)
    _check('integrate_rk4', actual[stage], reference[stage], ('act',))
    _check('actuation', actual[stage], reference[stage], FORCES)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_commit(chain, count):
    (_, actual, _), (_, weighted, end) = chain(count)
    _check('integrate_rk4', actual, {'act': weighted}, ('act',))
    _check('integrate_rk4', actual, end, STATE)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['frozen', 'neighbor', 'premature'])
def test_reject_tail_fault(chain, backend, tmp_path, fault):
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan
    from tests.support import kernel_contract_checks as _testing

    (stages, final, tail), (reference, weighted, _) = chain(129)
    commit = fault == 'premature'
    leaf, ports = tail['rk4_finish' if commit else 'actuation']
    args = [port.copy() for port in ports]
    activation = args[_rk4_plan._inputs(leaf).index('act')].reshape(128, 2)
    if commit:
        activation[0] = stages[-1]['act'][-1]
    elif fault == 'frozen':
        activation[0] = stages[0]['act'][-1]
    else:
        activation[0, 0] = activation[0, 1]
    with _testing.simulator_only() if backend == 'nki' else nullcontext():
        result = _execute(leaf, args, tmp_path / fault if backend == 'trn2' else None)
    outputs = dict(zip(_rk4_plan._outputs(leaf), result, strict=True))
    segment = 'integrate_rk4' if commit else 'actuation'
    expected = {'act': weighted} if commit else reference[2]
    for name in ('act',) if commit else FORCES:
        good = (final if commit else stages[2])[name][-1:]
        want = {name: expected[name][-1:]}
        _check(segment, {name: good}, want, (name,))
        with pytest.raises(AssertionError, match=f'^{name}:'):
            _check(segment, {name: outputs[name].reshape(128, -1)[:1]}, want, (name,))
