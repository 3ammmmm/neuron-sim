# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_forward.c (MuJoCo 4.1.0).
"""Preflight only. C stages adapted from MuJoCo 4.1.0 engine_forward.c, mj_RungeKutta."""

from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.rigid.integrators.integrate_rk4 import reference as integrate_rk4
from neuron_sim.types import Binding
from tests.rigid.integrators import test_rk4_final_state_behaviour
from tests.rigid.integrators import test_rk4_contact_stage_handoffs as stages
from tests.rigid.integrators import test_rk4_mixed_stage_batch_isolation as mixed
from tests.constraint.core.test_efc_jac import compile_program

XML = stages.XML.replace('<freejoint/>', '<freejoint name="ball"/>').replace('</mujoco>', '''
  <actuator><general joint="ball" gear="0 0 1 0 0 0" dyntype="filter" dynprm=".0625"/></actuator></mujoco>''')
STATE = ('qpos', 'qvel', 'act', 'time')
END = (*STATE, 'qacc_warmstart')
DRIVES = ((.25, .75), (.5, .75), (.25, -.25))
PATHS = ((.265, -1.), (.2578125, -1.), (.2666015625, -1.), (.5, 0.))
SEED = 75092


def _kernel(model, group):
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_finish_state as _rk4_finish_state, rk4_stage_calls as _rk4_stage_calls, rk4_stage_sphere_rows as _rk4_stage_sphere_rows, rk4_warmstart_commit
    from neuron_sim.rigid.integrators.rk4_stage_time import kernel as _rk4_stage_time
    from neuron_sim.actuation.core.actuation import kernel as actuation
    from neuron_sim.solver.cg import cg_iteration
    from neuron_sim.rigid.integrators import rk4_stage_contact_accel as contact

    cx = _conv.Context(group)
    ports = {key: cx.temp(1, width) for key, width in zip((*STATE, 'ctrl'), (model.nq, model.nv, 1, 1, 1), strict=True)}
    dynamics = contact.dynamics(cx, model)
    cx.fields['qfrc_actuator'] = dynamics.pop('qfrc_actuator')
    ports.update(dynamics)
    cx.fields.update(ports)
    values = []
    constants, bounds = contact.parameters(cx, model, values)
    moment = cx.temp(1, model.nv)
    values.append((moment.slot, np.broadcast_to(model.actuator_gear, cx.shapes[moment.slot]).copy()))
    cx.fields.update(actuator_moment=moment, actuator_force=cx.temp(1, 1),
                     actuator_length=cx.binary('fill', ports['act'], 0.))
    rows = make_constraint_layout(model).nefc_max
    sizes = dict(qpos=(1, model.nq), qvel=(1, model.nv), act=(1, 1), time=(1, 1), ctrl=(1, 1),
                 actuator_force=(1, 1), qfrc_actuator=(model.nv, 1), ncon=(1, 1), contact_dist=(1, 1),
                 contact_pos=(1, 3), contact_frame=(1, 9), efc_active=(rows, 1), efc_J=(rows, model.nv),
                 efc_pos=(rows, 1), efc_margin=(rows, 1), qacc_smooth=(model.nv, 1), committed=(1, 1),
                 qfrc_constraint=(model.nv, 1), efc_force=(rows, 1))
    bits = ('ncon', 'efc_active', 'committed')
    trace = {key: cx.temp(4 * size, width, nl.int32 if key in bits else nl.float32)
             for key, (size, width) in sizes.items()}
    stage = 0

    def record(key, tile):
        size = sizes[key][0]
        cx.issue('copy', trace[key].rows(stage * size, size), tile)

    emit_rows, emit_cg = _rk4_stage_sphere_rows.emit, cg_iteration.emit

    def observe_rows(context, model, candidate, friction):
        for key, tile in zip(('ncon', 'contact_dist', 'contact_pos', 'contact_frame'), candidate[2:], strict=True):
            record(key, tile)
        return emit_rows(context, model, candidate, friction)

    def observe_cg(context, model, fields, *, mode):
        for key in ('efc_active', 'efc_J', 'efc_pos', 'efc_margin', 'qacc_smooth'):
            record(key, fields[key])
        result = emit_cg(context, model, fields, mode=mode)
        for key in ('committed', 'qfrc_constraint', 'efc_force'):
            record(key, result[key])
        return result

    def derivative(context, position, velocity, activation, clock, rate, acc, act_dot):
        nonlocal stage
        context.fields.update(qpos=position, qvel=velocity, act=activation, time=clock, act_dot=act_dot,
                              actuator_velocity=velocity.cols(2))
        for key in (*STATE, 'ctrl'):
            record(key, context.fields[key])
        actuation.emit(context, model)
        for key in ('actuator_force', 'qfrc_actuator'):
            record(key, context.fields[key])
        active, jacobian, result = contact.emit(context, model, constants, bounds)
        acceleration = contact._reshape(context, result, 1, model.nv)
        context.issue('copy', rate, velocity)
        context.issue('copy', acc, acceleration)
        for tile in (active, jacobian, result, acceleration):
            context.release(tile)
        stage += 1

    with patch.object(_rk4_stage_sphere_rows, 'emit', observe_rows), patch.object(cg_iteration, 'emit', observe_cg):
        rates = _rk4_stage_calls.emit(cx, model, *(ports[key] for key in STATE), derivative)
    assert stage == 4
    trace.update(zip(('position_rate', 'qacc', 'act_dot'), rates, strict=True))
    state = _rk4_finish_state.emit(cx, model, ports['qpos'], ports['qvel'], ports['act'], *rates)
    clock = _rk4_stage_time.emit(cx, ports['time'], model.opt.timestep, 3)
    warm = rk4_warmstart_commit.emit(cx, model, rates[1])
    trace.update(('end_' + key, tile) for key, tile in zip(END, (*state, clock, warm), strict=True))
    binding = Binding('contact_activation_preflight', tuple(ports), tuple(trace))
    return contact.wrap(cx, binding, ports, values, tuple(tile.slot for tile in trace.values()))


def _launch(backend, model, initial, directory):
    from neuron_sim.runtime import conv as _conv
    from tests.support.mujoco_reference import kernel_compare

    count = initial.nenv
    kernel = _kernel(model, (count + 127) // 128)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    args, = kernel.batches(stages._inputs(model, initial))
    if backend == 'nki':
        with kernel_compare.SimWatch(str(Path(__file__).resolve().parents[3])) as watch:
            outputs = kernel.simulate_batch(*args)
        for result in watch.verdict():
            assert result.ok, result.line()
        assert watch.sim_calls == 1
        (_, captured, _), = watch.kernels
    else:
        outputs, _, _ = compile_program(kernel, args, directory)
    for key in (*STATE, 'ctrl'):
        index = kernel.reads.index(key)
        packed = captured[index] if backend == 'nki' else np.load(directory / 'sg00' / f'arg{index}.npy')
        actual = packed.reshape(128 * kernel.G, -1)[:count]
        np.testing.assert_array_equal(actual, getattr(initial, key).reshape(count, -1))
    trace, final = {}, {}
    for key, output in zip(kernel.writes, outputs, strict=True):
        data = output.reshape(128 * kernel.G, -1)[:count]
        if key.startswith('end_'):
            final[key[4:]] = data.reshape(getattr(initial, key[4:]).shape)
        else:
            trace[key] = data.reshape(count, 4, -1)
    for key in ('ncon', 'time', 'committed'):
        trace[key] = trace[key].squeeze(-1)
    trace['efc_J'] = trace['efc_J'].reshape(count, 4, -1, model.nv)
    trace['contact_pos'] = trace['contact_pos'][:, :, None, :]
    trace['contact_frame'] = trace['contact_frame'].reshape(count, 4, 1, 3, 3)
    stages._check_links(trace, model.opt.timestep)
    return [stages._frame(model, trace, index) for index in range(4)], final


def _c_stages(mjm, source, dtype):
    previous = source
    for fraction in (0., .5, .5, 1.):
        current = mujoco.MjData(mjm)
        step = fraction * mjm.opt.timestep
        current.qpos[:] = source.qpos
        mujoco.mj_integratePos(mjm, current.qpos, previous.qvel, step)
        current.qpos[:] = current.qpos.astype(dtype)
        current.qvel[:] = (source.qvel + step * previous.qacc).astype(dtype)
        current.act[:] = (source.act + step * previous.act_dot).astype(dtype)
        current.ctrl[:] = source.ctrl
        current.time = dtype(source.time + step)
        mujoco.mj_forward(mjm, current)
        yield current
        previous = current


def _stack(states, *keys):
    return {key: np.stack([getattr(state, key) for state in states]) for key in keys}


def _numpy_ref(model, initial):
    frames = []

    def forward(dynamics, state):
        result = test_rk4_final_state_behaviour._forward(dynamics, state)
        frames.append(loader.get_data(dynamics, result))
        return result

    final = integrate_rk4.run(model, forward(model, initial), forward=forward)
    return frames, vars(final)


def _check_drive(frame, states):
    testing.assert_fields(frame, _stack(states, 'act_dot', 'actuator_force', 'qfrc_actuator'),
                          'actuation', dtype=frame['act'].dtype)


def _check_frame(mjm, frame, tolerances):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    dtype = frame['act'].dtype
    level = dtype.name
    states, contacts, replay = [], [], []
    for lane in range(len(frame['act'])):
        state = mujoco.MjData(mjm)
        for key in ('qpos', 'qvel', 'act', 'ctrl'):
            getattr(state, key)[:] = frame[key][lane]
        state.time = frame['time'][lane]
        mujoco.mj_fwdPosition(mjm, state)
        mujoco.mj_fwdVelocity(mjm, state)
        mujoco.mj_fwdActuation(mjm, state)
        mujoco.mj_fwdAcceleration(mjm, state)
        states.append(state)
        contacts.append(mjref.contacts(mjm, state))
        if dtype == np.float32:
            replay.append(metrics.replay32_source(mjm, state.geom_xpos, state.geom_xmat, contacts[-1]))
    _check_drive(frame, states)
    matched = metrics.match_contacts(mjm, contacts, frame, 'contact_assemble', tolerances, level, dtype,
                                     replay=replay or None)
    for result in matched.results:
        assert result.ok, result.line()
    checks = metrics.match_rows(mjm, [mjref.efc(mjm, state) for state in states], contacts, frame, matched,
                                'constraint_assemble', tolerances, level, dtype, fields=('J', 'pos', 'margin'))
    for result in checks:
        assert result.ok, result.line()
    testing.assert_fields(frame, _stack(states, 'qacc_smooth'), 'acceleration', dtype=dtype)
    for lane, state in enumerate(states):
        if dtype == np.float32:
            mjref.round_data_f32(state)
        active = frame['efc_active'][lane].astype(bool)
        results = metrics.check_solve(mjm, state, stages.SOLVE, tolerances, level, qacc=frame['qacc'][lane],
                                      qfrc_constraint=frame['qfrc_constraint'][lane],
                                      efc_force=frame['efc_force'][lane, active])
        for result in results:
            assert result.ok, f'lane {lane}: {result.line()}'


def _verify(mjm, initial, frames, final, reference, expected, tolerances):
    from tests.support.mujoco_reference import metrics

    dtype = frames[0]['act'].dtype
    for index, (frame, states) in enumerate(zip(frames, reference, strict=True)):
        testing.assert_fields(frame, _stack(states, *STATE), 'integrate_rk4', dtype=dtype)
        np.testing.assert_array_equal(frame['ctrl'], initial.ctrl)
        np.testing.assert_array_equal(frame['ncon'], [state.ncon for state in states])
        if index:
            step = mjm.opt.timestep * (.5 if index < 3 else 1.)
            act = initial.act + step * frames[index - 1]['act_dot']
            testing.assert_fields(frame, {'act': act}, 'integrate_rk4', dtype=dtype)
            assert np.all(frame['act_dot'] != frames[0]['act_dot'])
        _check_frame(mjm, frame, tolerances)
    keys = (*STATE, 'ctrl', 'act_dot', 'actuator_force', 'qfrc_actuator', 'qacc', 'ncon', 'qfrc_constraint')
    trace = {key: np.stack([frame[key] for frame in frames], axis=1) for key in keys}
    mixed._check_isolation(trace, mjm.opt.timestep)
    mixed._check_reduction(trace, final, mjm.opt.timestep)
    mean = np.average(trace['act_dot'], axis=1, weights=(1, 2, 2, 1))
    testing.assert_fields(final, {'act': initial.act + mjm.opt.timestep * mean}, 'integrate_rk4', dtype=dtype)
    mixed._check_end(final, expected)
    for key in STATE:
        floor, tol = tolerances.lookup('step', key, dtype.name, 1)
        result = metrics.check_array(key, final[key], expected[key], floor, tol, dtype)
        assert result.ok, result.line()
    return trace


@pytest.fixture(scope='module', params=['float64', pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def runs(request, tmp_path_factory):
    with pytest.MonkeyPatch.context():
        from tests.support.mujoco_reference import metrics
        from tests.support.mujoco_reference import mjref
        from tests.support.mujoco_reference import segments

        backend = request.param
        dtype = np.float64 if backend == 'float64' else np.float32
        cg = segments.get('solve_cg')
        mjm = mjref.with_options(mujoco.MjModel.from_xml_string(XML), {**cg.opt, **cg.variants['validation']})
        if dtype == np.float32:
            mjm = mjref.round_model_f32(mjm)
        model = loader.put_model(mjm).cast(dtype)
        tolerances = metrics.Tolerances.load()
        results = {}
        for count in (1, 7, 129):
            sources = []
            rng = np.random.default_rng(SEED)
            for lane in range(count):
                source = mujoco.MjData(mjm)
                path = (0, 0, 0, 1, 2, 3)[lane % 6]
                height, speed = PATHS[path]
                source.qpos[2], source.qvel[2] = dtype(height), dtype(speed)
                source.act[0], source.ctrl[0] = DRIVES[lane if lane < 3 else rng.integers(len(DRIVES))]
                source.time = (lane + 1) / 8
                sources.append(source)
            initial = loader.put_data(mjm, sources, model, dtype)
            reference = list(zip(*(_c_stages(mjm, source, dtype) for source in sources), strict=True))
            for source in sources:
                mujoco.mj_step(mjm, source)
            expected = _stack(sources, *END)
            numpy_refs, reference_end = _numpy_ref(model, initial)
            trace = _verify(mjm, initial, numpy_refs, reference_end, reference, expected, tolerances)
            if backend != 'float64':
                frames, final = _launch(backend, model, initial, tmp_path_factory.mktemp(backend))
                trace = _verify(mjm, initial, frames, final, reference, expected, tolerances)
                for frame, numpy_ref in zip(frames, numpy_refs, strict=True):
                    stages._check_source(frame)
                    for segment, keys in (('integrate_rk4', STATE), ('actuation', ('act_dot', 'qfrc_actuator')),
                                          (stages.SOLVE, ('qacc', 'qfrc_constraint'))):
                        testing.assert_fields(frame, {key: numpy_ref[key] for key in keys}, segment, dtype=dtype)
                mixed._check_end(final, reference_end)
                testing.assert_fields(final, {'act': reference_end['act']}, 'integrate_rk4', dtype=dtype)
            results[count] = trace
            if count == 7:
                results['third'] = reference[2]
        yield model.opt.timestep, results


@pytest.mark.parametrize('count', [1, 7, 129])
def test_contact_and_activation(runs, count):
    _, results = runs
    trace = results[count]
    np.testing.assert_array_equal(trace['ncon'][0], [0, 1, 1, 0])
    assert np.all(trace['act'][:, 0] != 0)
    if count > 1:
        np.testing.assert_array_equal(trace['ncon'][3:6], [[0, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 0]])
        assert trace['ctrl'][0, 0] == trace['ctrl'][1, 0]
        assert trace['act'][0, 0] != trace['act'][1, 0]
        assert trace['qacc'][0, 0, 2] != trace['qacc'][1, 0, 2]
        assert trace['act'][0, 0] == trace['act'][2, 0]
        assert trace['ctrl'][0, 0] != trace['ctrl'][2, 0]
        assert trace['qacc'][0, 1, 2] != trace['qacc'][2, 1, 2]


def test_reject_first_act_dot(runs):
    _, results = runs
    trace = results[7]
    frame = {key: value[:, 2].copy() for key, value in trace.items()}
    _check_drive(frame, results['third'])
    frame['act_dot'][0] = trace['act_dot'][0, 0]
    with pytest.raises(AssertionError, match='act_dot:'):
        _check_drive(frame, results['third'])


def test_reject_stale_contact_force(runs):
    timestep, results = runs
    trace = results[7]
    wrong = trace['qfrc_constraint'].copy()
    wrong[0, 3] = wrong[0, 2]
    with pytest.raises(AssertionError, match='stale constraint force'):
        mixed._check_isolation(dict(trace, qfrc_constraint=wrong), timestep)
