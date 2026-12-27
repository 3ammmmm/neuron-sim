"""Observe the four resident derivative calls, not a complete RK4 kernel."""

from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.rigid.integrators.integrate_rk4 import reference as integrate_rk4
from neuron_sim.types import Binding
from tests.rigid.integrators.test_rk4_contact_acceleration import _assembled
from tests.rigid.integrators.test_rk4_final_state_behaviour import CASES
from tests.constraint.core.test_efc_jac import compile_program
from tests.rigid.integrators.test_rk4_transient_contact import _c_stages

STATE = ('qpos', 'qvel', 'time')
SOLVE = 'solve_cg@validation'
XML = '''<mujoco><option timestep=".03125" gravity="0 0 -8" integrator="RK4" cone="pyramidal" ls_iterations="2">
  <flag warmstart="disable"/></option><worldbody><geom type="plane" size="1 1 .1"/>
  <body><freejoint/><geom size=".25" mass="1"/></body></worldbody></mujoco>'''


def _scene(dtype, count, start=0):
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference import segments

    solver = segments.get('solve_cg')
    mjm = mjref.with_options(mujoco.MjModel.from_xml_string(XML), {**solver.opt, **solver.variants['validation']})
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    sources = [mujoco.MjData(mjm) for _ in range(count)]
    for index, source in enumerate(sources):
        height, speed, _ = CASES[(start + index) % len(CASES)]
        source.qpos[2], source.qvel[2], source.time = dtype(height), dtype(speed), (index + 1) / 8
    return mjm, model, sources, loader.put_data(mjm, sources, model, dtype)


def _kernel(model, group):
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_stage_calls as _rk4_stage_calls, rk4_stage_sphere_rows as _rk4_stage_sphere_rows
    from neuron_sim.solver.cg import cg_iteration
    from neuron_sim.rigid.integrators import rk4_stage_contact_accel as contact

    context = _conv.Context(group)
    ports = {key: context.temp(1, size) for key, size in zip(STATE, (model.nq, model.nv, 1), strict=True)}
    ports.update(contact.dynamics(context, model))
    context.fields.update(ports)
    values = []
    constants, bounds = contact.parameters(context, model, values)
    rows = make_constraint_layout(model).nefc_max
    shapes = dict(qpos=(1, model.nq), qvel=(1, model.nv), time=(1, 1), ncon=(1, 1), contact_dist=(1, 1),
                  contact_pos=(1, 3), contact_frame=(1, 9), efc_active=(rows, 1), efc_J=(rows, model.nv),
                  efc_pos=(rows, 1), efc_margin=(rows, 1), qacc_smooth=(model.nv, 1), committed=(1, 1),
                  qfrc_constraint=(model.nv, 1), efc_force=(rows, 1))
    bits = ('ncon', 'efc_active', 'committed')
    trace = {key: context.temp(4 * size, width, nl.int32 if key in bits else nl.float32)
             for key, (size, width) in shapes.items()}
    stage = 0

    def record(key, tile):
        size = shapes[key][0]
        context.issue('copy', trace[key].rows(stage * size, size), tile)

    emit_rows, emit_cg = _rk4_stage_sphere_rows.emit, cg_iteration.emit

    def observe_rows(cx, model, candidate, friction):
        for key, tile in zip(('ncon', 'contact_dist', 'contact_pos', 'contact_frame'), candidate[2:], strict=True):
            record(key, tile)
        return emit_rows(cx, model, candidate, friction)

    def observe_cg(cx, model, fields, *, mode):
        for key in ('efc_active', 'efc_J', 'efc_pos', 'efc_margin', 'qacc_smooth'):
            record(key, fields[key])
        result = emit_cg(cx, model, fields, mode=mode)
        for key in ('committed', 'qfrc_constraint', 'efc_force'):
            record(key, result[key])
        return result

    def derivative(cx, position, velocity, activation, clock, rate, acc, act_dot):
        nonlocal stage
        for key, tile in zip(STATE, (position, velocity, clock), strict=True):
            record(key, tile)
        cx.fields.update(qpos=position, qvel=velocity)
        active, jacobian, result = contact.emit(cx, model, constants, bounds)
        acceleration = contact._reshape(cx, result, 1, model.nv)
        cx.issue('copy', rate, velocity)
        cx.issue('copy', acc, acceleration)
        for tile in (active, jacobian, result, acceleration):
            cx.release(tile)
        stage += 1

    with patch.object(_rk4_stage_sphere_rows, 'emit', observe_rows), patch.object(cg_iteration, 'emit', observe_cg):
        trace['position_rate'], trace['qacc'], _ = _rk4_stage_calls.emit(
            context, model, ports['qpos'], ports['qvel'], context.temp(1, 0), ports['time'], derivative)
    assert stage == 4
    binding = Binding('stage_handoffs', tuple(ports), tuple(trace))
    return contact.wrap(context, binding, ports, values, tuple(tile.slot for tile in trace.values()))


def _inputs(model, initial):
    """Translation-invariant free-sphere inertia, no rotation, damping or external wrench."""
    mass = model.body_mass[1]
    diagonal = np.concatenate((np.full(3, mass, np.float32), model.body_inertia[1]))
    bias = np.zeros_like(initial.qvel)
    bias[:, :3] = -mass * model.opt.gravity
    basis = np.roll(np.eye(model.nv, dtype=np.float32), 3, axis=1)
    return initial.replace(M=np.broadcast_to(diagonal, initial.M.shape),
                           qLD=np.broadcast_to(diagonal, initial.qLD.shape),
                           qLDiagInv=np.broadcast_to(1 / diagonal, initial.qLDiagInv.shape), qfrc_bias=bias,
                           cdof=np.broadcast_to(basis, initial.cdof.shape))


def _run(backend, model, initial, directory):
    from tests.support.mujoco_reference import kernel_compare

    kernel = _kernel(model, (initial.nenv + 127) // 128)
    assert kernel.sbuf_peak <= 212984
    args, = kernel.batches(_inputs(model, initial))
    if backend == 'nki':
        with kernel_compare.SimWatch(str(Path(__file__).resolve().parents[3])) as watch:
            outputs = kernel.simulate_batch(*args)
        for result in watch.verdict():
            assert result.ok, result.line()
    else:
        outputs, _, _ = compile_program(kernel, args, directory)
    return _trace(model, kernel, outputs, initial)


def _trace(model, kernel, outputs, initial):
    trace = {key: array.reshape(128 * kernel.G, 4, -1)[:initial.nenv]
             for key, array in zip(kernel.writes, outputs, strict=True)}
    for key in ('ncon', 'time', 'committed'):
        trace[key] = trace[key].squeeze(-1)
    trace['efc_J'] = trace['efc_J'].reshape(initial.nenv, 4, -1, model.nv)
    trace['contact_pos'] = trace['contact_pos'][:, :, None, :]
    trace['contact_frame'] = trace['contact_frame'].reshape(initial.nenv, 4, 1, 3, 3)
    return trace


def _numpy_ref(model, initial):
    stages = []

    def forward(dynamics, state):
        result = run_segment(dynamics, _assembled(dynamics, state), 'solve_cg', device='reference')
        stages.append(loader.get_data(dynamics, result))
        return result

    final = integrate_rk4.run(model, forward(model, initial), forward=forward)
    assert len(stages) == 4
    return stages, final


def _frame(model, trace, stage):
    frame = {key: value[:, stage] for key, value in trace.items()}
    layout = make_constraint_layout(model)
    pair = make_contact_layout(model).pair_geom
    margin = make_contact_params(model).includemargin
    frame['contact_geom'] = np.where(frame['ncon'][:, None, None] != 0, pair, -1)
    frame['contact_includemargin'] = np.broadcast_to(margin, frame['contact_dist'].shape)
    for key in ('efc_type', 'efc_id'):
        frame[key] = np.broadcast_to(getattr(layout, key), frame['efc_active'].shape)
    return frame


def _check_state(frame, expected):
    testing.assert_fields(frame, {key: expected[key] for key in STATE}, 'integrate_rk4', dtype=frame['qpos'].dtype)


def _check_links(trace, timestep):
    np.testing.assert_array_equal(trace['time'][:, 1], trace['time'][:, 2])
    np.testing.assert_array_equal(trace['position_rate'], trace['qvel'])
    for stage, fraction in enumerate((.5, .5, 1.), 1):
        step = np.float32(fraction * timestep)
        position = trace['qpos'][:, 0].copy()
        position[:, :3] += step * trace['position_rate'][:, stage - 1, :3]
        velocity = trace['qvel'][:, 0] + step * trace['qacc'][:, stage - 1]
        expected = dict(qpos=position, qvel=velocity, time=trace['time'][:, 0] + step)
        _check_state({key: trace[key][:, stage] for key in STATE}, expected)
    assert np.all(trace['qpos'][:, 1, 2] != trace['qpos'][:, 2, 2])


def _check_source(frame):
    active = frame['efc_active'].any(axis=1)
    np.testing.assert_array_equal(frame['committed'], active)
    np.testing.assert_array_equal(frame['qfrc_constraint'][~active], 0, err_msg='stale constraint force')
    np.testing.assert_array_equal(frame['efc_force'][~active], 0)
    np.testing.assert_array_equal(frame['qacc'][~active], frame['qacc_smooth'][~active])
    assert np.all(frame['qfrc_constraint'][active, 2] > 0)
    assert np.all(frame['qacc'][active, 2] != frame['qacc_smooth'][active, 2]), 'missing contact acceleration'


def _check_frame(mjm, frame, level, tolerances):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    dtype = frame['qpos'].dtype
    states, contacts, replay = [], [], []
    for index, position in enumerate(frame['qpos']):
        state = mujoco.MjData(mjm)
        state.qpos[:], state.qvel[:], state.time = position, frame['qvel'][index], frame['time'][index]
        mujoco.mj_fwdPosition(mjm, state)
        mujoco.mj_fwdVelocity(mjm, state)
        mujoco.mj_fwdActuation(mjm, state)
        mujoco.mj_fwdAcceleration(mjm, state)
        states.append(state)
        contacts.append(mjref.contacts(mjm, state))
        if dtype == np.float32:
            replay.append(metrics.replay32_source(mjm, state.geom_xpos, state.geom_xmat, contacts[-1]))
    matched = metrics.match_contacts(mjm, contacts, frame, 'contact_assemble', tolerances, level, dtype,
                                     replay=replay or None)
    for result in matched.results:
        assert result.ok, result.line()
    testing.assert_fields(frame, dict(ncon=np.array([state.ncon for state in states])), 'contact_assemble')
    checks = metrics.match_rows(mjm, [mjref.efc(mjm, state) for state in states], contacts, frame, matched,
                                'constraint_assemble', tolerances, level, dtype, fields=('J', 'pos', 'margin'))
    for result in checks:
        assert result.ok, result.line()
    testing.assert_fields(frame, dict(qacc_smooth=np.stack([state.qacc_smooth for state in states])),
                          'acceleration', dtype=dtype)
    for index, state in enumerate(states):
        if dtype == np.float32:
            mjref.round_data_f32(state)
        active = frame['efc_active'][index].astype(bool)
        results = metrics.check_solve(mjm, state, SOLVE, tolerances, level, qacc=frame['qacc'][index],
                                      qfrc_constraint=frame['qfrc_constraint'][index],
                                      efc_force=frame['efc_force'][index, active])
        for result in results:
            assert result.ok, f'lane {index}: {result.line()}'


@pytest.fixture(scope='module', params=['float64', pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def batch(request, tmp_path_factory):
    from tests.support.mujoco_reference import metrics

    backend = request.param
    dtype = np.float64 if backend == 'float64' else np.float32
    mjm, model, sources, initial = _scene(dtype, 7 if dtype == np.float64 else 129)
    trace = None
    if dtype == np.float32:
        trace = _run(backend, model, initial, tmp_path_factory.mktemp(backend))
        _check_links(trace, mjm.opt.timestep)
    numpy_refs, final = _numpy_ref(model, initial)
    reference = list(zip(*(_c_stages(mjm, source, dtype) for source in sources), strict=True))
    for source in sources:
        mujoco.mj_step(mjm, source)
    expected = {key: np.stack([getattr(source, key) for source in sources]) for key in STATE}
    _check_state(vars(final), expected)
    return mjm, model, trace, numpy_refs, reference, metrics.Tolerances.load()


@pytest.mark.parametrize('path', range(len(CASES)), ids=['enter', 'release', 'separated'])
def test_stage_handoffs(batch, path):
    mjm, model, trace, numpy_refs, reference, tolerances = batch
    lanes = slice(path, None, len(CASES))
    for stage, count in enumerate(CASES[path][2]):
        states = reference[stage][lanes]
        assert all(state.ncon == count for state in states)
        expected = {key: np.stack([getattr(state, key) for state in states]) for key in STATE}
        numpy_ref = {key: value[lanes] for key, value in numpy_refs[stage].items() if isinstance(value, np.ndarray)}
        _check_state(numpy_ref, expected)
        _check_frame(mjm, numpy_ref, numpy_ref['qpos'].dtype.name, tolerances)
        if trace is not None:
            frame = {key: value[lanes] for key, value in _frame(model, trace, stage).items()}
            _check_state(frame, expected)
            _check_state(frame, numpy_ref)
            _check_source(frame)
            _check_frame(mjm, frame, 'kernel', tolerances)
            testing.assert_fields(frame, {key: numpy_ref[key] for key in ('efc_active', 'efc_J')},
                                  'constraint_assemble', dtype=np.float32)
            testing.assert_fields(frame, {key: numpy_ref[key] for key in ('qacc', 'qfrc_constraint')}, SOLVE,
                                  dtype=np.float32)


@pytest.fixture(scope='module')
def release(tmp_path_factory):
    mjm, model, _, initial = _scene(np.float32, 1, start=1)
    trace = _run('nki', model, initial, tmp_path_factory.mktemp('release'))
    np.testing.assert_array_equal(trace['ncon'][0], CASES[1][2])
    _check_links(trace, mjm.opt.timestep)
    for stage in range(4):
        _check_source(_frame(model, trace, stage))
    return model, trace


@pytest.mark.simulator
def test_reject_repeated_midpoint(release):
    model, trace = release
    wrong = trace['qpos'].copy()
    wrong[:, 2] = wrong[:, 1]
    with pytest.raises(AssertionError, match='qpos'):
        _check_links(dict(trace, qpos=wrong), model.opt.timestep)


@pytest.mark.simulator
def test_reject_first_acceleration(release):
    model, trace = release
    wrong = trace['qacc'].copy()
    wrong[:, 2] = wrong[:, 0]
    with pytest.raises(AssertionError, match='missing contact acceleration'):
        _check_source(_frame(model, dict(trace, qacc=wrong), 2))
    with pytest.raises(AssertionError, match='qvel'):
        _check_links(dict(trace, qacc=wrong), model.opt.timestep)


@pytest.mark.simulator
def test_reject_stale_force(release):
    model, trace = release
    released = _frame(model, trace, 3)
    with pytest.raises(AssertionError, match='stale constraint force'):
        _check_source(dict(released, qfrc_constraint=trace['qfrc_constraint'][:, 2]))
