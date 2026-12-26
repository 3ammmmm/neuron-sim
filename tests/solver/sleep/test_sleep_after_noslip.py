"""Replay each physical launch against the same float32 frame.

Same-entry replay plus C contact exits and scalar component clocks.
"""

from copy import copy

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.runtime import loader
from neuron_sim.runtime.flags import bit
from neuron_sim.runtime.layout import field_shapes
from neuron_sim.solver.sleep.sleep_after_noslip.static import BINDING, SOLVE_WRITES
from neuron_sim.solver.sleep.sleep_after_noslip import static as ports
from neuron_sim.rigid.integrators.integrate_euler import reference as integrate_euler
from neuron_sim.solver.noslip.noslip_step import reference as noslip_step
from neuron_sim.solver.sleep.sleep_after_noslip import reference as sleep_after_noslip
from neuron_sim.solver.sleep.sleep_after_noslip import reference as numpy_ref
from neuron_sim.solver.sleep.sleep_step import reference as sleep_step
from neuron_sim.types import make_data_class
from tests.chip.contact.test_broadphase import segment_resources
from tests.solver.sleep.test_sleep_step import _compare
from tests.support import compiled
from tests.support.cases import noslip_step_reference as contact
from tests.solver.noslip.test_noslip_step import _enable
from tests.solver.sleep.test_sleep_step import batch

BAD = 1 << bit('BAD_STATE')
HISTORY = ('xpos', 'xquat', 'qvel', 'qacc_warmstart', 'quiet_time', 'sleeping', 'body_island', 'flags', 'nisland')


def _check_solve(entry, result, expected):
    held = entry.reset | ((expected.flags & BAD) != 0) | ~entry.solve_efc_active.any(axis=1)
    for field in SOLVE_WRITES:
        name = 'solve_' + field
        actual, ref = getattr(result, name), getattr(expected, name)
        if ref.dtype != np.float32:
            equal(actual, ref, strict=True, err_msg=name)
            continue
        equal(actual[held].view(np.uint32), ref[held].view(np.uint32), err_msg=name)
        finite = np.isfinite(ref)
        equal(actual[~finite], ref[~finite], err_msg=name)
        bound = 16 * np.finfo(np.float32).eps * (1 + abs(ref[finite].astype(np.float64)))
        ratio = (abs(actual[finite].astype(np.float64) - ref[finite]) / bound).max(initial=0.)
        assert ratio <= 1, name


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.sleep.sleep_after_noslip import kernel as sleep_after_noslip
    from tests.support import kernel_contract_checks as _testing

    def run(control, entry, previous=None):
        kernel = sleep_after_noslip.build(control)
        assert sleep_after_noslip.BINDING is BINDING
        assert (kernel.reads, kernel.writes) == (BINDING.reads, BINDING.writes)
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        expected = numpy_ref.run(control, entry)
        batches = []
        for index, args in enumerate(kernel.batches(entry)):
            if previous is not None:
                args = tuple(previous[index][name] if name in HISTORY else value
                             for name, value in zip(kernel.input_names, args, strict=True))
            if request.param == 'nki':
                with _testing.simulator_only():
                    outputs = kernel.simulate_batch(*args)
            else:
                folder = tmp_path_factory.mktemp('joint')
                compile_trn2 = compiled.namespace()['compile_trn2']
                with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                    neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
                stats = segment_resources(folder)
                assert neff and stats['neff_bytes'] > 0
                assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
                assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
                assert stats['instructions']['DMA'] <= kernel.instructions['DMA']
            batch = dict(zip(kernel.output_names, outputs, strict=True))
            for name, output in batch.items():
                dtype = getattr(entry, name).dtype
                assert output.dtype == (np.float32 if dtype == np.float32 else np.int32)
                if dtype == np.bool_:
                    assert np.isin(output, (0, 1)).all(), name
            batches.append(batch)
        values = {}
        for name in kernel.output_names:
            template = getattr(entry, name)
            raw = np.concatenate([batch[name] for batch in batches])[:entry.nenv]
            values[name] = raw.reshape(template.shape).astype(template.dtype)
        result = entry.replace(**values)
        _compare(result, expected)
        _check_solve(entry, result, expected)
        return result, batches

    return run


@pytest.mark.parametrize(('count', 'speed', 'rounds', 'airborne'), [
    (1, 0., 1, False), (4, .14, 1, False), (128, -.14, 1, False), (4, .32, 1, False),
    (4, 7 / 48 - 1 / 8192, 1, False), (4, 7 / 48 + 1 / 8192, 1, False),
    (4, .14, 0, False), (4, .14, 1, True),
])
def test_threshold(execute, count, speed, rounds, airborne):
    model, control, state = _scene(np.float32, count, rounds)
    state.qvel[:, 0, 0] = speed
    state.quiet_time[:] = (np.arange(count) % 4)[:, None] * control.dt
    entry, solved, reference = _solve(model, control, state, airborne)
    result, _ = execute(control, entry)
    moving = np.linalg.norm(reference, axis=1) > control.linear_threshold
    elapsed = np.minimum(state.quiet_time + control.dt, control.sleep_duration)
    elapsed[moving, :2] = 0
    equal(result.quiet_time, elapsed)
    equal(result.sleeping, elapsed == control.sleep_duration)
    equal(result.wake, False)
    if abs(speed) == .14 and rounds and not airborne:
        before = integrate_euler.run(control.solve, solved).qvel
        assert (np.linalg.norm(before, axis=1) > control.linear_threshold).all()
        assert not moving.any() and result.sleeping[-1, 0]
        assert (result.solve_efc_force[:, 1:] != solved.efc_force[:, 1:]).any()


def test_angular_mapping(execute):
    model, control, state = _scene(np.float32, 4)
    state.qvel[:, 0, 0] = .14
    entry, _, _ = _solve(model, control, state)
    entry.mapped[:, 3] = True
    entry.body_jacobian[:, 3, 5, 0] = [2, -2, 3, -3]
    result, _ = execute(control, entry)
    equal(result.quiet_time[:2], control.dt)
    equal(result.quiet_time[2:, 2:4], 0)
    equal(result.wake, False)


def test_tail_isolation(execute):
    model, control, state = _scene(np.float32, 129)
    state.qvel[:, 0, 0] = .14
    state.valid[:, 2] = True
    state.wake_request[[0, 127], 3] = True
    state.xfrc_applied[128, 4, 0] = .25
    result, _ = execute(control, _solve(model, control, state)[0])
    equal(result.wake[[0, 127], :4], True)
    equal(result.wake[1:127], False)
    equal(result.wake[128], [False, False, False, False, True])
    equal(result.qvel[128, 4, 0], .25 * control.dt)
    equal(result.xfrc_applied, 0)
    equal(result.wake_request, False)


def test_rollback(execute):
    model, control, state = _scene(np.float32, 4)
    state.qvel[:, 0, 0] = .14
    state.reset[0] = True
    state.flags[1] = BAD
    state.quiet_time[2, 3] = -1
    state.wake_request[:, 1] = True
    state.fixed[3, 0] = True
    entry, _, _ = _solve(model, control, state)
    result, _ = execute(control, entry)
    equal(result.flags, [0, BAD, BAD, 0])
    equal(result.qvel[:, 0], entry.qvel[:, 0])
    equal(result.wake_request[:, 1], [False, True, True, False])
    equal(result.solve_solver_niter[:3], entry.solve_solver_niter[:3])
    equal(result.solve_solver_niter[3], entry.solve_solver_niter[3] + 1)


def test_support(execute):
    model, control, state = _scene(np.float32, 4)
    state.sleeping[:, :2] = True
    state.quiet_time[:, :2] = control.sleep_duration
    state.enabled[2] = True
    state.attachments[2, 0] = (0, 1)
    state.support_xpos[2, 0, 1, 0] = .125
    result, _ = execute(control, _solve(model, control, state)[0])
    equal(result.first_awake[2], [True, True, False, False, False])
    equal(result.wake[[0, 1, 3]], False)
    equal(result.qvel[2, 0], 0)


def test_kernel_history(execute):
    model, control, state = _scene(np.float32, 4)
    state.quiet_time[:] = 3 * control.dt
    state.qvel[:, 0, 0] = .14
    previous = None
    for step in range(5):
        state.valid[:, 2] = step in (1, 3)
        if step == 1:
            state.xfrc_applied[0, 1, 0] = .25
        if step == 2:
            state.wake_request[1, 3] = True
        if step == 3:
            state.reset[2] = True
        entry, _, _ = _solve(model, control, state)
        state, previous = execute(control, entry, previous)
        equal(state.nisland, 2 if step in (1, 3) else 3)
        equal(state.reset, False)
        equal(state.wake_request, False)
        equal(state.xfrc_applied, 0)
        if step == 0:
            equal(state.sleeping, True)
        elif step == 1:
            equal(state.first_awake[0], [True, True, True, True, False])
            equal(state.qvel[0, 1, 0], .25 * control.dt)
        elif step == 2:
            equal(state.wake[1], [False, False, True, True, False])
            equal(state.quiet_time[0, :4], control.dt)
        elif step == 3:
            equal(state.first_awake[1], [True, True, False, False, False])
            equal(state.quiet_time[2], 0)
            equal(state.qacc_warmstart[2], 0)
        else:
            equal(state.quiet_time[2], control.dt)
            equal(state.sleeping[3], True)


Frame = make_data_class(spec.name for spec in ports.FIELDS)


def _scene(dtype, count, iterations=1):
    control, state = batch(dtype, count, nbody=5, nedge=3, nattachment=1)
    control.linear_threshold = 1 / 16
    control.angular_threshold = 1 / 8
    control.sleep_duration = 7 / 16
    state.edges[:] = [(0, 1), (2, 3), (1, 2)]
    state.valid[:, :2] = True
    state.inv_mass.fill(1)
    model, _ = contact._scene('rest', dtype)
    model.opt.timestep = control.dt
    model.opt.gravity[2] = -.875
    model.geom_solref[:, 0] = .5
    model.geom_solimp[:, :2] = .875
    model.geom_friction[:, 0] = 2
    control.solve = _enable(loader.put_model(model).cast(dtype), iterations)
    return model, control, state


def _solve(model, control, state, airborne=False):
    enabled = copy(model)
    enabled.opt.noslip_iterations = control.solve.opt.noslip_iterations
    plain, reference = [], []
    for lane in range(state.nenv):
        source = mujoco.MjData(model)
        source.qvel[:] = state.qvel[lane, 0, :3]
        source.qpos[-1] = -.02734375
        if airborne or state.sleeping[lane, 0]:
            source.qpos[-1] = .25
            source.qfrc_applied[2] = -model.opt.gravity[2]
        target = copy(source)
        mujoco.mj_forward(model, source)
        mujoco.mj_forward(enabled, target)
        mujoco.mj_Euler(enabled, target)
        plain.append(source)
        reference.append(target.qvel.copy())
    solved = loader.put_data(model, plain, control.solve, state.dtype)
    mapped = np.zeros_like(state.sleeping)
    mapped[:, 0] = True
    jacobian = np.zeros((*mapped.shape, 6, 3), state.dtype)
    jacobian[:, 0, :3] = np.eye(3)
    workspace = {'solve_' + name: getattr(solved, name) for name in ports.SOLVE_READS}
    history = {name: getattr(state, name) for name in sleep_step.BINDING.reads + sleep_step.BINDING.writes}
    entry = Frame(state.nenv, state.dtype, **history, **workspace, mapped=mapped, body_jacobian=jacobian)
    return entry, solved, np.array(reference)


def _check(control, entry, solved, reference):
    post = noslip_step.run(control.solve, solved)
    advanced = integrate_euler.run(control.solve, post)
    contact._ratio('Euler velocity', advanced.qvel, reference, entry.dtype)
    velocity = entry.qvel.copy()
    selected = ~entry.reset & ~entry.sleeping[:, 0] & ~entry.fixed[:, 0] & (entry.flags == 0)
    velocity[selected, 0, :3] = advanced.qvel[selected]
    expected = sleep_step.run(control, entry.replace(qvel=velocity))
    snapshot = {name: getattr(entry, name).copy() for name in ports.BINDING.reads}
    result = sleep_after_noslip.run(control, entry)
    for name, original in snapshot.items():
        equal(getattr(entry, name), original, strict=True, err_msg=name)
    for name in sleep_step.BINDING.writes:
        equal(getattr(result, name), getattr(expected, name), strict=True, err_msg=name)
    held = entry.reset | ((expected.flags & (1 << bit('BAD_STATE'))) != 0)
    for name in noslip_step.BINDING.writes:
        want = getattr(post, name).copy()
        want[held] = getattr(solved, name)[held]
        equal(getattr(result, 'solve_' + name), want, strict=True, err_msg=name)
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_binding(dtype):
    model, control, state = _scene(dtype, 4)
    entry, _, _ = _solve(model, control, state)
    assert sleep_after_noslip.BINDING is ports.BINDING
    assert set(ports.BINDING.reads + ports.BINDING.writes) == {spec.name for spec in ports.FIELDS}
    for spec in ports.FIELDS:
        assert getattr(entry, spec.name).shape == (4, *field_shapes(spec, control)[0])
    control.dt *= 2
    with pytest.raises(ValueError, match='timesteps'):
        sleep_after_noslip.run(control, entry)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('speed', 'iterations', 'airborne'), [
    (0., 1, False), (.14, 1, False), (7 / 48 - 1 / 8192, 1, False),
    (7 / 48 + 1 / 8192, 1, False), (-.32, 1, False), (.14, 0, False), (.14, 1, True),
])
def test_crossing(dtype, speed, iterations, airborne):
    model, control, state = _scene(dtype, 4, iterations)
    state.qvel[:, 0, 0] = speed
    state.quiet_time[:] = np.arange(4)[:, None] * control.dt
    entry, solved, reference = _solve(model, control, state, airborne)
    equal(solved.efc_active, not airborne)
    result = _check(control, entry, solved, reference)
    limit = control.linear_threshold
    speeds = np.linalg.norm(reference, axis=1)
    boundary = np.count_nonzero(abs(speeds - limit) <= 16 * np.finfo(dtype).eps * (1 + limit))
    assert boundary == 0
    elapsed = np.minimum(state.quiet_time + control.dt, control.sleep_duration)
    elapsed[speeds > limit, :2] = 0
    equal(result.quiet_time, elapsed, strict=True)
    equal(result.sleeping, elapsed == control.sleep_duration)
    equal(result.active, ~result.sleeping)
    equal(result.wake, False)
    if speed == .14 and iterations and not airborne:
        assert speeds.max() < limit < integrate_euler.run(control.solve, solved).qvel[:, 0].min()
        assert np.any(result.solve_efc_force[:, 1:] != solved.efc_force[:, 1:])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [4, 129])
def test_reference_history(dtype, count):
    model, control, state = _scene(dtype, count)
    state.qvel[:, 0, 0] = np.where(np.arange(count) % 2, -.14, .14)
    timers = np.zeros_like(state.quiet_time)
    selected = np.arange(count) % 3 == 0
    for step in range(10):
        joined = step in (3, 5)
        state.valid[:, 2] = joined
        if step == 4:
            state.xfrc_applied[:, 1, 0] = .25
        if step == 6:
            state.wake_request[:, 3] = True
        if step == 7:
            state.reset[selected] = True
            state.qvel[selected, 0, 0] = -.25
            state.xpos[selected] = 7
        if step == 8:
            state.xfrc_applied[:, 4, 5] = .25
        entry, solved, reference = _solve(model, control, state)
        result = _check(control, entry, solved, reference)
        old = timers == control.sleep_duration
        wake = np.zeros_like(old)
        groups = [(0, 1, 2, 3), (4,)] if joined else [(0, 1), (2, 3), (4,)]
        speed = np.linalg.norm(reference, axis=1)
        for label, group in enumerate(groups):
            equal(result.body_island[:, group], label)
            pulse = (step == 4 and 1 in group) or (step == 6 and 3 in group) or (step == 8 and 4 in group)
            mixed = old[:, group].any(axis=1) & ~old[:, group].all(axis=1)
            wake[:, group] = (pulse | mixed)[:, None]
            moving = (0 in group) & (speed > control.linear_threshold)
            elapsed = timers[:, group].min(axis=1) + control.dt
            elapsed[moving | mixed | pulse] = 0
            timers[:, group] = np.minimum(elapsed, control.sleep_duration)[:, None]
        timers[entry.reset] = 0
        equal(result.nisland, len(groups))
        equal(result.quiet_time, timers, strict=True)
        equal(result.sleeping, timers == control.sleep_duration)
        equal(result.active, ~result.sleeping & ~entry.reset[:, None])
        equal(result.wake, wake)
        equal(result.first_awake, old & result.active)
        equal(result.xfrc_applied, 0)
        equal(result.wake_request, False)
        equal(result.reset, False)
        if step == 4:
            equal(result.qvel[:, 1, 0], 1 / 32)
            equal(result.qvel[:, 0], 0)
        if step == 7:
            equal(result.xpos[selected], 7)
            equal(result.qvel[selected, 0, 0], -.25)
            equal(result.qacc_warmstart[selected], 0)
        if step == 8:
            equal(result.qvel[:, 4, 5], 1 / 16)
        state = result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_protected_and_support(dtype):
    model, control, state = _scene(dtype, 4)
    state.qvel[:, 0, 0] = .14
    state.fixed[0, 0] = True
    state.flags[1] = 1 << bit('BAD_STATE')
    state.wake_request[1, 0] = True
    state.sleeping[2, :2] = True
    state.enabled[2] = True
    state.attachments[2, 0] = (0, 1)
    state.support_xpos[2, 0, 1, 0] = .125
    state.xfrc_applied[3, 0, 0] = .5
    entry, solved, reference = _solve(model, control, state)
    result = _check(control, entry, solved, reference)
    equal(result.qvel[:2, 0], state.qvel[:2, 0])
    assert result.wake_request[1, 0]
    equal(result.first_awake[2], [True, True, False, False, False])
    equal(result.qvel[2, 0], 0)
    equal(result.wake[3], [True, True, False, False, False])
    contact._ratio('loaded velocity', result.qvel[3, 0, 0], reference[3, 0] + 1 / 16, dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_angular_motion(dtype):
    model, control, state = _scene(dtype, 4)
    state.qvel[:, 0, 0] = .14
    entry, solved, reference = _solve(model, control, state)
    entry.mapped[:, 3] = True
    scale = np.array([2, -2, 3, -3], dtype=dtype)
    entry.body_jacobian[:, 3, 5, 0] = scale
    result = sleep_after_noslip.run(control, entry)
    angular = scale * reference[:, 0]
    contact._ratio('angular', result.qvel[:, 3, 5], angular, dtype)
    assert np.all(abs(angular[:2]) < control.angular_threshold)
    assert np.all(abs(angular[2:]) > control.angular_threshold)
    equal(result.quiet_time[:2], control.dt)
    equal(result.quiet_time[2:, 2:4], 0)
    equal(result.wake, False)
    assert np.all(2 * integrate_euler.run(control.solve, solved).qvel[:, 0] > control.angular_threshold)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_new_bad_state(dtype):
    model, control, state = _scene(dtype, 4)
    state.qvel[:, 0, 0] = .14
    state.quiet_time[2, 3] = -1
    state.xfrc_applied[2, 1, 0] = 1
    entry, _, _ = _solve(model, control, state)
    result = sleep_after_noslip.run(control, entry)
    equal(result.flags, [0, 0, 1 << bit('BAD_STATE'), 0])
    for name in set(ports.BINDING.reads).intersection(ports.BINDING.writes) - {'flags'}:
        equal(getattr(result, name)[2], getattr(entry, name)[2], err_msg=name)
    equal(result.quiet_time[[0, 1, 3]], control.dt)
