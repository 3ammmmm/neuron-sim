"""Closed-form winding paths and independent end-velocity equations.

Replay sampled phases with independent velocity and history feedback on each path.
"""

import json
from collections import Counter
from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.pd.pd_periodic_track import reference
from neuron_sim.actuation.pd.pd_periodic_track import reference as track
from tests.support import compiled as compiled_support


def _single(dtype, **changes):
    inputs = dict(inertia=np.ones((1, 1, 1), dtype), qpos=0, qvel=0, target_qpos=0,
                  target_qvel=0, kp=2, kd=1, qfrc_applied=0, timestep=0.125)
    return track.step(**(inputs | changes))


def _reference_check(actual, reference, dtype):
    reference = np.asarray(reference, np.float64)
    assert actual.dtype == dtype and actual.shape == reference.shape
    ratio = np.abs(actual - reference) / (16 * np.finfo(dtype).eps * (1 + np.abs(reference)))
    assert np.all(ratio <= 1), ratio.max()
    return ratio.max()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('sign', [-1, 1])
def test_half_memory_and_neighbors(dtype, sign):
    first = _single(dtype, target_qpos=sign)
    held = _single(dtype, history=first.history)
    half = dtype(np.pi)
    for target, expected in [(half, sign), (-half, sign), (np.nextafter(half, dtype(0)), 1),
                             (np.nextafter(half, dtype(4)), -1)]:
        result = _single(dtype, target_qpos=target, history=held.history)
        assert np.sign(result.qvel.item()) == expected
        assert result.history.direction.item() == expected
        if abs(target) == half:
            assert result.target_qpos.item() == expected * half
    reset = _single(dtype, target_qpos=-half, history=held.history, reset=True)
    assert reset.target_qpos.item() == half
    assert reset.target_turns.item() == 1


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_independent_phase_directions(dtype):
    history = None
    for measured, target in [(0, 0), (-1, 1), (-1, 1), (-5, 5), (-9, 9)]:
        result = _single(dtype, qpos=measured % 8, target_qpos=target % 8, period=8,
                         shortest=False, history=history)
        assert result.qpos.item() == measured
        assert result.target_qpos.item() == target
        history = result.history
    assert history.measured.direction.item() == -1
    assert history.command.direction.item() == 1


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reverse_across_cut(dtype):
    history = None
    for measured in (3, 5, 3, 4, 5, 3, 2, 0, -3, -5, -4, -5, -3):
        result = _single(dtype, qpos=(measured + 4) % 8 - 4, target_qpos=(-measured + 4) % 8 - 4,
                         period=8, shortest=False, history=history)
        history = result.history
        assert result.qpos.item() == measured
        assert result.target_qpos.item() == -measured
        assert history.measured.turns.item() == (measured + 4) // 8
        assert history.command.turns.item() == (4 - measured) // 8


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_velocity_only_and_disabled(dtype):
    result = _single(dtype, kp=0, kd=8, target_qvel=-2, qvel=1, force_min=-4)
    assert result.actuator_force.item() == -4
    assert result.qvel.item() == 0.5
    coast = _single(dtype, enabled=False, force_min=1, qvel=result.qvel, target_qvel=-2)
    assert coast.actuator_force.item() == coast.qacc.item() == 0
    assert coast.qvel.item() == 0.5


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('turns', [-4, 3])
def test_limited_tracking(dtype, turns):
    velocity = dtype(0)
    position = dtype(0)
    history = None
    sign = np.sign(turns)
    for frame in range(1, 33):
        result = _single(dtype, qpos=position % 8, qvel=velocity, period=8, shortest=False,
                         turns=turns, history=history, force_min=-1, force_max=1)
        assert result.target_turns.item() == turns
        assert result.actuator_force.item() == sign
        assert result.qvel.item() == sign * frame / 8
        assert result.qpos.item() == position
        velocity = result.qvel[0, 0]
        position += velocity / 8
        history = result.history
    assert history.measured.turns.item() == sign


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_invalid_history_and_mode_switch(dtype):
    first = _single(dtype, qpos=3, target_qpos=-3, period=8, shortest=False, turns=-2)
    assert first.target_qpos.item() == -19
    second = _single(dtype, qpos=-3, target_qpos=3, period=8, history=first.history)
    assert second.qpos.item() == 5 and second.target_qpos.item() == 3
    assert second.history.command.turns.item() == -1
    for valid, expected in [(True, (6, 10)), (False, (-2, 18))]:
        history = second.history._replace(valid=np.full((1, 1), valid))
        result = _single(dtype, qpos=-2, target_qpos=2, period=8, history=history, shortest=False, turns=2)
        assert (result.qpos.item(), result.target_qpos.item()) == expected
        assert result.history.valid.item()


def _dense(mass, error, velocity, speed, load, dt, enabled):
    identity = np.eye(2)
    stiffness = np.diag([2, 1.5] * enabled)
    damping = np.diag([1, 0.5] * enabled)
    system = np.block([[mass, -dt * identity], [dt * stiffness + damping, identity]])
    rhs = np.concatenate((dt * load, stiffness @ error + damping @ (speed - velocity)))
    rhs[2:] -= dt * stiffness @ velocity
    unlimited = np.linalg.solve(system, rhs)[2:]
    force = np.where(enabled, np.clip(unlimited, [-2, -3], [3, 1]), 0)
    acceleration = np.linalg.solve(mass, force + load)
    return unlimited, force, acceleration, velocity + dt * acceleration


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_crossings_and_coupled_feedback(dtype, nenv):
    rows = np.arange(nenv)[:, None]
    slots = rows + np.arange(2)
    mass = np.broadcast_to(np.array([[2, 0.5], [0.5, 1.5]], dtype), (nenv, 2, 2))
    period = np.array([8, 4])
    dt = (1 + rows[:, 0] % 3) / 32
    load = (slots % 5 - 2) / 4
    speed = (slots % 7 - 3) / 2
    velocity = np.zeros((nenv, 2), dtype)
    expected_velocity = velocity.astype(float)
    measured_origin = command_origin = 0
    history = None
    maximum = 0
    for frame in range(17):
        reset = (frame == 0) | ((slots + frame) % 13 == 0)
        enabled = (slots + frame) % 5 != 0
        shortest = (slots + frame // 4) % 2 == 0
        offsets = slots % 5 - 2
        measured = (rows % 3 + frame * np.array([2, -1])) + 0.25
        command = (rows % 4 + frame * np.array([-3, 1.5])) - 0.125
        measured_count = np.floor(measured / period + 0.5).astype(int)
        command_count = np.floor(command / period + 0.5).astype(int)
        measured_origin = np.where(reset, measured_count, measured_origin)
        command_origin = np.where(reset, command_count, command_origin)
        position = measured - measured_origin * period
        nearest = np.rint((position - command) / period).astype(int)
        lift = np.where(shortest, nearest, offsets - command_origin)
        target = command + lift * period
        result = track.step(mass, measured % period, velocity, command % period, speed, [2, 1.5], [1, 0.5], load,
                            dt, history=history, period=period, shortest=shortest, turns=offsets, reset=reset,
                            enabled=enabled, force_min=[-2, -3], force_max=[3, 1])
        history = result.history
        np.testing.assert_array_equal(history.valid, True)
        np.testing.assert_array_equal(history.measured.turns, measured_count - measured_origin)
        np.testing.assert_array_equal(history.command.turns, command_count - command_origin)
        np.testing.assert_array_equal(result.target_turns, command_count + lift)
        np.testing.assert_array_equal(result.qpos, position)
        np.testing.assert_array_equal(result.target_qpos, target)
        np.testing.assert_array_equal(history.direction, np.sign(target - position))
        reference = np.array([_dense(mass[row].astype(float), target[row] - position[row], expected_velocity[row],
                                     speed[row], load[row], dt[row], enabled[row]) for row in range(nenv)])
        for actual, expected in zip(result[3:7], reference.transpose(1, 0, 2), strict=True):
            maximum = max(maximum, _reference_check(actual, expected, dtype))
        clipped = (reference[:, 0] != reference[:, 1]) | ~enabled
        np.testing.assert_array_equal(result.actuator_force[clipped], reference[:, 1][clipped])
        velocity = result.qvel
        expected_velocity = reference[:, 3]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('invalid', [dict(period=0), dict(turns=1.5), dict(reset=1), dict(qpos=np.nan)])
def test_invalid_input(dtype, invalid):
    with pytest.raises(ValueError):
        _single(dtype, **invalid)


CASES = [('forward', 1), ('reverse', 7), ('ties', 7), ('limits', 7), ('switch', 7), ('reset', 129),
         ('reduction', 7), ('large_counts', 1)]


def _frames(case, nenv):
    env = np.arange(nenv, dtype=np.float32)[:, None]
    mass = np.broadcast_to(np.array([[2., .375], [.375, 1.25]], np.float32), (nenv, 2, 2)).copy()
    mass[:, 0, 0] += env[:, 0] / 256
    inputs = dict(inertia=mass, kp=[2., 1.5], kd=[1., .5], timestep=.03125 + env[:, 0] / 8192,
                  qfrc_applied=env / 128 + [.5, -.25], target_qvel=[-.25, .5], period=[8., 4.])
    if case == 'ties':
        half = np.array([4., 2.], np.float32)
        edge = np.stack([half, np.nextafter(half, 0), np.nextafter(half, np.inf)])
        for target in ([-1, 1], 0., 0., edge[np.arange(nenv) % 3] * [1, -1]):
            yield dict(inputs, qpos=0., target_qpos=target)
        yield dict(inputs, qpos=-half, target_qpos=0., reset=[True, False])
        return
    if case == 'reduction':
        raw = np.array([1e30, -1e19, 1001., -71., 9.8, -4., 0.], np.float32)[:, None]
        yield dict(inputs, qpos=raw, target_qpos=-raw, period=[2 * np.pi, 3.75])
        return
    if case == 'large_counts':
        phase = reference.Phase(np.array([[3., -1.5]], np.float32), np.array([[2**24, -2**24]]),
                                np.array([[1, -1]], np.int8))
        yield dict(inputs, qpos=[-3., 1.5], target_qpos=[-2., 1.], shortest=False, turns=[2, -2],
                   history=reference.History(phase, phase, phase.direction, np.ones((1, 2), bool)))
        return
    sign = -1 if case == 'reverse' else 1
    for frame in range(9 if case in ('forward', 'reverse') else 4):
        position = sign * frame * np.array([3., -1.25]) + env / 128
        goal = -position + [.5, .25]
        options = dict(shortest=False, turns=[-2, 3])
        if case == 'limits':
            options.update(force_min=[-1., .25], force_max=[1., 1.5], enabled=[True, frame % 2 == 0])
        if case == 'switch':
            options.update(shortest=[frame % 2 == 0, frame % 2 == 1], enabled=frame != 1)
        if case == 'reset':
            options.update(reset=(env == 128) & np.array([frame == 3, False]), shortest=env % 2 == 1)
        yield dict(inputs, qpos=position % inputs['period'], target_qpos=goal % inputs['period'], **options)


def _check(actual, expected, errors):
    for name in expected._fields:
        got, want = getattr(actual, name), getattr(expected, name)
        if isinstance(want, tuple):
            _check(got, want, errors)
        elif want.dtype == np.float32:
            assert got.shape == want.shape and got.dtype == want.dtype
            diff = np.abs(got.astype(np.float64) - want)
            ratio = diff / (16 * np.finfo(np.float32).eps * (1 + np.abs(want.astype(np.float64))))
            assert np.max(ratio) <= 1, (name, np.max(ratio), got, want)
            errors.append((diff.max(), ratio.max()))
        else:
            np.testing.assert_array_equal(got, want, strict=True, err_msg=name)


def _sequence(run, case, nenv):
    actual = expected = None
    errors = []
    for inputs in _frames(case, nenv):
        def advance(function, previous, inputs=inputs):
            state = dict(qvel=[.125, -.25]) if previous is None else dict(qvel=previous.qvel, history=previous.history)
            return function(**inputs, **state)

        expected = advance(reference.step, expected)
        actual = advance(run, actual)
        _check(actual, expected, errors)
        if case == 'limits':
            np.testing.assert_array_equal(actual.actuator_force, expected.actuator_force, strict=True)
    if case in ('forward', 'reverse'):
        sign = 1 if case == 'forward' else -1
        assert actual.history.measured.turns[0, 0] == sign * 3
        assert actual.history.command.turns[0, 0] == -sign * 3
    if case == 'reset':
        np.testing.assert_array_equal(actual.history.measured.turns[128], [0, -1])
        assert actual.history.measured.turns[127, 0] == 1


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv', CASES)
def test_nki(case, nenv):
    from neuron_sim.actuation.pd.pd_periodic_track import kernel as track

    _sequence(track.step, case, nenv)


@pytest.mark.simulator
def test_nki_invalid_history():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_periodic_track import kernel as track

    phase = track.Phase(3., 17, -1)
    inputs = dict(inertia=np.ones((1, 1, 1), np.float32), qpos=0., qvel=0., target_qpos=-4., target_qvel=0.,
                  kp=2., kd=1., qfrc_applied=-.5, timestep=.25, period=8., force_max=1.,
                  history=track.History(phase, phase, -1, False))
    with _testing.simulator_only():
        actual = track.step(**inputs)
    _check(actual, reference.step(**inputs), [])
    assert actual.target_qpos.item() == 4. and actual.qvel.item() == .125


def _compile(program, args, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    folder.mkdir()
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    allocation, = (folder / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
    function, = json.loads(allocation.read_text())['functions']
    counts = Counter(op['engine'] for block in function['blocks'] for op in block['instructions'])
    assert counts['DMA'] == program.instructions['DMA']
    assert program.sbuf_peak <= _conv.CAPACITY
    return outputs


@pytest.fixture
def compiled(tmp_path):
    from neuron_sim.actuation.pd.pd_periodic_track import kernel as track

    program = track.build(nv=2)
    serial = count()

    def run(**values):
        data = track.bind(**values)
        batches = [_compile(program, batch, tmp_path / str(next(serial))) for batch in program.batches(data)]
        result = {}
        for name, parts in zip(program.writes, zip(*batches, strict=True), strict=True):
            field = getattr(data, name)
            raw = np.concatenate(parts)[:data.nenv].reshape(field.shape)
            assert raw.dtype == (np.float32 if field.dtype == np.float32 else np.int32)
            if field.dtype == np.bool_:
                assert np.isin(raw, (0, 1)).all()
            result[name] = raw.astype(field.dtype, copy=False)
        return track.unpack(data.replace(**result))

    return run


@pytest.mark.compiled
@pytest.mark.parametrize('case,nenv', CASES)
def test_trn2(compiled, case, nenv):
    _sequence(compiled, case, nenv)
