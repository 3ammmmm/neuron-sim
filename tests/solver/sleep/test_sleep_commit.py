"""Per-body sleep transitions with independent world-frame rotation steps.

Then independent device and float32 reference trajectories through eight commits.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.flags import bit
from neuron_sim.solver.sleep.sleep_commit import reference as sleep_commit
from neuron_sim.solver.sleep.sleep_commit import reference as numpy_ref
from neuron_sim.solver.sleep.sleep_commit.reference import SleepState
from tests.support import compiled
from tests.support.fixtures import assert_fields


def _inputs(dtype, count=7):
    rng = np.random.default_rng(381)
    shape = (count, 4)

    def draw(*tail):
        return rng.normal(size=shape + tail).astype(dtype)

    quat = draw(4)
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    state = SleepState(draw(3), quat, draw(6), 100 * draw(6), np.zeros(shape, bool))
    basis = draw(3, 3)
    frame = dict(qacc=draw(6), xfrc_applied=draw(6), inv_mass=np.abs(draw()),
                 inv_inertia=basis @ basis.swapaxes(-1, -2), dt=dtype(0.025),
                 wake=np.zeros(shape, bool), active=np.ones(shape, bool), fixed=np.zeros(shape, bool),
                 flags=np.zeros(count, np.uint32))
    return state, frame


def _reference(state, qacc, xfrc_applied, inv_mass, inv_inertia, dt, wake, active, fixed, flags):
    out = SleepState(*(field.copy() for field in state))
    seed = np.zeros_like(state.qacc_warmstart)
    for env, body in np.ndindex(state.sleeping.shape):
        index = env, body
        if flags[env] & 1 or fixed[index]:
            continue
        if not active[index] and not wake[index]:
            out.sleeping[index] = True
            out.qvel[index] = 0
            out.qacc_warmstart[index] = 0
            continue
        out.sleeping[index] = False
        if state.sleeping[index]:
            out.qvel[index] = 0
        elif not wake[index]:
            seed[index] = state.qacc_warmstart[index]
        force, torque = np.split(xfrc_applied[index].astype(float), 2)
        external = np.r_[force * inv_mass[index], inv_inertia[index] @ torque]
        acc = qacc[index] + external
        velocity = out.qvel[index] + float(dt) * acc
        out.qacc_warmstart[index] = acc
        out.qvel[index] = velocity
        out.xpos[index] += float(dt) * velocity[:3]
        delta = np.array([1., 0., 0., 0.])
        mujoco.mju_quatIntegrate(delta, velocity[3:], float(dt))
        quat = state.xquat[index].astype(float)
        mujoco.mju_normalize4(quat)
        result = np.empty(4)
        mujoco.mju_mulQuat(result, delta, quat)
        out.xquat[index] = result
    return out, seed


def _check(state, frame, reference=None):
    inputs = [*state, *frame.values()]
    before = [value.copy() for value in inputs]
    expected, seed = _reference(state if reference is None else reference, **frame)
    actual_seed = sleep_commit.solver_seed(state, **{key: frame[key] for key in ('wake', 'active', 'fixed', 'flags')})
    actual = sleep_commit.run(state, **frame)
    for field, original in zip(inputs, before, strict=True):
        np.testing.assert_array_equal(field, original)
    for field, original in zip(actual, state, strict=True):
        assert field.dtype == original.dtype
        assert not np.shares_memory(field, original)
    np.testing.assert_array_equal(actual.sleeping, expected.sleeping)
    valid = (frame['flags'] & 1) == 0
    frozen = frame['fixed'] | ~valid[:, None]
    for field, original in zip(actual, state, strict=True):
        np.testing.assert_array_equal(field[frozen], original[frozen])
    stopped = expected.sleeping & ~frozen
    for field, original in zip(actual[:2], state[:2], strict=True):
        np.testing.assert_array_equal(field[stopped], original[stopped])
    for field in (actual.qvel, actual.qacc_warmstart):
        np.testing.assert_array_equal(field[stopped], 0)
    np.testing.assert_array_equal(actual_seed[seed == 0], 0)

    def fields(output):
        return dict(qpos=np.concatenate(output[:2], axis=-1)[valid], qvel=output.qvel[valid],
                    qacc_warmstart=output.qacc_warmstart[valid])

    assert_fields(fields(actual), fields(expected), 'integrate_euler', dtype=state.xpos.dtype)
    assert_fields(dict(qacc_warmstart=actual_seed), dict(qacc_warmstart=seed),
                  'integrate_euler', dtype=state.xpos.dtype)
    return actual, expected


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('mode', ['awake', 'sleep', 'wake', 'mixed'])
def test_batch(dtype, count, mode):
    state, frame = _inputs(dtype, count)
    if mode == 'sleep':
        state.sleeping[:] = True
        frame['active'][:] = False
    elif mode == 'wake':
        state.sleeping[:] = True
        frame['wake'][:] = True
    elif mode == 'mixed':
        state.sleeping[:, 1:] = True
        frame['active'][:, 1:3] = False
        frame['wake'][:, 2:] = True
        frame['fixed'][::2, 3] = True
        frame['flags'][1::3] = 1
        frame['flags'][2::3] = 2
    _check(state, frame)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('component', [0, 4])
def test_partial_island_wake_sequence(dtype, component):
    state, frame = _inputs(dtype)
    reference = state
    frame['fixed'][:, 3] = True
    frame['fixed'][1::2, 2] = True
    for step in range(8):
        frame['wake'][:] = False
        frame['active'][:] = step in (0, 4, 5, 7)
        frame['xfrc_applied'][:] = 0
        if step == 3:
            frame['wake'][:, 0] = True
            frame['active'][:, 1] = True
            frame['xfrc_applied'][:, 0, component] = 8
        if step == 7:
            frame['wake'][:] = True
        frame['qacc'] *= dtype(-0.8)
        state, reference = _check(state, frame, reference)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_force_pulse_and_seed_lifetime(dtype):
    state, frame = _inputs(dtype, 1)
    state.sleeping[:] = True
    state.qacc_warmstart[:] = np.nan
    frame['dt'] = dtype(0.125)
    frame['inv_mass'][:] = 0.5
    frame['qacc'][:] = 0
    frame['xfrc_applied'][:] = 0
    frame['xfrc_applied'][0, 0, 0] = 16
    frame['wake'][0, 0] = True
    first, reference = _check(state, frame)
    assert first.qvel[0, 0, 0] == 1
    assert first.qacc_warmstart[0, 0, 0] == 8
    frame['wake'][:] = False
    frame['xfrc_applied'][:] = 0
    second, _ = _check(first, frame, reference)
    np.testing.assert_array_equal(second.qvel, first.qvel)
    np.testing.assert_array_equal(second.qacc_warmstart, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_bad_environment_and_fixed_poison(dtype):
    state, frame = _inputs(dtype)
    frame['flags'][2] = 3
    frame['fixed'][:, 1] = True
    state.xquat[2] = np.inf
    state.qvel[2] = np.nan
    frame['inv_inertia'][2] = np.inf
    frame['xfrc_applied'][2] = 0
    frame['qacc'][:, 1] = np.nan
    with np.errstate(all='raise'):
        _check(state, frame)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_repeated_wake_preserves_momentum_not_seed(dtype):
    state, frame = _inputs(dtype)
    frame['wake'][:, 0] = True
    frame['active'][:, 1] = False
    frame['qacc'][:, 1] = np.nan
    frame['xfrc_applied'][:, 1] = np.inf
    frame['inv_mass'][:, 1] = 0
    with np.errstate(all='raise'):
        first, reference = _check(state, frame)
        _check(first, frame, reference)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('name', ['wake', 'flags', 'inv_mass', 'dt'])
def test_invalid_input(dtype, name):
    state, frame = _inputs(dtype)
    if name == 'dt':
        frame[name] = np.inf
    elif name == 'inv_mass':
        frame[name] = frame[name][:, :1]
    else:
        frame[name] = frame[name].astype(dtype)
    with pytest.raises(ValueError):
        sleep_commit.run(state, **frame)


STEPS = ('enter', 'frozen', 'pulse', 'resume', 'repeat_wake', 'mixed', 'reactivate', 'stop')
BAD = 1 << bit('BAD_STATE')


def _initial(rng, count):
    shape = (count, 5)
    position = rng.normal(size=(*shape, 3)).astype(np.float32)
    quat = rng.normal(size=(*shape, 4)).astype(np.float32)
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    velocity, cache = rng.normal(size=(2, *shape, 6)).astype(np.float32)
    sleeping = np.zeros(shape, bool)
    sleeping[:, 2] = True
    sleeping[::2, 4] = True
    sleeping[::2, 0] = True
    position[:, 0, 0] = np.nan
    cache[:, 0, 1] = -np.inf
    velocity[1:-1:5, 1, 3] = np.inf
    return numpy_ref.SleepState(position, quat, velocity, cache, sleeping)


def _frame(rng, count, step):
    shape = (count, 5)
    fixed = np.zeros(shape, bool)
    fixed[:, 0] = True
    flags = np.full(count, 1 << 29, np.int32)
    flags[1:-1:5] |= BAD
    active = np.ones(shape, bool)
    wake = np.zeros(shape, bool)
    qacc = rng.normal(size=(*shape, 6)).astype(np.float32)
    wrench = np.zeros_like(qacc)
    if step == 'enter':
        qacc[:, 4, 3:] = 0
    if step in ('enter', 'frozen', 'pulse'):
        active[:, 1:3] = False
    if step == 'frozen':
        wrench[:, 1:3] = 13
        qacc[:, 2] = np.nan
    if step == 'pulse':
        wake[-1, 1] = True
        active[-1, 2] = True
        wrench[-1, 1] = (8, -4, 2, 1, -3, 5)
        qacc[-1, 1] = 0
    if step == 'resume':
        active[:-1, 1:3] = False
    if step == 'repeat_wake':
        wake[:, 1:4] = True
        wrench[:, 3] = (-2, 5, 6, 1, 3, -4)
    if step == 'mixed':
        active[:] = rng.integers(2, size=shape)
        wake[:] = rng.integers(2, size=shape)
        fixed[:, 4] = True
        wrench[:] = rng.normal(size=wrench.shape)
    if step == 'stop':
        active.fill(False)
    qacc[:, 0] = np.inf
    inv_mass = rng.uniform(.1, 2, shape).astype(np.float32)
    inertia = np.array([[2, .25, -.5], [.25, 1, .125], [-.5, .125, 3]], np.float32)
    return dict(qacc=qacc, xfrc_applied=wrench, inv_mass=inv_mass, inv_inertia=np.broadcast_to(inertia, (*shape, 3, 3)),
                dt=np.float32(.0625 if step == 'pulse' else .015), wake=wake, active=active, fixed=fixed, flags=flags)


@pytest.fixture(scope='module', params=[pytest.param('level1', marks=pytest.mark.simulator),
                                        pytest.param('level2', marks=pytest.mark.compiled)])
def backend(request, tmp_path_factory):
    from neuron_sim.solver.sleep.sleep_commit import kernel as device

    kernel = device.build(5)
    assert 0 < kernel.sbuf_peak <= device.conv.CAPACITY
    assert kernel.instructions['DMA'] == len(kernel.reads) + len(kernel.writes)
    if request.param == 'level2':
        compile_trn2 = compiled.namespace()['compile_trn2']

    def execute(*args):
        if request.param == 'level1':
            outputs = kernel.simulate_batch(*args)
        else:
            folder = tmp_path_factory.mktemp('sleep_commit')
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
        for index, (array, width) in enumerate(zip(outputs, (3, 4, 6, 6, 1, 6), strict=True)):
            assert array.shape == (128, 1, 5, width)
            assert array.dtype == (np.int32 if index == 4 else np.float32)
        assert np.isin(outputs[4], [0, 1]).all()
        return outputs

    return kernel, execute


@pytest.fixture(scope='module', params=[1, 7, 129])
def trajectory(backend, request):
    from neuron_sim.solver.sleep.sleep_commit import kernel as device

    count = request.param
    rng = np.random.default_rng(108 + count)
    reference = _initial(rng, count)
    state = device.SleepState(*(field.copy() for field in reference))
    frames = {}
    for step in STEPS:
        frame = _frame(rng, count, step)
        masks = {key: frame[key] for key in ('wake', 'active', 'fixed', 'flags')}
        seed = numpy_ref.solver_seed(reference, **masks)
        reference = numpy_ref.run(reference, **frame)
        previous = state
        before = [array.copy() for array in (*previous, *frame.values())]
        state, actual_seed = device.launch(*backend, previous, **frame)
        for original, array in zip(before, (*previous, *frame.values()), strict=True):
            np.testing.assert_array_equal(array, original, strict=True)
        control = None
        if step == 'pulse':
            quiet = dict(frame, wake=np.zeros_like(frame['wake']))
            control = device.launch(*backend, previous, **quiet)
        frames[step] = previous, frame, state, actual_seed, reference, seed, control
    return frames


def _exact(actual, expected):
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32), strict=True)


def _ratio(actual, expected, name):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32
    for classify in (np.isnan, np.isposinf, np.isneginf):
        np.testing.assert_array_equal(classify(actual), classify(expected))
    finite = np.isfinite(expected)
    ratio = np.zeros_like(expected, dtype=np.float64)
    target = expected[finite].astype(np.float64)
    ratio[finite] = abs(actual[finite] - target) / ((abs(target) + 1) * (16 * np.finfo(np.float32).eps))
    env, body, col = np.unravel_index(ratio.argmax(), ratio.shape)
    return ratio.max().item(), f'{name} env={env} body={body} col={col}'


@pytest.mark.parametrize('step', STEPS)
def test_commit(trajectory, step):
    previous, frame, state, actual_seed, reference, seed, control = trajectory[step]
    bad = (frame['flags'] & BAD) != 0
    held = frame['fixed'] | bad[:, None]
    moving = ~held & (frame['active'] | frame['wake'])
    stopped = ~held & ~moving
    np.testing.assert_array_equal(state.sleeping, reference.sleeping, strict=True)
    for index, (actual, old) in enumerate(zip(state[:4], previous[:4], strict=True)):
        unchanged = ~moving if index < 2 else held
        _exact(actual[unchanged], old[unchanged])
        if index >= 2:
            _exact(actual[stopped], np.zeros_like(actual[stopped]))
    continuing = moving & ~previous.sleeping & ~frame['wake']
    _exact(actual_seed[continuing], previous.qacc_warmstart[continuing])
    _exact(actual_seed[~continuing], np.zeros_like(actual_seed[~continuing]))
    if control is not None:
        baseline, baseline_seed = control
        for actual, quiet in zip((*state, actual_seed), (*baseline, baseline_seed), strict=True):
            np.testing.assert_array_equal(actual[:-1], quiet[:-1], strict=True)
            if actual.dtype == np.float32:
                _exact(actual[:-1], quiet[:-1])
        assert baseline.sleeping[-1, 1] and not state.sleeping[-1, 1]
        impulse = frame['xfrc_applied'][-1, 1, :3] * frame['dt']
        _exact(state.qvel[-1, 1, :3], impulse * frame['inv_mass'][-1, 1])
    ratios = [_ratio(actual, target, name) for actual, target, name in
              zip((*state[:4], actual_seed), (*reference[:4], seed), (*state._fields[:4], 'seed'), strict=True)]
    worst, where = max(ratios)
    assert worst <= 1, (worst, where)
