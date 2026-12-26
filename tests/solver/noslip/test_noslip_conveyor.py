"""Closed forms and independent single-environment rigid point replay.

Exercise both execution paths with runtime contact and belt data.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.noslip.noslip_conveyor.reference import noslip_conveyor
from neuron_sim.solver.noslip.noslip_conveyor.reference import noslip_conveyor as reference
from tests.support import compiled


def _single(dtype):
    return dict(
        cvel=np.zeros((1, 2, 6), dtype), inv_mass=np.array([[0, 1]], dtype),
        inv_inertia=np.zeros((1, 2, 3, 3), dtype), body_id=np.array([[[0, 1]]]),
        arm=np.zeros((1, 1, 2, 3), dtype), frame=np.eye(3, dtype=dtype)[[2, 0, 1]][None, None],
        surface_xmat=np.tile(np.eye(3, dtype=dtype), (1, 1, 2, 1, 1)),
        surface_vel=np.zeros((1, 1, 2, 3), dtype), normal_impulse=np.array([[10]], dtype),
        friction=np.array([[.5]], dtype), valid=np.array([[True]]),
    )


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('first,second,initial,load,expected', [
    (2, 2, 0, 10, 0), (2, -2, 0, 10, 4), (0, 3, 0, 10, -3),
    (3, 1, 4, 10, -2), (4, 0, 0, 1, .5), (2, -1, 1, 0, 0),
])
def test_drive_sign(dtype, first, second, initial, load, expected):
    inputs = _single(dtype)
    inputs['surface_vel'][0, 0] = [[first, 0, 8], [second, 0, -5]]
    inputs['normal_impulse'][:] = load
    inputs['cvel'][0, 1, 3] = initial
    result = noslip_conveyor(**inputs, iterations=3)
    target = first - second
    np.testing.assert_array_equal(result.target, [[[target, 0]]])
    np.testing.assert_array_equal(result.impulse, [[[expected, 0]]])
    np.testing.assert_array_equal(result.slip, [[[initial + expected - target, 0]]])
    np.testing.assert_array_equal(result.work, [[expected * target]])
    np.testing.assert_array_equal(result.cvel[0, 1], [0, 0, 0, initial + expected, 0, 0])
    np.testing.assert_array_equal(result.cvel[:, 0], inputs['cvel'][:, 0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_rotated_disk(dtype):
    inputs = _single(dtype)
    inputs['surface_xmat'][0, 0, 0] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    inputs['surface_vel'][0, 0] = [[8, 0, 0], [-6, 0, 0]]
    inputs['frame'][0, 0, 1:] = [[0, 1, 0], [-1, 0, 0]]
    result = noslip_conveyor(**inputs, iterations=2)
    np.testing.assert_array_equal(result.target, [[[8, -6]]])
    np.testing.assert_array_equal(result.impulse, [[[4, -3]]])
    np.testing.assert_array_equal(result.cvel[0, 1, 3:], [3, 4, 0])
    np.testing.assert_array_equal(result.slip, [[[-4, 3]]])
    np.testing.assert_array_equal(result.work, [[50]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mode', ['fixed', 'frictionless', 'zero_rounds'])
def test_prescribed_rotation(dtype, mode):
    inputs = _single(dtype)
    inputs['cvel'][0, 0, 2] = 2
    inputs['arm'][0, 0, 0, 0] = 3
    inputs['surface_vel'][0, 0, 1, 1] = 1
    if mode == 'fixed':
        inputs['inv_mass'][:] = 0
    if mode == 'frictionless':
        inputs['friction'][:] = 0
    result = noslip_conveyor(**inputs, iterations=0 if mode == 'zero_rounds' else 2)
    np.testing.assert_array_equal(result.cvel, inputs['cvel'])
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.work, 0)
    np.testing.assert_array_equal(result.slip, [[[0, -5]]])


def _reference(cvel, inv_mass, inv_inertia, body_id, arm, frame, surface_xmat, surface_vel,
               normal_impulse, friction, valid, iterations):
    velocity = cvel.copy()
    target = np.zeros((len(valid), 2))
    impulse = np.zeros_like(target)
    slip = np.zeros_like(target)

    def speed(slot, state):
        points = []
        for side, body in enumerate(body_id[slot]):
            points.append(state[body, 3:] + np.cross(state[body, :3], arm[slot, side]))
        return frame[slot, 1:] @ (points[1] - points[0])

    def kick(slot, pair):
        change = np.zeros_like(velocity)
        world = pair @ frame[slot, 1:]
        for side, body in enumerate(body_id[slot]):
            push = world if side else -world
            change[body, :3] = inv_inertia[body] @ np.cross(arm[slot, side], push)
            change[body, 3:] = inv_mass[body] * push
        return change

    blocks = {}
    for slot in np.flatnonzero(valid):
        for side in range(2):
            belt = surface_xmat[slot, side] @ surface_vel[slot, side]
            target[slot] += (1 - 2 * side) * (frame[slot, 1:] @ belt)
        blocks[slot] = np.column_stack([speed(slot, kick(slot, axis)) for axis in np.eye(2)])
    for _ in range(iterations):
        for slot, block in blocks.items():
            radius = normal_impulse[slot] * friction[slot]
            if not radius or np.linalg.det(block) <= 0:
                continue
            trial = impulse[slot] + np.linalg.solve(block, target[slot] - speed(slot, velocity))
            length = np.linalg.norm(trial)
            if length > radius:
                trial *= radius / length
            velocity += kick(slot, trial - impulse[slot])
            impulse[slot] = trial
    for slot in blocks:
        slip[slot] = speed(slot, velocity) - target[slot]
    work = np.array([pair @ goal for pair, goal in zip(impulse, target, strict=True)])
    return impulse, velocity, target, slip, work


def _batch(dtype, count):
    rng = np.random.default_rng(470 + count)

    def sample(*shape):
        return rng.uniform(-.5, .5, (count, *shape)).astype(dtype)

    def rotations(*shape):
        return np.linalg.qr(sample(*shape, 3, 3))[0]

    inertia = sample(3, 3, 3)
    inertia = inertia @ inertia.swapaxes(-1, -2) + np.eye(3, dtype=dtype)
    inertia[:, 0] = 0
    mass = sample(3) + 1
    mass[:, 0] = 0
    valid = np.ones((count, 4), bool)
    valid[1::3, 1] = False
    valid[2::7] = False
    pairs = np.tile([[0, 1], [1, 2], [2, 0], [2, 1]], (count, 1, 1))
    pairs[~valid] = 99
    inputs = dict(cvel=sample(3, 6), inv_mass=mass, inv_inertia=inertia, body_id=pairs,
                  arm=sample(4, 2, 3), frame=rotations(4), surface_xmat=rotations(4, 2),
                  surface_vel=sample(4, 2, 3), normal_impulse=sample(4) + .5,
                  friction=sample(4) + .7, valid=valid)
    inputs['normal_impulse'][::4, 2] = 0
    for name in ('arm', 'frame', 'surface_xmat', 'surface_vel', 'normal_impulse', 'friction'):
        inputs[name][~valid] = np.nan
    return inputs


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 4])
def test_shared_points(dtype, count, iterations):
    inputs = _batch(dtype, count)
    saved = {name: value.copy() for name, value in inputs.items()}
    result = noslip_conveyor(**inputs, iterations=iterations)
    for name, value in inputs.items():
        np.testing.assert_array_equal(value, saved[name])
    expected = []
    for env in range(count):
        data = {name: value[env].astype(float) if value.dtype.kind == 'f' else value[env]
                for name, value in saved.items()}
        expected.append(_reference(**data, iterations=iterations))
    for name, actual, values in zip(result._fields, result, zip(*expected, strict=True), strict=True):
        reference = np.stack(values)
        assert actual.dtype == dtype and actual.shape == reference.shape
        if name != 'cvel':
            np.testing.assert_array_equal(actual[~inputs['valid']], 0)
        error = np.abs(actual - reference)
        ratio = error / (16 * np.finfo(dtype).eps * (np.abs(reference) + 1))
        assert ratio.max() <= 1
    np.testing.assert_array_equal(result.cvel[:, 0], inputs['cvel'][:, 0])
    idle = ~inputs['valid'].any(axis=1) | (iterations == 0)
    np.testing.assert_array_equal(result.cvel[idle], inputs['cvel'][idle])
    np.testing.assert_array_equal(result.impulse[inputs['normal_impulse'] == 0], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_empty(dtype):
    inputs = _single(dtype)
    for name in ('body_id', 'arm', 'frame', 'surface_xmat', 'surface_vel', 'normal_impulse', 'friction', 'valid'):
        inputs[name] = inputs[name][:, :0]
    result = noslip_conveyor(**inputs, iterations=2)
    assert result.impulse.shape == result.target.shape == result.slip.shape == (1, 0, 2)
    assert result.work.shape == (1, 0)
    np.testing.assert_array_equal(result.cvel, inputs['cvel'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_negative_iterations(dtype):
    with pytest.raises(ValueError, match='iterations'):
        noslip_conveyor(**_single(dtype), iterations=-1)


CASES = [(1, 'drive', 1), (7, 'reframe', 2), (129, 'bidirectional', 2), (7, 'eccentric', 4),
         (1, 'zero_load', 2), (7, 'zero_friction', 1), (7, 'fixed', 2), (7, 'masked', 1),
         (129, 'shared', 4), (7, 'zero_sweeps', 0)]


def _inputs(nenv, case):
    rng = np.random.default_rng(147 + nenv)
    ncon = 4 if case in ('shared', 'masked', 'eccentric', 'zero_sweeps') else 1

    def sample(*shape):
        return rng.uniform(-.5, .5, (nenv, *shape)).astype(np.float32)

    def rotations(*shape):
        matrix = np.linalg.qr(sample(*shape, 3, 3))[0]
        matrix[..., 0, :] *= np.sign(np.linalg.det(matrix))[..., None]
        return matrix

    inertia = sample(3, 3, 3)
    inertia = inertia @ inertia.swapaxes(-1, -2) + np.eye(3, dtype=np.float32)
    mass = sample(3) + 1
    mass[:, 0] = 0
    inertia[:, 0] = 0
    pairs = np.tile(np.array([[0, 1], [1, 2], [2, 0], [2, 1]], np.int32)[:ncon], (nenv, 1, 1))
    pairs[1::2] = pairs[1::2, :, ::-1].copy()
    data = dict(cvel=sample(3, 6), inv_mass=mass, inv_inertia=inertia, body_id=pairs, arm=sample(ncon, 2, 3),
                frame=rotations(ncon), surface_xmat=rotations(ncon, 2), surface_vel=sample(ncon, 2, 3),
                normal_impulse=sample(ncon) + .6, friction=sample(ncon) + .65, valid=np.ones((nenv, ncon), bool))
    data['cvel'][:, 0, 0] = -0.
    if case in ('drive', 'bidirectional'):
        data['arm'].fill(0)
        data['cvel'].fill(0)
        mass[:, 1] = 1
        data['frame'][:] = np.eye(3)[[2, 0, 1]]
        data['surface_xmat'][:] = np.eye(3)
        data['surface_vel'][:] = [[3, 0, 7], [-1, 0, -4]]
        data['surface_vel'][1::2] *= -1
        data['normal_impulse'].fill(2)
        data['friction'].fill(.5)
        data['surface_vel'][-1, 0, 0, 0] = 5
    elif case == 'fixed':
        inertia.fill(0)
        mass.fill(0)
    elif case == 'zero_load':
        data['normal_impulse'].fill(0)
    elif case == 'zero_friction':
        data['friction'].fill(0)
    elif case == 'masked':
        data['valid'][::2, 1] = False
        data['valid'][-1] = False
        pairs[~data['valid']] = -1
        for name in ('arm', 'frame', 'surface_xmat', 'surface_vel', 'normal_impulse', 'friction'):
            data[name][~data['valid']] = np.nan
    elif case == 'shared':
        data['normal_impulse'][::3, 2] = 0
        data['friction'][1::4, 1] = 0
    return data


def _check(data, iterations, actual, case):
    expected = reference(**data, iterations=iterations)
    fixed = (data['inv_mass'] == 0) & ~data['inv_inertia'].any(axis=(-1, -2))
    inactive = ~data['valid'] | (data['normal_impulse'] == 0) | (data['friction'] == 0)
    if not iterations or case == 'fixed':
        inactive[:] = True
    fixed[inactive.all(axis=1)] = True
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        assert np.isfinite(got).all()
        exact = fixed if name == 'cvel' else inactive if name in ('impulse', 'work') else ~data['valid']
        np.testing.assert_array_equal(got[exact].view(np.uint32), want[exact].view(np.uint32))
        values = want.astype(np.float64)
        error = abs(got - values)
        ratio = error / ((abs(values) + 1) * (16 * np.finfo(np.float32).eps))
        assert ratio.max() <= 1, name
    if case in ('drive', 'bidirectional'):
        sign = np.where(np.arange(len(fixed)) % 2, -1, 1)
        goal = 4 * sign
        goal[-1] = 6
        np.testing.assert_array_equal(actual.target[:, 0, 0], goal)
        np.testing.assert_array_equal(actual.impulse[:, 0, 0], sign)
        np.testing.assert_array_equal(actual.work[:, 0], abs(goal))


def _exercise(nenv, case, iterations, launch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.noslip.noslip_conveyor import kernel as conveyor

    data = _inputs(nenv, case)
    ncon = data['valid'].shape[1]
    program = conveyor.build(nbody=3, ncon=ncon, iterations=iterations)
    assert 0 < program.sbuf_peak <= _conv.CAPACITY and program.instructions['DMA'] == 16
    previous = None
    for frame in range(2 if case == 'reframe' else 1):
        if frame:
            data['surface_xmat'][-1, 0, 1] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
            data['frame'][-1, 0] = np.eye(3)[[2, 0, 1]]
            data['body_id'][-1, 0] = [2, 1]
        batches = [launch(program, args) for args in program.batches(SimpleNamespace(nenv=nenv, **data))]
        assert len(batches) == (nenv + 127) // 128
        fields = []
        for parts, shape in zip(zip(*batches, strict=True), [(ncon, 2), (3, 6), (ncon, 2), (ncon, 2), (ncon, 1)],
                                strict=True):
            assert all(part.shape == (128, 1, *shape) for part in parts)
            fields.append(np.concatenate(parts)[:nenv, 0])
        actual = conveyor.ConveyorResult(*fields[:4], fields[4][..., 0])
        _check(data, iterations, actual, case)
        if previous is not None:
            np.testing.assert_array_equal(previous[:-1], actual.target[:-1])
            assert not np.array_equal(previous[-1], actual.target[-1])
        previous = actual.target


def _simulate(program, args):
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        return program.simulate_batch(*args)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv, case, iterations', CASES)
def test_nki(nenv, case, iterations):
    _exercise(nenv, case, iterations, _simulate)


@pytest.mark.compiled
@pytest.mark.parametrize('nenv, case, iterations', CASES)
def test_trn2(nenv, case, iterations, tmp_path):
    LEVEL2 = compiled.namespace()

    def launch(program, args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        neff, outputs = LEVEL2['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                               simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        stats = LEVEL2['instruction_counts'](folder)
        assert stats['TENSOR_REDUCE'] and stats['TENSOR_TENSOR']
        assert len(list((folder / 'sg00').glob('output_*-birsim.npy'))) == 5
        return outputs

    _exercise(nenv, case, iterations, launch)


@pytest.mark.simulator
def test_nki_batch_entry():
    from neuron_sim.solver.noslip.noslip_conveyor import kernel as conveyor
    from tests.support import kernel_contract_checks as _testing

    data = _inputs(129, 'shared')
    with _testing.simulator_only():
        result = conveyor.noslip_conveyor(**data, iterations=1)
    _check(data, 1, result, 'batch')


@pytest.mark.simulator
def test_nki_reject_reversed_drive(monkeypatch):
    from neuron_sim.solver.noslip.noslip_conveyor import kernel as conveyor

    transport = conveyor._transport

    def reversed_drive(cx, *args):
        target = transport(cx, *args)
        cx.issue('neg', target, target)
        return target

    monkeypatch.setattr(conveyor, '_transport', reversed_drive)
    with pytest.raises(AssertionError, match='impulse'):
        _exercise(1, 'drive', 1, _simulate)
