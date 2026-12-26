"""Independent serial replay of colored point contacts, then the same runtime contact graphs on both NKI backends."""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.pgs.pgs_color_sweep import reference as sweep
from neuron_sim.solver.pgs.pgs_color_sweep.reference import pgs_color_sweep
from tests.constraint.core.test_efc_jac import compile_program


def _scene(dtype, pairs, nenv=1):
    count = len(pairs)
    shape = (nenv, count)
    cvel = np.zeros((nenv, 6, 6), dtype=dtype)
    mass = np.ones((nenv, 6), dtype=dtype)
    mass[:, [0, 5]] = 0
    inertia = mass[..., None, None] * np.eye(3, dtype=dtype)
    bodies = np.tile(np.array(pairs, dtype=int).reshape(count, 2), (nenv, 1, 1))
    arm = np.zeros((*shape, 2, 3), dtype=dtype)
    frame = np.tile(np.eye(3, dtype=dtype), (*shape, 1, 1))
    return cvel, mass, inertia, bodies, arm, frame, np.ones(shape, bool), np.full(shape, .5, dtype)


def _replay(cvel, mass, inertia, bodies, arm, frame, valid, friction, iterations):
    inverse = np.zeros((cvel.size, cvel.size))
    for body, value in enumerate(mass):
        offset = 6 * body
        inverse[offset:offset + 3, offset:offset + 3] = inertia[body]
        inverse[offset + 3:offset + 6, offset + 3:offset + 6] = np.eye(3) * value
    jac = np.zeros((len(valid), 3, cvel.size))
    for slot in np.flatnonzero(valid):
        for side, body in enumerate(bodies[slot]):
            offset = 6 * body
            left, mid, right = arm[slot, side]
            skew = np.array([[0, -right, mid], [right, 0, -left], [-mid, left, 0]])
            basis = frame[slot] * (2 * side - 1)
            jac[slot, :, offset:offset + 3] = -basis @ skew
            jac[slot, :, offset + 3:offset + 6] = basis
    response = inverse @ jac.transpose(0, 2, 1)
    diag = np.diagonal(jac @ response, axis1=1, axis2=2)
    active = valid & (diag > 0).all(axis=1)
    color = np.full(len(valid), -1)
    dynamic = set(np.flatnonzero(inverse.any(axis=1)) // 6)
    for slot in np.flatnonzero(active):
        neighbors = {color[prev] for prev in range(slot) if dynamic.intersection(bodies[slot], bodies[prev])}
        color[slot] = min(set(range(len(valid))) - neighbors)

    velocity = cvel.flatten()
    impulse = np.zeros((len(valid), 3))
    order = sorted(np.flatnonzero(active), key=color.__getitem__)
    for _ in range(iterations):
        for slot in order:
            old = impulse[slot].copy()
            normal = max(0., old[0] - jac[slot, 0] @ velocity / diag[slot, 0])
            velocity += response[slot, :, 0] * (normal - old[0])
            tangent = old[1:] - (jac[slot, 1:] @ velocity) / diag[slot, 1:]
            radius = friction[slot] * normal
            length = np.linalg.norm(tangent)
            if length > radius:
                tangent *= radius / length
            velocity += response[slot, :, 1:] @ (tangent - old[1:])
            impulse[slot] = normal, *tangent
    return color, impulse, velocity.reshape(cvel.shape), active


def _ratio(actual, expected, dtype):
    assert actual.dtype == dtype
    bound = 16 * np.finfo(dtype).eps * (1 + np.abs(expected))
    ratio = np.max(np.abs(actual - expected) / bound, initial=0.)
    assert ratio <= 1, ratio
    return ratio


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('pairs, colors', [
    ([(0, 1), (1, 2), (2, 3), (3, 4)], [0, 1, 0, 1]),
    ([(0, 1), (1, 2), (3, 1), (1, 4)], [0, 1, 2, 3]),
    ([(1, 2), (2, 3), (3, 1)], [0, 1, 2]),
    ([(1, 2), (2, 3), (3, 4), (4, 1)], [0, 1, 0, 1]),
    ([(0, 1), (2, 0), (0, 3), (0, 5)], [0, 0, 0, -1]),
    ([(1, 2), (2, 1), (3, 4), (1, 4)], [0, 1, 0, 2]),
    ([], []),
])
def test_first_fit(dtype, pairs, colors):
    args = _scene(dtype, pairs)
    result = sweep.pgs_color_sweep(*args, 3)
    np.testing.assert_array_equal(result.color[0], colors)
    np.testing.assert_array_equal(result.active[0], np.asarray(colors) >= 0)
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.cvel, args[0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_cross_color_velocity(dtype):
    args = _scene(dtype, [(0, 1), (1, 2), (2, 3)])
    args[0][0, :, 3] = [4, 0, 2, 0, 0, 0]
    result = sweep.pgs_color_sweep(*args, 1)
    np.testing.assert_array_equal(result.color, [[0, 1, 0]])
    np.testing.assert_array_equal(result.impulse[0, :, 0], [4, 1.5, 1])
    np.testing.assert_array_equal(result.cvel[0, :, 3], [4, 2.5, 2.5, 1, 0, 0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_disk_and_prescribed_velocity(dtype):
    args = _scene(dtype, [(0, 1), (0, 2), (0, 3)])
    args[0][0, 0, 3:] = [10, 6, 8]
    args[0][0, 3, 3] = 11
    args[-1][0, 1] = 0
    result = sweep.pgs_color_sweep(*args, 1)
    np.testing.assert_array_equal(result.impulse[0], [[10, 3, 4], [10, 0, 0], [0, 0, 0]])
    np.testing.assert_array_equal(result.cvel[0, 0], args[0][0, 0])
    np.testing.assert_array_equal(result.cvel[0, 1, 3:], [10, 3, 4])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_rotation_only_shared_body(dtype):
    args = _scene(dtype, [(1, 2), (1, 3), (1, 0), (2, 4)])
    args[1][0, 1] = 0
    args[4][0, :, 0, 1] = 1
    args[0][0, 1, 2] = -2
    result = sweep.pgs_color_sweep(*args, 1)
    np.testing.assert_array_equal(result.color, [[0, 1, -1, 1]])
    np.testing.assert_array_equal(result.impulse[0, :, 0], np.array([1, .5, 0, 1 / 3], dtype))
    assert result.cvel[0, 1, 2] == -.5


def _mixed(dtype, nenv):
    args = _scene(dtype, [(0, 1), (1, 2), (2, 3), (4, 0), (3, 4), (0, 5), (2, 4)], nenv)
    cvel, mass, inertia, bodies, arm, frame, valid, friction = args
    rng = np.random.default_rng(6701)
    cvel[:] = rng.uniform(-.6, .6, cvel.shape)
    cvel[:, 0, 3] += .75
    mass[:, 2] = .75
    inertia[:] = mass[..., None, None] * np.array([[1, .25, 0], [.25, .75, -.125], [0, -.125, .5]], dtype)
    arm[:] = rng.uniform(-.4, .4, arm.shape)
    frame[:, 1] = [[.6, .8, 0], [-.8, .6, 0], [0, 0, 1]]
    frame[:, 4] = np.roll(frame[:, 4], 1, axis=1)
    friction[:] = rng.uniform(.1, .65, valid.shape)
    valid[1::3, 1] = False
    valid[2::7] = False
    bodies[~valid] = -99
    frame[~valid] = arm[~valid] = friction[~valid] = np.nan
    return args


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 2, 5])
def test_serial_replay(dtype, nenv, iterations):
    args = _mixed(dtype, nenv)
    for array in args:
        array.flags.writeable = False
    result = sweep.pgs_color_sweep(*args, iterations)
    reference = [array.astype(float) if array.dtype.kind == 'f' else array for array in args]
    expected = [_replay(*scene, iterations) for scene in zip(*reference, strict=True)]
    color, impulse, velocity, active = map(np.stack, zip(*expected, strict=True))
    np.testing.assert_array_equal(result.color, color)
    np.testing.assert_array_equal(result.active, active)
    np.testing.assert_array_equal(result.impulse[~active], 0)
    np.testing.assert_array_equal(result.cvel[:, [0, 5]], args[0][:, [0, 5]])
    np.testing.assert_array_equal(result.cvel[~active.any(axis=1)], args[0][~active.any(axis=1)])
    for env in range(nenv):
        for number in np.unique(color[env, active[env]]):
            bodies = args[3][env, result.color[env] == number].ravel()
            moving = bodies[args[1][env, bodies] > 0]
            assert len(set(moving)) == len(moving)
    _ratio(result.impulse, impulse, dtype)
    _ratio(result.cvel, velocity, dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shuffled_batches(dtype, monkeypatch):
    args = _mixed(dtype, 7)
    expected = sweep.pgs_color_sweep(*args, 4)
    original = sweep._batches

    def shuffled(*inputs):
        rng = np.random.default_rng(6712)
        return [rng.permutation(batch) for batch in original(*inputs)]

    monkeypatch.setattr(sweep, '_batches', shuffled)
    for actual, baseline in zip(sweep.pgs_color_sweep(*args, 4), expected, strict=True):
        np.testing.assert_array_equal(actual, baseline)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_negative_iterations(dtype):
    with pytest.raises(ValueError, match='iterations'):
        sweep.pgs_color_sweep(*_scene(dtype, []), -1)


CASES = [
    ('chain', 1, 1), ('odd', 7, 2), ('even', 7, 1), ('fixed', 7, 1),
    ('star', 7, 0), ('rotation', 7, 1), ('swap', 7, 2), ('mixed', 129, 2),
]
GRAPHS = {
    'chain': [(0, 1), (1, 2), (2, 3)],
    'odd': [(1, 2), (2, 3), (3, 1)],
    'even': [(1, 2), (2, 3), (3, 4), (4, 1)],
    'fixed': [(0, 1), (2, 0), (0, 3), (0, 4)],
    'star': [(0, 1), (1, 2), (3, 1), (1, 4)],
    'rotation': [(1, 0), (2, 1), (0, 1)],
    'swap': [(1, 2), (2, 1), (3, 4), (1, 4)],
    'mixed': [(1, 2), (2, 3), (3, 4), (4, 1)],
}


def _kernel_scene(name, nenv):
    rng = np.random.default_rng(167)
    pairs = GRAPHS[name]
    shape = (nenv, len(pairs))
    velocity = rng.normal(size=(nenv, 5, 6)).astype(np.float32)
    mass = rng.uniform(.4, 1.5, (nenv, 5)).astype(np.float32)
    mass[:, 0] = 0
    identity = np.eye(3, dtype=np.float32)
    inertia = mass[..., None, None] * (identity + np.float32(.125))
    ids = np.tile(np.array(pairs, np.int32), (nenv, 1, 1))
    arm = rng.uniform(-.5, .5, (*shape, 2, 3)).astype(np.float32)
    frame = np.tile(identity, (*shape, 1, 1))
    valid = np.ones(shape, bool)
    friction = rng.uniform(0, 1, shape).astype(np.float32)
    if name == 'chain':
        velocity.fill(0)
        velocity[0, :, 3] = [4, 0, 2, 0, 0]
        mass[:, 1:] = 1
        arm.fill(0)
    elif name == 'fixed':
        mass[:, 4] = 0
        inertia[:, 4] = 0
        velocity[0, 0, 3:] = [10, 6, 8]
        velocity[0, 1:] = 0
        mass[0, 1:4] = 1
        arm[0] = 0
        friction[0] = [.5, .5, 0, 1]
    elif name == 'rotation':
        mass[:, 1] = 0
        arm[0, 0, 0] = 0
        arm[1, 0, 0] = [1, 0, 0]
    elif name == 'mixed':
        ids[1::2] = GRAPHS['star']
        ids[2::4] = GRAPHS['fixed']
        valid[3::5, 1] = False
        valid[7] = False
        ids[~valid] = [-9, 999]
        arm[~valid] = np.nan
        frame[::3] = identity[[1, 2, 0]]
        ids[-1] = GRAPHS['swap']
        valid[-1] = True
        arm[-1] = .125
    return SimpleNamespace(nenv=nenv, cvel=velocity, inv_mass=mass, inv_inertia=inertia, body_id=ids,
                           arm=arm, frame=frame, valid=valid, friction=friction)


def _check(data, iterations, outputs):
    from neuron_sim.solver.pgs.pgs_color_sweep import kernel as sweep

    expected = pgs_color_sweep(*(getattr(data, field) for field in sweep.BINDING.reads), iterations)
    color, impulse, velocity, active = outputs
    np.testing.assert_array_equal(color, expected.color)
    np.testing.assert_array_equal(active, expected.active)
    np.testing.assert_array_equal(impulse[~expected.active].view(np.uint32), 0)
    fixed = (data.inv_mass == 0) & ~data.inv_inertia.any(axis=(-2, -1))
    fixed[~expected.active.any(axis=1)] = True
    np.testing.assert_array_equal(velocity[fixed].view(np.uint32), data.cvel[fixed].view(np.uint32))
    for field, actual, reference in (('impulse', impulse, expected.impulse), ('cvel', velocity, expected.cvel)):
        assert actual.dtype == reference.dtype == np.float32
        error = np.abs(actual.astype(np.float64) - reference)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(reference.astype(np.float64))))
        assert ratio.max() <= 1, field
    return color, impulse


def _run(kernel, data, iterations, folder):
    from tests.support import kernel_contract_checks as _testing

    batches = []
    for index, args in enumerate(kernel.batches(data)):
        if folder is None:
            with _testing.simulator_only():
                outputs = kernel.simulate_batch(*args)
                if index == 1:
                    for array in args:
                        array[1:] = 0
                    padded = kernel.simulate_batch(*args)
                    for original, changed in zip(outputs, padded, strict=True):
                        np.testing.assert_array_equal(original[0].view(np.uint32), changed[0].view(np.uint32))
        else:
            path = folder / str(index)
            path.mkdir(parents=True)
            outputs, seconds, counts = compile_program(kernel, args, path)
            assert counts['TENSOR_TENSOR'] > 0
        assert len(outputs) == 4
        assert [item.dtype for item in outputs] == [np.int32, np.float32, np.float32, np.int32]
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    shapes = (data.valid.shape, (*data.valid.shape, 3), data.cvel.shape, data.valid.shape)
    actual = [np.concatenate(parts)[:data.nenv].reshape(shape)
              for parts, shape in zip(zip(*batches, strict=True), shapes, strict=True)]
    return _check(data, iterations, actual)


def _exercise(name, nenv, iterations, folder=None):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.pgs.pgs_color_sweep import kernel as sweep

    data = _kernel_scene(name, nenv)
    kernel = sweep.build(nbody=data.cvel.shape[1], nslot=data.valid.shape[1], iterations=iterations)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    color, impulse = _run(kernel, data, iterations, folder)
    if name == 'chain':
        np.testing.assert_array_equal(color[0], [0, 1, 0])
        assert abs(impulse[0, 1, 0] - 1.5) <= 16 * np.finfo(np.float32).eps * 2.5
    elif name == 'fixed':
        np.testing.assert_array_equal(color[0], [0, 0, 0, -1])
        assert np.all(impulse[0, 0] > 0)
        np.testing.assert_array_equal(impulse[0, 2, 1:], 0)
    elif name == 'star':
        np.testing.assert_array_equal(color[0], [0, 1, 2, 3])
        np.testing.assert_array_equal(impulse, 0)
    elif name == 'swap':
        np.testing.assert_array_equal(color[0], [0, 1, 0, 2])
        data.body_id[:] = GRAPHS['star']
        data.valid[1::2, 0] = False
        changed, _ = _run(kernel, data, iterations, None if folder is None else folder / 'changed')
        np.testing.assert_array_equal(changed[:2], [[0, 1, 2, 3], [-1, 0, 1, 2]])
    elif name == 'mixed':
        np.testing.assert_array_equal(color[-1], [0, 1, 0, 2])


@pytest.mark.simulator
@pytest.mark.parametrize('name,nenv,iterations', CASES)
def test_nki(name, nenv, iterations):
    _exercise(name, nenv, iterations)


@pytest.mark.compiled
@pytest.mark.parametrize('name,nenv,iterations', CASES)
def test_compiler(tmp_path, name, nenv, iterations):
    _exercise(name, nenv, iterations, tmp_path)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('backend', ['nki', 'compiler'])
def test_empty_slots(tmp_path, backend):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.pgs.pgs_color_sweep import kernel as sweep

    kernel = sweep.build(nbody=5, nslot=0, iterations=2)
    assert kernel.output_names == ('cvel',)
    data = _kernel_scene('chain', 1)
    for field in sweep.BINDING.reads[3:]:
        setattr(data, field, getattr(data, field)[:, :0])
    args, = kernel.batches(data)
    if backend == 'nki':
        with _testing.simulator_only():
            result = kernel.simulate_batch(*args)
    else:
        result, _, _ = compile_program(kernel, args, tmp_path)
    expected = pgs_color_sweep(*(getattr(data, field) for field in sweep.BINDING.reads), 2)
    assert not (expected.color.size or expected.impulse.size or expected.active.size)
    np.testing.assert_array_equal(result[:1, 0].view(np.uint32), expected.cvel.view(np.uint32))


@pytest.mark.simulator
def test_nki_missing_commit(monkeypatch):
    from neuron_sim.solver.pgs.pgs_color_sweep import kernel as sweep

    monkeypatch.setattr(sweep, '_commit', lambda *args: None)
    with pytest.raises(AssertionError, match='impulse'):
        _exercise('chain', 1, 1)
