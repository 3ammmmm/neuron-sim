"""Exact disk cases and an independent dense contact-space sweep.

Run the same contact tensors through NKI and scheduled trn2 BIR.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.noslip.noslip_sweep.reference import noslip_sweep
from neuron_sim.solver.noslip.noslip_sweep.reference import noslip_sweep as reference
from tests.support import compiled
from tests.support.chip_probe import resources
from tests.support.fixtures import assert_fields

BOUND = 16 * np.finfo(np.float32).eps


def _run(qvel, normal, jacobian, response, friction, seed, valid, rounds):
    inputs = qvel, normal, jacobian, response, friction, seed, valid
    originals = [value.copy() for value in inputs]
    with np.errstate(invalid="raise", divide="raise", over="raise"):
        result = noslip_sweep(*inputs, rounds)
    for value, original in zip(inputs, originals, strict=True):
        np.testing.assert_array_equal(value, original)
    for value, template in zip(result, (seed, seed, qvel, valid), strict=True):
        assert value.shape == template.shape
        assert value.dtype == template.dtype
    return result


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "speed,normal,mu,warm,valid,rounds,change,total,exit_speed,active",
    [
        ((0, 0), 2, 1, (0, 0), True, 1, (0, 0), (0, 0), (0, 0), True),
        ((1, -2), 6, .5, (0, 0), True, 1, (-1, 2), (-1, 2), (0, 0), True),
        ((6, -8), 10, .5, (0, 0), True, 1, (-3, 4), (-3, 4), (3, -4), True),
        ((-3, 4), 5, 1, (0, 0), True, 2, (3, -4), (3, -4), (0, 0), True),
        ((-2, 0), 2, 1, (1, 0), True, 3, (1, 0), (2, 0), (-1, 0), True),
        ((4, 0), 2, 1, (2, 0), True, 1, (-4, 0), (-2, 0), (0, 0), True),
        ((1, -1), 4, 1, (1, -1), True, 2, (-1, 1), (0, 0), (0, 0), True),
        ((0, 0), 1, 1, (0, 3), True, 1, (0, -2), (0, 1), (0, -2), True),
        ((1, 2), 0, 1, (1, 0), True, 2, (-1, 0), (0, 0), (0, 2), False),
        ((1, 2), 3, 0, (0, 2), True, 2, (0, -2), (0, 0), (1, 0), False),
        ((1, 2), 3, 1, (1, 2), False, 2, (0, 0), (0, 0), (1, 2), False),
        ((1, 2), 1, 1, (2, 3), True, 0, (0, 0), (2, 3), (1, 2), False),
    ],
)
def test_reference_disk(dtype, speed, normal, mu, warm, valid, rounds, change, total, exit_speed, active):
    identity = np.eye(2, dtype=dtype)[None, None]
    result = _run(np.array([speed], dtype), np.array([[normal]], dtype), identity, identity,
                  np.array([[mu]], dtype), np.array([[warm]], dtype), np.array([[valid]]), rounds)
    for actual, expected in zip(result, ([[change]], [[total]], [exit_speed], [[active]]), strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("reverse", [False, True])
def test_reference_shared_velocity(dtype, reverse):
    jacobian = np.array([[[[1, 0, 0], [0, 1, 0]], [[1, 0, 0], [0, 0, 1]]]], dtype)
    normal = np.array([[1, 4]], dtype)
    if reverse:
        jacobian = jacobian[:, ::-1]
        normal = normal[:, ::-1]
    delta, total, velocity, active = _run(
        np.array([[3, 0, 0]], dtype), normal, jacobian, jacobian.swapaxes(-1, -2),
        np.ones_like(normal), np.zeros((1, 2, 2), dtype), normal > 0, 1,
    )
    np.testing.assert_array_equal(total, [[[-3, 0], [0, 0]]] if reverse else [[[-1, 0], [-2, 0]]])
    np.testing.assert_array_equal(delta, total)
    np.testing.assert_array_equal(velocity, [[0, 0, 0]])
    np.testing.assert_array_equal(active, [[True, True]])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_coupled_tangents(dtype):
    jacobian = np.array([[[[1, 0, 0], [0, 1, 0]]]], dtype)
    response = np.array([[[[4, 2], [2, 2], [-1, 3]]]], dtype)
    normal = np.array([[5]], dtype)
    delta, total, velocity, active = _run(
        np.array([[4, 0, 1]], dtype), normal, jacobian, response, np.ones_like(normal),
        np.array([[[1, 0]]], dtype), normal > 0, 1,
    )
    np.testing.assert_array_equal(delta, [[[-2, 2]]])
    np.testing.assert_array_equal(total, [[[-1, 2]]])
    np.testing.assert_array_equal(velocity, [[0, 0, 9]])
    assert active.all()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_unusable_slots(dtype):
    jacobian = np.array([[[[1, 1], [1, 1]], [[0, 0], [0, 0]], [[np.nan] * 2] * 2]], dtype)
    normal = np.ones((1, 3), dtype)
    velocity = np.array([[2, -1]], dtype)
    seed = np.ones((1, 3, 2), dtype)
    seed[:, 2] = np.nan
    delta, total, result, active = _run(velocity, normal, jacobian, jacobian.swapaxes(-1, -2),
                                        normal, seed, np.array([[True, True, False]]), 2)
    np.testing.assert_array_equal(result, velocity)
    np.testing.assert_array_equal(delta, 0)
    np.testing.assert_array_equal(total, 0)
    assert not active.any()


def _reference(qvel, normal, jacobian, response, friction, seed, valid, rounds):
    velocity, normal, jacobian, response, friction, seed = (
        value.astype(np.float64) for value in (qvel, normal, jacobian, response, friction, seed)
    )
    seed[~valid] = 0
    total = seed.copy()
    active = np.zeros_like(valid)
    for env, speed in enumerate(velocity):
        rows = jacobian[env].reshape(-1, speed.size)
        columns = response[env].transpose(1, 0, 2).reshape(speed.size, -1)
        coupling = rows @ columns
        residual = rows @ speed
        for _ in range(rounds):
            for contact in np.flatnonzero(valid[env]):
                pair = slice(2 * contact, 2 * contact + 2)
                radius = normal[env, contact] * friction[env, contact]
                active[env, contact] = radius > 0
                old = total[env, contact]
                candidate = old - np.linalg.solve(coupling[pair, pair], residual[pair])
                length = np.linalg.norm(candidate)
                if length > radius:
                    candidate *= radius / length
                residual += coupling[:, pair] @ (candidate - old)
                total[env, contact] = candidate
        speed += columns @ (total[env] - seed[env]).ravel()
    return total - seed, total, velocity, active


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv,count,rounds", [(1, 0, 3), (1, 4, 1), (7, 5, 0), (7, 5, 4), (129, 4, 2)])
def test_cross_response(dtype, nenv, count, rounds):
    rng = np.random.default_rng(700 + nenv)
    qvel = rng.normal(size=(nenv, 6)).astype(dtype)
    jacobian = rng.uniform(-.25, .25, (nenv, count, 2, 6)).astype(dtype)
    jacobian[..., :2] += np.eye(2, dtype=dtype)
    inverse = rng.uniform(-.2, .2, (nenv, 6, 6)).astype(dtype)
    inverse = inverse @ inverse.swapaxes(-1, -2) + np.eye(6, dtype=dtype)
    response = inverse[:, None] @ jacobian.swapaxes(-1, -2)
    normal = rng.uniform(.25, 2, (nenv, count)).astype(dtype)
    friction = rng.uniform(.1, 1, normal.shape).astype(dtype)
    seed = rng.uniform(-.5, .5, jacobian.shape[:-1]).astype(dtype)
    env, slot = np.indices(normal.shape)
    valid = (env + slot) % 5 != 4
    normal[env % 7 == 2] = 0
    friction[(env + slot) % 8 == 5] = 0
    inputs = qvel, normal, jacobian, response, friction, seed, valid
    result = _run(*inputs, rounds)
    expected = _reference(*inputs, rounds)
    for actual, wanted in zip(result[:2], expected[:2], strict=True):
        assert_fields({"efc_force": actual}, {"efc_force": wanted}, "solve_cg@training", dtype=dtype)
        np.testing.assert_array_equal(actual[~valid], 0)
    assert_fields({"qvel": result[2]}, {"qvel": expected[2]}, "integrate_euler", dtype=dtype)
    np.testing.assert_array_equal(result[3], expected[3])
    order = rng.permutation(nenv)
    shuffled = _run(*(value[order] for value in inputs), rounds)
    for actual, original in zip(shuffled, result, strict=True):
        np.testing.assert_array_equal(actual, original[order])


def _compiled(kernel, args, folder):
    from nki import _config

    compile_trn2 = compiled.namespace()['compile_trn2']
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
    resources(folder)
    work = folder / 'sg00'
    scheduled, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    command = [package / 'starfish/bin/walrus_driver', '-i', scheduled, '--pass=bir_sim', '--enable-birsim=true',
               '--mem-mode=physical', '--enable-check-outputs=false', f'--program-dir={folder}',
               f'--act-root-json={tables}']
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(4)]

    def replay(ports):
        for name, port in zip(kernel.reads, ports, strict=True):
            np.save(work / f'{name}.npy', port)
        for path in outputs:
            path.unlink()
        subprocess.run(command, cwd=work, check=True)
        return tuple(np.load(path) for path in outputs)

    return first, replay


def _check(actual, expected, fields, iterations):
    np.testing.assert_array_equal(actual[3], expected[3], strict=True)
    no_response = (fields['response'] == 0).all(axis=(1, 3))
    no_response |= ~fields['valid'].any(axis=1)[:, None] | (iterations == 0)
    np.testing.assert_array_equal(actual[2][no_response], expected[2][no_response])
    for index, (result, target) in enumerate(zip(actual[:3], expected[:3], strict=True)):
        assert result.shape == target.shape and result.dtype == target.dtype == np.float32
        if index < 2:
            exact = ~expected[3] | (fields['response'] == 0).all(axis=(2, 3))
            np.testing.assert_array_equal(result[exact], target[exact])
        finite = np.isfinite(target)
        np.testing.assert_array_equal(np.isfinite(result), finite)
        np.testing.assert_array_equal(result[~finite], target[~finite])
        ratio = np.zeros(target.shape, np.float64)
        values = target[finite].astype(np.float64)
        ratio[finite] = abs(result[finite] - values) / (abs(values) + 1) / BOUND
        location = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        assert ratio.max() <= 1, (location, result[location], target[location])


@pytest.fixture(scope='module', params=[pytest.param('level1', marks=pytest.mark.simulator),
                                        pytest.param('level2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.noslip.noslip_sweep import kernel as noslip_sweep

    programs = {}

    def execute(fields, iterations=2):
        nenv, nslot = fields['valid'].shape
        nv = fields['qvel'].shape[1]
        key = nv, nslot, iterations
        kernel = noslip_sweep.build(nv=nv, nslot=nslot, iterations=iterations)
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        original = {name: value.copy() for name, value in fields.items()}
        expected = reference(**fields, iterations=iterations)
        chunks = []
        for ports in kernel.batches(SimpleNamespace(nenv=nenv, **fields)):
            if request.param == 'level1':
                outputs = kernel.simulate_batch(*ports)
            elif key not in programs:
                outputs, programs[key] = _compiled(kernel, ports, tmp_path_factory.mktemp('noslip'))
            else:
                outputs = programs[key](ports)
            for output, template in zip(outputs, expected, strict=True):
                assert output.shape[:2] == (128, 1)
                assert output.dtype == (np.int32 if template.dtype == bool else np.float32)
            assert np.isin(outputs[3], (0, 1)).all()
            chunks.append(outputs)
        assert len(chunks) == (nenv + 127) // 128
        actual = tuple(np.concatenate(parts)[:nenv].reshape(target.shape).astype(target.dtype, copy=False)
                       for parts, target in zip(zip(*chunks, strict=True), expected, strict=True))
        _check(actual, expected, fields, iterations)
        for name, value in fields.items():
            np.testing.assert_array_equal(value, original[name], strict=True)
        return actual

    return execute


def _fields(nenv=1, nslot=1, nv=3):
    shape = nenv, nslot
    rows = np.broadcast_to(np.eye(2, nv, dtype=np.float32), (*shape, 2, nv)).copy()
    return dict(qvel=np.zeros((nenv, nv), 'f'), normal_impulse=np.ones(shape, 'f'), jacobian=rows,
                response=rows.swapaxes(-1, -2).copy(), friction=np.ones(shape, 'f'),
                tangent_impulse=np.zeros((*shape, 2), 'f'), valid=np.ones(shape, bool))


@pytest.mark.parametrize('speed,load,mu,seed,total', [
    ((0, 0), 1, 1, (0, 0), (0, 0)),
    ((0, 0), 1, 1, (0, 3), (0, 1)),
    ((1, -2), 3, 1, (0, 0), (-1, 2)),
    ((-3, 4), 10, .5, (0, 0), (3, -4)),
    ((6, -8), 10, .5, (0, 0), (-3, 4)),
    ((-8, -6), 2, 2.5, (0, 0), (4, 3)),
    ((-2, 0), 2, 1, (1, 0), (2, 0)),
    ((4, 0), 2, 1, (2, 0), (-2, 0)),
    ((1, -1), 4, 1, (1, -1), (0, 0)),
    ((1, 2), 0, 3, (1, -2), (0, 0)),
    ((1, 2), 3, 0, (-2, 1), (0, 0)),
    ((0, 0), 0, 0, (0, 0), (0, 0)),
])
def test_kernel_disk(run, speed, load, mu, seed, total):
    fields = _fields()
    fields['qvel'][0] = *speed, -7
    fields['normal_impulse'][:] = load
    fields['friction'][:] = mu
    fields['tangent_impulse'][:] = seed
    delta = np.subtract(total, seed)
    expected = (np.array([[delta]], 'f'), np.array([[total]], 'f'),
                np.array([[*np.add(speed, delta), -7]], 'f'), np.array([[load * mu > 0]]))
    _check(run(fields), expected, fields, 2)


@pytest.mark.parametrize('reverse', [False, True])
def test_kernel_shared_velocity(run, reverse):
    fields = _fields(nslot=2)
    fields['qvel'][:] = [3, 0, 0]
    fields['normal_impulse'][:] = [4, 1] if reverse else [1, 4]
    fields['jacobian'][0, 1, 1] = [0, 0, 1]
    fields['response'][:] = fields['jacobian'].swapaxes(-1, -2)
    delta, total, velocity, active = run(fields, 1)
    np.testing.assert_allclose(total, [[[-3, 0], [0, 0]]] if reverse else [[[-1, 0], [-2, 0]]], atol=BOUND)
    np.testing.assert_array_equal(delta, total)
    np.testing.assert_allclose(velocity, 0, atol=BOUND)
    assert active.all()


def test_coupled_response(run):
    fields = _fields()
    fields['qvel'][:] = [4, 0, 1]
    fields['response'][:] = [[4, 2], [2, 2], [-1, 3]]
    fields['normal_impulse'][:] = 5
    fields['tangent_impulse'][:] = [1, 0]
    delta, total, velocity, active = run(fields)
    np.testing.assert_array_equal(delta, [[[-2, 2]]])
    np.testing.assert_array_equal(total, [[[-1, 2]]])
    np.testing.assert_array_equal(velocity, [[0, 0, 9]])
    assert active.all()


@pytest.mark.parametrize('iterations', [0, 2])
def test_unusable(run, iterations):
    fields = _fields(7, 3)
    fields['qvel'][:] = [1, -2, 3]
    fields['tangent_impulse'][:] = [4, -5]
    fields['jacobian'][:, 0] = 1
    fields['response'][:, 0] = 1
    fields['response'][:, 1] = 0
    fields['valid'][:, 2] = False
    for name in ('jacobian', 'response', 'tangent_impulse', 'normal_impulse', 'friction'):
        fields[name][:, 2] = np.nan
    delta, total, velocity, active = run(fields, iterations)
    np.testing.assert_array_equal(velocity, fields['qvel'])
    assert not (active.any() or delta.any() or total.any())


def test_bad_environments(run):
    fields = _fields(7)
    fields['qvel'][:, 0] = [1, np.nan, 2, 3, 4, 5, -1]
    fields['qvel'][3:5, 2] = [np.inf, -np.inf]
    fields['valid'][3:5] = False
    with np.errstate(invalid='ignore'):
        velocity = run(fields)[2]
    np.testing.assert_array_equal(np.flatnonzero(~np.isfinite(velocity).all(axis=1)), [1, 3, 4])


def _mixed(nenv):
    fields = _fields(nenv, 3, 4)
    rng = np.random.default_rng(107 + nenv)
    rows = fields['jacobian']
    rows += rng.uniform(-.25, .25, rows.shape).astype('f')
    matrix = rng.uniform(-.2, .2, (nenv, 4, 4)).astype('f')
    inverse = matrix @ matrix.swapaxes(-1, -2) + np.eye(4, dtype='f')
    fields['response'][:] = inverse[:, None] @ rows.swapaxes(-1, -2)
    for name, low, high in [('normal_impulse', .1, 2), ('friction', .1, 1),
                            ('qvel', -2, 2), ('tangent_impulse', -.5, .5)]:
        fields[name][:] = rng.uniform(low, high, fields[name].shape)
    fields['valid'][1::5, 0] = False
    fields['normal_impulse'][2::7, 1] = 0
    fields['friction'][3::8, 2] = 0
    return fields


@pytest.mark.parametrize('nenv,iterations', [(7, 0), (1, 2), (7, 2), (129, 2), (7, 4)])
def test_dense(run, nenv, iterations):
    fields = _mixed(nenv)
    actual = run(fields, iterations)
    if iterations:
        assert not np.array_equal(actual[2], reference(**fields, iterations=1)[2])
    else:
        np.testing.assert_array_equal(actual[1], np.where(fields['valid'][..., None], fields['tangent_impulse'], 0))


def test_tail_isolation(run):
    fields = _mixed(129)
    before = run(fields)
    fields['normal_impulse'][-1] = 0
    after = run(fields)
    for old, new in zip(before, after, strict=True):
        np.testing.assert_array_equal(old[:-1], new[:-1])
        assert np.any(old[-1] != new[-1])


@pytest.mark.simulator
def test_level1_array_interface():
    from neuron_sim.solver.noslip.noslip_sweep import kernel as noslip_sweep

    fields = _mixed(129)
    result = noslip_sweep.noslip_sweep(**fields, iterations=2)
    _check(result, reference(**fields, iterations=2), fields, 2)
    empty = _fields(7, 0)
    for actual, expected in zip(noslip_sweep.noslip_sweep(**empty, iterations=2),
                                reference(**empty, iterations=2), strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize('nenv', [7, 129])
def test_frame_switch(run, nenv):
    fields = _mixed(nenv)
    _, seed, velocity, active = run(fields)
    fields.update(qvel=velocity, tangent_impulse=seed)
    fields['normal_impulse'][:, 0] = 0
    fields['valid'][:, 1] = False
    fields['friction'][:, 2] = 1
    delta, total, velocity, next_active = run(fields)
    assert np.any(active != next_active)
    np.testing.assert_array_equal(delta[:, 0], -seed[:, 0])
    np.testing.assert_array_equal(delta[:, 1], 0)
    fields.update(qvel=velocity, tangent_impulse=total)
    fields['normal_impulse'][:] = 1
    fields['valid'][:] = True
    assert run(fields)[3].all()
