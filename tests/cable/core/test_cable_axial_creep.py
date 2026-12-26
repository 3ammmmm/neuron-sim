"""Closed-form checks for irreversible cable extension and support loads.

Independent reference and device histories, including the tail physical batch.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.cable.core.cable_axial_creep.reference import run
from neuron_sim.cable.core.cable_axial_creep.reference import run as reference
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def check(actual, expected, dtype, scale=None):
    expected = np.asarray(expected, dtype=float)
    assert actual.dtype == dtype and actual.shape == expected.shape
    if scale is None:
        scale = np.abs(expected)
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + scale))
    assert np.max(ratio) <= 1, ratio


def line(length, dtype):
    return np.array([[[0, 0, 0], [length, 0, 0]]], dtype=dtype)


@pytest.mark.parametrize(('spring', 'rate'), [(4, 0.125), (2, 1), (0, 1), (4, 0)])
def test_sustained_stretch(dtype, spring, rate):
    history = np.array([[0.5]], dtype=dtype)
    elapsed = 0
    for step in (0, 0.03125, 0.125, 0.5, 1, 32):
        previous = history.copy()
        result = run(line(3, dtype), [[0, 1]], 1, spring, rate, history, step, fixed=True)
        np.testing.assert_array_equal(history, previous)
        check(result.trial_tension, [[1.5 * spring * math.exp(-spring * rate * elapsed)]], dtype)
        elapsed += step
        residual = 1.5 * math.exp(-spring * rate * elapsed)
        check(result.permanent_extension, [[2 - residual]], dtype)
        check(result.rest_length, [[3 - residual]], dtype)
        check(result.tension, [[spring * residual]], dtype)
        assert np.all(result.permanent_extension >= previous)
        if not step or not spring or not rate:
            np.testing.assert_array_equal(result.permanent_extension, previous, strict=True)
        history = result.permanent_extension


def test_constant_mean_load(dtype):
    """Hold each length for one half-life: mean tension = 2/log(2)."""
    history = 0
    for index in range(5):
        result = run(line(3 + index, dtype), [[0, 1]], 1, 2, 0.5, history, dtype(math.log(2)))
        check(result.trial_tension, [[4]], dtype)
        check(result.tension, [[2]], dtype)
        check(result.permanent_extension, [[index + 1]], dtype)
        history = result.permanent_extension


@pytest.mark.parametrize('length', [0, 0.75, 1.5, 2])
def test_unload_reload(dtype, length):
    loaded = run(line(3, dtype), [[0, 1]], 1, 2, 0.5, 0, dtype(math.log(2)))
    check(loaded.permanent_extension, [[1]], dtype)
    released = run(line(length, dtype), [[0, 1]], 1, 2, 0.5, loaded.permanent_extension, 8, fixed=True)
    np.testing.assert_array_equal(released.permanent_extension, loaded.permanent_extension, strict=True)
    for field in (released.trial_tension, released.tension, released.node_force, released.reaction):
        np.testing.assert_array_equal(field, 0)
    reload = run(line(2.5, dtype), [[0, 1]], 1, 2, 0.5, released.permanent_extension, 0.5)
    check(reload.trial_tension, [[1]], dtype)
    check(reload.tension, [[math.exp(-0.5)]], dtype)
    check(reload.permanent_extension, [[1.5 - 0.5 * math.exp(-0.5)]], dtype)


def test_disable_resume(dtype):
    history = np.array([[0.75]], dtype=dtype)
    off = run(line(4, dtype), [[0, 1]], 1, 4, 0.5, history, 100, edge_valid=False, fixed=True)
    np.testing.assert_array_equal(off.permanent_extension, history, strict=True)
    np.testing.assert_array_equal(off.rest_length, [[1.75]])
    for field in (off.trial_tension, off.tension, off.node_force, off.reaction):
        np.testing.assert_array_equal(field, 0)
    on = run(line(4, dtype), [[0, 1]], 1, 4, 0.5, off.permanent_extension, 0.25)
    check(on.tension, [[9 * math.exp(-0.5)]], dtype)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_support(dtype, nenv):
    sample = np.arange(nenv)
    size = 1 + sample[:, None] / 256
    position = (size[..., None] * np.array([[0, 0, 0], [3, 4, 0], [3, 1, 4]])).astype(dtype)
    history = np.column_stack((sample / 128, 0.25 + sample / 256)).astype(dtype)
    enabled = np.column_stack((sample % 3 != 1, sample % 5 != 2))
    fixed = np.column_stack((sample % 2 == 0, sample % 3 == 0, sample % 2 == 1))
    step = (size / 4).astype(dtype)
    result = run(position, [[0, 1], [1, 2]], [2, 3], [2, 1], [0.25, 1], history, step, enabled, fixed)

    lengths = np.repeat(5 * size, 2, axis=1)
    initial = history.astype(float) + [2, 3]
    trial = (lengths - initial) * [2, 1] * enabled
    tension = trial * np.exp(-step.astype(float) * [0.5, 1])
    rest = np.where(enabled, lengths - tension / [2, 1], initial)
    check(result.length, lengths, dtype)
    check(result.trial_tension, trial, dtype)
    check(result.tension, tension, dtype)
    check(result.rest_length, rest, dtype)
    check(result.permanent_extension, rest - [2, 3], dtype)
    np.testing.assert_array_equal(result.permanent_extension[~enabled], history[~enabled], strict=True)
    np.testing.assert_array_equal(result.tension[~enabled], 0)
    first = tension[:, :1] * [0.6, 0.8, 0]
    second = tension[:, 1:] * [0, -0.6, 0.8]
    force = np.stack((first, second - first, -second), axis=1)
    scale = np.stack((abs(first), abs(first) + abs(second), abs(second)), axis=1)
    check(result.node_force, force, dtype, scale)
    check(result.reaction, -force * fixed[..., None], dtype, scale * fixed[..., None])
    np.testing.assert_array_equal(result.reaction[fixed], -result.node_force[fixed], strict=True)
    np.testing.assert_array_equal(result.reaction[~fixed], 0)


@pytest.fixture
def compiler(monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    return compiled.fresh()


def _compiled(compiler, folder, kernel, data):
    from neuron_sim.cable.core.cable_axial_creep import kernel as creep

    batches = []
    for index, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        stats = compiler.instruction_counts(artifacts)
        assert Path(neff).stat().st_size and stats['TENSOR_TENSOR'] > 0
        for name, output in zip(kernel.writes, outputs, strict=True):
            tail = data.position.shape[1:] if name in ('node_force', 'reaction') else (data.stiffness.shape[1], 1)
            assert output.shape == (128, 1, *tail) and output.dtype == np.float32
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    arrays = [np.concatenate(parts)[:data.nenv, 0] for parts in zip(*batches, strict=True)]
    return creep.CableAxialCreep(*(array[..., 0] for array in arrays[:5]), *arrays[5:])


def _check(actual, expected, data, edges, step):
    start, end = edges.T
    delta = data.position[:, end] - data.position[:, start]
    length = expected.length[..., None]
    unit = np.divide(delta, length, out=np.zeros_like(delta), where=length > 0)
    terms = np.abs(unit * expected.tension[..., None]).astype(float)
    load_scale = np.zeros_like(data.position, dtype=float)
    for index, pair in enumerate(edges):
        for node in pair:
            load_scale[:, node] += terms[:, index]
    for name in expected._fields:
        value, target = getattr(actual, name), getattr(expected, name)
        assert value.dtype == target.dtype == np.float32 and value.shape == target.shape
        assert np.isfinite(value).all() and np.isfinite(target).all()
        bound = 16 * float(np.finfo(np.float32).eps) * (1 + np.abs(target.astype(float)))
        if name in ('node_force', 'reaction'):
            bound = 16 * float(np.finfo(np.float32).eps) * step * (1 + load_scale)
        ratio = np.abs(value.astype(float) - target) / bound
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[worst] <= 1, (name, worst, value[worst], target[worst])
    frozen = (expected.trial_tension == 0) | (data.dt == 0) | (data.creep_rate == 0)
    np.testing.assert_array_equal(actual.permanent_extension[frozen], data.permanent_extension[frozen])
    np.testing.assert_array_equal(actual.tension[expected.trial_tension == 0], 0)
    np.testing.assert_array_equal(actual.reaction[~data.fixed], 0)
    np.testing.assert_array_equal(actual.reaction[data.fixed], -actual.node_force[data.fixed])


_CASES = [
    ('sustained', 1, (3., 3., 3.)),
    ('reload', 7, (3., 0.5, 3.5)),
    ('disabled', 7, (2., 4., 2.5)),
    ('slack', 1, (0., 0.75, 2.)),
    ('short', 7, (2.5, 2.5)),
    ('shared', 129, (1., 1.25, 0.875)),
]


def _trajectory(case, nenv, scales, compiler=None, folder=None):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.cable.core.cable_axial_creep import kernel as creep

    sample = np.arange(nenv, dtype=np.float32)[:, None]
    if case == 'shared':
        edges = np.array([[0, 1], [1, 2], [3, 1], [1, 4], [4, 4]])
        base = np.array([[0, 0, 0], [2, 1, 1], [1, 3, -1], [3, -1, 1], [1, 1, 3]], np.float32)
        material = ([1, 1.5, 0.75, 1, 2], [2, 1, 3, 0, 4], [0.25, 0, 0.5, 1, 2])
    else:
        edges = np.array([[0, 1]])
        base = np.array([[0, 0, 0], [1, 0, 0]], np.float32)
        material = (1, 2, 0.5)
    shape = (nenv, len(edges))
    rest, spring, rate = (np.broadcast_to(np.asarray(value, np.float32), shape) for value in material)
    history = np.broadcast_to(sample / 1024, shape).copy()
    expected_history = history.copy()
    fixed = (sample + np.arange(len(base))) % 3 == 1
    kernel = creep.build(edges, len(base))
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    for step, scale in enumerate(scales, 1):
        position = base * (scale + sample[:, :, None] / 512)
        valid = np.ones(shape, bool)
        if case == 'disabled' and step == 2:
            valid[:] = False
        if case == 'shared':
            valid[:, 2] = sample[:, 0] % 4 != step
        dt = np.full(shape, 0.375, np.float32)
        if case == 'short':
            dt[:, 0] = [0, 1e-8, 1e-5, 0.125, 0.25, 10, 90]
        data = SimpleNamespace(nenv=nenv, position=position, reference_length=rest, stiffness=spring,
                               creep_rate=rate, permanent_extension=history, dt=dt, edge_valid=valid, fixed=fixed)
        expected = reference(position, edges, rest, spring, rate, expected_history, dt, valid, fixed)
        if compiler is None:
            actual = creep.run(position, edges, rest, spring, rate, history, dt, valid, fixed)
        else:
            actual = _compiled(compiler, folder / str(step), kernel, data)
        _check(actual, expected, data, edges, step)
        if case == 'short':
            assert actual.permanent_extension[1, 0] > history[1, 0]
        history, expected_history = actual.permanent_extension, expected.permanent_extension


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv,scales', _CASES)
def test_nki_history(case, nenv, scales):
    _trajectory(case, nenv, scales)


@pytest.mark.compiled
@pytest.mark.parametrize('case,nenv,scales', _CASES)
def test_trn2_history(case, nenv, scales, compiler, tmp_path):
    _trajectory(case, nenv, scales, compiler, tmp_path)
