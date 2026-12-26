"""Analytic holds and scalar replay of moving, heterogeneous cables, then the kernel against the reference.

Kernel part: frame-by-frame float32 checks shared by both NKI execution levels. The compiled level runs the
lowered trn2 program, including both physical batches for 129 environments.
"""

import math

import numpy as np
import pytest

from neuron_sim.cable.core.cable_viscoelastic.reference import run
from neuron_sim.cable.core.cable_viscoelastic.reference import run as reference
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def reference_check(actual, expected, dtype, scale=None):
    expected = np.asarray(expected, dtype=float)
    assert actual.dtype == dtype and actual.shape == expected.shape
    if scale is None:
        scale = np.abs(expected)
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + scale))
    assert np.max(ratio) <= 1, ratio


def line(length, dtype):
    return np.array([[[0, 0, 0], [length, 0, 0]]], dtype=dtype)


@pytest.mark.parametrize(('spring', 'branch', 'initial'), [(2, 5, 0), (0, 3, 0.5), (4, 0, 1), (1, 4, 3)])
def test_constant_extension(dtype, spring, branch, initial):
    history = np.array([[initial]], dtype=dtype)
    elapsed = 0
    for step in (0, 0.03125, 0.125, 0.5, 1, 16):
        result = run(line(3, dtype), [[0, 1]], 1, spring, branch, 0.5, history, step)
        elapsed += step
        remaining = (2 - initial) * math.exp(-elapsed / 0.5)
        reference_check(result.internal_extension, [[2 - remaining]], dtype)
        reference_check(result.tension, [[max(0, 2 * spring + branch * remaining)]], dtype)
        history = result.internal_extension


@pytest.mark.parametrize('length', [0, 0.75, 1, 1.125])
def test_release_and_reload(dtype, length):
    with np.errstate(all='raise'):
        released = run(line(length, dtype), [[0, 1]], 1, 1, 4, 1, 2, 0.5, fixed=True)
    target = max(length - 1, 0)
    recovered = target + (2 - target) * math.exp(-0.5)
    reference_check(released.internal_extension, [[recovered]], dtype)
    np.testing.assert_array_equal(released.tangent, [[[int(length > 0), 0, 0]]])
    np.testing.assert_array_equal(released.extension, [[target]])
    for field in (released.tension, released.node_force, released.reaction):
        np.testing.assert_array_equal(field, 0)
    reload = run(line(3, dtype), [[0, 1]], 1, 1, 4, 1, released.internal_extension, 0.25)
    reference_check(reload.tension, [[2 + 4 * (2 - recovered) * math.exp(-0.25)]], dtype)


def test_disable_then_enable(dtype):
    position = line(4, dtype)
    history = np.array([[0.75]], dtype=dtype)
    result = run(position, [[0, 1]], 1, 2, 4, 1, history, 3, edge_valid=False, fixed=True)
    np.testing.assert_array_equal(result.internal_extension, history, strict=True)
    for field in (result.tangent, result.extension, result.tension, result.node_force, result.reaction):
        np.testing.assert_array_equal(field, 0)
    resumed = run(position, [[0, 1]], 1, 2, 4, 1, result.internal_extension, 0)
    np.testing.assert_array_equal(resumed.tension, [[15]])
    np.testing.assert_array_equal(resumed.internal_extension, history, strict=True)


def test_shared_support(dtype):
    position = np.array([[[0, 0, 0], [3, 0, 0], [3, 0, 2], [3, -4, 0]]], dtype=dtype)
    result = run(position, [[1, 0], [2, 1], [1, 3]], 1, [1, 2, 3], 2, 1, [1, 0, 2], 0,
                 fixed=[False, True, False, True])
    np.testing.assert_array_equal(result.tension, [[4, 4, 11]])
    np.testing.assert_array_equal(result.node_force, [[[4, 0, 0], [-4, -11, 4], [0, 0, -4], [0, 11, 0]]])
    np.testing.assert_array_equal(result.reaction, [[[0, 0, 0], [4, 11, -4], [0, 0, 0], [0, -11, 0]]])


def scalar_frame(position, edges, materials, history, steps, enabled, fixed):
    tangent = np.zeros((*history.shape, 3))
    extension = np.zeros(history.shape)
    updated = history.astype(float)
    tension = np.zeros(history.shape)
    force = np.zeros(position.shape)
    magnitude = np.zeros_like(force)
    for env, coords in enumerate(position.astype(float)):
        for index, (start, end) in enumerate(edges):
            if not enabled[env, index]:
                continue
            rest, spring, branch, tau = materials[:, index].astype(float)
            length = math.dist(coords[start], coords[end])
            stretch = max(0, length - rest)
            extension[env, index] = stretch
            old = float(history[env, index])
            new = stretch + (old - stretch) * math.exp(-float(steps[env, 0]) / tau)
            updated[env, index] = new
            load = max(0, spring * stretch + branch * (stretch - new))
            tension[env, index] = load
            if length:
                direction = (coords[end] - coords[start]) / length
                tangent[env, index] = direction
                for node, sign in ((start, 1), (end, -1)):
                    force[env, node] += sign * load * direction
                    magnitude[env, node] += abs(load * direction)
    reaction = np.zeros_like(force)
    reaction[fixed] = -force[fixed]
    return tangent, extension, updated, tension, force, reaction, magnitude


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_moving_chain(dtype, nenv):
    rng = np.random.default_rng(19019)
    edges = np.array([[2, 3], [1, 0], [2, 1], [3, 4]])
    materials = np.array([[0.8, 1, 0.7, 1.2], [1, 0.5, 1.5, 2],
                          [1.5, 1, 0.75, 0.5], [0.15, 0.75, 1, 2]], dtype=dtype)
    history = rng.uniform(0, 0.4, (nenv, 4)).astype(dtype)
    fixed = rng.random((nenv, 5)) < 0.4
    fixed[:, 0] = True
    for frame, (spacing, dt) in enumerate([(1.8, 0.125), (1.4, 0.4), (0.35, 0.2), (1.6, 0.05)]):
        position = rng.uniform(-0.2, 0.2, (nenv, 5, 3))
        position[:, :, frame % 3] += spacing * np.arange(5)
        position = position.astype(dtype)
        if frame == 2:
            position[-1, 3] = position[-1, 2]
        enabled = rng.random(history.shape) > 0.15
        enabled[-1] = [True, True, frame != 1, True]
        steps = rng.uniform(dt, 2 * dt, (nenv, 1)).astype(dtype)
        reference = scalar_frame(position, edges, materials, history, steps, enabled, fixed)
        history.flags.writeable = False
        result = run(position, edges, *materials, history, steps, enabled, fixed)
        for actual, expected in zip(result[:4], reference[:4], strict=True):
            reference_check(actual, expected, dtype)
        reference_check(result.node_force, reference[4], dtype, reference[6])
        reference_check(result.reaction, reference[5], dtype, reference[6] * fixed[..., None])
        np.testing.assert_array_equal(result.reaction[~fixed], 0)
        np.testing.assert_array_equal(result.reaction[fixed], -result.node_force[fixed])
        np.testing.assert_array_equal(result.internal_extension[~enabled], history[~enabled])
        np.testing.assert_array_equal(result.tension[reference[3] == 0], 0)
        history = result.internal_extension


CASES = ('hold', 'unload', 'shared', 'disable', 'dynamic')


def frames(case, nenv):
    env = np.arange(nenv)[:, None]
    scale = 1 + env.astype(np.float32) / 256
    if case in ('hold', 'unload'):
        position = np.zeros((nenv, 2, 3), np.float32)
        for distance, step in zip((3, 3, 3) if case == 'hold' else (3, 0.5, 1.125),
                                  (0.125, 0.25, 0.5), strict=True):
            position[:, 1, 0] = distance
            yield position, np.array([[0, 1]]), 1, 2, 4, scale, step, True, [True, False]
        return
    edges = np.array([[0, 1], [1, 2], [2, 3], [4, 1], [1, 0], [1, 2], [3, 3]])
    position = np.tile(np.array([[0, 0, 0], [2, 0, 0], [2, 3, 0], [1, 1, 2], [2, 0, 4],
                                 [7, 8, 9]], np.float32), (nenv, 1, 1))
    ordinal = np.arange(len(edges))
    rng = np.random.default_rng(119)
    for frame in range(3):
        valid = np.ones((nenv, len(edges)), bool)
        fixed = (env + np.arange(6) + frame) % 3 == 1
        step = scale * (0.125, 0., 0.75)[frame]
        if case == 'disable' and frame == 1:
            step = scale * 0.375
            valid[:, 3] = False
            position[:, 4] = np.nan
            position[:, 2] = position[:, 1]
        elif case == 'disable' and frame == 2:
            position[:, 4] = [1, -1, 3]
        elif case == 'dynamic':
            position = rng.uniform(-1.5, 1.5, size=position.shape).astype(np.float32)
            step = rng.uniform(0, 2, size=valid.shape).astype(np.float32)
            valid = (env + ordinal + frame) % 5 != 0
        else:
            position[:, 1, 0] = scale[:, 0] + 1 + frame / 4
        yield (position, edges, 0.5 + ordinal / 8, scale * (1 + frame / 4), 1 + ordinal / 8,
               0.25 + ordinal / 4, step, valid, fixed)


def kernel_check(actual, expected, args, steps):
    position, edges, _, stiffness, transient, tau, history, dt, valid, fixed = args
    extension = expected.extension
    residual = np.exp(-np.asarray(dt, np.float32) / np.asarray(tau, np.float32)) * (extension - history)
    terms = np.abs(extension * np.asarray(stiffness, np.float32)) + np.abs(residual * np.asarray(transient, np.float32))
    loads = np.zeros_like(position, dtype=np.float64)
    for index, pair in enumerate(edges):
        for node in pair:
            loads[:, node] += np.abs(expected.tangent[:, index] * expected.tension[:, index, None])
    assert actual._fields == expected._fields
    for name, got, ref in zip(actual._fields, actual, expected, strict=True):
        assert got.dtype == ref.dtype == np.float32 and got.shape == ref.shape
        assert np.isfinite(got).all()
        magnitude = {'tension': terms, 'node_force': loads, 'reaction': loads}.get(name, np.abs(ref))
        rounds = steps if name in ('tension', 'node_force', 'reaction') else 1
        bound = 16 * np.finfo(np.float32).eps * rounds * (1 + magnitude.astype(np.float64))
        ratio = np.abs(got.astype(np.float64) - ref) / bound
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, got[worst], ref[worst])
    np.testing.assert_array_equal(actual.reaction, np.where(np.broadcast_to(fixed, position.shape[:2])[..., None],
                                                            -actual.node_force, 0))
    assert (actual.tension >= 0).all()
    assert not actual.tension[actual.extension == 0].any()


def replay(case, nenv, execute):
    previous = None
    for frame, values in enumerate(frames(case, nenv)):
        if frame == 0:
            history = np.full((nenv, len(values[1])), 0.25, np.float32)
            baseline = history.copy()
        args = (*values[:6], history, *values[6:])
        expected = reference(*values[:6], baseline, *values[6:])
        actual = execute(*args)
        kernel_check(actual, expected, (*values[:6], baseline, *values[6:]), frame + 1)
        frozen = ~np.broadcast_to(args[8], history.shape) | (np.broadcast_to(args[7], history.shape) == 0)
        np.testing.assert_array_equal(actual.internal_extension[frozen], history[frozen])
        if case == 'hold' and frame:
            assert (actual.tension < previous).all()
        if case == 'unload' and frame:
            assert not actual.tension.any()
        previous = actual.tension
        history, baseline = actual.internal_extension, expected.internal_extension


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_simulated(case, nenv):
    from neuron_sim.cable.core.cable_viscoelastic import kernel as cable

    replay(case, nenv, cable.run)


def short_step(execute):
    position = np.array([[[0, 0, 0], [65537, 0, 0], [0, 0, 0]]], np.float32)
    args = (position, np.array([[0, 1], [1, 2]]), 1, 0, 1, [1, 0.01], np.zeros((1, 2), np.float32),
            [2.**-28, 1.], True, True)
    kernel_check(execute(*args), reference(*args), args, 1)


@pytest.mark.simulator
def test_short_and_long_steps():
    from neuron_sim.cable.core.cable_viscoelastic import kernel as cable

    short_step(cable.run)


@pytest.mark.simulator
def test_isolated_nodes():
    from neuron_sim.cable.core.cable_viscoelastic import kernel as cable

    args = (np.ones((7, 3, 3), np.float32), np.empty((0, 2), int), 1, 1, 1, 1, 0, 1)
    for actual, expected in zip(cable.run(*args), reference(*args), strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.fixture
def compiled(monkeypatch, tmp_path_factory):
    from nki import _config

    from neuron_sim.cable.core.cable_viscoelastic import kernel as cable
    from neuron_sim.runtime import conv as _conv
    from tests.support import compiled

    def execute(*args):
        data = cable._data(*args)
        kernel = cable.build(args[1], data.position.shape[1])
        batches = []
        for inputs in kernel.batches(data):
            folder = tmp_path_factory.mktemp('viscoelastic')
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                _, outputs = compiled.compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder),
                                                   simulate_compiled=True)
            stats = resources(folder)
            assert stats['neff_bytes'] > 0
            assert stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert stats['instructions']['DMA'] == kernel.instructions['DMA']
            for name, output in zip(kernel.writes, outputs, strict=True):
                field = getattr(data, name)
                assert output.shape == (128, 1, field.shape[1], 3 if field.ndim == 3 else 1)
            batches.append(outputs)
        assert len(batches) == (data.nenv + 127) // 128
        return cable.CableViscoelastic(*(np.concatenate(parts)[:data.nenv].reshape(getattr(data, name).shape)
                                        for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True)))

    return execute


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_compiled(case, nenv, compiled):
    replay(case, nenv, compiled)


@pytest.mark.compiled
def test_compiled_short_and_long_steps(compiled):
    short_step(compiled)
