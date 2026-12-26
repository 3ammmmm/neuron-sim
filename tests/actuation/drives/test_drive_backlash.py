"""Run identical backlash histories through NKI and trn2 compiler simulation.

Hand-resolved flank sequences and a scalar shared-load trajectory.
"""

from itertools import count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_backlash.reference import BacklashResult, advance
from neuron_sim.actuation.drives.drive_backlash import reference as drive_backlash
from tests.support.chip_probe import resources

BOUND = 16 * float(np.finfo(np.float32).eps)


@pytest.fixture(params=['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def sample(request, tmp_path, monkeypatch):
    from nki import _config
    from neuron_sim.runtime import conv as _conv

    launches = count()
    if request.param == 'level2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        from tests.support import compiled
        compile_trn2 = compiled.namespace()['compile_trn2']

    def launch(kernel, args):
        if request.param == 'level1':
            return kernel.simulate_batch(*args)
        folder = tmp_path / str(next(launches))
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        stats = resources(folder)
        assert Path(neff).stat().st_size == stats['neff_bytes'] > 0
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert stats['instructions']['DMA'] == kernel.instructions['DMA']
        return outputs

    def run(kernel, data):
        batches = []
        assert kernel.writes == BacklashResult._fields
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        for args in kernel.batches(data):
            outputs = launch(kernel, args)
            for name, tile in zip(kernel.writes, outputs, strict=True):
                tail = (1, data.actuator_moment.shape[2]) if name == 'qfrc_actuator' else (data.side.shape[1], 1)
                assert tile.shape == (128, kernel.G, *tail)
                assert tile.dtype == (np.int32 if name == 'side' else np.float32)
            batches.append(outputs)
        assert len(batches) == (data.nenv + 128 * kernel.G - 1) // (128 * kernel.G)
        return BacklashResult(*(np.concatenate(parts).reshape(-1, parts[0].shape[2] * parts[0].shape[3])[:data.nenv]
                                for parts in zip(*batches, strict=True)))

    return run


def _data(pos, vel, side, parameters, moment, reset=False):
    nenv = len(side)
    fields = {name: np.broadcast_to(value, (nenv, *value.shape)) for name, value in parameters.items()}
    return SimpleNamespace(nenv=nenv, input_pos=pos, input_vel=vel, output_pos=np.zeros_like(pos),
                           output_vel=np.zeros_like(vel), side=side, actuator_moment=moment,
                           reset=np.broadcast_to(reset, (nenv,)), **fields)


def _check(actual, data, parameters, frame=1):
    expected = advance(data.input_pos, data.output_pos, data.input_vel, data.output_vel, data.side,
                       **parameters, actuator_moment=data.actuator_moment, reset=data.reset)
    np.testing.assert_array_equal(actual.side, expected.side)
    gap = parameters['gap']
    distance = np.abs(data.input_pos - data.output_pos)
    thresholds = np.count_nonzero(np.abs(distance - gap) < BOUND * (gap + 1))
    assert 100 * thresholds <= distance.size
    ratios = {}
    for name in expected._fields:
        if name == 'side':
            continue
        value = getattr(actual, name)
        reference = getattr(expected, name).astype(np.float64)
        assert value.shape == reference.shape and np.isfinite(value).all()
        scale = np.abs(reference) + 1
        if name == 'qfrc_actuator':
            terms = data.actuator_moment.astype(np.float64) * expected.actuator_force[..., None]
            scale = frame * (np.abs(terms).sum(axis=1) + 1)
        else:
            np.testing.assert_array_equal(value[reference == 0], 0)
        ratios[name] = float(np.max(np.abs(value - reference) / (BOUND * scale)))
        assert ratios[name] <= 1, (frame, name, ratios)
    return expected


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('nu,nv', [(1, 1), (3, 2), (5, 3)])
def test_shared_projection(sample, nenv, nu, nv):
    from neuron_sim.actuation.drives.drive_backlash import kernel as drive_backlash

    rng = np.random.default_rng(1301 + nenv + nu)
    kernel = drive_backlash.build(SimpleNamespace(nu=nu, nv=nv))
    params = dict(gap=np.linspace(.125, .75, nu, dtype=np.float32),
                  stiffness=rng.uniform(2, 8, nu).astype(np.float32),
                  damping=rng.uniform(.5, 3, nu).astype(np.float32),
                  forcerange=np.tile(np.array([[-2.25, 3.75]], np.float32), (nu, 1)))
    shape = (nenv, nu)
    data = _data(rng.uniform(-2, 2, shape).astype(np.float32), rng.uniform(-4, 4, shape).astype(np.float32),
                 rng.integers(-1, 2, shape, dtype=np.int8), params, rng.normal(size=(*shape, nv)).astype(np.float32))
    data.output_pos = rng.normal(size=shape).astype(np.float32)
    data.output_vel = rng.normal(size=shape).astype(np.float32)
    _check(sample(kernel, data), data, params)


@pytest.mark.simulator
@pytest.mark.parametrize('direction', [-1, 1])
def test_touch_reset(sample, direction):
    from neuron_sim.actuation.drives.drive_backlash import kernel as drive_backlash

    kernel = drive_backlash.build(SimpleNamespace(nu=2, nv=1), G=2)
    params = dict(gap=np.array([1, 0], np.float32), stiffness=np.array([8, 2], np.float32),
                  damping=np.array([2, 3], np.float32), forcerange=np.array([[-5, 7], [-2, 4]], np.float32))
    pos = np.full((257, 2), direction * 1.25, np.float32)
    moment = np.ones((257, 2, 1), np.float32)
    side = np.zeros_like(pos, np.int8)
    history = side.copy()
    for frame, speed in enumerate((1, 0, 0, -1), 1):
        pos[[1, -1]] = direction * params['gap']
        vel = np.full_like(pos, -direction * 2)
        vel[[1, -1]] = direction * speed
        reset = (np.arange(len(pos)) == 256) & (frame == 3)
        data = _data(pos, vel, side, params, moment, reset)
        actual = sample(kernel, data)
        data.side = history
        expected = _check(actual, data, params, frame)
        if frame == 3:
            np.testing.assert_array_equal(actual.side[1], direction)
            np.testing.assert_array_equal(actual.side[-1], 0)
        side, history = actual.side, expected.side


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_feedback(sample, nenv):
    from neuron_sim.actuation.drives.drive_backlash import kernel as drive_backlash

    kernel = drive_backlash.build(SimpleNamespace(nu=3, nv=1))
    gear = np.array([1, -.5, 1.5], np.float32)
    moment = np.broadcast_to(gear[None, :, None], (nenv, 3, 1))
    params = dict(gap=np.array([.25, .125, .375], np.float32), stiffness=np.array([3, 4, 2], np.float32),
                  damping=np.array([.25, .5, .125], np.float32),
                  forcerange=np.array([[-1, 2], [-2, 1.5], [-2.5, 3]], np.float32))
    pos = np.linspace(-.04, .04, nenv, dtype=np.float32)[:, None]
    vel = np.full_like(pos, .125)
    side = np.zeros((nenv, 3), np.int8)
    ref_pos, ref_vel, history = pos.copy(), vel.copy(), side.copy()
    for frame, command in enumerate((.1, 1.3, .6, .03, -1.5, -.7, .05, .8), 1):
        target = np.broadcast_to(np.array([command, command * .75, -command], np.float32), side.shape)
        speed = np.array([1, .5, -1], np.float32) * (-1 if 3 <= frame <= 5 else 1)
        data = _data(target, np.broadcast_to(speed, side.shape), side, params, moment)
        data.output_pos, data.output_vel = pos * gear, vel * gear
        actual = sample(kernel, data)
        data.output_pos, data.output_vel, data.side = ref_pos * gear, ref_vel * gear, history
        expected = _check(actual, data, params, frame)
        side, history = actual.side, expected.side
        vel += .015625 * actual.qfrc_actuator
        pos += .03125 * vel
        ref_vel += .015625 * expected.qfrc_actuator
        ref_pos += .03125 * ref_vel


def _single(dtype, count=1):
    return dict(gap=np.array([1], dtype), stiffness=np.array([8], dtype), damping=np.array([2], dtype),
                forcerange=np.array([[-5, 7]], dtype), actuator_moment=np.full((count, 1, 1), -2, dtype))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('direction', [-1, 1])
def test_round_trip(dtype, direction):
    model = _single(dtype)
    side = np.zeros((1, 1), np.int8)
    for offset, rate, travel, strain, flank, effort in [
        (0.25, 2, 0.25, 0, 0, 0),
        (0.875, 5, 0.875, 0, 0, 0),
        (1.25, 1, 1, 0.25, 1, 4),
        (2, 2, 1, 1, 1, 12),
        (1.5, -1, 1, 0.5, 1, 2),
        (1.125, -2, 1, 0.125, 1, 0),
        (0.75, -3, 0.75, 0, 0, 0),
        (-0.75, -4, -0.75, 0, 0, 0),
        (-1.125, -1, -1, -0.125, -1, -3),
        (-2, -1, -1, -1, -1, -10),
        (-1.25, 2, -1, -0.25, -1, 0),
        (-0.5, 1, -0.5, 0, 0, 0),
        (1.375, 0.5, 1, 0.375, 1, 4),
        (-1.25, -0.5, -1, -0.25, -1, -3),
    ]:
        output = np.array([[3.5]], dtype)
        speed = np.array([[-1.25]], dtype)
        side.flags.writeable = False
        result = drive_backlash.advance(output + direction * offset, output, speed + direction * rate,
                                        speed, side, **model)
        force = min(7, max(-5, direction * effort))
        expected = direction * travel, direction * strain, direction * flank, force, -force, -2 * force
        for actual, value in zip(result, expected, strict=True):
            assert actual.shape == (1, 1) and actual.item() == value
        side = result.side


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('direction', [-1, 1])
def test_touch_and_local_reset(dtype, direction):
    model = _single(dtype, 257)
    pos = np.full((257, 1), direction * 1.25, dtype)
    zero = np.zeros_like(pos)
    side = np.zeros(pos.shape, np.int8)
    for index, rate, reset, expected in [
        (0, 0, False, 0), (128, 0, False, direction), (128, 0, True, 0),
        (128, 0, False, 0), (128, direction, True, direction), (128, -direction, False, 0),
    ]:
        pos.fill(direction * 1.25)
        pos[index] = direction
        if reset:
            pos[1] = direction
        velocity = zero.copy()
        velocity[index] = rate
        mask = np.zeros(len(pos), bool)
        mask[index] = reset
        result = drive_backlash.advance(pos, zero, velocity, zero, side, reset=mask, **model)
        expected_side = np.full_like(side, direction)
        expected_side[index] = expected
        force = np.full_like(pos, 2 * direction)
        force[index] = 2 * rate if expected else 0
        if reset:
            force[1] = 0
        np.testing.assert_array_equal(result.side, expected_side)
        np.testing.assert_array_equal(result.actuator_force, force)
        side = result.side


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('offset, rate, previous, flank, force', [
    (0, 1, -1, 1, 2), (0, -2, 1, -1, -4), (0, 0, -1, -1, 0),
    (0.25, -2, 0, 1, -2), (-0.125, 2, 0, -1, 3),
])
def test_zero_gap(dtype, offset, rate, previous, flank, force):
    model = _single(dtype, 129)
    model['gap'].fill(0)
    pos = np.full((129, 1), 0.125, dtype)
    vel = np.full_like(pos, 0.5)
    pos[-1], vel[-1] = offset, rate
    zero = np.zeros_like(pos)
    result = drive_backlash.advance(pos, zero, vel, zero, np.full(pos.shape, previous), **model)
    np.testing.assert_array_equal(result.travel, zero)
    np.testing.assert_array_equal(result.deflection, pos)
    np.testing.assert_array_equal(result.side[:, 0], [1] * 128 + [flank])
    np.testing.assert_array_equal(result.actuator_force[:, 0], [2] * 128 + [force])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_reference_shared_feedback(dtype, count):
    gear = np.array([1, -0.5, 1.5], dtype)
    moment = np.broadcast_to(gear[None, :, None], (count, 3, 1))
    gap = np.array([0.25, 0.125, 0.375], dtype)
    stiffness = np.array([3, 4, 2], dtype)
    damping = np.array([0.25, 0.5, 0.125], dtype)
    bounds = np.array([[-1, 2], [-2, 1.5], [-2.5, 3]], dtype)
    pos = np.linspace(-0.04, 0.04, count, dtype=dtype)[:, None]
    vel = np.full_like(pos, 0.125)
    ref_pos, ref_vel = pos.astype(float), vel.astype(float)
    side = np.zeros((count, 3), np.int8)
    peak = thresholds = 0
    for frame, command in enumerate([0.1, 0.5, 1.3, 0.6, 0.03, -0.6, -1.5, -0.7, 0.05, 0.8], 1):
        target = np.broadcast_to(np.array([command, command * 0.75, -command], dtype), side.shape)
        speed = np.broadcast_to(np.array([1, 0.5, -1], dtype) * (1 if frame <= 3 or frame >= 8 else -1), side.shape)
        result = drive_backlash.advance(target, pos * gear, speed, vel * gear, side, gap, stiffness,
                                        damping, bounds, moment)
        expected = np.zeros((count, 3, 4))
        for row in range(count):
            for drive, ratio in enumerate(gear.astype(float)):
                delta = float(target[row, drive]) - ratio * ref_pos[row, 0]
                rate = float(speed[row, drive]) - ratio * ref_vel[row, 0]
                width = float(gap[drive])
                thresholds += int(abs(abs(delta) - width) < 16 * np.finfo(dtype).eps * (width + 1))
                if delta > width:
                    strain = delta - width
                    force = min(bounds[drive, 1], max(0, stiffness[drive] * strain + damping[drive] * rate))
                    expected[row, drive] = width, strain, 1, force
                elif delta < -width:
                    strain = delta + width
                    force = max(bounds[drive, 0], min(0, stiffness[drive] * strain + damping[drive] * rate))
                    expected[row, drive] = -width, strain, -1, force
                else:
                    expected[row, drive, 0] = delta
        travel, strain, flank, force = expected.transpose(2, 0, 1)
        terms = force * gear
        load = terms.sum(axis=1, keepdims=True)
        np.testing.assert_array_equal(result.side, flank)
        assert result.side.dtype == np.int8
        for actual, reference in [(result.travel, travel), (result.deflection, strain),
                                  (result.actuator_force, force), (result.input_force, -force),
                                  (result.qfrc_actuator, load)]:
            assert actual.dtype == dtype and actual.shape == reference.shape
            scale = np.abs(reference) + 1
            if actual is result.qfrc_actuator:
                scale = frame * (np.abs(terms).sum(axis=1, keepdims=True) + 1)
            error = np.abs(actual.astype(float) - reference) / (16 * np.finfo(dtype).eps * scale)
            assert np.all(error <= 1)
            peak = max(peak, error.max())
        fixed = (force == 0) | (force == bounds[:, 0]) | (force == bounds[:, 1])
        np.testing.assert_array_equal(result.actuator_force[fixed], force[fixed])
        np.testing.assert_array_equal(result.input_force, -result.actuator_force)
        side = result.side
        vel += result.qfrc_actuator / 32
        pos += vel / 16
        ref_vel += load / 32
        ref_pos += ref_vel / 16
    assert thresholds <= 0.01 * count * 30


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('field, value', [('gap', -1), ('stiffness', -1), ('damping', np.inf),
                                          ('forcerange', 1), ('actuator_moment', np.nan), ('side', 2)])
def test_invalid_inputs(dtype, field, value):
    model = _single(dtype)
    model['side'] = np.zeros((1, 1), np.int8)
    model[field].fill(value)
    zero = np.zeros((1, 1), dtype)
    with pytest.raises(ValueError):
        drive_backlash.advance(zero, zero, zero, zero, **model)
