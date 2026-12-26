"""Run identical moving-section inputs on both NKI execution levels."""

from copy import deepcopy
from itertools import count
from math import gcd
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.runtime.layout import field_shapes
from neuron_sim.sph.boundary.sph_periodic_section import static as ports
from neuron_sim.sph.boundary.sph_periodic_section.reference import BINDING, sph_periodic_section
from neuron_sim.sph.boundary.sph_periodic_section.static import FRAME
from tests.support import compiled

BOX = (2, 4, 8)
REFERENCE_NORMAL = ((1, 0, 0), (0, -2, 0), (1, -2, 1), (0, 0, 1))


def reference_frame(dtype, nenv=1, size=1, sections=1):
    env, slot = np.indices((nenv, size))
    return dict(particle_id=slot.copy(), generation=env.copy(), valid=np.ones(slot.shape, bool),
                pos=np.zeros((*slot.shape, 3), dtype), crossings=np.zeros((*slot.shape, 3), np.int64),
                mass=np.ones(slot.shape, dtype), vel=np.ones((*slot.shape, 3), dtype),
                center=np.zeros((nenv, sections, 3), dtype))


def _reference(start, end, box, normal):
    nenv, size = end['valid'].shape
    sections = end['center'].shape[1]
    lengths = np.broadcast_to(np.asarray(box, float), (nenv, 3))
    normals = np.broadcast_to(normal, (nenv, sections, 3))
    count = np.zeros((nenv, size, sections), np.int64)
    flux = np.zeros((nenv, sections, 4))
    scale = np.zeros_like(flux)
    for env, new in zip(*np.nonzero(end['valid']), strict=True):
        matches = np.flatnonzero(start['valid'][env]
                                 & (start['particle_id'][env] == end['particle_id'][env, new])
                                 & (start['generation'][env] == end['generation'][env, new]))
        if not matches.size:
            continue
        paths, amounts = [], []
        for frame, slot in ((start, matches.item()), (end, new)):
            world = frame['pos'][env, slot].astype(float) + lengths[env] * frame['crossings'][env, slot]
            paths.append(world - frame['center'][env].astype(float))
            amounts.append(float(frame['mass'][env, slot]) * np.array([1., *frame['vel'][env, slot]]))
        for section, axis in enumerate(normals[env]):
            cartesian = axis / lengths[env]
            left, right = (path[section] @ cartesian for path in paths)
            spacing = gcd(*axis)
            for image in range(int(min(left, right) / spacing) - 1, int(max(left, right) / spacing) + 2):
                plane = image * spacing
                if left < plane <= right:
                    sign = 1
                elif right <= plane < left:
                    sign = -1
                else:
                    continue
                fraction = (plane - left) / (right - left)
                amount = (1 - fraction) * amounts[0] + fraction * amounts[1]
                count[env, new, section] += sign
                flux[env, section] += sign * amount
                scale[env, section] += abs(amount)
    return count, flux, scale


def _check(start, end, box=BOX, normal=(1, 0, 0)):
    dtype = end['pos'].dtype
    count, flux, scale = _reference(start, end, box, normal)
    snapshots = deepcopy((start, end))
    result = sph_periodic_section(start, end, box, normal)
    np.testing.assert_array_equal(result['count'], count, strict=True)
    actual = np.concatenate((result['mass_flux'][..., None], result['momentum_flux']), axis=-1)
    assert actual.dtype == dtype and actual.shape == flux.shape
    ratio = abs(actual - flux) / (16 * np.finfo(dtype).eps * (scale + 1))
    assert np.all(ratio <= 1)
    assert result['history'].keys() == end.keys()
    for name in end:
        np.testing.assert_array_equal(result['history'][name], snapshots[1][name], strict=True)
        assert not np.shares_memory(result['history'][name], end[name])
        for frame, snapshot in zip((start, end), snapshots, strict=True):
            np.testing.assert_array_equal(frame[name], snapshot[name], strict=True)
    return result


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('moving', [False, True])
def test_expanded_images(dtype, nenv, moving):
    rng = np.random.default_rng(70)
    box = np.broadcast_to(BOX, (nenv, 3)).copy()
    box[::2] *= 2
    normal = np.broadcast_to(REFERENCE_NORMAL, (nenv, 4, 3)).copy()
    normal[1::2] *= -1
    start, end = (reference_frame(dtype, nenv, 8, 4) for _ in range(2))
    for frame in (start, end):
        frame['pos'][:] = rng.integers(0, 32, frame['pos'].shape) * box[:, None] / 32
        frame['crossings'][:] = rng.integers(-3, 4, frame['pos'].shape)
        frame['mass'][:] = rng.integers(1, 10, (nenv, 8)) / 4
        frame['vel'][:] = rng.integers(-8, 9, frame['pos'].shape) / 4
        frame['center'][:] = (rng.integers(-12, 12, (nenv, 4, 3)) / 4 + [1/128, 1/128, 1/256]) * box[:, None]
    if not moving:
        end['center'][:] = start['center']
    end['particle_id'][:] = end['particle_id'][:, ::-1]
    _check(start, end, box, normal)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('turns', [-5, -1, 1, 4])
def test_signed_wraps(dtype, turns):
    start = reference_frame(dtype)
    start['crossings'][..., 0] = 2**40
    start['pos'][..., 0] = 0.5
    end = deepcopy(start)
    end['crossings'][..., 0] += turns
    result = _check(start, end)
    assert result['count'].item() == turns
    assert result['mass_flux'].item() == turns
    end['center'][..., 0] = turns * 2
    moving = _check(start, end)
    assert moving['count'].item() == 0
    end['crossings'][:] = start['crossings']
    assert _check(start, end)['count'].item() == -turns


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('sign', [-1, 1])
def test_adjacent_frames(dtype, sign):
    frames = []
    for step in range(5):
        frame = reference_frame(dtype)
        world = sign * (step * 2.75 - 2.5)
        frame['crossings'][..., 0], frame['pos'][..., 0] = divmod(world, 2)
        frame['center'][..., 0] = sign * step / 4
        frame['mass'][:] = 1 + step
        frame['vel'][:] = [1, -2, 0.5]
        frames.append(frame)
    whole = _check(frames[0], frames[-1])
    previous = frames[0]
    pieces = []
    for frame in frames[1:]:
        part = _check(previous, frame)
        pieces.append(part)
        previous = part['history']
    assert [part['count'].item() for part in pieces] == [2 * sign, sign, sign, sign]
    for name in ('count', 'mass_flux', 'momentum_flux'):
        np.testing.assert_array_equal(sum(part[name] for part in pieces), whole[name])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_short_arrival_across_wrap(dtype):
    start = reference_frame(dtype)
    start['pos'][..., 0] = np.finfo(dtype).eps / 4
    end = reference_frame(dtype)
    end['pos'][..., 0] = 1
    end['crossings'][..., 0] = -1
    end['center'][..., 0] = -1
    end['mass'][:] = 3
    end['vel'][:] = [-1, 0, 2]
    result = _check(start, end)
    np.testing.assert_array_equal(result['momentum_flux'][0, 0], [3, 0, -6])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_identity_lifecycle(dtype):
    start = reference_frame(dtype, size=5)
    start['valid'][0, 4] = False
    start['pos'][0, 4] = np.nan
    start['mass'][0] = [1, 2, 3, 4, 5]
    end = reference_frame(dtype, size=5)
    end['particle_id'][0] = [2, 0, 1, 4, 8]
    end['generation'][0, 2] += 1
    end['crossings'][0, :, 0] = [1, -2, 8, 9, -7]
    end['pos'][0, :, 0] = 1
    end['valid'][0, 4] = False
    end['mass'][0, 4] = np.nan
    result = _check(start, end)
    np.testing.assert_array_equal(result['count'][0, :, 0], [1, -1, 0, 0, 0])
    empty = reference_frame(dtype, size=5)
    empty['valid'][:] = False
    cleared = _check(result['history'], empty)
    assert not _check(cleared['history'], start)['count'].any()


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('shape', [(0, 3, 2), (7, 0, 2), (1, 2, 0)])
def test_empty(dtype, shape):
    frame = reference_frame(dtype, *shape)
    _check(frame, deepcopy(frame))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('bad', ['particle_id', 'generation', 'crossings', 'mass', 'normal', 'box_size'])
def test_invalid(dtype, bad):
    start = reference_frame(dtype, size=2)
    end = deepcopy(start)
    options = dict(normal=(1, 0, 0), box_size=BOX)
    if bad in options:
        options[bad] = (0, 0, 0)
    elif bad == 'crossings':
        end[bad] = end[bad].astype(np.uint64)
    else:
        end[bad][:] = -1 if bad == 'generation' else 0
    with pytest.raises(ValueError):
        sph_periodic_section(start, end, **options)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_binding(dtype):
    frame = reference_frame(dtype, 7, 5, 4)
    result = _check(frame, deepcopy(frame), normal=REFERENCE_NORMAL)
    inputs = {'history_' + name: value for name, value in frame.items()}
    inputs.update(frame, box_size=np.broadcast_to(BOX, (7, 3)).astype(dtype),
                  normal=np.broadcast_to(REFERENCE_NORMAL, (7, 4, 3)))
    outputs = {name: result[name] for name in ('count', 'mass_flux', 'momentum_flux')}
    outputs.update({'history_' + name: value for name, value in result['history'].items()})
    assert BINDING is ports.BINDING and ports.STAGES == ()
    assert tuple(inputs) == BINDING.reads and tuple(outputs) == BINDING.writes
    arrays = inputs | outputs
    assert tuple(arrays) == tuple(field.name for field in ports.FIELDS)
    for field in ports.FIELDS:
        tail, _ = field_shapes(field, SimpleNamespace(nparticle=5, nsection=4))
        assert arrays[field.name].shape == (7, *tail)
        assert arrays[field.name].dtype == {'real': dtype, 'int': np.int64, 'bool': bool}[field.kind]


KERNEL_NORMAL = ((1, 0, 0), (2, -4, 2))


def kernel_frame(nenv=1):
    env, slot = np.indices((nenv, 4))
    shape = (nenv, 4, 3)
    return dict(particle_id=2**55 + slot, generation=2**36 + env, valid=np.ones(slot.shape, bool),
                pos=np.full(shape, .5, np.float32), crossings=np.full(shape, 2**40, np.int64),
                mass=(slot + 1).astype(np.float32), vel=np.broadcast_to([1, -2, .25], shape).astype(np.float32),
                center=np.zeros((nenv, 2, 3), np.float32))


def _compare(actual, expected, contributions):
    assert actual.keys() == expected.keys()
    assert actual['history'].keys() == expected['history'].keys()
    for name in FRAME:
        np.testing.assert_array_equal(actual['history'][name], expected['history'][name], strict=True)
    np.testing.assert_array_equal(actual['count'], expected['count'], strict=True)
    for name in ('mass_flux', 'momentum_flux'):
        value, ref = actual[name], expected[name]
        assert value.dtype == ref.dtype and value.shape == ref.shape
        ref = ref.astype(np.float64)
        scale = sum(abs(part[name].astype(np.float64)) for part in contributions)
        ratio = abs(value - ref) / (16 * np.finfo(np.float32).eps * (scale + 1))
        assert np.all(ratio <= 1)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def check(request, tmp_path, monkeypatch):
    from neuron_sim.sph.boundary.sph_periodic_section import kernel as device

    kernel = device.build(SimpleNamespace(nparticle=4, nsection=2))
    assert device.BINDING is BINDING and kernel.reads == BINDING.reads and kernel.writes == BINDING.writes
    launch = kernel.simulate_batch
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        tools = compiled.namespace()
        launches = count()

        def launch(*args):
            folder = tmp_path / str(next(launches))
            folder.mkdir()
            neff, outputs = tools['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
            return outputs

    def run(previous, current, box=BOX, normal=KERNEL_NORMAL):
        expected = sph_periodic_section(previous, current, box, normal)
        result = device.run(kernel, previous, current, box, normal, launch=launch)
        contributions = []
        for slot in range(current['valid'].shape[1]):
            valid = current['valid'] & (np.arange(current['valid'].shape[1]) == slot)
            contributions.append(sph_periodic_section(previous, dict(current, valid=valid), box, normal))
        _compare(result, expected, contributions)
        for name in FRAME:
            assert not np.shares_memory(result['history'][name], current[name])
        return result

    return run


@pytest.mark.parametrize('sign', [-1, 1])
def test_multi_period(check, sign):
    previous, current = kernel_frame(), kernel_frame()
    current['crossings'][0, :, 0] += sign * np.array([2, 7, 3, 4])
    current['mass'] += 2
    current['vel'] *= -3
    current['center'][0, 1] = [1.5, -2, 1]
    result = check(previous, current)
    np.testing.assert_array_equal(result['count'][0, :, 0], sign * np.array([2, 7, 3, 4]))


def test_endpoint_once(check):
    previous, current = kernel_frame(), kernel_frame()
    previous['pos'][0, :, 0] = [.5, 1.5, 1, 1]
    previous['center'][:, :, 0] = current['center'][:, :, 0] = 1
    current['pos'][0, :, 0] = [1, 1, .5, 1.5]
    current['mass'] *= 3
    result = check(previous, current)
    np.testing.assert_array_equal(result['count'][0, :, 0], [1, -1, 0, 0])
    assert result['mass_flux'][0, 0] == -3


def test_comoving(check):
    previous, current = kernel_frame(7), kernel_frame(7)
    turns = np.arange(-3, 4)[:, None]
    current['crossings'][..., 0] += turns
    current['center'][..., 0] = turns * 2 + .25
    current['pos'][..., 0] += .25
    result = check(previous, current)
    for name in ('count', 'mass_flux', 'momentum_flux'):
        assert not result[name].any()


def test_no_stale_claim(check):
    previous, current = kernel_frame(), kernel_frame()
    previous['valid'][0, 3] = False
    previous['pos'][0, 3] = np.nan
    current['particle_id'][:] = current['particle_id'][:, [2, 0, 1, 3]]
    current['generation'][0, 1] += 2**48
    current['particle_id'][0, 2] += 2**32
    current['crossings'][..., 0] += [2, 5, -6, 8]
    result = check(previous, current)
    np.testing.assert_array_equal(result['count'][0, :, 0], [2, 0, 0, 0])


def test_history_chain(check):
    previous, current = kernel_frame(7), kernel_frame(7)
    previous['valid'][:] = False
    for step in range(3):
        current['particle_id'][:] = np.roll(current['particle_id'], 1, axis=1)
        current['crossings'][..., 0] += [1, 2, -1, 0]
        current['center'][..., 0] += [step / 2, -step]
        current['mass'] += step
        result = check(previous, current)
        if step == 0:
            assert not result['count'].any()
        previous = result['history']


def test_tail_and_oblique(check):
    rng = np.random.default_rng(170)
    previous, current = kernel_frame(129), kernel_frame(129)
    box = np.broadcast_to(BOX, (129, 3)).copy()
    box[::2] *= 2
    normal = np.broadcast_to(KERNEL_NORMAL, (129, 2, 3)).copy()
    normal[1::2] *= -1
    for frame in (previous, current):
        frame['pos'][:] = rng.integers(0, 32, frame['pos'].shape) * box[:, None] / 32
        frame['center'][:] = rng.integers(-12, 12, frame['center'].shape) / 8
        frame['crossings'] += rng.integers(-3, 4, frame['crossings'].shape)
        frame['vel'][:] = rng.integers(-8, 9, frame['vel'].shape) / 4
        frame['mass'][:] = rng.integers(1, 10, frame['mass'].shape) / 4
    current['particle_id'][::2] = current['particle_id'][::2, ::-1]
    current['valid'][::3, 1] = False
    current['vel'][~current['valid']] = np.nan
    check(previous, current, box, normal)


def test_wide_counts(check):
    previous = kernel_frame()
    previous['crossings'][0, :, 0] = [-1, -2**52, 2**48, 2**60]
    current = deepcopy(previous)
    current['crossings'][0, :, 0] += [1, 2**35 + 5, -2**29 - 1, -3]
    check(previous, current)
