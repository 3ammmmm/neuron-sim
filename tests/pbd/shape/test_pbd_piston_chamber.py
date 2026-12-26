"""Analytic right tetrahedra with a separate, signed piston displacement, then the kernel.

The kernel cases make field-by-field endpoint and history checks on both NKI execution paths.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_piston_chamber.reference import PistonChamberStep, pbd_piston_chamber
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, count=1, shared=False):
    points = [[0, 0, 0], [3, 0, 0], [0, 2, 0], [0, 0, 2], [0, 0, -3]]
    cells = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])[:2 if shared else 1]
    faces = cells[:, [[0, 2, 1], [1, 2, 3], [0, 1, 3], [0, 3, 2]]]
    position = np.tile(np.array(points, dtype), (count, 1, 1))
    shape = (count, len(cells))
    return dict(position=position, next_position=position.copy(), inv_mass=np.ones(position.shape[:2], dtype),
                triangles=faces.reshape(-1, 3), face_chamber=np.repeat(np.arange(len(cells)), 4),
                chamber_piston=np.zeros(len(cells), int), piston_area=np.full(shape, .5, dtype),
                stroke=np.full((count, 1), .5, dtype), next_stroke=np.full((count, 1), 1, dtype),
                internal_energy=np.full(shape, 35, dtype), external_pressure=np.full(shape, 2, dtype),
                valid=np.ones(position.shape[:2], bool), chamber_valid=np.ones(shape, bool))


def _check(actual, reference, dtype):
    assert actual.dtype == dtype and actual.shape == reference.shape
    ratio = np.abs(actual.astype(float) - reference) / (16 * np.finfo(dtype).eps * (1 + np.abs(reference)))
    assert ratio.max() <= 1, ratio.max()


def _gradient(height, sign=1):
    result = np.zeros((len(height), 5, 3))
    result[:, 1, 0] = height / 3
    result[:, 2, 1] = height / 2
    result[:, 3 if sign == 1 else 4, 2] = sign
    result[:, 0] = -result.sum(axis=1)
    return result


@pytest.mark.parametrize('area,start,end,height,back', [
    (.5, .5, 1, 2, 2), (.5, 1, .5, 2, 2), (-.25, .5, 1, 2, 0),
    (.5, .5, .5, 2, 8), (.5, .5, .5, 2.5, 12), (.5, .5, 1, 2.25, 1),
    (1.25, -.25, .125, 1.75, 0), (-.75, 1, -.25, 2.75, 3),
])
def test_reference_endpoints(dtype, area, start, end, height, back):
    data = _case(dtype)
    data['piston_area'][:] = area
    data['stroke'][:] = start
    data['next_stroke'][:] = end
    data['next_position'][:, 3, 2] = height
    data['external_pressure'][:] = back
    result = pbd_piston_chamber(**data)
    initial_pressure = 14 / (2 - area * start)
    volume = height - area * end
    energy = 35 - initial_pressure * (volume - (2 - area * start))
    pressure = energy / (2.5 * volume)
    assert result.valid.dtype == bool and result.valid.all()
    for field, expected in ((result.geometry_volume, height), (result.swept_volume, area * end),
                            (result.volume, volume), (result.pressure, pressure),
                            (result.surface_work, initial_pressure * (height - 2)),
                            (result.piston_work, initial_pressure * area * (start - end)),
                            (result.internal_energy, energy), (result.piston_force, area * (back - pressure))):
        _check(field, np.array([[expected]]), dtype)
    _check(result.node_force, (pressure - back) * _gradient(np.array([height])), dtype)
    if height == 2 and start == end:
        np.testing.assert_array_equal(result.internal_energy, data['internal_energy'])
        for field in (result.node_force, result.piston_force, result.surface_work, result.piston_work):
            np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_end(dtype, count):
    data = _case(dtype, count, shared=True)
    index = np.arange(count)
    height = 2 + (index % 7 - 3) / 16
    end = (index % 9 - 4) / 8
    data['next_position'][:, 3, 2] = height
    data['next_stroke'][:, 0] = end
    data['piston_area'][:, 1] = -1
    data['internal_energy'][:, 1] = 52.5
    data['external_pressure'][:, 1] = 1
    data['position'] += index[:, None, None]
    data['next_position'] += index[:, None, None]
    result = pbd_piston_chamber(**data)
    assert result.valid.all()
    volumes = np.column_stack((height - end / 2, 3 + end))
    energy = [35, 52.5] - (volumes - [1.75, 3.5]) * [8, 6]
    pressure = energy / (2.5 * volumes)
    upper, lower = (pressure - [2, 1]).T
    forces = upper[:, None, None] * _gradient(height) + lower[:, None, None] * _gradient(np.full(count, 3.), -1)
    _check(result.node_force, forces, dtype)
    _check(result.piston_force, (lower - upper / 2)[:, None], dtype)
    _check(result.volume, volumes, dtype)
    _check(result.pressure, pressure, dtype)
    _check(result.internal_energy, energy, dtype)
    _check(result.piston_work, (end[:, None] - .5) * [-4, 6], dtype)
    _check(result.surface_work, (height[:, None] - 2) * [8, 0], dtype)


def test_fixed_shell_cycle(dtype):
    data = _case(dtype)
    data['inv_mass'][:] = 0
    data['next_position'][:] = 99
    for end, energy, work in [(1, 37, -2), (.5, 37 - 37 / 15, 37 / 15)]:
        data['next_stroke'][:] = end
        step = pbd_piston_chamber(**data)
        np.testing.assert_array_equal(step.geometry_volume, [[2]])
        np.testing.assert_array_equal(step.surface_work, [[0]])
        _check(step.internal_energy, np.array([[energy]]), dtype)
        _check(step.piston_work, np.array([[work]]), dtype)
        net = energy / (2.5 * (2 - end / 2)) - 2
        _check(step.node_force, net * _gradient(np.array([2.])), dtype)
        data['internal_energy'] = step.internal_energy
        data['stroke'][:] = end
    np.testing.assert_array_equal(data['next_position'], 99)


def test_rotated_dilation(dtype):
    data = _case(dtype)
    data['next_position'] = np.roll(data['position'] * 1.25, 1, axis=2)
    data['position'] = np.roll(data['position'], 1, axis=2)
    step = pbd_piston_chamber(**data)
    volume = 2 * 1.25**3
    energy = 35 - 8 * (volume - 2) + 2
    net = energy / (2.5 * (volume - .5)) - 2
    _check(step.surface_work, np.array([[8 * (volume - 2)]]), dtype)
    _check(step.internal_energy, np.array([[energy]]), dtype)
    _check(step.node_force, np.roll(_gradient(np.array([2.])), 1, axis=2) * 1.25**2 * net, dtype)


def test_isolation(dtype):
    data = _case(dtype, 8, shared=True)
    data['chamber_piston'][1] = 1
    for name in ('stroke', 'next_stroke'):
        data[name] = np.repeat(data[name], 2, axis=1)
    data['chamber_valid'][0, 0] = False
    data['valid'][1, 3] = False
    data['position'][1, 3] = np.nan
    data['next_position'][2, 3, 2] = -1
    data['stroke'][3, 0] = 5
    data['next_stroke'][4, 0] = 5
    data['next_position'][5, 3, 2] = 10
    data['piston_area'][6, 0] = 0
    data['external_pressure'][7, 0] = np.inf
    step = pbd_piston_chamber(**data)
    np.testing.assert_array_equal(step.valid, np.tile([False, True], (8, 1)))
    np.testing.assert_array_equal(step.internal_energy[:, 0], 35)
    for field in (step.volume, step.pressure, step.surface_work, step.piston_work, step.piston_force):
        np.testing.assert_array_equal(field[:, 0], 0)
    net = (35 + 14 / 11) / 6.25 - 2
    _check(step.node_force, net * _gradient(np.full(8, 3.), -1), dtype)
    _check(step.piston_force[:, 1], np.full(8, -net / 2), dtype)


@pytest.mark.parametrize('error', ['open', 'orientation', 'piston', 'precision', 'shape'])
def test_invalid_model(error):
    data = _case(np.float64)
    if error == 'open':
        data['triangles'] = data['triangles'][1:]
        data['face_chamber'] = data['face_chamber'][1:]
    elif error == 'orientation':
        data['triangles'][0] = data['triangles'][0, ::-1]
    elif error == 'piston':
        data['chamber_piston'][0] = -1
    elif error == 'precision':
        data['stroke'] = data['stroke'].astype(np.float32)
    else:
        data['internal_energy'] = np.ones(1)
    with pytest.raises(TypeError if error == 'precision' else ValueError):
        pbd_piston_chamber(**data)


CELLS = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])
SIDES = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
CASES = [('compression', 1), ('return', 7), ('static', 7), ('fixed', 7), ('shared', 7),
         ('invalid', 7), ('disabled', 7), ('tail', 129), ('history', 7), ('oblique', 128)]


def _frame(case, count):
    chambers = 1 if case == 'compression' else 2
    triangles = CELLS[:chambers, SIDES].transpose(1, 0, 2).reshape(-1, 3)
    points = np.array([[0, 0, 0], [3, 0, 0], [0, 2, 0], [0, 0, 2], [0, 0, -3]], np.float32)
    index = np.arange(count)
    position = np.tile(points[:3 + chambers], (count, 1, 1))
    position += index[:, None, None].astype(np.float32)
    labels = np.tile(np.arange(chambers, dtype=np.int32), (count, 4))
    routes = np.tile(np.arange(chambers, dtype=np.int32), (count, 1))
    if chambers == 2:
        labels[1::2] = 1 - labels[1::2]
        routes[2::3] = 1 - routes[2::3]
    shape = count, chambers
    area = np.full(shape, .5, np.float32)
    area[:, 1:] = -.75
    stroke = np.full(shape, .5, np.float32)
    stroke[:, 1:] = -.25
    end = stroke + .5
    target = position.copy()
    target[:, 3, 2] += .125
    target[:, 4:, 2] += .25
    weights = np.ones(position.shape[:2], np.float32)
    enabled = np.ones(shape, bool)
    valid = np.ones_like(weights, bool)
    energy = np.full(shape, 35, np.float32)
    energy[:, 1:] = 47
    back = np.full(shape, 2, np.float32)
    if case == 'return':
        end = stroke - .625
    elif case == 'static':
        target[:] = position
        end[:] = stroke
        back[0, 0] = 8
    elif case == 'fixed':
        weights[:, 3] = 0
        weights[::2] = 0
        target[weights == 0] = np.nan
    elif case == 'shared':
        routes[:] = index[:, None] % 2
        target[:, 1, 1] += .25
        target[:, 2, 0] -= .375
    elif case == 'invalid':
        end[0, 0] = 6
        stroke[1, 0] = 8
        target[2, 3, 2] -= 4
        target[3, 4, 2] -= 20
        area[4, 1] = 0
        position[5, 3, 2] -= 3
        end[6] = 12
    elif case == 'disabled':
        valid[0, 3] = False
        position[0, 3] = np.nan
        weights[1, 4] = np.inf
        weights[2, 3] = -1
        enabled[3, 1] = False
        back[3, 1] = np.nan
        energy[4, 0] = -2
        back[5, 0] = -1
        enabled[6] = False
        energy[6] = [np.nan, np.inf]
    elif case == 'oblique':
        rng = np.random.default_rng(195)
        position += rng.uniform(-.2, .2, position.shape).astype(np.float32)
        target += rng.uniform(-.2, .2, target.shape).astype(np.float32)
    elif case == 'tail':
        target[:, 3, 2] += (index % 9 - 4) / 16
        end[:, 0] += (index % 7 - 3) / 8
        energy[:, 0] += index / 16
        routes[::4] = 1
        valid[3::5, 4] = False
    return triangles, SimpleNamespace(nenv=count, position=position, next_position=target, inv_mass=weights,
                                      face_chamber=labels, chamber_piston=routes, piston_area=area, stroke=stroke,
                                      next_stroke=end, internal_energy=energy, external_pressure=back,
                                      node_valid=valid, chamber_valid=enabled)


def _reference(triangles, data):
    results = []
    for index in range(data.nenv):
        row = slice(index, index + 1)
        results.append(pbd_piston_chamber(
            data.position[row], data.next_position[row], data.inv_mass[row], triangles,
            data.face_chamber[index], data.chamber_piston[index], data.piston_area[row], data.stroke[row],
            data.next_stroke[row], data.internal_energy[row], data.external_pressure[row], data.node_valid[row],
            data.chamber_valid[row]))
    return PistonChamberStep(*(np.concatenate(parts) for parts in zip(*results, strict=True)))


def _execute(kernel, data, level, folder):
    from nki import _config
    from neuron_sim.runtime.conv import CAPACITY

    batches = []
    for batch, args in enumerate(kernel.batches(data)):
        if level == 'nki':
            outputs = kernel.simulate_batch(*args)
        else:
            compile_trn2 = compiled.namespace()['compile_trn2']
            art = folder / str(batch)
            art.mkdir(parents=True)
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(art), simulate_compiled=True)
            assert '--target trn2' in (art / 'log-neuron-cc.txt').read_text()
            report = resources(art)
            assert neff and report['neff_bytes'] > 0
            assert 0 < report['sbuf_bytes_per_partition'] <= CAPACITY
        assert all(tile.shape[:2] == (128, 1) for tile in outputs)
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    return [np.concatenate(parts)[:data.nenv, 0] for parts in zip(*batches, strict=True)]


def _compare(outputs, expected):
    ratios = {}
    for name, tile, reference in zip(expected._fields, outputs, expected, strict=True):
        actual = tile if name == 'node_force' else tile[..., 0]
        assert actual.shape == reference.shape
        if name == 'valid':
            assert actual.dtype == np.int32
            np.testing.assert_array_equal(actual, reference)
            continue
        assert actual.dtype == reference.dtype == np.float32
        if name not in ('node_force', 'piston_force'):
            inactive = ~expected.valid
            np.testing.assert_array_equal(actual[inactive].view(np.uint32), reference[inactive].view(np.uint32))
        else:
            inactive = ~expected.valid.any(axis=1)
            np.testing.assert_array_equal(actual[inactive], 0.)
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(actual[~finite], reference[~finite])
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(reference[finite].astype(float)))
        ratios[name] = float(np.max(np.abs(actual[finite].astype(float) - reference[finite]) / bound))
        assert ratios[name] <= 1, (name, ratios[name])


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count', CASES)
def test_kernel_endpoints(case, count, level, tmp_path):
    from neuron_sim.pbd.shape.pbd_piston_chamber.kernel import build
    from neuron_sim.runtime.conv import CAPACITY

    triangles, data = _frame(case, count)
    kernel = build((triangles, data.position.shape[1], data.piston_area.shape[1], data.stroke.shape[1]))
    assert kernel.writes == PistonChamberStep._fields
    assert 0 < kernel.sbuf_peak <= CAPACITY
    expected = _reference(triangles, data)
    outputs = _execute(kernel, data, level, tmp_path / 'first')
    _compare(outputs, expected)
    if case == 'history':
        assert expected.valid.all()
        data.position = data.next_position
        data.next_position = data.position.copy()
        data.next_position[:, 3, 2] -= .375
        data.stroke = data.next_stroke
        data.next_stroke = data.stroke - .25
        data.internal_energy = expected.internal_energy
        second = _reference(triangles, data)
        data.internal_energy = outputs[kernel.writes.index('internal_energy')][..., 0]
        _compare(_execute(kernel, data, level, tmp_path / 'second'), second)
