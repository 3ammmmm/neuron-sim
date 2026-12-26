"""Run the same wet seam cases through NKI and simulated trn2 instructions.

Closed-form material metrics and exact moments of linear seam loads.
"""

from inspect import signature
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.coupling.deformable.wet_cloth_cable import static as schema
from neuron_sim.coupling.deformable.wet_cloth_cable.reference import wet_cloth_cable as numpy_ref
from neuron_sim.coupling.deformable.wet_cloth_cable.reference import BINDING, WetClothCable, wet_cloth_cable
from tests.support import compiled as compile_support
from tests.support.chip_probe import resources

CASES = ('forward', 'reverse_cloth', 'reverse_cable', 'reverse_both', 'shared', 'duplicate', 'corners',
         'short', 'zero_cloth', 'zero_cable', 'collapsed_cloth', 'collapsed_cable', 'invalid_uv', 'moisture',
         'disabled', 'padding', 'drag', 'empty', 'free', 'tail')


def _scene(case, count):
    def batch(points):
        return np.tile(np.array(points, np.float32), (count, 1, 1))

    cloth = batch([[0, 0, 0], [2, 0, 0], [0, 1, 0], [2, 1, .25]])
    cable = batch([[0, 1, 0], [4, 1, 0], [4, 2, .5]])
    cloth_speed, cable_speed = np.zeros_like(cloth), np.zeros_like(cable)
    cloth_speed[:, :2, 2] = [1, 3]
    cable_speed[:, :2, 2] = [-1, 2]
    water = np.full((count, 2), .5, np.float32)
    faces = np.array([[0, 1, 2], [3, 2, 1]])
    uv = cloth[0, :, :2].copy()
    data = dict(reference=uv, faces=faces, bindings=[[0, 0, 1, 0, 1]], cloth_position=cloth,
                cable_position=cable, cloth_velocity=cloth_speed, cable_velocity=cable_speed, moisture=water,
                alpha_warp=.5, alpha_weft=-.25, warp=4, weft=2, shear=3, stiffness=2, damping=1.5,
                cloth_interval=[.25, .75], cable_interval=[0, .75])
    if case in ('reverse_cloth', 'reverse_both'):
        data['cloth_interval'].reverse()
    if case in ('reverse_cable', 'reverse_both'):
        data['cable_interval'].reverse()
    if case in ('shared', 'duplicate', 'corners', 'tail'):
        data.update(bindings=[[0, 0, 1, 0, 1], [0, 1, 0, 1, 0], [1, 1, 2, 1, 2]],
                    cloth_interval=[[0, .5], [.75, 0], [.25, 1]], cable_interval=[[0, .5], [.5, 1], [1, 0]],
                    stiffness=[1, 2, .5], damping=[.5, 0, 1])
        if case == 'duplicate':
            data['bindings'][1] = data['bindings'][0]
        if case == 'corners':
            data['reference'] = uv[faces]
            data['reference'][1] = [[0, 0], [0, 4], [1, 0]]
        if case == 'tail':
            rng = np.random.default_rng(170)
            water[:] = rng.random(water.shape, dtype=np.float32)
            cable += rng.uniform(-.25, .25, cable.shape).astype(np.float32)
            cloth_speed[:] = rng.uniform(-1, 1, cloth.shape)
            data.update(active=rng.random((count, 3)) > .2, enabled=rng.random(water.shape) > .1,
                        cable_interval=rng.random((count, 3, 2), dtype=np.float32))
    elif case == 'short':
        data.update(cloth_interval=[.5, .5 + 2**-20], cable_interval=[.25 + 2**-19, .25])
    elif case.startswith('zero_'):
        data[case[5:] + '_interval'] = [.25, .25]
    elif case.startswith('collapsed_'):
        position = data[case[10:] + '_position']
        position[:, 1] = position[:, 0]
    elif case == 'invalid_uv':
        uv[2] = [1, 0]
    elif case == 'moisture':
        water[:, 0] = [0, .5, 1, -1, np.nan, 4, 5]
    elif case == 'disabled':
        data.update(enabled=np.arange(count)[:, None] % 2 == 0, active=np.arange(count)[:, None] % 3 != 0)
    elif case == 'padding':
        data.update(bindings=[[0, 0, 1, 0, 1], [-1, -1, 8, 2, 99]], active=[True, False],
                    cloth_interval=[[0, 1], [np.nan, -1]], stiffness=[2, np.nan])
    elif case == 'drag':
        data.update(stiffness=0, damping=np.arange(count, dtype=np.float32)[:, None])
    elif case == 'empty':
        data['bindings'] = np.empty((0, 5), np.int32)
    elif case == 'free':
        cloth[:, 3, 2] = 0
        cloth *= 1.25
        cable[:, :2] = cloth[:, :2]
        data.update(alpha_weft=.5, cable_interval=data['cloth_interval'], damping=0)
    return data


def _check(actual, expected):
    assert actual._fields == expected._fields == BINDING.writes
    worst = (0., '', 0)
    for name, value, ref in zip(BINDING.writes, actual, expected, strict=True):
        assert value.shape == ref.shape and value.dtype == ref.dtype
        if ref.dtype == np.bool_:
            np.testing.assert_array_equal(value, ref)
            continue
        assert ref.dtype == np.float32 and np.isfinite(value).all()
        if not ref.size:
            continue
        error = abs(value.astype(np.float64) - ref)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(ref.astype(np.float64))))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= 1, (name, index, value[index], ref[index], ratio[index])
        worst = max(worst, (float(ratio[index]), name, int(index[0])))
    np.testing.assert_array_equal(actual.reference_metric[~expected.face_valid], 0)
    for field in actual[3:13]:
        np.testing.assert_array_equal(field[~expected.valid], 0)
    np.testing.assert_array_equal(actual.cable_point_force, -actual.cloth_point_force)
    inactive = ~expected.valid.any(axis=1)
    np.testing.assert_array_equal(actual.cloth_attachment[inactive], 0)
    np.testing.assert_array_equal(actual.cable_force[inactive], 0)
    np.testing.assert_array_equal(actual.cloth_force[inactive], actual.internal_force[inactive])


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', CASES)
def test_wet_seam(level, case, tmp_path):
    from nki import _config

    from neuron_sim.coupling.deformable.wet_cloth_cable import kernel
    from neuron_sim.runtime.conv import CAPACITY, Kernel
    from tests.support.kernel_contract_checks import simulator_only

    count = 129 if case == 'tail' else 1 if case == 'forward' else 7
    data = _scene(case, count)
    expected = numpy_ref(**data)
    assert kernel.BINDING is BINDING
    calls = 0
    simulate = Kernel.simulate_batch

    def launch(program, *args):
        nonlocal calls
        calls += 1
        assert program.reads == BINDING.reads and program.writes == BINDING.writes
        if level == 'nki':
            with simulator_only():
                outputs = simulate(program, *args)
        else:
            folder = tmp_path / str(calls)
            folder.mkdir()
            helper = compile_support.namespace()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = helper['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                                       simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= CAPACITY
            assert report['instructions']['DMA'] == program.instructions['DMA']
        for index in (1, 7):
            assert np.isin(outputs[index], (0., 1.)).all()
        return outputs

    with patch.object(Kernel, 'simulate_batch', launch):
        actual = kernel.wet_cloth_cable(**data)
    assert calls == (count + 127) // 128
    _check(actual, expected)
    if case == 'forward':
        assert (abs(actual.reference_length - 2.5) <= 16 * np.finfo(np.float32).eps * 3.5).all()
        np.testing.assert_array_equal(actual.length, 2.)
        np.testing.assert_array_equal(actual.cloth_point_force[..., 1], 2.)
    if case == 'short':
        assert actual.valid.all() and (actual.cloth_point_force[..., 1] > 0).all()
    if case == 'free':
        for field in (actual.internal_force, *actual[11:]):
            np.testing.assert_array_equal(field, 0.)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, expected, scale=None):
    expected = np.asarray(expected, np.float64)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(expected) if scale is None else scale))
    ratio = abs(actual.astype(np.float64) - expected) / bound
    assert np.all(ratio <= 1), ratio.max()


def scene(dtype, count=1):
    def batch(points):
        return np.tile(np.array(points, dtype), (count, 1, 1))

    cloth = batch([[0, 0, 0], [2, 0, 0], [0, 1, 0]])
    cable = batch([[0, 1, 0], [2, 1, 0], [4, 1, 0]])
    return dict(reference=cloth[0, :, :2].copy(), faces=np.array([[0, 1, 2]]), bindings=[[0, 0, 1, 0, 1]],
                cloth_position=cloth, cable_position=cable, cloth_velocity=np.zeros_like(cloth),
                cable_velocity=np.zeros_like(cable), moisture=np.zeros((count, 1), dtype),
                alpha_warp=.5, alpha_weft=-.25, warp=4, weft=2, shear=3,
                cloth_interval=[0, 1], cable_interval=[0, 1], stiffness=2, damping=3)


def test_ports():
    assert BINDING is schema.BINDING
    assert BINDING.segment == 'wet_cloth_cable' and schema.STAGES == ()
    assert BINDING.reads == tuple(signature(wet_cloth_cable).parameters)[3:]
    assert BINDING.writes == WetClothCable._fields


def test_cycle(dtype):
    data = scene(dtype)
    data['bindings'] = [[0, 1, 2, 0, 1]]
    data['reference'] = data['reference'][data['faces']]
    for water in (0, 1, .5, 0):
        data['moisture'][:] = water
        result = wet_cloth_cable(**data)
        along, across = 1 + water / 2, 1 - water / 4
        expected = np.diag([(2 * along)**2, across**2])
        np.testing.assert_array_equal(result.reference_metric, [[expected]])
        check(result.reference_length, np.sqrt(expected.trace()))
        check(result.cloth_length, np.sqrt(5))
        horizontal, vertical = 1 - along**2, 1 - across**2
        internal = np.array([[[horizontal, vertical, 0], [-horizontal, 0, 0], [0, -vertical, 0]]])
        np.testing.assert_array_equal(result.internal_force, internal)
        check(result.cloth_force - result.cloth_attachment, internal)
    np.testing.assert_array_equal(data['reference'], [[[0, 0], [2, 0], [0, 1]]])


@pytest.mark.parametrize('scale', [1, 1.25, 1.5])
def test_free_uniform_growth(dtype, scale):
    data = scene(dtype)
    data['alpha_weft'] = .5
    data['moisture'][:] = 2 * (scale - 1)
    data['cloth_position'] *= scale
    data['cable_position'][:, :2] = data['cloth_position'][:, :2]
    result = wet_cloth_cable(**data)
    np.testing.assert_array_equal(result.reference_metric, [[np.diag([4, 1]) * scale**2]])
    for length in result[3:7]:
        np.testing.assert_array_equal(length, 2 * scale)
    assert result.valid.all()
    for load in (result.internal_force, *result[11:]):
        np.testing.assert_array_equal(load, 0)


@pytest.mark.parametrize('reverse_cloth', [False, True])
@pytest.mark.parametrize('reverse_cable', [False, True])
def test_oriented_linear_moments(dtype, reverse_cloth, reverse_cable):
    data = scene(dtype)
    data['cable_position'][0, 1, 0] = 4
    data['cloth_velocity'][0, :2, 2] = [1, 3]
    data['cable_velocity'][0, :2, 2] = [-1, 2]
    cloth = np.array([.25, .75])[::-1 if reverse_cloth else 1]
    cable = np.array([0, .75])[::-1 if reverse_cable else 1]
    data.update(cloth_interval=cloth, cable_interval=cable)
    result = wet_cloth_cable(**data)
    for value in result:
        assert value.dtype == (np.bool_ if value is result.face_valid or value is result.valid else dtype)
    np.testing.assert_array_equal(result.cloth_length, 1)
    np.testing.assert_array_equal(result.cable_length, 3)
    np.testing.assert_array_equal(result.length, 2)
    start, end = np.column_stack((2 * (4 * cable - 2 * cloth), [2, 2], 3 * (3 * cable - 2 * cloth - 2)))

    def integral(span):
        second = (span[0] * (2 * start + end) + span[1] * (start + 2 * end)) / 3
        return np.array([[start + end - second, second, np.zeros(3)]])

    check(result.cloth_attachment, integral(cloth))
    check(result.cable_force, -integral(cable))
    np.testing.assert_array_equal(result.cloth_point_force, -result.cable_point_force)
    for sample, sign in enumerate((-1, 1)):
        fraction = .5 + sign / np.sqrt(12)
        left, right = (pair[0] * (1 - fraction) + pair[1] * fraction for pair in (cloth, cable))
        check(result.cloth_point[0, 0, sample], [2 * left, 0, 0])
        check(result.cable_point[0, 0, sample], [4 * right, 1, 0])
        check(result.relative_velocity[0, 0, sample], [0, 0, 3 * right - 2 * left - 2])
        check(result.cloth_point_force[0, 0, sample], start * (1 - fraction) + end * fraction)


def test_shared_nodes_and_overlapping_rows(dtype):
    data = scene(dtype)
    data.update(bindings=[[0, 0, 1, 0, 1], [0, 1, 0, 1, 0], [0, 1, 0, 1, 2]],
                cloth_interval=[[0, .5], [0, .5], [0, 1]], cable_interval=[[0, .5], [0, .5], [0, 1]])
    result = wet_cloth_cable(**data)
    check(result.cloth_force, [[[16/3, 4, 0], [8/3, 4, 0], [0, 0, 0]]])
    check(result.cable_force, [[[0, -2, 0], [-8/3, -4, 0], [-16/3, -2, 0]]])
    check(result.cloth_force.sum(1) + result.cable_force.sum(1), 0,
          np.array([[16, 16, 0]]))


def test_local_corners_on_adjacent_faces(dtype):
    data = scene(dtype)
    data.update(faces=np.array([[0, 1, 2], [3, 2, 1]]), moisture=np.array([[0, 1]], dtype),
                reference=np.array([[[0, 0], [2, 0], [0, 1]], [[0, 0], [0, 4], [1, 0]]], dtype),
                bindings=[[0, 1, 2, 0, 1], [1, 1, 2, 1, 0]], stiffness=0, damping=[1, 2])
    data['cloth_position'] = np.array([[[0, 0, 0], [3, 0, 0], [0, 4, 0], [3, 4, 0]]], dtype)
    data['cloth_velocity'] = np.zeros_like(data['cloth_position'])
    data['cable_position'][0, 1] = [0, 1, 3]
    data['cable_velocity'][:, :, 2] = 1
    result = wet_cloth_cable(**data)
    check(result.reference_length, [[np.sqrt(5), np.sqrt(11.25)]])
    np.testing.assert_array_equal(result.length, [[4, 4]])
    check(result.cloth_attachment, [[[0, 0, 0], [0, 0, 6], [0, 0, 6], [0, 0, 0]]])
    check(result.cable_force, [[[0, 0, -6], [0, 0, -6], [0, 0, 0]]])


def test_empty_seam(dtype):
    data = scene(dtype)
    data['bindings'] = np.empty((0, 5), np.int32)
    data['moisture'][:] = 1
    result = wet_cloth_cable(**data)
    assert result.cloth_point.shape == (1, 0, 2, 3)
    np.testing.assert_array_equal(result.cable_force, 0)
    np.testing.assert_array_equal(result.cloth_force, [[[-1.25, .4375, 0], [1.25, 0, 0], [0, -.4375, 0]]])


@pytest.mark.parametrize('side', ['cable', 'cloth'])
@pytest.mark.parametrize('mode', ['zero_span', 'collapse', 'same_node'])
def test_degenerate(dtype, side, mode):
    data = scene(dtype)
    if mode == 'zero_span':
        data[side + '_interval'] = [.25, .25]
    elif mode == 'collapse':
        data[side + '_position'][:, 1] = data[side + '_position'][:, 0]
    else:
        data['bindings'][0][2 if side == 'cloth' else 4] = 0
    result = wet_cloth_cable(**data)
    assert result.face_valid.all()
    for field in result[3:-1]:
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.cloth_force, result.internal_force)


def test_invalid_face_and_padding(dtype):
    data = scene(dtype, 3)
    data['moisture'][1] = np.nan
    data.update(enabled=[[True], [True], [False]], active=[True, False], stiffness=[2, np.nan],
                bindings=[[0, 0, 1, 0, 1], [-1, -1, 7, -1, 99]], cable_interval=[[0, 1], [np.nan, -1]])
    result = wet_cloth_cable(**data)
    np.testing.assert_array_equal(result.face_valid[:, 0], [True, False, False])
    np.testing.assert_array_equal(result.valid, [[True, False], [False, False], [False, False]])
    for field in result[3:13]:
        np.testing.assert_array_equal(field[:, 1], 0)
    for field in result:
        np.testing.assert_array_equal(field[1:], 0)
    check(result.cloth_force[0], [[0, 2, 0], [0, 2, 0], [0, 0, 0]])


@pytest.mark.parametrize('count', [1, 7, 129])
def test_batch(dtype, count):
    data = scene(dtype, count)
    index = np.random.default_rng(7070).permutation(count)
    water = index / 128
    height = 1 + water
    speed = water - .5
    active = index % 3 != 1
    data['moisture'][:, 0] = water
    data['cable_position'][:, :, 1] = height[:, None]
    data['cable_velocity'][:, :, 2] = speed[:, None]
    data['active'] = active[:, None]
    result = wet_cloth_cable(**data)
    np.testing.assert_array_equal(result.valid[:, 0], active)
    np.testing.assert_array_equal(result.reference_length[:, 0], active * (2 + water))
    load = np.zeros((count, 3, 3))
    load[:, :2, 1] = (active * 2 * height)[:, None]
    load[:, :2, 2] = (active * 3 * speed)[:, None]
    check(result.cloth_attachment, load)
    check(result.cable_force, -load)
    internal = np.zeros_like(load)
    internal[:, 0, 0] = 1 - (1 + water / 2)**2
    internal[:, 0, 1] = 1 - (1 - water / 4)**2
    internal[:, 1, 0] = -internal[:, 0, 0]
    internal[:, 2, 1] = -internal[:, 0, 1]
    check(result.cloth_force, internal + load)
    for field in result[3:-1]:
        np.testing.assert_array_equal(field[~active], 0)


@pytest.mark.parametrize(('key', 'value', 'error'), [
    ('bindings', [[0, 0, 3, 0, 1]], IndexError), ('bindings', [[0, 0, 1, -1, 1]], IndexError),
    ('active', 1, TypeError), ('cloth_interval', [0, 1.1], ValueError), ('damping', -1, ValueError),
    ('stiffness', np.inf, ValueError), ('cable_interval', [np.nan, 1], ValueError),
])
def test_reject_bad_binding(key, value, error):
    data = scene(np.float32)
    data[key] = value
    with pytest.raises(error):
        wet_cloth_cable(**data)
