"""Closed-form exchange and independent dense interface assembly, then the same interface frames exercised on
NKI and compiled trn2 instructions.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.thermal.fem_interface_heat.reference import InterfaceSide, fem_interface_heat
from neuron_sim.fem.thermal.fem_interface_heat.reference import fem_interface_heat as numpy_ref
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected, scale=None):
    expected = np.asarray(expected, float)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(expected) if scale is None else scale))
    ratio = abs(actual.astype(float) - expected) / bound
    assert np.max(ratio, initial=0) <= 1


def _side(dtype, value, capacity):
    reference = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 1]], dtype)
    return InterfaceSide(reference, np.array([[2, 1, 3, 0]]), reference[:1], np.array([0]),
                         reference[None], np.array([[value, 2, 5, 7]], dtype), capacity)


def test_two_capacities(dtype):
    hot = _side(dtype, 20, 2)
    cold = _side(dtype, 4, 4)
    for step in range(1, 5):
        result = fem_interface_heat(hot, cold, 3, 2)
        difference = 16 * .5**step
        _reference_check(result.temperature_a, [[(28 + 2 * difference) / 3, 2, 5, 7]])
        _reference_check(result.temperature_b, [[(28 - difference) / 3, 2, 5, 7]])
        _reference_check(result.pair_heat, [[4 * difference / 3]])
        hot = hot._replace(temperature=result.temperature_a)
        cold = cold._replace(temperature=result.temperature_b)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_dense_interface(dtype, nenv):
    rng = np.random.default_rng(34034)

    def field(low, high, *shape):
        return rng.uniform(low, high, (nenv, *shape)).astype(dtype)

    base = _side(dtype, 0, 1)
    other = np.vstack((base.reference, np.array([[0, 0, -2]], dtype)))
    interp_a = np.array([[.5, .25, .25, 0], [.125, .75, .125, 0], [.25, .25, .5, 0]], dtype)
    interp_b = np.array([[.125, .25, 0, .625, 0], [.5, .125, 0, 0, .375], [.25, .5, 0, .25, 0]], dtype)
    side_a = base._replace(points=interp_a @ base.reference, face=np.zeros(3, int),
                           position=base.reference * field(.5, 2, 1, 3), temperature=field(-3, 5, 4),
                           capacity=field(.5, 3, 4), fraction=np.array([.25, .5, .25], dtype))
    side_b = InterfaceSide(other, np.array([[3, 0, 2, 1], [1, 4, 0, 2]]), interp_b @ other,
                           np.array([0, 1, 0]), other * field(.5, 2, 1, 3), field(-3, 5, 5), field(1, 4, 5))
    resistance = field(.5, 3, 3)
    active = rng.random((nenv, 3)) > .2
    active[0] = True
    dt = field(.01, .2)
    state = np.hstack((side_a.temperature, side_b.temperature)).astype(float)
    capacity = np.hstack((side_a.capacity, side_b.capacity)).astype(float)
    result = fem_interface_heat(side_a, side_b, resistance, dt, active=active)
    assert all(value.dtype == dtype for value in result)
    jump = np.hstack((interp_a, -interp_b)).astype(float)
    area_a = side_a.position[:, 1, 0].astype(float) * side_a.position[:, 2, 1] / 2
    area_b = side_b.position[:, 1, 0].astype(float) * side_b.position[:, 3, 2] / 2
    area = active * np.minimum(area_a[:, None] * [.25, .5, .25], area_b[:, None] * [.5, 2, .5])
    factor = dt[:, None].astype(float) * area / resistance
    matrix = np.stack([-jump.T @ np.diag(row) @ jump for row in factor])
    nodal = (matrix @ state[..., None])[..., 0]
    pair = factor * (state @ jump.T)
    scale = abs(pair) @ abs(jump)
    _reference_check(result.point_temperature_a, state[:, :4] @ interp_a.T)
    _reference_check(result.point_temperature_b, state[:, 4:] @ interp_b.T)
    _reference_check(result.effective_area, area)
    _reference_check(result.pair_heat, pair)
    actual = np.hstack((result.nodal_heat_a, result.nodal_heat_b))
    _reference_check(actual, nodal, scale)
    _reference_check(np.hstack((result.temperature_a, result.temperature_b)), state + nodal / capacity)
    _reference_check(actual.sum(axis=1), np.zeros(nenv), abs(nodal).sum(axis=1))
    np.testing.assert_array_equal(actual[:, [3, 6]], 0)
    np.testing.assert_array_equal(result.pair_heat[~active], 0)
    np.testing.assert_array_equal(np.hstack((side_a.temperature, side_b.temperature)), state)


@pytest.mark.parametrize('case', ['insulated', 'inactive', 'collapsed', 'outside', 'interior', 'zero_dt', 'equal'])
def test_no_exchange(dtype, case):
    first = _side(dtype, 12, 1)
    second = _side(dtype, 12 if case == 'equal' else 4, 2)
    if case == 'collapsed':
        second = second._replace(position=np.zeros_like(second.position))
    if case in ('outside', 'interior'):
        point = [3, .25, 0] if case == 'outside' else [.25, .25, .25]
        second = second._replace(points=np.array([point], dtype))
    result = fem_interface_heat(first, second, np.inf if case == 'insulated' else 1,
                                0 if case == 'zero_dt' else 1, active=case != 'inactive')
    np.testing.assert_array_equal(result.effective_area, int(case in ('insulated', 'zero_dt', 'equal')))
    for value in (result.pair_heat, result.nodal_heat_a, result.nodal_heat_b):
        np.testing.assert_array_equal(value, 0)
    np.testing.assert_array_equal(result.temperature_a, first.temperature)
    np.testing.assert_array_equal(result.temperature_b, second.temperature)


def test_uniform_temperature(dtype):
    side = _side(dtype, 1, 1)._replace(temperature=np.full((1, 4), 293.15, dtype))
    other = side._replace(points=np.array([[.34, .51, 0]], dtype))
    result = fem_interface_heat(side, other, .01, .2)
    np.testing.assert_array_equal(result.pair_heat, 0)
    np.testing.assert_array_equal(result.temperature_b, other.temperature)


def test_empty(dtype):
    side = _side(dtype, 1, 0)
    empty = side._replace(points=side.points[:0], face=side.face[:0])
    result = fem_interface_heat(empty, empty, 1, 1)
    assert result.pair_heat.shape == (1, 0)
    np.testing.assert_array_equal(result.temperature_a, side.temperature)
    np.testing.assert_array_equal(result.temperature_b, side.temperature)


def test_partial_contact(dtype):
    first = _side(dtype, 12, [2, 0, 0, 0])
    first = first._replace(points=first.reference[[0, 1]], face=np.array([0, 0]))
    second = first._replace(points=first.reference[[2, 0]], capacity=[0, 0, 1, 0])
    result = fem_interface_heat(first, second, 1, 1, active=[True, False])
    np.testing.assert_array_equal(result.effective_area, [[.5, 0]])
    np.testing.assert_array_equal(result.nodal_heat_a, [[-3.5, 0, 0, 0]])
    np.testing.assert_array_equal(result.nodal_heat_b, [[0, 0, 3.5, 0]])
    np.testing.assert_array_equal(result.temperature_a, [[10.25, 2, 5, 7]])
    np.testing.assert_array_equal(result.temperature_b, [[12, 2, 8.5, 7]])


@pytest.mark.parametrize('resistance', [0, -1, np.nan])
def test_invalid_resistance(dtype, resistance):
    side = _side(dtype, 1, 1)
    with pytest.raises(ValueError, match='resistance'):
        fem_interface_heat(side, side, resistance, 1)


CASES = [('closed', 1), ('shared', 7), ('insulated', 7), ('reordered', 7),
         ('unbound', 7), ('collapse', 7), ('tail', 129)]


def _case(case, nenv):
    rng = np.random.default_rng(134)
    ref = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    other = np.vstack((ref, np.array([[0, 0, -2]], np.float32)))
    weights_a = np.array([[.5, .25, .25, 0], [.125, .75, .125, 0], [.25, .25, .5, 0]], np.float32)
    weights_b = np.array([[.125, .25, 0, .625, 0], [.5, .125, 0, 0, .375], [.25, .5, 0, .25, 0]], np.float32)

    def field(low, high, *shape):
        return rng.uniform(low, high, (nenv, *shape)).astype(np.float32)

    if case == 'closed':
        hot = InterfaceSide(ref, np.arange(4)[None], ref[:1], np.array([0]), ref[None],
                            np.array([[20, 3, 2, 1]], np.float32), 2)
        cold = hot._replace(temperature=np.array([[4, 2, 1, 0]], np.float32), capacity=4)
        return hot, cold, 2, 1, True
    side_a = InterfaceSide(ref, np.array([[2, 1, 3, 0]]), weights_a @ ref, np.zeros(3, int),
                           ref + field(-.25, .25, 4, 3), field(-4, 6, 4), field(.5, 3, 4),
                           np.array([.25, .5, .25], np.float32))
    side_b = InterfaceSide(other, np.array([[3, 0, 2, 1], [1, 4, 0, 2]]), weights_b @ other, np.array([0, 1, 0]),
                           other + field(-.35, .35, 5, 3), field(-5, 7, 5), field(.5, 4, 5))
    resistance = field(.3, 3, 3)
    active = rng.random((nenv, 3)) > .25
    active[0] = True
    dt = field(.01, .3)
    if case == 'insulated':
        resistance[:] = np.inf
        side_a.capacity.fill(0)
        side_b.capacity.fill(0)
    elif case == 'reordered':
        order = [1, 0, 2, 4, 3]
        side_b = side_b._replace(reference=other[order], position=side_b.position[:, order],
                                 temperature=side_b.temperature[:, order], capacity=side_b.capacity[:, order],
                                 tets=np.argsort(order)[side_b.tets[::-1, ::-1]], face=np.array([1, 0, 1]))
    elif case == 'unbound':
        side_a.points[1] = [.1, .1, .1]
        side_b.points[0] = [7, 4, -2]
    elif case == 'collapse':
        side_a.position[::2, 1] = side_a.position[::2, 0]
        side_b.position[1::2, 3] = side_b.position[1::2, 0]
        dt[-1] = 0
    elif case == 'tail':
        active[-1] = [True, False, True]
        resistance[-1, 2] = np.inf
        side_a.temperature[-1] += 10
    return side_a, side_b, resistance, dt, active


def _kernel_check(case, args, actual):
    side_a, side_b, resistance, dt, active = args
    expected = numpy_ref(side_a, side_b, resistance, dt, active=active)
    assert actual._fields == expected._fields
    bound = 16 * np.finfo(np.float32).eps
    ratios = {}
    for name, result, ref in zip(expected._fields, actual, expected, strict=True):
        assert result.dtype == ref.dtype == np.float32 and result.shape == ref.shape
        assert np.isfinite(result).all() and np.isfinite(ref).all()
        error = abs(result.astype(float) - ref)
        ratio = error / (bound * (1 + abs(ref.astype(float))))
        ratios[name] = float(ratio.max())
        assert ratios[name] <= 1, (name, ratios[name], np.unravel_index(ratio.argmax(), ratio.shape))
        np.testing.assert_array_equal(result[ref == 0], 0)
    np.testing.assert_array_equal(actual.effective_area > 0, expected.effective_area > 0)
    np.testing.assert_array_equal(actual.pair_heat != 0, expected.pair_heat != 0)
    for side, heat, updated, ref_heat, sign in (
        (side_a, actual.nodal_heat_a, actual.temperature_a, expected.nodal_heat_a, -1),
        (side_b, actual.nodal_heat_b, actual.temperature_b, expected.nodal_heat_b, 1),
    ):
        silent = ref_heat == 0
        np.testing.assert_array_equal(updated[silent].view(np.uint32), side.temperature[silent].view(np.uint32))
        residual = heat.sum(axis=1, dtype=float) - sign * actual.pair_heat.sum(axis=1, dtype=float)
        scale = abs(ref_heat).sum(axis=1, dtype=float) + abs(expected.pair_heat).sum(axis=1, dtype=float)
        assert (abs(residual) <= bound * (1 + scale)).all()
    if case == 'closed':
        np.testing.assert_array_equal(actual.pair_heat, [[8]])
        np.testing.assert_array_equal(actual.temperature_a, [[16, 3, 2, 1]])
        np.testing.assert_array_equal(actual.temperature_b, [[6, 2, 1, 0]])
    if case == 'tail':
        assert actual.pair_heat[-1, 0] > 0


@pytest.mark.simulator
@pytest.mark.parametrize(('case', 'nenv'), CASES)
def test_nki(case, nenv, monkeypatch):
    from neuron_sim.fem.thermal.fem_interface_heat import kernel as device

    args = _case(case, nenv)
    side_a, side_b, resistance, dt, active = args
    kernel = device.build(side_a, side_b)
    launches = []
    simulate = device.nki.simulate

    def traced(function):
        launches.append(function)
        return simulate(function)

    monkeypatch.setattr(device.nki, 'simulate', traced)
    actual = kernel.run(side_a, side_b, resistance, dt, active=active)
    assert launches == [kernel.function] * ((nenv + 127) // 128)
    _kernel_check(case, args, actual)


@pytest.mark.simulator
def test_nki_reuse_across_frames():
    from neuron_sim.fem.thermal.fem_interface_heat import kernel as device

    hot, cold, resistance, dt, active = _case('closed', 1)
    kernel = device.build(hot, cold)
    first = kernel.run(hot, cold, resistance, dt, active=active)
    moved = hot.position.copy()
    moved[:, 1] *= .5
    warm = hot._replace(position=moved, temperature=first.temperature_a, capacity=1)
    hotter = cold._replace(temperature=first.temperature_b + 18)
    second = kernel.run(warm, hotter, 4, .5)
    _kernel_check('second', (warm, hotter, 4, .5, True), second)
    np.testing.assert_array_equal(second.pair_heat, [[-.5]])
    np.testing.assert_array_equal(second.temperature_a[:, 0], [16.5])
    np.testing.assert_array_equal(hot.temperature[:, 0], [20])


@pytest.mark.simulator
def test_nki_zero_capacity():
    from neuron_sim.fem.thermal.fem_interface_heat import kernel as device

    hot, cold, resistance, dt, active = _case('closed', 1)
    hot = hot._replace(capacity=0)
    with pytest.raises(ValueError, match='capacity'):
        device.fem_interface_heat(hot, cold, resistance, dt, active=active)


@pytest.mark.simulator
def test_nki_empty():
    from neuron_sim.fem.thermal.fem_interface_heat import kernel as device

    hot, cold, resistance, dt, active = _case('closed', 1)
    empty = [side._replace(face=side.face[:0], points=side.points[:0]) for side in (hot, cold)]
    result = device.fem_interface_heat(*empty, resistance, dt, active=active)
    assert result.pair_heat.shape == (1, 0)
    np.testing.assert_array_equal(result.temperature_a, hot.temperature)
    np.testing.assert_array_equal(result.temperature_b, cold.temperature)


@pytest.mark.compiled
@pytest.mark.parametrize(('case', 'nenv'), CASES)
def test_trn2(case, nenv, tmp_path, monkeypatch):
    from neuron_sim.fem.thermal.fem_interface_heat import kernel as device
    from neuron_sim.runtime.conv import CAPACITY

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = compiled.namespace()
    args = _case(case, nenv)
    side_a, side_b, resistance, dt, active = args
    kernel = device.build(*(side._replace(position=None, temperature=None, capacity=None) for side in (side_a, side_b)))
    data = kernel.frame(side_a, side_b, resistance, dt, active=active)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    batches = []
    for index, fields in enumerate(kernel.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        neff, outputs = compiler['compile_trn2'](kernel.function, *fields, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
        counts = compiler['instruction_counts'](folder)
        assert Path(neff).stat().st_size > 0 and counts['TENSOR_TENSOR'] > 0
        assert all(output.shape[:2] == (128, 1) and output.shape[-1] == 1 for output in outputs)
        batches.append(outputs)
    assert len(batches) == (nenv + 127) // 128
    actual = device.FemInterfaceHeat(*(np.concatenate(chunks)[:nenv, 0, :, 0] for chunks in zip(*batches, strict=True)))
    _kernel_check(case, args, actual)
