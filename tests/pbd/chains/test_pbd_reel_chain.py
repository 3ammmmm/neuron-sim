"""Length ledgers, closed-form loading and a scalar segment-by-segment reference, then identical reel bindings
exercised in NKI and trn2 instruction simulation.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.chains.pbd_reel_chain.reference import pbd_reel_chain
from neuron_sim.pbd.chains.pbd_reel_chain.reference import pbd_reel_chain as reference


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _line(dtype):
    position = np.zeros((1, 5, 3), dtype=dtype)
    position[0, :, 0] = [0, 2, 3, 4, 6]
    return dict(timestep=.5, position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.array([[0, 1, 1, 1, 1]], dtype),
                chains=np.arange(5)[None], segment_length=np.array([[1, .5, 1.5, 1]], dtype),
                available_length=np.array([[.5]], dtype), reel_speed=np.zeros((1, 1), dtype),
                min_length=np.zeros((1, 1), dtype), max_length=np.array([[4]], dtype),
                compliance=np.zeros((1, 1), dtype), valid=np.ones((1, 5), bool),
                constraint_valid=np.ones((1, 1), bool), iterations=3)


def test_length_ledger(dtype):
    args = _line(dtype)
    args['inv_mass'].fill(0)
    args['position'][0, 0, 0] = -0.
    for speed, length, change, last, rest in [
        (6, 3.5, 3, 3, [1, .5, 1.5, .5]),
        (0, 3.5, 0, 3, [1, .5, 1.5, .5]),
        (-4, 1.5, -2, 1, [1, .5, 0, 0]),
        (9, 4, 2.5, 3, [1, .5, 1.5, 1]),
        (1, 4, 0, 3, [1, .5, 1.5, 1]),
        (-10, 0, -4, -1, [0, 0, 0, 0]),
        (2, 1, 1, 0, [1, 0, 0, 0]),
    ]:
        args['reel_speed'].fill(speed)
        before = args['available_length'].copy()
        out = pbd_reel_chain(**args)
        np.testing.assert_array_equal(args['available_length'], before)
        np.testing.assert_array_equal(out.available_length, [[length]])
        np.testing.assert_array_equal(out.actual_change, [[change]])
        np.testing.assert_array_equal(out.end_segment, [[last]])
        np.testing.assert_array_equal(out.rest_length, [[rest]])
        assert out.position.tobytes() == args['position'].tobytes()
        for field in (out.velocity, out.multiplier, out.drive_work):
            assert field.tobytes() == np.zeros_like(field).tobytes()

        args['available_length'] = out.available_length


@pytest.mark.parametrize('speed,target,work', [(-2, .25, 1.75), (2, .75, -1.25), (0, .5, 0)])
def test_reference_limited_work(dtype, speed, target, work):
    args = _line(dtype)
    args['min_length'].fill(.25)
    args['max_length'].fill(.75)
    args['reel_speed'].fill(speed)
    out = pbd_reel_chain(**args)
    np.testing.assert_array_equal(out.multiplier, [[target - 2]])
    np.testing.assert_array_equal(out.drive_work, [[work]])
    np.testing.assert_array_equal(out.position[0, :, 0], [0, target, 3, 4, 6])
    np.testing.assert_array_equal(out.velocity[0, :, 0], [0, 2 * (target - 2), 0, 0, 0])


def test_migrated_endpoint(dtype):
    """Tail (3,4) -> (3,2.5) -> (2.6,2.7) -> (2.6,2.5); responses 1,5,1."""
    args = _line(dtype)
    args['reel_speed'].fill(4)
    out = pbd_reel_chain(**args)
    np.testing.assert_array_equal(out.end_segment, [[2]])
    np.testing.assert_array_equal(out.position[0, [0, 1, 4], 0], [0, 2, 6])
    _reference_check(out.position[0, 2:4, 0], np.array([2.6, 2.5]))
    _reference_check(out.drive_work, np.array([[-8 * (1.5 + .2 + .2)]]))


def _reference_check(actual, reference):
    bound = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(reference))
    ratio = np.max(np.abs(actual.astype(float) - reference) / bound)
    assert ratio <= 1, ratio
    return float(ratio)


def test_slack_taut_pause_release(dtype):
    args = _line(dtype)
    args['position'][0, 1, 0] = .375
    args['compliance'].fill(.25)
    for speed, final, multiplier, work in [(0, .375, 0, 0), (-.5, .3125, -.0625, .0625),
                                           (0, .25, 0, 0), (1, .1875, 0, 0)]:
        args['reel_speed'].fill(speed)
        out = pbd_reel_chain(**args)
        np.testing.assert_array_equal(out.position[0, 1], [final, 0, 0])
        np.testing.assert_array_equal(out.multiplier, [[multiplier]])
        np.testing.assert_array_equal(out.drive_work, [[work]])
        args.update(position=out.position, velocity=out.velocity, available_length=out.available_length)


def test_padding_crossing(dtype):
    args = _line(dtype)
    args['valid'][0, 2] = False
    args['inv_mass'][0, 2] = np.nan
    args['reel_speed'].fill(2)
    out = pbd_reel_chain(**args)
    np.testing.assert_array_equal(out.position[0, :, 0], [0, 2, 0, 4, 6])
    np.testing.assert_array_equal(out.available_length, [[1.5]])
    np.testing.assert_array_equal(out.drive_work, 0)
    args['available_length'] = out.available_length
    args['reel_speed'].fill(-2)
    out = pbd_reel_chain(**args)
    np.testing.assert_array_equal(out.position[0, :, 0], [0, .5, 0, 4, 6])
    np.testing.assert_array_equal(out.drive_work, [[6]])


def _reference(args):
    dt = args['timestep']
    start = args['position'].astype(float)
    valid = args['valid']
    weights = args['inv_mass'].astype(float)
    moving = valid & (weights > 0)
    predicted = np.where(valid[..., None], start, 0.)
    predicted[moving] += dt * (args['velocity'][moving].astype(float) + dt * args['acceleration'][moving].astype(float))
    final = predicted.copy()
    available = args['available_length'].astype(float)
    change = np.zeros_like(available)
    tension = np.zeros_like(available)
    work = np.zeros_like(available)
    terminal = np.full(available.shape, -1)
    rest = np.zeros((*available.shape, args['segment_length'].shape[1]))
    for env, points in enumerate(final):
        paths = {}
        for row, chain in enumerate(args['chains']):
            slot = env, row
            old = available[slot]
            if args['constraint_valid'][slot]:
                command = float(args['reel_speed'][slot]) * dt
                change[slot] = min(float(args['max_length'][slot]) - old,
                                   max(float(args['min_length'][slot]) - old, command))
                available[slot] += change[slot]
            left = available[slot]
            edges = []
            for edge, capacity in enumerate(args['segment_length'][row]):
                if left <= 0:
                    break
                terminal[slot] = edge
                edges.append((chain[edge], chain[edge + 1]))
                rest[env, row, edge] = min(left, float(capacity))
                left -= rest[env, row, edge]
            if args['constraint_valid'][slot] and all(valid[env, node] for pair in edges for node in pair):
                paths[row] = edges
        for _ in range(args['iterations']):
            for row, edges in paths.items():
                slot = env, row
                stretch = 0.
                pull = np.zeros_like(points)
                for edge, (first, second) in enumerate(edges):
                    vector = points[second] - points[first]
                    distance = np.linalg.norm(vector)
                    stretch += distance - rest[env, row, edge]
                    if distance:
                        pull[first] += vector / distance
                        pull[second] -= vector / distance
                response = sum(mass * (vec @ vec) for mass, vec in zip(weights[env], pull, strict=True))
                if response > 0:
                    load = max(0., (stretch + response * dt**2 * tension[slot]) /
                               (response * dt**2 + float(args['compliance'][slot])))
                    points += weights[env, :, None] * pull * ((load - tension[slot]) * dt**2)
                    tension[slot] = load
        for row in paths:
            for edge, capacity in enumerate(args['segment_length'][row]):
                before = min(float(capacity), max(0., float(args['available_length'][env, row])
                                                  - sum(map(float, args['segment_length'][row, :edge]))))
                work[env, row] += tension[env, row] * (before - rest[env, row, edge])
    velocity = np.zeros_like(final)
    velocity[moving] = (final[moving] - start[moving]) / dt
    return predicted, final, velocity, available, terminal, rest, -tension * dt**2, change, work


def _batch(dtype, count):
    rng = np.random.default_rng(78)
    shape = (count, 3)
    position = rng.uniform(-.75, .75, (count, 7, 3)).astype(dtype)
    position[::5, 2] = position[::5, 1]
    weights = rng.choice([.5, 1., 2.], size=position.shape[:2]).astype(dtype)
    weights[:, 0] = 0
    weights[::5, 1:3] = 0
    valid = np.ones_like(weights, bool)
    valid[::4, 6] = False
    enabled = np.ones(shape, bool)
    enabled[1::4, 1] = False
    return dict(timestep=.5, position=position, velocity=rng.normal(0, .125, position.shape).astype(dtype),
                acceleration=rng.normal(0, .25, position.shape).astype(dtype), inv_mass=weights,
                chains=np.array([[0, 1, 2, 3, 6], [4, 2, 5, 2, 3], [6, 3, 1, 4, 0]]),
                segment_length=np.array([[1, .5, .75, 1], [.75, 1, 1, .5], [.5, 1, .75, 1]], dtype),
                available_length=rng.choice([.375, 1.125, 2.625], shape).astype(dtype),
                reel_speed=rng.choice([-5., -.5, 0., 1., 5.], shape).astype(dtype),
                min_length=np.full(shape, .125, dtype), max_length=np.full(shape, 3.125, dtype),
                compliance=rng.choice([.125, .25, .5], shape).astype(dtype), valid=valid, constraint_valid=enabled)


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 5])
def test_segment_reference(dtype, count, iterations, record_property):
    args = _batch(dtype, count)
    args['iterations'] = iterations
    expected = _reference(args)
    result = pbd_reel_chain(**args)
    for name, actual, ref in zip(result._fields, result, expected, strict=True):
        if name == 'end_segment':
            assert actual.dtype.kind == 'i'
        else:
            assert actual.dtype == dtype
        if name in ('end_segment', 'available_length', 'actual_change', 'rest_length'):
            np.testing.assert_array_equal(actual, ref)
            continue
        record_property(name, _reference_check(actual, ref))
    fixed = args['inv_mass'] == 0
    assert result.position[fixed].tobytes() == args['position'][fixed].tobytes()
    np.testing.assert_array_equal(result.velocity[fixed], 0)
    np.testing.assert_array_equal(result.position[~args['valid']], 0)
    np.testing.assert_array_equal(result.multiplier[~args['constraint_valid']], 0)
    assert np.all(result.multiplier <= 0)


@pytest.mark.parametrize('field,value', [('timestep', 0), ('iterations', -1), ('min_length', .75),
                                         ('max_length', 5), ('compliance', -1), ('segment_length', 0),
                                         ('chains', 5), ('reel_speed', np.nan)])
def test_invalid_input(dtype, field, value):
    args = _line(dtype)
    if isinstance(args[field], np.ndarray):
        args[field].fill(value)
    else:
        args[field] = value
    with pytest.raises(ValueError):
        pbd_reel_chain(**args)


def _kernel_check(data, actual, expected):
    assert actual._fields == expected._fields
    for name, result, target in zip(expected._fields, actual, expected, strict=True):
        assert result.shape == target.shape
        if name == 'end_segment':
            assert result.dtype == np.int32
            np.testing.assert_array_equal(result, target)
            continue
        assert result.dtype == target.dtype == np.float32
        np.testing.assert_array_equal(np.isnan(result), np.isnan(target))
        finite = np.isfinite(target)
        np.testing.assert_array_equal(result[~finite], target[~finite])
        error = abs(result[finite].astype(float) - target[finite])
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(target[finite].astype(float))))
        assert ratio.max(initial=0) <= 1, name
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    for result, target in zip(actual[:3], expected[:3], strict=True):
        assert result[fixed].tobytes() == target[fixed].tobytes()
    inactive = ~data['constraint_valid'] | (expected.end_segment < 0)
    for result, target in ((actual.multiplier, expected.multiplier), (actual.drive_work, expected.drive_work)):
        assert result[inactive].tobytes() == target[inactive].tobytes()


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from neuron_sim.pbd.chains.pbd_reel_chain import kernel as reel
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        from tests.support.compiled import compile_trn2

    def execute(data, kernel=None, frame=0):
        model, packed = reel.prepare(**data)
        if kernel is None:
            kernel = reel.build(model)
        assert kernel.sbuf_peak <= 212984
        batches = []
        for index, inputs in enumerate(kernel.batches(packed)):
            if request.param == 'nki':
                outputs = kernel.simulate_batch(*inputs)
            else:
                folder = tmp_path / f'{frame}-{index}'
                folder.mkdir()
                neff, outputs = compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder),
                                             simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            assert len(outputs) == 9 and all(array.shape[:2] == (128, 1) for array in outputs)
            batches.append(outputs)
        assert len(batches) == (packed.nenv + 127) // 128
        actual = reel.unpack(model, batches, packed.nenv)
        _kernel_check(data, actual, reference(**data))
        return actual, kernel

    return execute


@pytest.mark.parametrize('speed,length,work', [(-2, .25, 1.75), (2, .75, -1.25), (0, .5, 0)])
def test_kernel_limited_work(run, speed, length, work):
    data = _line(np.float32)
    data['min_length'].fill(.25)
    data['max_length'].fill(.75)
    data['reel_speed'].fill(speed)
    result, _ = run(data)
    np.testing.assert_array_equal(result.drive_work, [[work]])
    np.testing.assert_array_equal(result.position[0, :, 0], [0, length, 3, 4, 6])


def test_reverse_and_cold_start(run):
    data = _line(np.float32)
    data['reel_speed'].fill(4)
    first, kernel = run(data)
    assert first.end_segment.item() == 2 and first.multiplier.item() < 0
    data.update(position=first.position, velocity=first.velocity, available_length=first.available_length)
    data['reel_speed'].fill(-4)
    second, _ = run(data, kernel, 1)
    assert second.end_segment.item() == 0 and second.multiplier.item() == -1.5
    assert second.drive_work.item() == 12
    data.update(position=second.position, velocity=second.velocity, available_length=second.available_length)
    third, _ = run(data, kernel, 2)
    assert third.end_segment.item() == -1 and third.multiplier.item() == third.drive_work.item() == 0
    np.testing.assert_array_equal(third.rest_length, 0)


@pytest.mark.parametrize('envs,rounds', [(7, 0), (7, 5), (129, 2)])
def test_shared_nodes(run, envs, rounds):
    data = _batch(np.float32, envs)
    data['iterations'] = rounds
    for key in ('inv_mass', 'velocity', 'acceleration', 'position'):
        data[key][~data['valid']] = np.nan
    for key in ('reel_speed', 'compliance'):
        data[key][~data['constraint_valid']] = np.nan
    data['position'][-1, 4, 2] += 1
    result, _ = run(data)
    if envs == 129:
        assert not np.array_equal(result.position[0], result.position[-1])


def test_nearly_coincident_after_projection(run):
    data = _batch(np.float32, 2048)
    for key, value in data.items():
        if isinstance(value, np.ndarray) and len(value) == 2048:
            data[key] = value[1664:1792]
    data['iterations'] = 5
    run(data)


def test_boundary_and_invalid_prefix(run):
    data = _line(np.float32)
    data['valid'][0, 2] = False
    data['reel_speed'].fill(1)
    first, kernel = run(data)
    assert first.end_segment.item() == 0 and first.multiplier.item() == -1
    data['reel_speed'].fill(2)
    next_frame, _ = run(data, kernel, 1)
    assert next_frame.end_segment.item() == 1 and next_frame.actual_change.item() == 1
    assert next_frame.multiplier.item() == next_frame.drive_work.item() == 0
    assert next_frame.position.tobytes() == next_frame.predicted_position.tobytes()


@pytest.mark.parametrize('mode', ['slack', 'fixed', 'coincident'])
def test_no_response(run, mode):
    data = _line(np.float32)
    data['reel_speed'].fill(-.25)
    if mode == 'fixed':
        data['inv_mass'].fill(0)
        data['position'][0, 1, 1] = -0.
    else:
        data['position'][0, 1, 0] = .125 if mode == 'slack' else 0
    result, _ = run(data)
    assert result.position.tobytes() == data['position'].tobytes()
    for field in (result.multiplier, result.velocity, result.drive_work):
        assert field.tobytes() == np.zeros_like(field).tobytes()


@pytest.mark.simulator
@pytest.mark.parametrize('empty', [False, True])
def test_nki_public_entry(empty):
    from neuron_sim.pbd.chains.pbd_reel_chain import kernel as reel
    data = _batch(np.float32, 129)
    data.update(timestep=.35, iterations=2)
    if empty:
        for key in ('chains', 'segment_length'):
            data[key] = data[key][:0]
        for key in ('available_length', 'reel_speed', 'min_length', 'max_length', 'compliance', 'constraint_valid'):
            data[key] = data[key][:, :0]
    _kernel_check(data, reel.pbd_reel_chain(**data), reference(**data))
    data['position'] = data['position'].astype(np.float64)
    with pytest.raises(TypeError):
        reel.pbd_reel_chain(**data)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['drive_work', 'position'])
def test_nki_fault_detection(monkeypatch, fault):
    from neuron_sim.pbd.chains.pbd_reel_chain import kernel as reel
    data = _line(np.float32)
    data['reel_speed'].fill(4)
    original_emit, original_prefix = reel.emit, reel._prefix

    def omit_work(cx, model, constants):
        original_emit(cx, model, constants)
        work = cx.fields['drive_work']
        cx.issue('fill', work, work, 0.)

    def shift_mask(cx, column, chain):
        mask = original_prefix(cx, column, chain)
        shifted = cx.binary('fill', mask, 0.)
        count = len(chain) - 2
        cx.issue('copy', shifted.rows(1, count), mask.rows(0, count))
        cx.release(mask)
        return shifted

    if fault == 'drive_work':
        monkeypatch.setattr(reel, 'emit', omit_work)
    else:
        monkeypatch.setattr(reel, '_prefix', shift_mask)
    actual = reel.pbd_reel_chain(**data)
    with pytest.raises(AssertionError, match=fault):
        _kernel_check(data, actual, reference(**data))
