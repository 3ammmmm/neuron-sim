"""Exact stream comparison, independent replay, and chained device history."""

import numpy as np
import pytest

from neuron_sim.render.export.render_instance_delta.reference import InstanceFrame, render_instance_delta
from tests.render.export.test_render_basis_exchange import compile_replay


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def frame(rows, dtype, capacity=None, views=(1, 1), height=4):
    shape = (*views, len(rows) if capacity is None else capacity)
    result = InstanceFrame(np.full(shape, -9, np.int64), np.full(shape, -2, np.int64),
                           np.full((*shape, height, 4), np.nan, dtype), np.full(shape, -7, np.int64),
                           np.full(views, len(rows), np.int32), np.full(views, 15, np.int32))
    for slot, (identity, generation, translation, resource) in enumerate(rows):
        result.instance_id[..., slot] = identity
        result.generation[..., slot] = generation
        result.transform[:, :, slot] = np.eye(height, 4)
        result.transform[:, :, slot, 0, 3] = translation
        result.resource_id[..., slot] = resource
    return result


def keys(records, view):
    return [(records.camera_id[view], records.instance_id[view][slot], records.generation[view][slot])
            for slot in range(records.count[view])]


def snapshot(source, view):
    return {key: (source.transform[view][slot].tobytes(), source.resource_id[view][slot])
            for slot, key in enumerate(keys(source, view))}


def replay(table, delta, view):
    for key in keys(delta.removed, view):
        del table[key]
    for slot, key in enumerate(keys(delta.added, view)):
        assert key not in table
        table[key] = delta.added.transform[view][slot].tobytes(), delta.added.resource_id[view][slot]
    for slot, key in enumerate(keys(delta.pose, view)):
        table[key] = delta.pose.transform[view][slot].tobytes(), table[key][1]
    for slot, key in enumerate(keys(delta.resource, view)):
        table[key] = table[key][0], delta.resource.resource_id[view][slot]
    order = keys(delta.target, view)
    assert len(order) == len(table)
    return {key: table[key] for key in order}


def reference_check(previous, current, reset=False, tables=None):
    delta = render_instance_delta(current, previous, reset)
    for records, source in zip(delta, (previous, current, current, current, current), strict=True):
        assert records.instance_id.shape == records.generation.shape == source.instance_id.shape
        np.testing.assert_array_equal(records.camera_id, source.camera_id)
        assert records.count.shape == source.count.shape
        assert np.all((records.count >= 0) & (records.count <= source.instance_id.shape[2]))
        tail = np.arange(source.instance_id.shape[2]) >= records.count[..., None]
        assert np.all(records.instance_id[tail] == -1)
        assert np.all(records.generation[tail] == 0)
        for field in records:
            if field is not None:
                assert field.flags.c_contiguous
        for field in (records.transform, records.resource_id):
            if field is not None:
                assert np.all(field[tail] == 0)
    assert delta.added.transform.dtype == delta.pose.transform.dtype == current.transform.dtype
    assert delta.pose.resource_id is delta.resource.transform is None
    for view in np.ndindex(current.count.shape):
        before = snapshot(previous, view)
        after = snapshot(current, view)
        common = set(before) & set(after)
        if np.broadcast_to(reset, current.count.shape[:1])[view[0]]:
            common.clear()
        assert keys(delta.removed, view) == [key for key in before if key not in common]
        assert keys(delta.added, view) == [key for key in after if key not in common]
        for index, records in enumerate((delta.pose, delta.resource)):
            assert keys(records, view) == [key for key in after if key in common
                                          and before[key][index] != after[key][index]]
        restored = replay(before if tables is None else tables[view], delta, view)
        assert list(restored.items()) == list(after.items())
        if tables is not None:
            tables[view] = restored
    return delta


REFERENCE_ROWS = [(91, 3, 2, 11), (7, 0, 4, 12), (32, 4, 6, 13), (5, 1, 8, 14)]


def test_slot_reuse_and_reorder(dtype):
    old = frame(REFERENCE_ROWS, dtype)
    current = frame([REFERENCE_ROWS[2], (88, 0, 4, 12), REFERENCE_ROWS[0], (5, 2, 8, 14)], dtype, 6)
    delta = reference_check(old, current)
    assert delta.removed.instance_id[0, 0].tolist() == [7, 5, -1, -1]
    assert delta.added.instance_id[0, 0].tolist() == [88, 5, -1, -1, -1, -1]
    assert not delta.pose.count.any() and not delta.resource.count.any()


def test_three_frame_replay(dtype):
    first = frame(REFERENCE_ROWS, dtype, 7)
    second = frame([(5, 1, 9, 14), (32, 4, 6, 77), (91, 3, -1, 51)], dtype)
    third = frame([REFERENCE_ROWS[1], REFERENCE_ROWS[0], (5, 1, 9, 14), REFERENCE_ROWS[2]], dtype)
    tables = {(0, 0): snapshot(first, (0, 0))}
    delta = reference_check(first, second, tables=tables)
    assert delta.pose.instance_id[0, 0].tolist() == [5, 91, -1]
    assert delta.resource.instance_id[0, 0].tolist() == [32, 91, -1]
    reference_check(second, third, tables=tables)


@pytest.mark.parametrize('change', ['none', 'pose', 'resource', 'reorder'])
def test_single_change(dtype, change):
    previous = frame(REFERENCE_ROWS, dtype, 6, height=3)
    current = frame(REFERENCE_ROWS[::-1] if change == 'reorder' else REFERENCE_ROWS, dtype, 6, height=3)
    current.instance_id[..., 4:] = 91
    if change == 'pose':
        current.transform[0, 0, 2, 2, 1] = np.nextafter(dtype(0), dtype(1))
    if change == 'resource':
        current.resource_id[0, 0, 1] = 2**55 + 3
    delta = reference_check(previous, current)
    assert [records.count.item() for records in delta] == [0, 0, int(change == 'pose'), int(change == 'resource'), 4]


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed_views_and_reset(dtype, nenv):
    previous = frame(REFERENCE_ROWS, dtype, views=(nenv, 3))
    current = frame(REFERENCE_ROWS, dtype, views=(nenv, 3))
    current.camera_id[::2, 1] = 20
    current.count[:, 2] = np.arange(nenv) % 5
    previous.count[1::3, 0] = 0
    current.resource_id[:, 2, 0] += np.arange(nenv)
    current.transform[:, 0, 1, 1, 3] = np.arange(nenv)
    reset = np.arange(nenv) % 5 == 3
    reset[-1] = True
    delta = reference_check(previous, current, reset)
    np.testing.assert_array_equal(delta.removed.count[-1], previous.count[-1])
    np.testing.assert_array_equal(delta.added.count[-1], current.count[-1])


@pytest.mark.parametrize(('before', 'after'), [(0, 0), (0, 4), (4, 0)])
def test_empty_tables(dtype, before, after):
    reference_check(frame(REFERENCE_ROWS[:before], dtype), frame(REFERENCE_ROWS[:after], dtype))


def test_snapshot_ownership_and_bitwise_pose(dtype):
    previous = frame(REFERENCE_ROWS, dtype)
    current = frame(REFERENCE_ROWS, dtype)
    current.transform[0, 0, 0, 1, 3] = -0.0
    previous.transform[0, 0, 1, 0, 0] = current.transform[0, 0, 1, 0, 0] = np.nan
    delta = reference_check(previous, current)
    assert delta.pose.count.item() == 1
    current.transform.fill(1)
    current.instance_id.fill(0)
    assert np.signbit(delta.pose.transform[0, 0, 0, 1, 3])
    assert delta.target.instance_id[0, 0, 0] == 91


@pytest.mark.parametrize('invalid', ['duplicate', 'negative_generation', 'overflow', 'precision'])
def test_invalid_frame_even_on_reset(invalid):
    previous = frame(REFERENCE_ROWS, np.float32)
    current = frame(REFERENCE_ROWS, np.float64 if invalid == 'precision' else np.float32)
    if invalid == 'duplicate':
        current.instance_id[..., 1] = 91
        current.generation[..., 1] = 3
    elif invalid == 'negative_generation':
        current.generation[..., 0] = -1
    elif invalid == 'overflow':
        current.count.fill(5)
    with pytest.raises(ValueError):
        render_instance_delta(current, previous, True)


KERNEL_ROWS = [(2**55 + 1, 7, 1, 2**58 + 3), (2**55 + 2, 0, 2, 11), (2**55 + 1, 2**32 + 7, 3, 12),
               (2**55 + 1 + 2**32, 7, 4, 13), (0, 0, 5, 14)]


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def kernel_check(request, tmp_path_factory):
    from neuron_sim.render.export.render_instance_delta import kernel as device
    from tests.support import kernel_contract_checks as _testing

    programs = {}

    def compare(previous, current, reset=False):
        expected = render_instance_delta(current, previous, reset)
        if request.param == 'nki':
            with _testing.simulator_only():
                actual, history = device.run(current, previous, reset)
        else:
            spec, inputs = device.bind(current, previous, reset)
            if spec not in programs:
                initial, programs[spec] = compile_replay(device.build(spec), inputs, tmp_path_factory.mktemp('delta'))
                first = programs[spec](*next(device.build(spec).batches(inputs)))
                for value, baseline in zip(first, initial, strict=True):
                    np.testing.assert_array_equal(value, baseline, strict=True)
            actual, history = device.run(current, previous, reset, launch=programs[spec])
        for table, reference in zip(actual, expected, strict=True):
            for value, target in zip(table, reference, strict=True):
                if target is None:
                    assert value is None
                else:
                    assert value.shape == target.shape and value.dtype == target.dtype
                    np.testing.assert_array_equal(value.view(np.uint8), target.view(np.uint8))
        for view in np.ndindex(current.count.shape):
            restored = replay(snapshot(previous, view), actual, view)
            after = list(snapshot(current, view).items())
            assert list(restored.items()) == after
            assert list(snapshot(history, view).items()) == after
        tail = np.arange(current.instance_id.shape[2]) >= current.count[..., None]
        assert not history.transform[tail].view(np.uint32).any() and not history.resource_id[tail].any()
        return history

    return compare


@pytest.mark.parametrize('change', ['none', 'reverse', 'generation', 'delete', 'resource', 'pose', 'both'])
def test_commit(kernel_check, change):
    previous = frame(KERNEL_ROWS, np.float32)
    rows = KERNEL_ROWS[::-1] if change == 'reverse' else KERNEL_ROWS
    current = frame(rows, np.float32)
    if change == 'generation':
        current.generation[..., 0] += 2**40
        current.instance_id[..., 3] = 42
    if change == 'delete':
        current.count[...] = 2
    if change in ('resource', 'both'):
        current.resource_id[..., 0] += 2**32
        current.resource_id[..., 3] += 1
    if change in ('pose', 'both'):
        current.transform.view(np.uint32)[0, 0, :, 1, 2] = [1, 0x80000000, 0, 0x7fc01234, 0x7f800000]
    kernel_check(previous, current)


def test_history(kernel_check):
    previous = frame(KERNEL_ROWS, np.float32, views=(7, 2), height=3)
    current = frame([KERNEL_ROWS[3], (19, 4, 7, 5), KERNEL_ROWS[0], KERNEL_ROWS[2]], np.float32, 5, (7, 2), 3)
    current.count[1::2, 0] = 0
    current.transform[:, :, 2, 1, 1] = -2
    current.resource_id[:, :, 2] = 2**60 + 1
    history = kernel_check(previous, current, np.arange(7) % 3 == 1)
    kernel_check(history, frame(KERNEL_ROWS[::-1], np.float32, views=(7, 2), height=3))


def test_empty_and_resize(kernel_check):
    empty = frame([], np.float32)
    full = frame(KERNEL_ROWS, np.float32)
    kernel_check(empty, full)
    kernel_check(full, empty)
    kernel_check(empty, empty)


def test_mixed_views(kernel_check):
    shape = (129, 3)
    previous = frame(KERNEL_ROWS, np.float32, views=shape)
    current = frame(KERNEL_ROWS[::-1], np.float32, views=shape)
    lanes = np.arange(np.prod(shape)).reshape(shape)
    for source in (previous, current):
        source.instance_id[:] += lanes[..., None] * 100
    previous.count[:] = lanes % 6
    current.count[:] = (lanes // 2 + 2) % 6
    previous = previous._replace(camera_id=(2**54 + lanes).astype(np.int64))
    current = current._replace(camera_id=previous.camera_id.copy())
    current.camera_id[::4, 1] += 2**32
    current.camera_id[1::4, 2] += 1
    current.resource_id[..., 2] += lanes
    current.transform[..., 3, 2, 3] = lanes
    kernel_check(previous, current, np.arange(129) % 5 == 2)


def test_dynamic_slots(kernel_check):
    rng = np.random.default_rng(198)
    shape = (2049, 1)
    previous = frame(KERNEL_ROWS, np.float32, views=shape)
    current = frame(KERNEL_ROWS, np.float32, views=shape)
    for source in (previous, current):
        order = rng.permuted(np.broadcast_to(np.arange(len(KERNEL_ROWS)), source.instance_id.shape), axis=2)
        for field in source[:4]:
            indices = order.reshape(*order.shape, *(1,) * (field.ndim - 3))
            field[:] = np.take_along_axis(field, indices, axis=2)
        source.count[:] = rng.integers(0, len(KERNEL_ROWS) + 1, shape)
    current.generation[::7, :, 1] += 1
    current.resource_id[::3, :, 2] += 2**36
    current.transform[::5, :, 0, 0, 3] *= -1
    kernel_check(previous, current, rng.random(shape[0]) < 0.1)
