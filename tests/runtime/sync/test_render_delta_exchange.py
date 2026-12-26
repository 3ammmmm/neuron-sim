"""Compare packed device streams with the reference and replay without its consumer."""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.runtime.sync.render_delta_exchange.reference import render_delta_exchange, replay, snapshot
from tests.support.chip_probe import resources


def _compiled(kernel, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from tests.support import compiled as compiled_support

    compiler = compiled_support.namespace()
    initial = [np.zeros(shape, np.int32) for shape in kernel.shapes]
    initial[0][..., :-5] = initial[1][..., :-5] = -1
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, _ = compiler['compile_trn2'](kernel.function, *initial, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size and '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= _conv.CAPACITY
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def launch(*args):
        for name, value in zip(kernel.reads, args, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in outputs:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={(work / "act_info.json").resolve()}'], cwd=work, check=True)
        return tuple(np.load(path) for path in outputs)

    return launch


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def level(request):
    return request.param


@pytest.fixture(scope='module', params=[np.int32, np.int64], ids=['id32', 'id64'])
def device(request, level, tmp_path_factory):
    from neuron_sim.runtime.sync.render_delta_exchange.kernel import ExchangeSpec, build
    from tests.support import kernel_contract_checks as _testing

    dtype = request.param
    spec = ExchangeSpec(6, (3, 1, 1), np.dtype(dtype).itemsize // 4)
    kernel = build(spec, G=spec.id_words)
    if level == 'trn2':
        launch = _compiled(kernel, tmp_path_factory.mktemp('exchange'))
    else:
        def launch(*args):
            with _testing.simulator_only():
                return kernel.simulate_batch(*args)

    def run(previous, current, reset):
        data = SimpleNamespace(nenv=len(current), previous=previous, current=current, reset=reset.astype(np.int32))
        batches = [launch(*args) for args in kernel.batches(data)]
        return tuple(np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:len(current)]
                     for parts in zip(*batches, strict=True))

    return dtype, run


def _kernel_frame(row, nenv, dtype):
    lanes = np.arange(nenv)[:, None]
    keys = np.asarray(row)[(np.arange(len(row)) + lanes) % len(row)]
    identity = 2**40 + (keys // 4) * 2**32 + keys % 4 if dtype == np.int64 else np.where(keys == 0, 0, 2**25 + keys)
    ids = np.where(keys < 0, -1, identity + lanes * 100).astype(dtype)
    pose = (keys[..., None] + np.arange(3) + lanes[..., None] * 0.25).astype(np.float32)
    return snapshot(ids, dict(pose=pose, visible=keys % 2 == 0, layer=(keys + 2**28).astype(np.int32)))


def _words(array):
    return np.ascontiguousarray(array).view(np.int32).reshape(*array.shape[:2], -1)


def _pack(frame):
    return np.concatenate([_words(frame.instance_id), _words(frame.fields['pose']),
                           frame.fields['visible'][..., None].astype(np.int32),
                           frame.fields['layer'][..., None]], axis=2)


def _reference(previous, current, reset):
    delta = render_delta_exchange(previous, current, reset)
    nenv, size = current.instance_id.shape
    ids = current.instance_id.itemsize // 4
    counts = np.zeros((nenv, 1, 12), np.int32)
    indices = np.zeros((nenv, size, 12), np.int32)
    records = np.zeros((nenv, size, 3 * ids + 6), np.int32)
    dirty = np.zeros((nenv, size, 3), np.int32)

    def append(env, channel, slot):
        rank = counts[env, 0, channel]
        indices[env, rank, channel] = slot
        counts[env, 0, channel] += 1
        return rank

    for channel, events in enumerate(delta[:3]):
        for event in events:
            rank = append(event.env, channel, event[-2])
            words = np.array([event.instance_id], current.instance_id.dtype).view(np.int32)
            records[event.env, rank, channel * ids:(channel + 1) * ids] = words
            if channel == 1:
                records[event.env, rank, -1] = event.source
    for name, env, start, stop, payload in delta.updates:
        field = list(current.fields).index(name)
        append(env, 6 + field, start)
        append(env, 9 + field, stop)
        dirty[env, start:stop, field] = 1
        offset = 3 * ids + (0, 3, 4)[field]
        values = payload.view(np.int32) if name == 'pose' else payload.astype(np.int32)[:, None]
        for slot, value in enumerate(values, start):
            rank = append(env, 3 + field, slot)
            records[env, rank, offset:offset + len(value)] = value
    return counts, indices, records, dirty, _pack(current)


def _kernel_check(actual, expected):
    for value, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(value, reference, strict=True)


def _kernel_consume(base, outputs, ids):
    counts, slots, records = outputs[:3]
    result = base.copy()
    for env, (count, index, data) in enumerate(zip(counts[:, 0], slots, records, strict=True)):
        dest = result[env]
        for channel, sources in enumerate((index[:count[0], 0], data[:count[1], -1])):
            assert np.array_equal(dest[sources, :ids], data[:len(sources), channel * ids:(channel + 1) * ids])
            dest[sources, :ids] = -1
            dest[sources, ids:] = 0
        for rank, slot in enumerate(index[:count[1], 1]):
            dest[slot] = base[env, data[rank, -1]]
        for rank, slot in enumerate(index[:count[2], 2]):
            dest[slot, :ids] = data[rank, 2 * ids:3 * ids]
        offset = 0
        for field, width in enumerate((3, 1, 1)):
            cursor = 0
            for rank in range(count[6 + field]):
                start, stop = index[rank, 6 + field], index[rank, 9 + field]
                assert 0 <= start < stop <= len(dest)
                column = 3 * ids + offset
                dest[start:stop, ids + offset:ids + offset + width] = data[cursor:cursor + stop - start,
                                                                          column:column + width]
                cursor += stop - start
            assert cursor == count[3 + field]
            offset += width
    return result


@pytest.mark.parametrize(('case', 'nenv'), [('stream', 129), ('reset', 7), ('empty', 1), ('swap', 7),
                                         ('bits', 1), ('runs', 7), ('reuse', 129), ('delete', 1)])
def test_exchange(device, case, nenv):
    dtype, run = device
    full = [0, 1, 2, 3, 4, 5]
    empty = [-1] * 6
    previous = _kernel_frame(empty if case in ('empty', 'stream') else full, nenv, dtype)
    frames = {'stream': [full, [2, 0, 1, 5, 7, -1], [7, 4, 1, -1, 6, 9], [7, 4, 1, -1, 6, 9]],
              'empty': [empty], 'swap': [[1, 0, 4, 5, 3, 2]], 'reuse': [[6, 1, 8, 3, 4, 9]], 'delete': [empty]}
    history = receiver = _pack(previous)
    for step, row in enumerate(frames.get(case, [full])):
        current = _kernel_frame(row, nenv, dtype)
        reset = (np.arange(nenv) % 3 == 1) & (case == 'reset' or (case == 'stream' and step == 2))
        if case == 'runs':
            current.fields['pose'][:, [0, 1, 3, 5], 2] += 0.5
            current.fields['visible'][:, 2:5] ^= True
            current.fields['layer'][:, -1] += 1
        if case == 'bits':
            before = previous.fields['pose'].view(np.uint32)
            before[0, :, 0] = [0, 0x7fc00001, 0x7fc00002, 0x7f800000, 1, 0xff800000]
            current.fields['pose'][:] = previous.fields['pose']
            current.fields['pose'].view(np.uint32)[0, [0, 1, 4], 0] = [0x80000000, 0x7fc00002, 2]
            history = receiver = _pack(previous)
        if case == 'stream' and step == 1:
            current.fields['pose'][current.instance_id[:, 0] >= 0, 0, 1] *= -1
        packed = _pack(current)
        actual = run(history, packed, reset)
        expected = _reference(previous, current, reset)
        _kernel_check(actual, expected)
        receiver = _kernel_consume(receiver, actual, previous.instance_id.itemsize // 4)
        np.testing.assert_array_equal(receiver, packed, strict=True)
        if case == 'runs':
            missing = [array.copy() for array in actual]
            missing[0][0, 0, 3] -= 1
            merged = [array.copy() for array in actual]
            merged[1][0, :, 6] = [0, 5, 0, 0, 0, 0]
            merged[1][0, :, 9] = [4, 6, 0, 0, 0, 0]
            merged[0][0, 0, [6, 9]] -= 1
            for broken in (missing, merged):
                with pytest.raises(AssertionError):
                    _kernel_check(broken, expected)
                with pytest.raises(AssertionError):
                    _kernel_consume(history, broken, previous.instance_id.itemsize // 4)
        previous, history = current, actual[-1]


def _reference_frame(rows, dtype=np.float32):
    ids = np.array(rows, np.int64)
    value = np.where(ids < 0, 0, ids + 1).astype(dtype)
    world = value[..., None, None] * np.eye(4, dtype=dtype)
    position = value[..., None, None] * np.arange(12, dtype=dtype).reshape(4, 3)
    return ids, dict(world=world, position=position, normal=-position,
                     visible=ids >= 0, layer=value.astype(np.int32))


def _exact(actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


def _reference_check(state, raw):
    ids, fields = raw
    _exact(state.instance_id, ids)
    assert state.fields.keys() == fields.keys()
    for name, values in fields.items():
        expected = values.copy()
        expected[ids < 0] = 0
        _exact(state.fields[name], expected)


def _records(frame):
    ids, fields = frame
    return {key: (int(ids[key]), {name: values[key].copy() for name, values in fields.items()})
            for key in np.ndindex(ids.shape) if ids[key] >= 0}


def _reference_consume(records, delta):
    pending = {}
    for env, slot, identity in delta.removed:
        assert records.pop((env, slot))[0] == identity
    for env, source, dest, identity in delta.moved:
        item = records.pop((env, source))
        assert item[0] == identity and (env, dest) not in pending
        pending[env, dest] = item
    for env, slot, identity in delta.added:
        assert (env, slot) not in pending
        pending[env, slot] = (identity, {})
    assert records.keys().isdisjoint(pending)
    records.update(pending)
    for name, env, start, stop, payload in delta.updates:
        assert stop - start == len(payload) > 0
        for offset, value in enumerate(payload):
            records[env, start + offset][1][name] = value.copy()


def _check_records(records, raw):
    expected = _records(raw)
    assert records.keys() == expected.keys()
    for key, (identity, fields) in expected.items():
        actual_id, actual = records[key]
        assert actual_id == identity and actual.keys() == fields.keys()
        for name, value in fields.items():
            _exact(actual[name], value)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_stream(dtype, nenv):
    sequence = [[0, 2, 8, -1], [0, 2, 8, -1], [2, 0, 8, 5], [8, 5, 2, 0],
                [-1, 5, 9, 0], [5, -1, -1, 0], [-1] * 4, [9, 2, 0, 8]]
    initial = _reference_frame([sequence[env % 8] for env in range(nenv)], dtype)
    previous = base = snapshot(*initial)
    _reference_check(base, initial)
    records = _records(base)
    for step in range(1, 9):
        raw = _reference_frame([sequence[(env + step) % 8] for env in range(nenv)], dtype)
        ids, fields = raw
        fields['world'][ids == 5, 0, 3] = step
        fields['position'][ids == 2, 3, 2] += step // 2
        current = snapshot(*raw)
        reset = (np.arange(nenv) % 5 == 0) & (step == 4)
        delta = render_delta_exchange(previous, current, reset)
        _reference_consume(records, delta)
        _check_records(records, raw)
        base = replay(base, delta)
        _reference_check(base, raw)
        previous = current


@pytest.mark.parametrize('name', ['world', 'position', 'normal', 'visible', 'layer'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_single_field_runs(name, dtype):
    raw = _reference_frame([[9, 8, 7, 6, 5, 4, 3]] * 2, dtype)
    previous = snapshot(*raw)
    values = raw[1][name]
    for env, slot in [(0, 0), (0, 1), (0, 3), (0, 5), (0, 6), (1, 0)]:
        index = (env, slot) + (-1,) * (values.ndim - 2)
        values[index] = not values[index] if name == 'visible' else values[index] + 1
    current = snapshot(*raw)
    delta = render_delta_exchange(previous, current)
    assert not (delta.removed or delta.moved or delta.added)
    assert [run[:4] for run in delta.updates] == [
        (name, 0, 0, 2), (name, 0, 3, 4), (name, 0, 5, 7), (name, 1, 0, 1)]
    current.fields[name].fill(0)
    for run in delta.updates:
        assert run.payload.flags.c_contiguous
        _exact(run.payload, values[run.env, run.start:run.stop])
    _reference_check(replay(previous, delta), raw)


def test_external_slots_ignore_input_order_and_padding():
    ids, fields = _reference_frame([[7, -1, 3, 1]])
    fields['world'][0, 1] = 99
    previous = snapshot(ids, fields, slot=np.array([[2, -1, 0, 3]]))
    raw = _reference_frame([[3, -1, 7, 1]])
    _reference_check(previous, raw)
    current = snapshot(*raw)
    assert render_delta_exchange(previous, current) == ((), (), (), ())


def test_swap_and_overwrite_deleted_slot_without_field_writes():
    previous = snapshot(*_reference_frame([[0, 8, 6, 2]]))
    raw = _reference_frame([[8, 0, -1, 6]])
    delta = render_delta_exchange(previous, snapshot(*raw))
    assert delta.removed == ((0, 3, 2),)
    assert delta.moved == ((0, 1, 0, 8), (0, 0, 1, 0), (0, 2, 3, 6))
    assert not (delta.added or delta.updates)
    _reference_check(replay(previous, delta), raw)


def test_cycle_and_move_with_change():
    previous = snapshot(*_reference_frame([[1, 3, 9, -1]]))
    raw = _reference_frame([[9, 1, 3, -1]])
    raw[1]['normal'][0, 1, 2, 2] = 73
    delta = render_delta_exchange(previous, snapshot(*raw))
    assert delta.moved == ((0, 2, 0, 9), (0, 0, 1, 1), (0, 1, 2, 3))
    assert not (delta.removed or delta.added)
    assert [run[:4] for run in delta.updates] == [('normal', 0, 1, 2)]
    _reference_check(replay(previous, delta), raw)
    _reference_check(previous, _reference_frame([[1, 3, 9, -1]]))


def test_reuse_identical_bytes_and_local_reset():
    ids, fields = _reference_frame([[2, -1, 6]] * 129)
    previous = snapshot(ids, fields)
    ids[0, 0] = 2**50
    delta = render_delta_exchange(previous, snapshot(ids, fields), np.arange(129) == 128)
    assert delta.removed == ((0, 0, 2), (128, 0, 2), (128, 2, 6))
    assert delta.added == ((0, 0, 2**50), (128, 0, 2), (128, 2, 6))
    assert not delta.moved
    assert sorted(run[:4] for run in delta.updates) == sorted(
        (name, env, slot, slot + 1) for name in fields for env, slot in [(0, 0), (128, 0), (128, 2)])
    _reference_check(replay(previous, delta), (ids, fields))


def test_delete_to_empty():
    previous = snapshot(*_reference_frame([[7, 8]]))
    raw = _reference_frame([[-1, -1]])
    delta = render_delta_exchange(previous, snapshot(*raw))
    assert delta == (((0, 0, 7), (0, 1, 8)), (), (), ())
    _reference_check(replay(previous, delta), raw)


@pytest.mark.parametrize('missing', ['removed', 'updates'])
def test_consumer_detects_lost_record(missing):
    previous = snapshot(*_reference_frame([[1, 2]]))
    raw = _reference_frame([[-1, 2]])
    raw[1]['position'][0, 1, 2, 1] += 1
    delta = render_delta_exchange(previous, snapshot(*raw))
    records = _records(previous)
    _reference_consume(records, delta._replace(**{missing: ()}))
    with pytest.raises(AssertionError):
        _check_records(records, raw)


@pytest.mark.parametrize('shape', [(0, 3), (2, 0), (1, 4)])
def test_empty_axes(shape):
    ids = np.broadcast_to(np.arange(shape[1]), shape)
    raw = ids, {'position': np.empty((*shape, 0, 3))}
    previous = snapshot(*raw)
    delta = render_delta_exchange(previous, snapshot(*raw))
    assert delta == ((), (), (), ())
    _reference_check(replay(previous, delta), raw)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_bitwise_changes(dtype):
    ids = np.arange(4)[None, :]
    values = np.array([[np.nan, np.inf, 0., 1.]], dtype)
    previous = snapshot(ids, {'depth': values})
    values[0, 2:] = [-0., np.nextafter(dtype(1), dtype(2))]
    delta = render_delta_exchange(previous, snapshot(ids, {'depth': values}))
    assert [run[:4] for run in delta.updates] == [('depth', 0, 2, 4)]
    _exact(replay(previous, delta).fields['depth'], values)


@pytest.mark.parametrize(('ids', 'slot'), [([[1, 1]], None), ([[1, -2]], None), ([[1, 2]], [[0, 0]]),
                                          ([[1, 2]], [[2, 0]]), ([[1, 2]], [[-1, 0]])])
def test_invalid_identity_or_slot(ids, slot):
    with pytest.raises(ValueError):
        snapshot(np.array(ids), {}, slot=None if slot is None else np.array(slot))


@pytest.mark.parametrize('change', ['capacity', 'name', 'dtype', 'shape'])
def test_layout_change_requires_snapshot(change):
    previous = snapshot(*_reference_frame([[1, 2]]))
    ids, fields = _reference_frame([[1]] if change == 'capacity' else [[1, 2]])
    if change == 'name':
        fields['transform'] = fields.pop('world')
    elif change == 'dtype':
        fields['world'] = fields['world'].astype(np.float64)
    elif change == 'shape':
        fields['world'] = fields['world'][..., :3, :]
    with pytest.raises(ValueError, match='layout'):
        render_delta_exchange(previous, snapshot(ids, fields))
