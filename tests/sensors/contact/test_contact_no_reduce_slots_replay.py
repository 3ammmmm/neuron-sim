"""Replay the no-reduce contact record slots from the ordered inputs, before any capacity truncation."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.sensors.contact.test_contact_sensor_record_slots import caller


def freeze(path, nenv):
    from neuron_sim.sensors.contact.contact_sensor_record_slots.reference import record_slots

    capacity = 2
    slots = np.arange(13, dtype=np.int32)
    env = np.arange(nenv, dtype=np.int32)[:, None]
    record_id = 13 * env + (5 * slots + 3) % 13
    patterns = np.zeros((4, slots.size), dtype=bool)
    patterns[0, [1, 4, 7, 10]] = True
    patterns[1, 8] = True
    patterns[3, [2, 6]] = True
    matched = patterns[env[:, 0] % 4]
    order = (slots - env - 2) % 13
    expected = record_slots(record_id[env, order], matched[env, order], capacity)
    payload = dict(record_id=record_id, matched=matched, slot_order=order, capacity=np.int32(capacity))
    np.savez(path, **payload)
    with np.load(path, allow_pickle=False) as packet:
        assert set(packet.files) == set(payload)
        for name, original in payload.items():
            np.testing.assert_array_equal(packet[name], original, strict=True)
    return expected


def replay(path, backend):
    import nki

    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as packet:
        order = packet['slot_order']
        ids = np.take_along_axis(packet['record_id'], order, axis=1)
        mask = np.take_along_axis(packet['matched'], order, axis=1)
        capacity = int(packet['capacity'])
    nenv, count = ids.shape
    kernel = caller(count, capacity, 1)
    batches = []
    for start in range(0, nenv, 128):
        rows = slice(start, start + 128)
        used = len(ids[rows])
        labels = np.zeros((128, 1, count, 1), np.int32)
        masks = np.zeros((128, 1, 2, count), np.float32)
        labels[:used, 0, :, 0] = ids[rows]
        masks[:used, 0, 0] = ~mask[rows]
        masks[:used, 0, 1] = mask[rows]
        if backend == 'sim':
            with _testing.simulator_only():
                result = nki.simulate(kernel)(labels, masks)
        elif backend == 'compiled':
            from tests.support.compiled import compile_trn2

            folder = path.parent / f'batch{start}'
            folder.mkdir()
            neff, result = compile_trn2(kernel, labels, masks, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        else:
            raise ValueError(backend)
        for tile in result:
            assert tile.shape == (128, 1, capacity, 1) and tile.dtype == np.int32
        batches.append(tuple(tile[:used, 0, :, 0] for tile in result))
    source, valid = (np.concatenate(parts) for parts in zip(*batches, strict=True))
    np.savez(path.with_name(f'{backend}.npz'), source=source, valid=valid)


def run_child(path, backend):
    command = ('import sys; from pathlib import Path; '
               'from tests.sensors.contact.test_contact_no_reduce_slots_replay import replay; '
               'replay(Path(sys.argv[1]), sys.argv[2])')
    subprocess.run([sys.executable, '-c', command, str(path), backend],
                   cwd=Path(__file__).resolve().parents[3], check=True)
    with np.load(path.with_name(f'{backend}.npz'), allow_pickle=False) as result:
        return result['source'], result['valid']


def check(actual, expected):
    source, valid = expected
    np.testing.assert_array_equal(actual[0], source, strict=True)
    np.testing.assert_array_equal(actual[1], valid.astype(np.int32), strict=True)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('backend', ['sim', 'compiled'])
def test_replay(tmp_path, nenv, backend):
    path = tmp_path / 'input.npz'
    expected = freeze(path, nenv)
    check(run_child(path, backend), expected)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['keep_last', 'repeat_first_env'])
def test_reject_wrong_selection(tmp_path, fault):
    path = tmp_path / 'input.npz'
    expected = freeze(path, 7)
    with np.load(path, allow_pickle=False) as packet:
        changed = dict(packet)
    if fault == 'keep_last':
        order = changed['slot_order']
        mask = np.take_along_axis(changed['matched'], order, axis=1)
        from_end = np.cumsum(mask[:, ::-1], axis=1)[:, ::-1]
        np.put_along_axis(changed['matched'], order, mask & (from_end <= changed['capacity']), axis=1)
    else:
        for name in ('matched', 'record_id', 'slot_order'):
            changed[name][:] = changed[name][0]
    corrupt = tmp_path / 'corrupt.npz'
    np.savez(corrupt, **changed)
    actual = run_child(corrupt, 'sim')
    if fault == 'keep_last':
        np.testing.assert_array_equal(actual[1], expected[1])
    with pytest.raises(AssertionError):
        check(actual, expected)
