"""Input-only replay of the contact max-force source selection; only the parent has the MuJoCo reference records."""

import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.layout_contact import slot_of_contact
from neuron_sim.runtime.loader import put_data, put_model
from tests.support.fixtures import assert_fields
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.contact.slots.sensor_contact_match.reference import match
from neuron_sim.sensors.contact.sensor_contact_maxforce.reference import select
from neuron_sim.types import SensorType
from tests.sensors.contact.test_sensor_contact_maxforce import _caller
from tests.sensors.contact.test_sensor_contact_maxforce import _scene, _state


def freeze(path, nenv, dtype):
    mjm = _scene('elliptic')
    model = put_model(mjm)
    base, swap, missing, tie, zero = [_state(mjm, 'elliptic', dtype, case)
                                      for case in ('base', 'base', 'missing', 'tie', 'zero')]
    first, second = (slice(con.efc_address, con.efc_address + 3) for con in swap.contact[:2])
    swap.efc_force[first], swap.efc_force[second] = swap.efc_force[second].copy(), swap.efc_force[first].copy()
    mujoco.mj_sensorAcc(mjm, swap)
    tie.efc_force[tie.contact[1].efc_address + 3] = 32
    mujoco.mj_sensorAcc(mjm, tie)
    before, after = (state.sensordata.reshape(4, -1) for state in (base, swap))
    np.testing.assert_array_equal(before[2:, 1:4], after[3:1:-1, 1:4])
    np.testing.assert_array_equal(before[2:, 4:], after[2:, 4:])
    assert before[0, -3] != after[0, -3]
    tied_scores = np.sum(tie.sensordata.reshape(4, -1)[2:, 1:4] ** 2, axis=1)
    assert (tied_scores[0] == tied_scores[1]) == (dtype == np.float32)
    cases = (base, swap, tie, missing, zero)
    states = [cases[index % len(cases)] for index in range(nenv)]
    data = put_data(mjm, states, model, dtype)
    matched = match(table(model, (SensorType.CONTACT,)), data.contact_geom, data.contact_cand >= 0)[:, :2, ::-1]
    wrench = contact_force(model, data)[:, ::-1]
    ids = np.full(data.contact_cand.shape, -1, np.int32)
    for env, state in enumerate(states):
        ids[env, slot_of_contact(mjm, state, model)] = np.arange(state.ncon)
    np.savez(path, matched=matched, forcetorque=wrench, contact_id=ids[:, ::-1])
    return states, data.contact_dist[:, ::-1], data.contact_pos[:, ::-1]


def replay(path, backend):
    import nki

    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as packet:
        assert set(packet.files) == {'matched', 'forcetorque', 'contact_id'}
        mask, wrench, ids = (packet[key] for key in ('matched', 'forcetorque', 'contact_id'))
    if backend in ('reference32', 'reference64'):
        assert wrench.dtype == (np.float64 if backend == 'reference64' else np.float32)
        return select(mask, wrench, ids)
    assert wrench.dtype == np.float32 and backend in ('sim', 'compiled')
    nenv, sensors, count = mask.shape
    kernel = _caller(1, sensors, count, True)
    batches = []
    for start in range(0, nenv, 128):
        used = min(128, nenv - start)
        args = []
        for port in (mask.astype(np.float32), wrench, ids[..., None]):
            tile = np.zeros((128, 1, *port.shape[1:]), port.dtype)
            tile[:used, 0] = port[start:start + used]
            args.append(tile)
        if backend == 'sim':
            with _testing.simulator_only():
                out = nki.simulate(kernel)(*args)
        else:
            from tests.support.compiled import compile_trn2

            directory = path.parent / f'batch{start}'
            directory.mkdir()
            neff, out = compile_trn2(kernel, *args, artifacts_dir=str(directory), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        assert all(array.shape == (128, 1, sensors, 1) for array in out)
        batches.append(tuple(array[:used, 0, :, 0] for array in out))
    return tuple(np.concatenate(parts) for parts in zip(*batches, strict=True))


def check(path, slot, valid, reference):
    states, dist, pos = reference
    with np.load(path, allow_pickle=False) as packet:
        mask, wrench, ids = (packet[key] for key in ('matched', 'forcetorque', 'contact_id'))
    assert slot.shape == valid.shape == mask.shape[:2] and slot.dtype.kind == 'i'
    for env, state in enumerate(states):
        records = state.sensordata.reshape(4, -1)
        np.testing.assert_array_equal(valid[env], records[:2, 0] > 0)
        for sensor, expected in enumerate(records[:2]):
            source = slot[env, sensor]
            if not valid[env, sensor]:
                assert source == -1
                continue
            assert 0 <= source < mask.shape[-1] and mask[env, sensor, source]
            candidates = records[2:]
            if (sensor == 0 and wrench.dtype == np.float32 and expected[0] == 2
                    and np.ptp(np.sum(candidates[:, 1:4] ** 2, axis=1)) == 0):
                expected, = candidates[(candidates[:, -3:] == pos[env, source]).all(axis=1)]
            contact, = np.flatnonzero((state.contact.pos == expected[-3:]).all(axis=1))
            expected_slot, = np.flatnonzero(ids[env] == contact)
            assert source == expected_slot
            actual = np.concatenate(([mask[env, sensor].sum()], wrench[env, source],
                                     [dist[env, source]], pos[env, source])).astype(wrench.dtype)
            assert_fields({'sensordata': actual}, {'sensordata': expected}, 'sensor_acc', dtype=wrench.dtype)


@pytest.mark.parametrize('backend', [pytest.param('sim', marks=pytest.mark.simulator),
                                     pytest.param('compiled', marks=pytest.mark.compiled),
                                     pytest.param('reference32', marks=pytest.mark.simulator),
                                     pytest.param('reference64', marks=pytest.mark.simulator)])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_replay(tmp_path, backend, nenv):
    path = tmp_path / 'input.npz'
    reference = freeze(path, nenv, np.float64 if backend == 'reference64' else np.float32)
    command = ('import sys; from pathlib import Path; import numpy as np; '
               'from tests.contact.core.test_contact_max_force_source_replay import replay; '
               'path, backend = Path(sys.argv[1]), sys.argv[2]; '
               'slot, valid = replay(path, backend); '
               "np.savez(path.with_name(f'{backend}.npz'), slot=slot, valid=valid)")
    subprocess.run([sys.executable, '-c', command, str(path), backend],
                   cwd=Path(__file__).resolve().parents[3], check=True)
    with np.load(path.with_name(f'{backend}.npz'), allow_pickle=False) as output:
        check(path, output['slot'], output['valid'], reference)
