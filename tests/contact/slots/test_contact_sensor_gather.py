"""Contact sensor fields gathered by the kernel, against the reference gather and the C sensor readings.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.sensors.contact.sensor_contact_gather import gather
from neuron_sim.contact.slots.sensor_contact_match.reference import match
from neuron_sim.sensors.contact.sensor_contact_maxforce.reference import select
from neuron_sim.types import SensorType
from tests.sensors.contact.test_sensor_contact_gather import _model
from tests.sensors.contact.test_sensor_contact_maxforce import _state


def _probe(group, sensors, count):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.contact.slots import contact_sensor_gather as device
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(group)
    valid, index = cx.temp(sensors, 1), cx.temp(sensors, 1, nl.int32)
    fields = [cx.temp(max(1, count), width, dtype).rows(0, count)
              for width, dtype in ((1, nl.float32), (3, nl.float32), (6, nl.float32), (2, nl.int32))]
    before = cx.live
    outputs = device.emit(cx, valid, index, *fields)
    assert cx.live == before + group * sensors * 12 * 4
    assert cx.instructions['DMA'] == 0 and cx.peak <= _conv.CAPACITY
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = tuple(out.slot for out in outputs)

    @nki.jit
    def kernel(valid, index, dist, pos, wrench, tag):
        slots = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, field in enumerate((valid, index, dist, pos, wrench, tag)):
            nisa.dma_copy(dst=slots[num], src=field)
        device.execute_ops(slots, ops)
        result = []
        for num in targets:
            out = nl.ndarray(shapes[num], dtypes[num], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[num])
            result.append(out)
        return tuple(result)

    return kernel, cx


def _records(nenv):
    mjm = _model('maxforce')
    states = [_state(mjm, 'elliptic', np.float32, case) for case in ('base', 'swap', 'missing')]
    partial = mujoco.MjData(mjm)
    partial.qpos[1] = 1
    mujoco.mj_forward(mjm, partial)
    states.append(partial)
    for state in states:
        for slot, contact in enumerate(state.contact):
            contact.pos[:] += (slot + 1) * np.array([.125, .25, .5])
            state.efc_force[contact.efc_address:contact.efc_address + 6] += (slot + 1) * np.arange(1, 7) / 64
        state.efc_force[:] = state.efc_force.astype(np.float32)
        mujoco.mj_sensorAcc(mjm, state)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, states, model, np.float32)
    matched = match(table(model, (SensorType.CONTACT,)), data.contact_geom, data.contact_cand >= 0)[:, :2]
    wrench = contact_force(model, data)
    index, valid = select(matched, wrench)
    np.testing.assert_array_equal(index[:2], [[0, 1], [1, 1]])
    np.testing.assert_array_equal(valid[-1], [True, False])
    lanes = np.arange(nenv) % len(states)
    if nenv > 128:
        lanes[128] = 1
    valid, index = valid[lanes], index[lanes].astype(np.int32)
    index[~valid] = np.broadcast_to([2, -2**31], index.shape)[~valid]
    fields = [field[lanes] for field in (data.contact_dist[..., None], data.contact_pos, wrench)]
    for field in fields:
        field[data.contact_cand[lanes] < 0] = -197.
    tag = np.arange(index.shape[0] * wrench.shape[1], dtype=np.int32).reshape(nenv, -1) + 2**25
    fields.append(np.stack((tag, np.ones_like(tag)), -1))
    c_reference = np.stack([state.sensordata.reshape(4, -1)[:2] for state in states])[lanes]
    return valid, index, fields, matched.sum(-1)[lanes], c_reference


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv,empty', [(1, False), (7, False), (129, False), (7, True)])
def test_records(nenv, empty, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    valid, index, fields, found, c_reference = _records(nenv)
    if empty:
        valid[:] = False
        fields = [field[:, :0] for field in fields]
        c_reference.fill(0)
        found.fill(0)
    expected = gather(valid, index, *fields)
    group = (nenv + 127) // 128
    kernel, cx = _probe(group, valid.shape[1], fields[0].shape[1])
    args = []
    for field in (valid[..., None].astype(np.float32), index[..., None], *fields):
        packed = np.full((128 * group, max(1, field.shape[1]), field.shape[2]), 0, field.dtype)
        packed[:nenv, :field.shape[1]] = field
        args.append(packed.reshape(128, group, *packed.shape[1:]))
    if compiled:
        from tests.support.compiled import fresh

        compiler = fresh()
        neff, result = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        compiler.instruction_counts(tmp_path)
    else:
        with _testing.simulator_only():
            result = nki.simulate(kernel)(*args)
    actual = []
    for out, ref in zip(result, expected, strict=True):
        assert out.shape == (128, group, *ref.shape[1:])
        all_lanes = out.reshape(-1, *ref.shape[1:])
        actual.append(all_lanes[:nenv])
        np.testing.assert_array_equal(actual[-1], ref, strict=True)
        np.testing.assert_array_equal(all_lanes[nenv:], 0)

    def reading(parts):
        dist, pos, wrench, tag = parts
        return {'sensordata': np.concatenate((found[..., None].astype(np.float32), wrench, dist, pos), -1),
                'source': tag[..., 0], 'valid': tag[..., 1]}

    got = reading(actual)
    _testing.assert_kernel_fields('sensor_acc', '*', got, reading(expected))
    testing.assert_fields(got, {'sensordata': c_reference, 'valid': c_reference[..., 0] > 0}, 'sensor_acc', dtype=np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [7, 129])
def test_valid_index_outside_the_slots_reads_zeros(nenv):
    """A valid index outside [0, K) (a "not found" sentinel of a diverged row) reads zeros, never another row."""
    import nki

    from tests.support import kernel_contract_checks as _testing

    valid, index, fields, _, _ = _records(nenv)
    count = fields[0].shape[1]
    stray = np.flatnonzero(np.arange(nenv) % 3 == 0)
    outside = np.array([count, count + 5, -1, -2**31, 2**31 - 1], np.int32)
    valid[stray, 1] = True
    index[stray, 1] = outside[np.arange(len(stray)) % len(outside)]
    inside = valid & (index >= 0) & (index < count)
    expected = gather(inside, np.where(inside, index, 0).astype(np.int32), *fields)
    group = (nenv + 127) // 128
    kernel, _ = _probe(group, valid.shape[1], count)
    args = []
    for field in (valid[..., None].astype(np.float32), index[..., None], *fields):
        packed = np.zeros((128 * group, max(1, field.shape[1]), field.shape[2]), field.dtype)
        packed[:nenv, :field.shape[1]] = field
        args.append(packed.reshape(128, group, *packed.shape[1:]))
    with _testing.simulator_only():
        result = nki.simulate(kernel)(*args)
    for out, ref in zip(result, expected, strict=True):
        np.testing.assert_array_equal(out.reshape(-1, *ref.shape[1:])[:nenv], ref, strict=True)
