"""Contact-frame force decoding checked against MuJoCo C, and replayed through the selected-record kernel wrapper.
"""

import copy
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.contact.slots.sensor_contact_match.reference import match
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import slot_of_contact
from neuron_sim.runtime.loader import put_data, put_model
from neuron_sim.sensors.contact.contact_sensor_record_slots.reference import record_slots
from neuron_sim.sensors.contact.sensor_contact_gather import gather
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.types import SensorType
from tests.contact.core.test_contact_sensor_force_witness import contact_force_witness, selected_readings
from tests.sensors.contact.test_selected_contact_force_reading import _probe
from tests.support import compiled
from tests.support.fixtures import assert_fields

XML = '''
<mujoco><option cone="{cone}"/>
  <default><geom type="sphere" size=".25" contype="0" conaffinity="1"/></default>
  <worldbody><geom name="floor" type="plane" size="3 3 .1" contype="1" conaffinity="0"/>
    <body pos="-1 0 .125"><joint type="slide"/><geom/></body>
    <body pos="0 0 .5"><joint type="slide"/><geom/></body>
    <body pos="1 0 .125"><joint type="slide"/><geom condim="4"/></body>
  </worldbody>
  <sensor><contact geom1="floor" data="force" num="3" reduce="none"/></sensor>
</mujoco>'''


def _snapshots(mjm, dtype):
    before = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, before)
    np.testing.assert_array_equal(before.contact.geom, [[0, 1], [0, 3]])
    first, second = before.contact.efc_address
    assert first == 0 and 1 < second < before.nefc
    before.efc_force[:] = np.arange(1, before.nefc + 1, dtype=dtype) ** 2
    mujoco.mj_sensorAcc(mjm, before)
    after = copy.copy(before)
    after.efc_force[second:] *= 2
    mujoco.mj_sensorAcc(mjm, after)
    return before, after


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
def test_unreduced_force_source(dtype, cone):
    mjm = mujoco.MjModel.from_xml_string(XML.format(cone=cone))
    states = _snapshots(mjm, dtype)
    model = put_model(mjm)
    data = put_data(mjm, states, model, dtype)
    data.sensordata.fill(np.nan)
    occupied = data.contact_cand >= 0
    np.testing.assert_array_equal(occupied, [[True, False, True]] * 2)
    starts = make_constraint_layout(model).contact_efc_address
    np.testing.assert_array_equal(data.efc_active[:, starts], occupied)
    assert starts[2] > starts[1] > 1
    np.testing.assert_array_equal(np.flatnonzero(data.efc_force[0] != data.efc_force[1]),
                                  np.arange(starts[2], data.efc_force.shape[1]))

    sensors = table(model, (SensorType.CONTACT,))
    matched = match(sensors, data.contact_geom, occupied)[:, 0]
    slots = np.broadcast_to(np.arange(occupied.shape[1]), occupied.shape)
    source, valid = record_slots(slots, matched, mjm.nsensordata // 3)
    readings, = gather(valid, source, contact_force(model, data)[..., :3])
    expected = np.stack([state.sensordata for state in states])
    assert_fields({'sensordata': readings.reshape(2, -1)}, {'sensordata': expected}, 'sensor_acc', dtype=dtype)
    assert not np.array_equal(readings[0, 0], readings[0, 1])
    np.testing.assert_array_equal(np.any(readings[0] != readings[1], axis=-1), [False, True, False])
    np.testing.assert_array_equal(readings[:, 2], 0)


@pytest.fixture(scope='module')
def frozen(request, tmp_path_factory):
    case = request.param
    folder = tmp_path_factory.mktemp(case)
    nenv, address = {'forward': (1, 2), 'reversed': (129, 4), 'invalid': (7, 1)}[case]
    mjm, solved, model, data = contact_force_witness(np.float32, separated=case == 'invalid')
    rows = np.arange(nenv) % len(solved)
    sensor = int(case == 'reversed')
    start = mjm.sensor_adr[sensor]
    valid = data.contact_cand[rows, 0] >= 0
    reverse = mjm.sensor_objid[sensor] != data.contact_geom[rows, 0, 0]
    assert np.all(valid == (case != 'invalid'))
    if case != 'invalid':
        assert np.all(reverse == (case == 'reversed'))
    force = contact_force(model, data)[rows, 0, :3]
    axes = data.contact_frame[rows, 0, :2].copy()
    if case == 'invalid':
        force[:] = [17, -23, 31]
        axes[:] = [[1, 2, 3], [-4, -5, -6]]
    assert np.all(force != 0)
    width = address + 12
    initial = (1000 + np.arange(nenv * width, dtype=np.float32)).reshape(nenv, width)
    np.savez(folder / 'inputs.npz', force=force, normal=axes[:, 0], tangent=axes[:, 1], valid=valid,
             reversed_order=reverse, address=address, sensordata=initial)

    reference = initial.astype(np.float64)
    reference[:, address:address + 9] = np.stack([source.sensordata for source in solved])[rows, start:start + 9]
    numpy_ref = initial.copy()
    numpy_ref[:, address:address + 9] = selected_readings(mjm, model, data)[rows, start:start + 9]
    np.savez(folder / 'expected.npz', reference=reference, numpy_ref=numpy_ref)
    return folder


def replay(path, backend, artifacts):
    import nki

    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as packet:
        initial = packet['sensordata']
        address = int(packet['address'])
        axes = np.stack((packet['normal'], packet['tangent']), axis=1)
        fields = (initial[:, :, None], packet['force'][:, None], axes,
                  packet['valid'][:, None, None], packet['reversed_order'][:, None, None])
    nenv, width = initial.shape
    group = (nenv + 127) // 128
    kernel, _ = _probe(group, width, address)
    rows = np.arange(128 * group) % nenv
    args = [field[rows].astype(np.float32).reshape(128, group, *field.shape[1:]) for field in fields]
    if backend == 'nki':
        with _testing.simulator_only():
            output = nki.simulate(kernel)(*args)
    else:
        compile_trn2 = compiled.namespace()['compile_trn2']
        artifacts.mkdir()
        neff, output = compile_trn2(kernel, *args, artifacts_dir=str(artifacts), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    assert output.shape == (128, group, width, 1)
    return output.reshape(-1, width)[:nenv]


def check(actual, folder):
    from tests.support import kernel_contract_checks as _testing

    got = {'sensordata': actual}
    with np.load(folder / 'expected.npz', allow_pickle=False) as expected:
        assert_fields(got, {'sensordata': expected['reference']}, 'sensor_acc', dtype=np.float32)
        _testing.assert_kernel_fields('sensor_acc', '*', got, {'sensordata': expected['numpy_ref']})
    with np.load(folder / 'inputs.npz', allow_pickle=False) as packet:
        address = int(packet['address'])
        guards = np.arange(actual.shape[1]) - address
        outside = (guards < 0) | (guards >= 9)
        np.testing.assert_array_equal(actual[:, outside], packet['sensordata'][:, outside])


@pytest.mark.simulator
@pytest.mark.parametrize('backend', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('frozen', ['forward', 'reversed', 'invalid'], indirect=True)
def test_replay(frozen, backend):
    actual = replay(frozen / 'inputs.npz', backend, frozen / 'compile')
    check(actual, frozen)
    np.save(frozen / f'{backend}.npy', actual)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['negate_all_force', 'shift_address'])
@pytest.mark.parametrize('frozen', ['reversed'], indirect=True)
def test_reject_wrong_record(frozen, fault, tmp_path):
    with np.load(frozen / 'inputs.npz', allow_pickle=False) as packet:
        changed = dict(packet)
    if fault == 'shift_address':
        changed['address'] += 1
    else:
        changed['force'][:, :2] *= -1
    path = tmp_path / 'wrong.npz'
    np.savez(path, **changed)
    actual = replay(path, 'nki', tmp_path)
    with pytest.raises(AssertionError, match='sensordata:'):
        check(actual, frozen)


DIMS = (6, 1, 3, 4, 6)


def _scene(cone, flag=''):
    bodies = ''.join(f'<body pos="{index} 0 .09"><freejoint/><geom name="s{index}" size=".1"/></body>'
                     for index in range(len(DIMS)))
    pairs = ''.join(f'<pair geom1="ground" geom2="s{index}" condim="{dim}" friction="1 .5 .25 .125 .0625"/>'
                    for index, dim in enumerate(DIMS))
    return mujoco.MjModel.from_xml_string(f'''
        <mujoco><option cone="{cone}">{flag}</option><default><geom contype="0" conaffinity="0"/></default>
        <worldbody><geom type="plane" name="ground" size="2 2 .1"/>{bodies}</worldbody>
        <contact>{pairs}</contact></mujoco>''')


@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7])
def test_contact_force_matches_c(cone, dtype, nenv):
    mjm = _scene(cone)
    model = put_model(mjm)
    sources = []
    expected = np.zeros((nenv, len(DIMS), 6))
    for env in range(nenv):
        source = mujoco.MjData(mjm)
        if env % 3 == 1:
            source.qpos[2] += 1
        elif env % 3 == 2:
            source.qpos[2::7] += 1
        mujoco.mj_forward(mjm, source)
        assert source.ncon == (5, 4, 0)[env % 3]
        row = np.arange(1, source.nefc + 1)
        source.efc_force[:] = (env + 1) * row**2
        for index, slot in enumerate(slot_of_contact(mjm, source, model)):
            assert slot >= 0
            mujoco.mj_contactForce(mjm, source, index, expected[env, slot])
        sources.append(source)
    data = put_data(mjm, sources, model, dtype)
    force = np.where(data.efc_active, data.efc_force, np.nan)
    actual = contact_force(model, data.replace(efc_force=force))
    assert_fields({'occupied': data.contact_cand >= 0}, {'occupied': expected[..., 0] != 0}, 'contact_force')
    assert actual.dtype == dtype
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('flag', ['contact', 'constraint'])
def test_no_rows(flag):
    mjm = _scene('pyramidal', f'<flag {flag}="disable"/>')
    model = put_model(mjm)
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    data = put_data(mjm, [source], model)
    assert data.efc_force.shape == (1, 0)
    slots = 0 if flag == 'contact' else len(DIMS)
    np.testing.assert_array_equal(contact_force(model, data), np.zeros((1, slots, 6)))


def test_invalid_slot_does_not_use_live_rows():
    mjm = _scene('elliptic')
    model = put_model(mjm)
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    source.efc_force[:] = np.arange(1, source.nefc + 1)
    data = put_data(mjm, [source], model)
    cand, active = data.contact_cand.copy(), data.efc_active.copy()
    cand[0, -2] = -1
    address = make_constraint_layout(model).contact_efc_address[-1]
    active[0, address:address + 6] = False
    actual = contact_force(model, data.replace(contact_cand=cand, efc_active=active))
    np.testing.assert_array_equal(actual[0, -2:], np.zeros((2, 6)))
