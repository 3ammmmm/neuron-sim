"""Replay geometric readings from one already-selected contact, without collision stages."""

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields, staged

XML = '''<mujoco><worldbody><geom name="floor" type="plane" size="1 1 .1"/>
  <body><joint name="slide" type="slide"/><geom name="ball" size=".2"/></body>
</worldbody><sensor>
  <jointvel joint="slide"/>
  <contact name="pos" geom1="floor" geom2="ball" data="pos"/>
  <contact name="dist" geom1="floor" geom2="ball" data="dist"/>
  <contact name="normal" geom1="ball" geom2="floor" data="normal"/>
  <jointvel joint="slide"/>
</sensor></mujoco>'''
FIELDS = ('pos', 'dist', 'normal')
BITS = {name: 1 << int(getattr(mujoco.mjtConDataField, 'mjCONDATA_' + name.upper())) for name in FIELDS}


def save_case(folder, field, dtype):
    model = mujoco.MjModel.from_xml_string(XML)
    dist = np.full(2, -.013456789, dtype=dtype)
    pos = np.tile(np.array([.123456789, -.25, .73], dtype=dtype), (2, 1))
    frame = np.tile(np.eye(3, dtype=dtype), (2, 1, 1))
    if field == 'dist':
        dist[1] = .0254321
    elif field == 'pos':
        pos[1] = [-.47, .29, .37]
    elif field == 'normal':
        frame[1] = [[-.6, .8, 0], [-.8, -.6, 0], [0, 0, 1]]

    initial = np.tile(np.arange(model.nsensordata, dtype=dtype) + 81, (2, 1))
    geom = np.array([model.geom('floor').id, model.geom('ball').id])
    sources = []
    for row in range(2):
        source = mujoco.MjData(model)
        record = mujoco.MjContact()
        record.geom[:] = geom
        record.dist = dist[row]
        record.pos[:] = pos[row]
        record.frame[:] = frame[row].ravel()
        assert mujoco.mj_addContact(model, source, record) == 0 and source.ncon == 1
        source.sensordata[:] = initial[row]
        sources.append(source)
    reference = staged(model, sources, 'mj_sensorPos')
    ids = [model.sensor(name).id for name in FIELDS]
    path = folder / 'inputs.npz'
    np.savez(path, dist=dist, pos=pos, frame=frame, geom=geom, initial=initial,
             sensor_intprm=model.sensor_intprm[ids], sensor_adr=model.sensor_adr[ids],
             sensor_dim=model.sensor_dim[ids], direction=[1, 1, -1])
    return path, np.stack([state.sensordata for state in reference])


def replay(packet):
    readings = packet['initial'].copy()
    values = {BITS['dist']: packet['dist'][:, None], BITS['pos']: packet['pos'],
              BITS['normal']: packet['frame'][:, 0]}
    for params, address, width, direction in zip(packet['sensor_intprm'], packet['sensor_adr'],
                                                 packet['sensor_dim'], packet['direction'], strict=True):
        spec = params[0]
        value = values[spec]
        assert value.shape[1] == width
        readings[:, address:address + width] = -value if spec == BITS['normal'] and direction < 0 else value
    return readings


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('field', FIELDS)
def test_selected_geometry(field, dtype, tmp_path):
    path, expected = save_case(tmp_path, field, dtype)
    with np.load(path, allow_pickle=False) as packet:
        actual = replay(packet)
        index = FIELDS.index(field)
        start = packet['sensor_adr'][index]
        end = start + packet['sensor_dim'][index]
        initial = packet['initial']

    def compare(readings):
        assert_fields({'sensordata': readings}, {'sensordata': expected}, 'sensor_pos', dtype=dtype)

    compare(actual)
    assert np.any(expected[0, start:end] != expected[1, start:end])
    np.testing.assert_array_equal(actual[0, :start], actual[1, :start])
    np.testing.assert_array_equal(actual[0, end:], actual[1, end:])
    np.testing.assert_array_equal(actual[:, [0, -1]], initial[:, [0, -1]])
    for neighbor in (start - 1, end):
        damaged = actual.copy()
        damaged[1, neighbor] = actual[1, start]
        with pytest.raises(AssertionError, match='sensordata:'):
            compare(damaged)
