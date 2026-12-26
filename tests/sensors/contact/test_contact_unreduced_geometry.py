import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.sensors.contact.contact_unreduced_geometry import write_geometry


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('channels', [('dist',), ('pos',), ('normal',), ('dist', 'pos', 'normal')])
def test_sparse_records(channels, dtype):
    matched = np.array([[1, 0, 1, 0, 1, 1], [0, 1, 0, 0, 1, 0], [0] * 6], dtype=bool)
    capacity = 3
    tag = np.arange(matched.size).reshape(matched.shape)
    dist = (-(tag + 1) / 32).astype(dtype)
    pos = np.stack((tag + 10, tag - 20, 2 * tag), axis=-1).astype(dtype)
    angle = tag.astype(dtype) / 8
    frame = np.zeros((*matched.shape, 3, 3), dtype=dtype)
    frame[..., 0, 0], frame[..., 0, 1] = np.cos(angle), np.sin(angle)
    frame[..., 1, 0], frame[..., 1, 1] = -np.sin(angle), np.cos(angle)
    frame[..., 2, 2] = 1
    flip = tag % 3 == 1
    width = sum(1 if name == 'dist' else 3 for name in channels)
    initial = np.arange(3 * (4 + width * capacity), dtype=dtype).reshape(3, -1) + 100
    expected = initial.copy()
    expected[:, 2:-2] = 0
    for env, sources in enumerate(((0, 2, 4), (1, 4), ())):
        offset = 2
        for source in sources:
            normal = frame[env, source, 0] * (-1 if flip[env, source] else 1)
            values = {'dist': [dist[env, source]], 'pos': pos[env, source], 'normal': normal}
            expected[env, offset:offset + width] = np.concatenate([values[name] for name in channels])
            offset += width

    initial.setflags(write=False)
    actual = write_geometry(initial, 2, capacity, matched, dist=dist if 'dist' in channels else None,
                            pos=pos if 'pos' in channels else None, frame=frame if 'normal' in channels else None,
                            flip=flip if 'normal' in channels else None)
    assert actual.dtype == dtype
    assert_fields({'sensordata': actual}, {'sensordata': expected}, 'sensor_pos', dtype=dtype)
    np.testing.assert_array_equal(actual[:, [0, 1, -2, -1]], initial[:, [0, 1, -2, -1]])
    np.testing.assert_array_equal(actual[1, 2 + 2 * width:-2], 0)
    np.testing.assert_array_equal(actual[2, 2:-2], 0)


def test_no_source_slots():
    initial = np.array([[81., 82., 83., 84.]])
    actual = write_geometry(initial, 1, 2, np.empty((1, 0), dtype=bool), dist=np.empty((1, 0)))
    expected = np.array([[81., 0., 0., 84.]])
    assert_fields({'sensordata': actual}, {'sensordata': expected}, 'sensor_pos', dtype=actual.dtype)
