"""EPA feature selection on the original and rounded C models."""

import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.contact.narrowphase.ellipsoid_cylinder_pair.reference import ellipsoid_cylinder_pair
from tests.scenarios.test_ellipsoid_cylinder_rounding_witness import pair, snapshot


def _contacts(scenes, dtype):
    inputs = []
    for geom in ('ellipsoid', 'cylinder'):
        for field in ('xpos', 'xmat', 'size'):
            values = np.stack([fields[geom, field] for fields, _ in scenes]).astype(dtype)
            inputs.append(values.reshape(-1, 3, 3) if field == 'xmat' else values)
    valid, dist, pos, frame = ellipsoid_cylinder_pair(*inputs)
    assert valid.dtype == np.bool_
    counts = [record['ncon'] for _, record in scenes]
    np.testing.assert_array_equal(counts, np.ones(len(scenes), int))
    np.testing.assert_array_equal(valid, counts)
    for _, record in scenes:
        np.testing.assert_array_equal(record['contact_geom'], [[1, 0]])
    return [dict(contact_dist=distance, contact_pos=point, contact_frame=basis)
            for distance, point, basis in zip(dist, pos, frame, strict=True)]


def _reference(record):
    return dict(contact_dist=record['contact_dist'][0], contact_pos=record['contact_pos'][0],
                contact_frame=record['contact_frame'].reshape(3, 3))


def _compare(actual, reference, dtype):
    for field, value in reference.items():
        assert_fields(actual, {field: value}, 'narrowphase_ellipsoid_cylinder', dtype=dtype)


@pytest.mark.parametrize('reverse', [False, True])
def test_original_features(reverse):
    scenes = pair(np.float64)
    if reverse:
        scenes = scenes[::-1]
    actual = _contacts(scenes, np.float64)
    for contact, (_, record), (_, other) in zip(actual, scenes, scenes[::-1], strict=True):
        _compare(contact, _reference(record), np.float64)
        for field in ('contact_pos', 'contact_frame'):
            with pytest.raises(AssertionError, match=field):
                _compare(contact, {field: _reference(other)[field]}, np.float64)


def test_coaxial_float64_uses_c_feature():
    scene = snapshot(.25, np.float64)
    _compare(_contacts([scene], np.float64)[0], _reference(scene[1]), np.float64)


def test_nearby_float64_hulls():
    scenes = [snapshot(.25 + offset, np.float64) for offset in (1e-11, -.014, .037)]
    for contact, (_, record) in zip(_contacts(scenes, np.float64), scenes, strict=True):
        _compare(contact, _reference(record), np.float64)


def _rounded_candidate(contact, fields, record):
    reference = _reference(record)
    center = fields['cylinder', 'xpos']
    np.testing.assert_array_equal(fields['ellipsoid', 'xpos'][:2], center[:2])
    for geom in ('ellipsoid', 'cylinder'):
        np.testing.assert_array_equal(fields[geom, 'xmat'].reshape(3, 3), np.eye(3))
    basis = reference['contact_frame']
    signs = np.ones(3)
    signs[:2] = np.where(contact['contact_frame'][0, :2] * basis[0, :2] < 0, -1, 1)
    reflected = signs * basis
    reflected[2] *= np.prod(signs)
    return {**reference, 'contact_frame': reflected,
            'contact_pos': center + signs * (reference['contact_pos'] - center)}


def test_rounded_features_use_one_complete_candidate():
    scenes = pair(np.float32)
    for contact, (fields, record) in zip(_contacts(scenes, np.float32), scenes, strict=True):
        candidate = _rounded_candidate(contact, fields, record)
        _compare(contact, candidate, np.float32)
        mixed = {**contact, 'contact_pos': 2 * fields['cylinder', 'xpos'].astype(np.float32) - contact['contact_pos']}
        mixed['contact_pos'][2] = contact['contact_pos'][2]
        with pytest.raises(AssertionError, match='contact_pos'):
            _compare(mixed, _rounded_candidate(mixed, fields, record), np.float32)
