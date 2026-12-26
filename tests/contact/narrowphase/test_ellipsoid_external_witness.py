"""Normal-offset geometry, exercising the resident projector on both NKI tiers."""

from types import SimpleNamespace

import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.contact.narrowphase.ellipsoid_oblique_witness import ellipsoid_oblique_witness
from tests.contact.narrowphase.test_axis_witness import SEGMENT, _reference
from tests.constraint.core.test_efc_jac import compile_program
from tests.primitives.test_prim_recip import program
from tests.contact.narrowphase.test_ellipsoid_ellipsoid_contacts import _rotation


def _cases(count, dtype):
    rows = np.resize([3, 0, 2, 1], count)
    size = np.array([.31, .48, .19], dtype=dtype)
    directions = np.array([[2, -1, 3], [-3, 4, 1]], dtype=dtype)[rows // 2]
    surface = size * (directions / np.linalg.norm(directions, axis=-1, keepdims=True))
    normal = surface / size**2
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    local = surface + dtype(.08) * normal
    moved = rows % 2
    origins = np.array([.17, -.23, .31], dtype=dtype) * moved[:, None].astype(dtype)
    origins[:, 0] += np.arange(count, dtype=dtype) * dtype(.001)
    rotations = np.stack([np.eye(3, dtype=dtype), _rotation([2, -3, 1], .71, dtype)])[moved]
    centers = origins + np.matvec(rotations, local)
    inputs = np.column_stack((np.broadcast_to(size, centers.shape), centers, origins, rotations.reshape(count, 9)))

    numpy_ref = ellipsoid_oblique_witness(size, centers, origins, rotations)
    contact = _reference(dtype(.09), size, centers, origins, rotations)
    normal_c = np.asarray(contact['contact_frame'])[:, 0]
    native = np.asarray(contact['contact_pos']) + .5 * np.asarray(contact['contact_dist'])[:, None] * normal_c
    radial_local = local / np.linalg.norm(local / size, axis=-1, keepdims=True)
    return inputs, numpy_ref, native, origins + np.matvec(rotations, radial_local)


def _inline(cx, geometry):
    from neuron_sim.contact.narrowphase.ellipsoid_external_witness import emit

    return emit(cx, geometry.cols(0, 3), geometry.cols(3, 3), geometry.cols(6, 3), geometry.cols(9, 9))


def test_double_reference():
    _, numpy_ref, native, _ = _cases(7, np.float64)
    assert_fields({'contact_pos': numpy_ref}, {'contact_pos': native}, SEGMENT, dtype=np.float64)


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('level', [1, pytest.param(2, marks=pytest.mark.compiled)], ids=['nki', 'compiled'])
def test_external_witness(count, level, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    inputs, numpy_ref, native, radial = _cases(count, np.float32)
    group = (count + 127) // 128
    data = inputs[np.arange(128 * group) % count].reshape(128, group, 1, 18)
    kernel, context = program(_inline, data.shape)
    if level == 1:
        with _testing.simulator_only():
            output, = nki.simulate(kernel)(data)
    else:
        outputs, _, counts = compile_program(SimpleNamespace(function=kernel), (data,), tmp_path)
        output, = outputs
    assert output.shape == (128, group, 1, 3)
    point = output.reshape(-1, 3)[:count]
    _testing.assert_kernel_fields(SEGMENT, '*', {'contact_pos': point}, {'contact_pos': numpy_ref})
    assert_fields({'contact_pos': point}, {'contact_pos': native}, SEGMENT, dtype=np.float32)
    with pytest.raises(AssertionError, match='contact_pos'):
        _testing.assert_kernel_fields(SEGMENT, '*', {'contact_pos': radial}, {'contact_pos': numpy_ref})
