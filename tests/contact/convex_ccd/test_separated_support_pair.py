from pathlib import Path

import numpy as np
import pytest

from neuron_sim.contact.convex_ccd.convex_support_pair import support_pair
from tests.contact.convex_ccd.test_convex_support_pair import _check
from tests.support import compiled as compiled_support


def _case(count, dtype):
    env = np.arange(count)
    first = np.array([[2, -1, .5], [-1, 1, 0], [2, 1, 1], [-1, -2, 1.]])
    second = np.array([[1, 1, 0], [-2, -1, 0], [.5, -.5, 3], [1, -2, -1], [-2, 2, .5]])
    directions = np.array([[.8, -.3, 1], [-.8, .3, -1], [1, 0, 0], [1, 2**-26, 0], [0, 0, 0]])
    angle = np.where(env % 7 < 5, 0, env * .41)
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.tile(np.eye(3), (count, 1, 1))
    rotation[:, 0, 0] = rotation[:, 1, 1] = cosine
    rotation[:, 0, 1], rotation[:, 1, 0] = -sine, sine
    other_rotation = rotation.transpose(0, 2, 1).copy()
    other_rotation[env % 7 >= 5] = np.roll(other_rotation[env % 7 >= 5], 1, axis=1)
    position = np.column_stack((env * .01 + .5, -env * .07, env * .13))
    scale = 1 + (env % 3)[:, None, None] * .07
    direction = directions[np.array([0, 1, 2, 3, 4, 0, 1])[env % 7]]
    return tuple(np.asarray(field, dtype) for field in
                 (first * scale, position, rotation, second / scale, 8 - position, other_rotation, direction))


def _check_pair(inputs, outputs, dtype):
    vert_a, pos_a, mat_a, vert_b, pos_b, mat_b, direction = inputs
    point_a, point_b, index_a, index_b = outputs
    for env in range(len(direction)):
        _check(point_a[env], index_a[env], (vert_a[env], pos_a[env], mat_a[env]), direction[env], dtype)
        _check(point_b[env], index_b[env], (vert_b[env], pos_b[env], mat_b[env]), -direction[env], dtype)


def test_double_reference_ties():
    inputs = _case(7, np.float64)
    _check_pair(inputs, support_pair(*inputs), np.float64)


@pytest.mark.simulator
@pytest.mark.parametrize(('count', 'singleton'), [(1, None), (7, None), (129, None), (7, 'a'), (7, 'b')])
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'bir'])
def test_support_pair(count, singleton, compiled, tmp_path):
    import nki

    from neuron_sim.contact.convex_ccd import separated_support_pair as _separated_support_pair
    from tests.support import kernel_contract_checks as _testing

    inputs = list(_case(count, np.float32))
    if singleton is not None:
        side = 0 if singleton == 'a' else 3
        inputs[side] = inputs[side][:, -1:]
        inputs[0][:, :, 0] -= 10
        inputs[3][:, :, 0] += 10
    group = (count + 127) // 128
    kernel = _separated_support_pair.build(group, vertices_a=inputs[0].shape[1], vertices_b=inputs[3].shape[1])
    lanes = np.arange(128 * group)
    lanes[lanes >= count] = 0
    args = [field[lanes].reshape(shape) for field, shape in zip(inputs, kernel.shapes, strict=True)]
    if compiled:
        compiler = compiled_support.fresh()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            outputs = nki.simulate(kernel.function)(*args)
    got = []
    for tile, width, dtype in zip(outputs, (3, 3, 1, 1), (np.float32, np.float32, np.int32, np.int32), strict=True):
        assert tile.shape == (128, group, 1, width) and tile.dtype == dtype
        got.append(tile.reshape((-1, 3) if width == 3 else (-1,))[:count])
    numpy_ref = support_pair(*inputs)
    _check_pair(inputs, got, np.float32)
    _check_pair(inputs, numpy_ref, np.float32)
    for point, index, ref_point, ref_index in zip(got[:2], got[2:], numpy_ref[:2], numpy_ref[2:], strict=True):
        same = index == ref_index
        _testing.assert_kernel_fields('narrowphase_mesh_mesh', '*', {'contact_pos': point[same]},
                                      {'contact_pos': ref_point[same]})
