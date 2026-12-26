"""Two-level replay of moving points in a fused caller."""

from pathlib import Path

import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from tests.runtime import test_point_jdot_velocity_reference as reference


def _check(actual, expected):
    assert_fields({'cacc': actual}, {'cacc': expected}, 'rne_postconstraint', dtype=np.float32)


@pytest.mark.simulator
def test_inline_lifetime():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.core import point_jdot_velocity

    _, _, model, data, point, bodies = reference.make_point_inputs(np.float32, (reference.MOVING,))
    cx = _conv.Context(2)
    for name in ('cdof', 'cdof_dot', 'cvel', 'subtree_com'):
        cx.fields[name] = cx.temp(*getattr(data, name).shape[1:])
    cx.fields['qvel'] = cx.temp(model.nv, 1)
    points = cx.temp(*point.shape[1:])
    resident = cx.live
    outputs = point_jdot_velocity.emit(cx, model, points, bodies)
    for tile in outputs:
        assert tile.shape == (len(bodies), 3)
        cx.release(tile)
    assert cx.live == resident and cx.slot_bytes <= _conv.CAPACITY
    assert all(tile.slot not in cx.free for tile in (*cx.fields.values(), points))


@pytest.fixture(scope='module', params=[('L1', 1), ('L1', 129), pytest.param(('L2', 16), marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.core import point_jdot_velocity

    level, count = request.param
    group = (count + 127) // 128
    velocities = [reference.MIXED[index % len(reference.MIXED)] for index in range(count)]
    if count >= 16:
        velocities[9] = tuple(-speed for speed in velocities[4])
        velocities[10] = (*reference.MOVING[:2], 0, 0, 0)
        velocities[15] = (0, 0, *reference.MOVING[2:])
    mjm, frames, model, data, point, bodies = reference.make_point_inputs(np.float32, velocities)
    numpy_ref = reference.point_jdot_velocity(model, data, point, bodies, data.qvel)
    expected = reference.c_jdot_velocity(mjm, frames, point, bodies)
    center = reference.c_jdot_velocity(mjm, frames, data.xipos[:, bodies], bodies)
    inputs = (data.cdof, data.cdof_dot, data.cvel, data.subtree_com, data.qvel[..., None], point)
    lanes = np.zeros(128 * group, dtype=np.intp)
    lanes[:count] = np.arange(count)
    args = [array[lanes].reshape(128, group, *array.shape[1:]) for array in inputs]
    if level == 'L1':
        with _testing.simulator_only():
            kernel = point_jdot_velocity.build(model, group, bodies=bodies)
            output = kernel.simulate_batch(*args)
    else:
        from tests.support.compiled import compile_trn2
        folder = tmp_path_factory.mktemp('point_jdot_velocity')
        kernel = point_jdot_velocity.build(model, group, bodies=bodies)
        neff, output = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    assert kernel.sbuf_peak <= _conv.CAPACITY
    valid = []
    for array in output:
        assert array.dtype == np.float32 and array.shape == (128, group, len(bodies), 3)
        flat = array.reshape(-1, len(bodies), 3)
        np.testing.assert_array_equal(flat[count:], np.broadcast_to(flat[0], flat[count:].shape))
        valid.append(flat[:count])
    tip = bodies == mjm.body('tip').id
    return valid, numpy_ref, (expected[..., 3:], expected[..., :3]), center[..., 3:], tip


@pytest.mark.simulator
@pytest.mark.parametrize('part', [0, 1], ids=['linear', 'angular'])
@pytest.mark.parametrize('source', ['C', 'reference'])
def test_product(run, part, source):
    output, numpy_ref, expected, _, _ = run
    target = (expected if source == 'C' else numpy_ref)[part]
    _check(output[part], target)


@pytest.mark.simulator
def test_offset(run):
    output, _, expected, center, tip = run
    assert output[0][0, tip].any() and output[1][0, tip].any()
    with pytest.raises(AssertionError, match='cacc:'):
        _check(output[0][0, tip], center[0, tip])
    _check(output[0][0, tip], expected[0][0, tip])


@pytest.mark.simulator
def test_motion_witnesses(run):
    output, _, expected, _, tip = run
    if len(output[0]) == 1:
        assert not np.array_equal(*output[0][0, tip])
        return
    for actual, target in zip(output, expected, strict=True):
        assert not actual[1].any() and not actual[3, tip].any()
        _check(4 * actual[0], target[5])
        _check(actual[4], target[9])
        with pytest.raises(AssertionError, match='cacc:'):
            _check(actual[10, tip] + actual[15, tip], target[0, tip])
    assert output[0][2, tip].any() and output[0][3].any()
