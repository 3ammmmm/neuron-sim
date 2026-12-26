"""Check both NKI execution levels.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.rigid.tendons.test_tendon import offset_frames, reference_paths
from tests.support import compiled
from tests.support import fixtures as testing


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv,previous,changed', [(2, 0, 1), (2, 0, 0), (1, 1, 0), (129, 1, 128)])
def test_batch_write(nenv, previous, changed, backend, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.tendons import tendon_path_batch_write as _tendon_path_batch_write
    from tests.support import kernel_contract_checks as _testing

    mjm, poses = offset_frames('sphere')
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, poses, model, dtype=np.float32)
    points = 2 * mjm.nwrap
    capacity = 4
    counts = np.zeros((2, mjm.ntendon), np.int32)
    obj = np.full((*counts.shape, capacity), -99, np.int32)
    xyz = np.full((*obj.shape, 3), np.nan, np.float32)
    for pose, tendon, (ids, coords) in reference_paths(model, data):
        count = len(ids)
        counts[pose, tendon] = count
        obj[pose, tendon, :count], xyz[pose, tendon, :count] = ids, coords
    np.testing.assert_array_equal(counts, [[4, 4], [2, 4]])
    assert poses[0].ten_wrapadr[1] != poses[1].ten_wrapadr[1]

    group = (nenv + 127) // 128
    kernel = _tendon_path_batch_write.build(model, group, capacity=capacity)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    current = np.full(128 * group, previous)
    current[changed] = 1 - previous
    current[nenv:] = current[0]
    old = poses[previous]
    fields = (counts[current], obj[current], xyz[current], np.tile(old.wrap_obj, (current.size, 1, 1)),
              np.tile(old.wrap_xpos.astype(np.float32), (current.size, 1, 1)))
    args = [field.reshape(shape) for field, shape in zip(fields, kernel.shapes, strict=True)]
    if backend == 'nki':
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)
    else:
        compile_trn2 = compiled.namespace()['compile_trn2']
        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0

    for out, rows, width, dtype in zip(outputs, (mjm.ntendon, mjm.ntendon, points, points), (1, 1, 1, 3),
                                       (np.int32, np.int32, np.int32, np.float32), strict=True):
        assert (out.shape, out.dtype) == ((128, group, rows, width), dtype)
    addresses, numbers, objects, positions = (out.reshape(-1, *out.shape[2:]) for out in outputs)
    for env, pose in enumerate(current[:nenv]):
        frame = poses[pose]
        np.testing.assert_array_equal(addresses[env, :, 0], frame.ten_wrapadr)
        np.testing.assert_array_equal(numbers[env, :, 0], frame.ten_wrapnum)
        for tendon, (start, count) in enumerate(zip(frame.ten_wrapadr, frame.ten_wrapnum, strict=True)):
            valid = slice(start, start + count)
            np.testing.assert_array_equal(objects[env, valid, 0], frame.wrap_obj.reshape(-1)[valid])
            np.testing.assert_array_equal(objects[env, valid, 0], obj[pose, tendon, :count])
            for reference in (frame.wrap_xpos.reshape(-1, 3)[valid], xyz[pose, tendon, :count]):
                testing.assert_fields({'ten_length': positions[env, valid]}, {'ten_length': reference},
                                      'tendon', dtype=np.float32)
