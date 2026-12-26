from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.rigid.tendons.tendon_path_pair_write import tendon_path_pair_write
from tests.rigid.tendons.test_tendon_path_pair_write import MODEL, _frames, _inputs
from tests.support import compiled
from tests.support import fixtures as testing


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv', [('empty', 1), ('holes', 7), ('current', 129)])
def test_store(case, nenv, backend, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.tendons import tendon_path_store as _tendon_path_store
    from tests.support import kernel_contract_checks as _testing

    model = mujoco.MjModel.from_xml_string(MODEL)
    frames = _frames(model, (0, 1))
    lanes = np.arange(nenv) % 2
    adr, num, obj, xpos = [array[lanes].copy() for array in _inputs(frames, np.float32)]
    capacity = obj.shape[-1]
    points = model.nwrap * 2
    old_obj = -2**25 - np.arange(nenv * points, dtype=np.int32).reshape(nenv, -1, 2)
    old_xpos = -np.arange(1, nenv * points * 3 + 1, dtype=np.float32).reshape(nenv, -1, 6)
    if case == 'current':
        assert set(adr[:, 1]) == {3, 5}
    else:
        adr[:] = np.stack([lanes + 1, points - lanes - 2], axis=1)
        num[:] = np.stack([2 - lanes, 2 + lanes], axis=1)
        num[0, 0], adr[0, 0] = 0, points
        if case == 'empty':
            num[:] = 0
        else:
            adr[1] = (4, 5)
            adr[2] = (points - 2, 1)
        old_xpos[:, 0, 0] = -0.0
        obj[:] = 2**25 + np.arange(obj.size, dtype=np.int32).reshape(obj.shape)
        xpos[:] = np.arange(xpos.size, dtype=np.float32).reshape(xpos.shape) + 0.25
        xpos[np.arange(capacity) >= num[..., None]] = np.nan

    expected = (old_obj.copy(), old_xpos.copy())
    tendon_path_pair_write(adr, num, obj, xpos, *expected)
    if case == 'current':
        for env, lane in enumerate(lanes):
            frame = frames[lane]
            stop = frame.ten_wrapnum.sum()
            for array, name, width in zip(expected, ('wrap_obj', 'wrap_xpos'), (1, 3), strict=True):
                np.testing.assert_array_equal(array[env].reshape(-1, width)[:stop],
                                              getattr(frame, name).reshape(-1, width)[:stop].astype(array.dtype))

    group = (nenv + 127) // 128
    kernel = _tendon_path_store.build(loader.put_model(model), group, capacity=capacity)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    fields = (adr, num, obj, xpos, old_obj, old_xpos)
    physical = np.arange(128 * group) % nenv
    args = [field[physical].reshape(shape) for field, shape in zip(fields, kernel.shapes, strict=True)]
    if backend == 'nki':
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)
    else:
        compile_trn2 = compiled.namespace()['compile_trn2']
        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0

    got, want = {}, {}
    for name, out, ref, shape in zip(kernel.writes, outputs, expected, kernel.shapes[-2:], strict=True):
        assert (out.shape, out.dtype) == (shape, ref.dtype)
        got[name] = out.reshape(-1, *ref.shape[1:])[:nenv].view(np.uint32)
        want[name] = ref.view(np.uint32)
    testing.assert_fields(got, want, kernel.segment)
