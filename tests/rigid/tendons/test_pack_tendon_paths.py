from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.rigid.tendons.tendon_path_outputs import tendon_path_outputs
from neuron_sim.rigid.tendons.tendon_path_slice.reference import tendon_path_slice
from tests.rigid.tendons.test_tendon_path_pair_write import MODEL, _frames, _inputs
from tests.support import compiled


def _run(kernel, fields, backend, directory):
    from tests.support import kernel_contract_checks as _testing

    nenv = len(fields[0])
    lanes = np.arange(128 * kernel.G)
    lanes[nenv:] = 0
    args = [field[lanes].reshape(shape) for field, shape in zip(fields, kernel.shapes, strict=True)]
    if backend == 'nki':
        with _testing.simulator_only():
            return kernel.simulate_batch(*args)
    compile_trn2 = compiled.namespace()['compile_trn2']
    directory.mkdir()
    neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(directory), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    return outputs


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv,new_count', [(1, 3), (7, 3), (129, 0)], ids=['single', 'shorter', 'empty'])
def test_current_paths(backend, nenv, new_count, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.tendons import pack_tendon_paths as _pack_tendon_paths
    from tests.support.mujoco_reference import metrics

    xyz_bounds = metrics.Tolerances.load().for_model('*').lookup('tendon', 'wrap_xpos', 'kernel')
    mjm = mujoco.MjModel.from_xml_string(MODEL)
    wrapped, direct = _frames(mjm, (0, 1))
    _, numbers, objects, positions = _inputs([wrapped, direct], np.float32)
    np.testing.assert_array_equal(numbers, [[5, 4], [3, 4]])
    group = (nenv + 127) // 128
    kernel = _pack_tendon_paths.build(loader.put_model(mjm), group, capacity=objects.shape[-1])
    assert kernel.sbuf_peak <= _conv.CAPACITY
    changed = nenv - 1
    for frame in range(2):
        poses = np.zeros(nenv, np.int32)
        poses[changed] = frame
        counts, obj, xyz = numbers[poses], objects[poses], positions[poses]
        if new_count == 0:
            env_ids = np.arange(nenv, dtype=np.int32)[:, None]
            obj[:, 1] += 2**25 + env_ids
            xyz[:, 1, :, 2] += env_ids
            if frame:
                counts[changed, 0] = 0
        reference = tendon_path_outputs(obj, xyz, counts, mjm.nwrap)
        outputs = _run(kernel, (counts, obj, xyz), backend, tmp_path / str(frame))
        got = {}
        for name, out, ref, tail in zip(kernel.writes, outputs, reference,
                                        [(mjm.ntendon, 1)] * 2 + [(2 * mjm.nwrap, 1), (2 * mjm.nwrap, 3)],
                                        strict=True):
            assert (out.shape, out.dtype) == ((128, group, *tail), ref.dtype)
            got[name] = out.reshape(128 * group, *ref.shape[1:])[:nenv]
            bounds = xyz_bounds if name == 'wrap_xpos' else (0, 0)
            check = metrics.check_array(name, got[name], ref, *bounds, np.float32)
            assert check.ok, check.line()
            assert check.err == 0, check.line()
        assert got['ten_wrapadr'][changed, 1] == (new_count if frame else 5)
        for env in range(nenv):
            for tendon, count in enumerate(counts[env]):
                ids, coords = tendon_path_slice(**got, env=env, tendon=tendon)
                np.testing.assert_array_equal(ids, obj[env, tendon, :count])
                np.testing.assert_array_equal(coords, xyz[env, tendon, :count])
