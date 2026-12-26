from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.contact.narrowphase.capsule_ellipsoid_contacts import contacts
from tests.contact.narrowphase.test_capsule_ellipsoid_shallow_reference import MODEL, SEGMENT

FIELDS = ('valid', 'contact_dist', 'contact_pos', 'contact_frame')


def _samples(count, dtype):
    model = mujoco.MjModel.from_xml_string(MODEL)
    cap, ell = (model.geom(name).id for name in ('cap', 'ell'))
    sizes = model.geom_size.copy()
    inputs, records = [], []
    for env in range(count):
        hit = env % 3 != 1
        state = mujoco.MjData(model)
        scale = 1 + (env % 3) / 16
        model.geom_size[:] = (scale * sizes).astype(dtype)
        offset = (.196 if hit else .5, .103, .073)
        if hit and env % 4 in (2, 3):
            offset = (.19, .103, .35 if env % 4 == 2 else -.35)
        state.qpos[:3] = scale * np.array(offset)
        mujoco.mj_kinematics(model, state)
        angle = env % 5 * .14
        cosine, sine = np.cos(angle), np.sin(angle)
        rotation = np.array([[1, 0, 0], [0, cosine, -sine], [0, sine, cosine]])
        state.geom_xpos[:] = (state.geom_xpos @ rotation.T + (env % 7) / 64).astype(dtype)
        matrices = state.geom_xmat.reshape(-1, 3, 3)
        matrices[:] = (rotation @ matrices).astype(dtype)
        inputs.append(tuple(value.copy() for index in (cap, ell) for value in
                            (state.geom_xpos[index], matrices[index], model.geom_size[index])))
        mujoco.mj_collision(model, state)
        assert state.ncon == int(hit)
        if hit:
            row = state.contact[0]
            assert tuple(row.geom) == (cap, ell) and -.01 < row.dist < 0
            records.append((True, row.dist, row.pos.copy(), row.frame.reshape(3, 3).copy()))
        else:
            records.append((False, 0., np.zeros(3), np.zeros((3, 3))))
    return (tuple(np.asarray(column, dtype=dtype) for column in zip(*inputs, strict=True)),
            dict(zip(FIELDS, map(np.asarray, zip(*records, strict=True)), strict=True)))


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('level', ['reference64', pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('bir', marks=pytest.mark.compiled)])
def test_pair(count, level, tmp_path):
    dtype = np.float64 if level == 'reference64' else np.float32
    inputs, reference = _samples(count, dtype)
    numpy_ref = dict(zip(FIELDS, contacts(*inputs), strict=True))
    if level == 'reference64':
        got = numpy_ref
    else:
        from neuron_sim.contact.narrowphase import capsule_ellipsoid_shallow as shallow
        from neuron_sim.runtime import conv as _conv
        from tests.support import kernel_contract_checks as _testing

        group = (count + 127) // 128
        kernel = shallow.build(G=group)
        assert kernel.sbuf_peak <= _conv.CAPACITY
        lanes = np.arange(128 * group) % count
        args = [field[lanes].reshape(shape) for field, shape in zip(inputs, kernel.shapes, strict=True)]
        if level == 'nki':
            with _testing.simulator_only():
                outputs = kernel.simulate_batch(*args)
        else:
            from tests.support import compiled

            compiler = compiled.namespace()
            neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(tmp_path),
                                                     simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        got = {}
        for name, output, width in zip(FIELDS, outputs, (1, 1, 3, 9), strict=True):
            assert output.shape == (128, group, 1, width)
            got[name] = output.reshape(128 * group, *reference[name].shape[1:])[:count]
        np.testing.assert_array_equal(got['valid'], reference['valid'])
        got['valid'] = got['valid'].astype(bool)
        _testing.assert_kernel_fields(SEGMENT, '*', got, numpy_ref)
    assert_fields(got, reference, SEGMENT, dtype=dtype)
    for field in FIELDS[1:]:
        np.testing.assert_array_equal(got[field][~reference['valid']], 0.)
