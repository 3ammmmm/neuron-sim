"""Compare the four public fields on identical rounded poses at both NKI levels.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.tendons.tendon.static import BINDING as PUBLIC
from neuron_sim.rigid.tendons.tendon import reference as tendon
from tests.rigid.tendons.test_tendon import offset_frames
from tests.rigid.tendons.test_spool_path_records import _stage
from tests.constraint.core.test_efc_jac import compile_program
from tests.rigid.tendons.test_tendon import _SLIDE
from tests.rigid.tendons.test_tendon import _SPOOL_QPOS, _SPOOL_XML


def _inputs(scene):
    if scene == 'multi':
        return mujoco.MjModel.from_xml_string(_SLIDE), np.array([[0.], [-.5], [.4]])
    if scene == 'spool':
        return mujoco.MjModel.from_xml_string(_SPOOL_XML), _SPOOL_QPOS
    if scene in ('sphere', 'cylinder'):
        model, frames = offset_frames(scene)
        return model, np.stack([state.qpos for state in frames])
    model = testing.model(f'tendon/{scene}.xml')
    return model, np.stack([state.qpos for state in testing.states(model, 3, seed=53)])


def _verify(kernel_compare, model, mjm, poses, backend, directory, previous=None):
    from neuron_sim.rigid.tendons import tendon_path_from_pose as fused
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    states, refs = _stage(mjm, poses)
    nenv = len(states)
    data = loader.put_data(mjm, states, model, np.float32)
    names = ('ten_wrapadr', 'ten_wrapnum', 'wrap_obj', 'wrap_xpos')
    assert names == fused.BINDING.writes and set(names).issubset(PUBLIC.writes)
    data = data.replace(**(previous if previous is not None else
                           {name: np.full_like(getattr(data, name), -77) for name in names}))
    reference = tendon.run(model, data)
    numpy_ref = {name: getattr(reference, name) for name in names}
    snapshots = [dict(dense={name: getattr(ref, name) for name in names},
                      wrap_allow=kernel_compare.metrics.tangent_allow(mjm, ref)) for ref in refs]
    group = (nenv + 127) // 128
    seg = kernel_compare.seglib.Segment('pose_paths', 'public paths', '', '', writes=names)
    case = kernel_compare.runner.Case(seg, 'tendon', '*', 'inline', '', nenv, 0, group, 1, mjm, mjm, [], snapshots,
                                      {})
    table = kernel_compare.metrics.CaseTolerances(kernel_compare.metrics.Tolerances.load(), {})
    checks = kernel_compare.runner.compare(case, numpy_ref, table, 'float32', 'float32')
    assert len(checks) == 4 and all(item.ok for item in checks), [item.line() for item in checks]

    kernel = fused.build(model, group)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    assert not set(kernel.input_names).intersection(names + ('path_obj', 'path_xpos'))
    args, = kernel.batches(data)
    if backend == 'nki':
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)
    else:
        directory.mkdir()
        outputs, _, stats = compile_program(kernel, args, directory)
    actual = {}
    for name, out in zip(names, outputs, strict=True):
        assert out.dtype == numpy_ref[name].dtype
        actual[name] = out.reshape(128 * group, *numpy_ref[name].shape[1:])[:nenv]
    checks = kernel_compare.kernel_vs_reference(case, actual, numpy_ref, table)
    checks += kernel_compare.runner.compare(case, actual, table, 'float32', 'float32')
    assert len(checks) == 8 and all(item.ok for item in checks), [item.line() for item in checks]
    return actual


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('scene,nenv', [('site', 129), ('sphere', 2), ('pulley_site', 1), ('fixed_site', 3),
                                        ('multi', 3), ('spool', 9), ('pulley_fixed_site_wrap', 3), ('fixed', 1)])
def test_pose_fields(scene, nenv, backend, tmp_path, monkeypatch):
    from tests.support.mujoco_reference import kernel_compare

    mjm, poses = _inputs(scene)
    model = loader.put_model(mjm).cast(np.float32)
    _verify(kernel_compare, model, mjm, poses[np.arange(nenv) % len(poses)], backend, tmp_path / 'frame')


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
def test_reroute(backend, tmp_path, monkeypatch):
    from tests.support.mujoco_reference import kernel_compare

    mjm, poses = _inputs('cylinder')
    model = loader.put_model(mjm).cast(np.float32)
    first = _verify(kernel_compare, model, mjm, poses[[0, 0]], backend, tmp_path / 'first')
    second = _verify(kernel_compare, model, mjm, poses, backend, tmp_path / 'second', first)
    for name in first:
        np.testing.assert_array_equal(second[name][0], first[name][0])
    old, new = (int(frame['ten_wrapadr'][1, 1]) for frame in (first, second))
    assert (old, new) == (4, 2)
    count = second['ten_wrapnum'][1, 1]
    ids = second['wrap_obj'][1].ravel()
    assert ids[new] == -1 and ids[old] == mjm.geom('other').id
    assert not np.array_equal(ids[new:new + count], ids[old:old + count])
