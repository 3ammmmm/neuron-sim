from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.rigid.core.postconstraint_external_sum import postconstraint_external_sum
from neuron_sim.runtime.loader import put_model
from tests.support import compiled as compiled_support

SOURCES = ('contact', 'equality', 'tendon', 'user')
FORCES = ((256, 5, -4), (-96, -2, 6), (192, 3, 2), (-351, 4, -8))
ARMS = ((1, 2, 0), (0, -1, 1), (2, 1, 2), (-1, 2, 1))
TORQUES = ((2, 3, 1), (0, 0, 0), (0, 0, 0), (5, 2, -3))


def _loads(case, nenv):
    bodies = ''.join(f'<body pos="{2 * idx} 0 0"><freejoint/><geom size=".1"/></body>' for idx in range(4))
    scene = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody>{bodies}</worldbody></mujoco>')
    state = mujoco.MjData(scene)
    mujoco.mj_forward(scene, state)
    shape = (nenv, scene.nbody, 6)
    reference = np.empty(shape)
    full = {name: np.zeros(shape, np.float32) for name in SOURCES}
    for lane in range(nenv):
        state.xfrc_applied[:] = 0
        for idx, name in enumerate(SOURCES):
            body = 1 + ((idx + lane) % 4 if case == 'split' else 0)
            force = (lane + 1) * np.array(FORCES[idx])
            arm, torque = np.array(ARMS[idx]), np.array(TORQUES[idx])
            if case == 'cancel':
                if idx >= 2:
                    continue
                arm = np.zeros(3)
                torque = (1, -1)[idx] * np.array([17, -31, 12])
            center = state.subtree_com[scene.body_rootid[body]]
            point = state.xipos[body] + arm
            wrench = np.empty(6)
            mujoco.mju_transformSpatial(wrench, np.r_[torque, force], 1, center, point, np.eye(3).ravel())
            full[name][lane, body] = wrench
            if name != case:
                state.xfrc_applied[body, :3] += force
                state.xfrc_applied[body, 3:] += torque + np.cross(arm, force)
        mujoco.mj_rnePostConstraint(scene, state)
        reference[lane] = state.cfrc_ext
    complete = postconstraint_external_sum(**full) if case in SOURCES else None
    if complete is not None:
        full[case].fill(0)
    if case == 'cancel':
        assert not reference[:, 1, :3].any() and reference[:, 1, 3:].any()
    return put_model(scene), full, reference, complete


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('case,nenv', [('full', 1), *((name, 1) for name in SOURCES), ('cancel', 7), ('split', 129)])
def test_ext_sum(case, nenv, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import postconstraint_ext_sum as _postconstraint_ext_sum
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference.kernel_compare import metrics

    model, sources, reference, complete = _loads(case, nenv)
    expected = {'cfrc_ext': postconstraint_external_sum(**sources)}
    group = (nenv + 127) // 128
    kernel = _postconstraint_ext_sum.build(model, group)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    lanes = np.arange(128 * group)
    lanes[nenv:] = 0
    args = [sources[name][lanes].reshape(shape) for name, shape in zip(kernel.reads, kernel.shapes, strict=True)]
    bounds = metrics.Tolerances.load().for_model('*').lookup('rne_postconstraint', 'cfrc_ext', 'float32')
    with _testing.simulator_only():
        simulated = kernel.simulate_batch(*args)
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    neff, compiled = compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    for output in (simulated, compiled):
        assert output.shape == (128, group, model.nbody, 6)
        actual = output.reshape(-1, model.nbody, 6)[:nenv]
        _testing.assert_kernel_fields('rne_postconstraint', '*', {'cfrc_ext': actual}, expected)
        result = metrics.check_array('cfrc_ext', actual, reference, *bounds, np.float32)
        assert result.ok and result.n == reference.size, result.line()
        np.testing.assert_array_equal(actual, reference)
        np.testing.assert_array_equal(actual, expected['cfrc_ext'])
        if complete is not None:
            comparison = metrics.check_array('cfrc_ext', actual, complete, *bounds, np.float32)
            assert not comparison.ok, f'removing {case} was indistinguishable from the full sum'
