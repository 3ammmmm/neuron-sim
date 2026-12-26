from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support import compiled as compiled_support
from neuron_sim.runtime.layout_contact import slot_of_contact
from neuron_sim.runtime.loader import put_data, put_model
from neuron_sim.solver.postconstraint.postconstraint_contact_wrench.reference import postconstraint_contact_wrench
from tests.scenarios.test_postconstraint_external_sum_reference import compare_external_sum, rebuild_input


def _cases():
    scene = mujoco.MjModel.from_xml_string('''<mujoco><option cone="elliptic"/>
      <default><geom size=".25" mass="1" contype="0" conaffinity="0"/></default><worldbody>
        <geom name="floor" type="plane" size="2 2 .1"/>
        <body name="root" pos="0 0 .125"><freejoint/><geom/>
          <body name="tip" pos=".5 0 0"><joint/><geom name="ball"/></body></body>
        <body name="other" pos="2 0 1"><freejoint/><geom/></body></worldbody>
      <contact><pair geom1="floor" geom2="ball" condim="6"/></contact>
      <equality><connect body1="root" anchor="0 .125 0"/></equality></mujoco>''')
    model = put_model(scene)
    source = mujoco.MjData(scene)
    mujoco.mj_forward(scene, source)
    assert source.ncon == 1 and source.contact[0].dim == 6
    source.efc_force[:] = np.arange(1, source.nefc + 1)
    slot, = slot_of_contact(scene, source, model)
    tip, other = (scene.body(name).id for name in ('tip', 'other'))
    source.xfrc_applied[tip] = (3, -4, 5, 2, -9, -3)
    states = [rebuild_input(source, user=user, contact=contact) for user, contact in
              ((False, False), (False, True), (True, False), (True, True), (True, True))]
    states[4].xfrc_applied[[tip, other]] = states[4].xfrc_applied[[other, tip]]
    data = put_data(scene, states, model, np.float32)
    local = np.zeros((*data.contact_cand.shape, 6), np.float32)
    reference = []
    for index, state in enumerate(states):
        force = np.empty(6)
        mujoco.mj_contactForce(scene, state, 0, force)
        local[index, slot] = force
        mujoco.mj_rnePostConstraint(scene, state)
        reference.append(state.cfrc_ext.copy())
    base, contact, user, same, split = reference
    assert np.any(base) and np.any(np.cross((user - base)[tip, :3], (contact - base)[tip, :3]))
    compare_external_sum(base, user, contact, same)
    np.testing.assert_array_equal(split[tip], contact[tip])
    assert np.any(split[other] != contact[other])
    expected = postconstraint_contact_wrench(model, data, local)
    applied = data.xfrc_applied[:, 1:]
    arm = data.xipos[:, 1:] - data.subtree_com[:, model.body_rootid[1:]]
    expected[:, 1:, :3] += applied[:, :, 3:] + np.cross(arm, applied[:, :, :3])
    expected[:, 1:, 3:] += applied[:, :, :3]
    return model, data, local, expected, np.stack(reference) - base


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_post_contact_user_force(nenv, compiled, tmp_path, monkeypatch):
    import nki

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import post_contact_user_force as _post_contact_user_force
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference.kernel_compare import metrics

    model, data, local, expected, reference = _cases()
    group = (nenv + 127) // 128
    cases = (np.arange(nenv) + 3) % len(reference)
    lanes = cases[np.arange(128 * group) % nenv]
    kernel = _post_contact_user_force.build(model, group)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    inputs = []
    for name, shape, dtype in zip(kernel.reads, kernel.shapes, kernel.dtypes, strict=True):
        field = local if name == 'local_force' else getattr(data, name)
        inputs.append(field[lanes].astype(dtype).reshape(shape))
    if compiled:
        compiler = compiled_support.fresh()
        neff, output = compiler.compile_trn2(kernel.function, *inputs, artifacts_dir=str(tmp_path),
                                             simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            output = nki.simulate(kernel.function)(*inputs)
    assert output.shape == (128, group, model.nbody, 6)
    actual = output.reshape(-1, model.nbody, 6)[:nenv]
    _testing.assert_kernel_fields('rne_postconstraint', '*', {'cfrc_ext': actual}, {'cfrc_ext': expected[cases]})
    bounds = metrics.Tolerances.load().for_model('*').lookup('rne_postconstraint', 'cfrc_ext', 'float32')
    checked = metrics.check_array('cfrc_ext', actual, reference[cases], *bounds, np.float32)
    assert checked.ok and checked.n == actual.size, checked.line()
    np.testing.assert_array_equal(actual, reference[cases], err_msg='cfrc_ext: exact dyadic fixture')
