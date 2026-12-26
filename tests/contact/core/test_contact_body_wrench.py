"""Contact-only body wrenches checked against the reference and MuJoCo C, simulated and compiled.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import slot_of_contact
from neuron_sim.runtime.loader import put_data, put_model
from neuron_sim.solver.postconstraint.postconstraint_contact_wrench.reference import postconstraint_contact_wrench


def _fixture(nenv, disabled):
    scene = mujoco.MjModel.from_xml_string('''<mujoco><option cone="elliptic"/>
      <default><geom size=".25" mass="1" contype="0" conaffinity="0"/></default>
      <worldbody><geom name="floor" type="plane" size="2 2 .1"/>
        <body pos="-1 0 .125"><freejoint/><geom/>
          <body pos="1 0 0"><joint/><geom name="tip"/></body></body>
        <body pos=".375 0 .125"><freejoint/><geom name="ball"/></body></worldbody>
      <contact><pair geom1="tip" geom2="ball" condim="6"/>
        <pair geom1="floor" geom2="tip" condim="6"/></contact></mujoco>''')
    if disabled:
        scene.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
    model = put_model(scene)
    states, records = [], []
    for lane in range(nenv):
        case = lane % 7
        state = mujoco.MjData(scene)
        if case == 6:
            state.qpos[2] += 2
            state.qpos[-5] += 4
        mujoco.mj_forward(scene, state)
        state.subtree_com[:] = state.subtree_com.astype(np.float32)
        assert state.ncon == (0 if disabled or case == 6 else 2)
        slots = slot_of_contact(scene, state, model)
        values = []
        for contact in state.contact:
            ground = 0 in contact.geom
            if lane // 7 % 2:
                contact.geom[:] = contact.geom[::-1].copy()
            force = np.array([1, 2, 1, 5, 0, -2] if ground else [2, -3, 5, 7, 11, -13], np.float32)
            force *= np.float32(1 + lane // 7)
            contact.frame[:] = np.float32([0, .6, .8, 1, 0, 0, 0, .8, -.6])
            contact.pos[:] = np.float32([.2 + (case == 1), .125, -.5])
            state.efc_force[contact.efc_address:contact.efc_address + 6] = force
            values.append(force)
        states.append(state)
        records.append((slots, values))
    data = put_data(scene, states, model, np.float32)
    local = np.full((*data.contact_cand.shape, 6), np.nan, np.float32)
    address = make_constraint_layout(model).contact_efc_address
    for lane, (state, (slots, values)) in enumerate(zip(states, records, strict=True)):
        case = lane % 7
        for slot, value in zip(slots, values, strict=True):
            local[lane, slot] = value
        if not disabled and 2 <= case <= 5:
            slot = slots[0]
            if case == 2:
                data.contact_cand[lane, slot] = -1
            elif case == 3:
                data.efc_active[lane, address[slot]] = False
            else:
                data.contact_geom[lane, slot, case - 4] = -1
            if case < 4:
                state.contact[0].efc_address = -1
            else:
                state.contact[0].geom[case - 4] = -1
            local[lane, slot] = np.nan
        mujoco.mj_rnePostConstraint(scene, state)
    return model, data, local, np.stack([state.cfrc_ext for state in states])


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv,disabled', [(1, False), (7, False), (129, False), (1, True)])
def test_contact_body_wrench(nenv, disabled, compiled, tmp_path):
    import nki

    from neuron_sim.contact.core import contact_body_wrench as _contact_body_wrench
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference.kernel_compare import metrics

    model, data, local, reference = _fixture(nenv, disabled)
    expected = postconstraint_contact_wrench(model, data, local)
    group = (nenv + 127) // 128
    lanes = np.arange(128 * group) % nenv
    kernel = _contact_body_wrench.build(model, group)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    inputs = []
    for name, shape, dtype in zip(kernel.reads, kernel.shapes, kernel.dtypes, strict=True):
        field = local if name == 'local_force' else getattr(data, name)
        inputs.append(field[lanes].astype(dtype).reshape(shape))
    if compiled:
        from tests.support.compiled import fresh

        compiler = fresh()
        neff, output = compiler.compile_trn2(kernel.function, *inputs, artifacts_dir=str(tmp_path),
                                             simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            output = nki.simulate(kernel.function)(*inputs)
    assert output.shape == (128, group, model.nbody, 6)
    actual = output.reshape(-1, model.nbody, 6)[:nenv]
    got = {'cfrc_ext': actual}
    _testing.assert_kernel_fields('rne_postconstraint', '*', got, {'cfrc_ext': expected})
    bounds = metrics.Tolerances.load().for_model('*').lookup('rne_postconstraint', 'cfrc_ext', 'float32')
    checked = metrics.check_array('cfrc_ext', actual, reference, *bounds, np.float32)
    assert checked.ok and checked.n == reference.size, checked.line()
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
    if nenv >= 7:
        np.testing.assert_array_equal(actual[0, :, 3:], actual[1, :, 3:])
        assert not np.array_equal(actual[0, :, :3], actual[1, :, :3])
        np.testing.assert_array_equal(actual[6], 0.)
