"""Composed contact and equality body wrenches checked against the reference and MuJoCo C, simulated and compiled.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import slot_of_contact
from neuron_sim.runtime.loader import put_data, put_model
from neuron_sim.solver.postconstraint.equality_body_force import equality_body_force
from neuron_sim.solver.postconstraint.postconstraint_contact_wrench.reference import postconstraint_contact_wrench
from tests.support.fixtures import assert_fields


def _fixture(nenv, cone, condim):
    scene = mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="{cone}"/>
      <default><geom contype="0" conaffinity="0"/></default>
      <worldbody><geom name="floor" type="plane" size="1 1 .125"/>
        <body name="shared" pos="0 0 .25"><freejoint/><geom name="ball" size=".25"/></body>
        <body name="peer" pos="1 0 1"><freejoint/><geom size=".125"/></body>
        <body name="other" pos="2 0 1"><freejoint/><geom name="otherball" size=".25"/></body>
      </worldbody><contact><pair geom1="floor" geom2="ball" condim="{condim}"/>
        <pair geom1="floor" geom2="otherball" condim="{condim}"/></contact>
      <equality><connect body1="shared" body2="peer" anchor=".25 .125 0"/></equality></mujoco>''')
    model = put_model(scene)
    states, decoded = [], []
    for lane in range(nenv):
        state = mujoco.MjData(scene)
        case = lane % 7
        shared = case < 3 or case == 6
        state.qpos[2], state.qpos[16] = (np.float32(.23), 1) if shared else (1, np.float32(.23))
        mujoco.mj_forward(scene, state)
        assert state.ne == 3 and state.ncon == 1
        contact = state.contact[0]
        assert contact.efc_address == 3 and contact.dim == condim
        np.testing.assert_array_equal(contact.geom, [scene.geom('floor').id,
                                                     scene.geom('ball' if shared else 'otherball').id])
        scale = 1 + lane // 7
        state.efc_force[:] = 0
        if case in (0, 1, 3, 4):
            rows = [256.25, .7, -.3] if cone == 'elliptic' else [65, 63, 65.25, 63]
            if condim == 6:
                rows += [.5, -64., 2.75]
            state.efc_force[3:] = np.array(rows, np.float32) * scale
        if case in (0, 2, 3, 5):
            state.efc_force[:3] = np.array([2.1, -3.7, -256.125], np.float32) * scale
        force = np.zeros(6)
        mujoco.mj_contactForce(scene, state, 0, force)
        if condim == 6 and case in (0, 1, 3, 4):
            assert np.all(force[3:] != 0)
        slot, = slot_of_contact(scene, state, model)
        decoded.append((slot, force))
        mujoco.mj_rnePostConstraint(scene, state)
        states.append(state)
    data = put_data(scene, states, model, np.float32)
    data.efc_force[:, make_constraint_layout(model).ne:] = 0
    local = np.full((*data.contact_cand.shape, 6), np.nan, np.float32)
    for lane, (slot, force) in enumerate(decoded):
        local[lane, slot] = force
    reference = np.stack([state.cfrc_ext for state in states])
    shared = scene.body('shared').id
    assert reference[0, shared, 5] == .125
    if condim == 6:
        assert abs(reference[0, shared, 1]) < .1
    if nenv >= 7:
        assert reference[1, shared, 5] == 256.25 and reference[2, shared, 5] == -256.125
        assert reference[3, scene.body('other').id, 5] == 256.25 and reference[3, shared, 5] == -256.125
    return model, data, local, reference


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv,cone,condim', [(1, 'elliptic', 3), (7, 'pyramidal', 3),
                                             (7, 'elliptic', 6), (129, 'elliptic', 3)])
def test_contact_equality(nenv, cone, condim, compiled, tmp_path):
    import nki

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import postconstraint_contact_equality as _postconstraint_contact_equality
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference.kernel_compare import metrics

    model, data, local, reference = _fixture(nenv, cone, condim)
    expected = postconstraint_contact_wrench(model, data, local) + equality_body_force(
        model, data.efc_force, data.xpos, data.xquat, data.subtree_com)
    group = (nenv + 127) // 128
    kernel = _postconstraint_contact_equality.build(model, group)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    lanes = np.arange(128 * group) % nenv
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
    assert_fields(got, {'cfrc_ext': reference}, 'rne_postconstraint', dtype=np.float32)
    _testing.assert_kernel_fields('rne_postconstraint', '*', got, {'cfrc_ext': expected})
    bounds = metrics.Tolerances.load().for_model('*').lookup('rne_postconstraint', 'cfrc_ext', 'float32')
    checked = metrics.check_array('cfrc_ext', actual, reference, *bounds, np.float32)
    assert checked.ok and checked.n == reference.size, checked.line()
