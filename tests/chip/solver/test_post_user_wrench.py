"""Replay a change of wrench reference point with the inertial frame frozen."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from tests.support.chip_probe import Probe

pytestmark = pytest.mark.chip

POST = 'rne_postconstraint'
READS = ('xfrc_applied', 'xipos', 'subtree_com', 'cinert', 'cvel', 'cacc')
WRITES = ('cfrc_ext', 'net_force', 'cfrc_int')
XML = '''<mujoco>
  <option gravity="0 0 -256"/>
  <worldbody>
    <body name="carrier" pos="1 -2 3" quat=".5 .5 .5 .5">
      <joint type="slide" axis="1 0 0"/>
      <geom size=".25" mass="2"/>
      <body name="shoe" pos="1 .5 -.25">
        <geom pos=".25 -.25 .5" size=".125" mass="1"/>
      </body>
      <body name="peer" pos="-.5 1 .5"><geom size=".125" mass="1"/></body>
    </body>
  </worldbody>
</mujoco>'''


def _build(model, double_count=False):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import post_body_net_force as _post_body_net_force, post_user_wrench as _post_user_wrench
    from neuron_sim.solver.postconstraint.postconstraint_force_scan import kernel as _postconstraint_force_scan

    context = _conv.Context(1)
    inputs = [context.temp(model.nbody, width) for width in (6, 3, 3, 10, 6, 6)]
    external = _post_user_wrench.emit(context, model, *inputs[:3])
    local = _post_body_net_force.emit(context, *inputs[3:], external)
    scan_input = context.binary('sub', local, external) if double_count else local
    total = _postconstraint_force_scan.emit(context, model, scan_input)
    outputs = (external.slot, local.slot, total.slot)
    shapes, ops = tuple(context.shapes), tuple(context.ops)
    context.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def fused(xfrc_applied, xipos, subtree_com, cinert, cvel, cacc):
        sources = (xfrc_applied, xipos, subtree_com, cinert, cvel, cacc)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(len(sources)):
            nisa.dma_copy(dst=slots[index], src=sources[index])
        _conv.execute_ops(slots, ops)
        results = [nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=results[index], src=slots[slot])
        return results[0], results[1], results[2]

    return _conv.Kernel('user_wrench_shift', READS, WRITES, 1, context.instructions, context.peak, fused,
                        shapes[:len(inputs)])


def _frame(scene, lane, pure, case):
    state = mujoco.MjData(scene)
    sign = -1 if lane % 2 or lane >= 128 else 1
    state.qpos[0] = lane / 32
    state.qvel[0] = sign * .5
    state.qacc[0] = sign * 2
    mujoco.mj_kinematics(scene, state)
    mujoco.mj_comPos(scene, state)
    mujoco.mj_comVel(scene, state)
    point = state.xipos[2].copy()
    origin = state.subtree_com[1]
    shift = np.array([-2., -2., .25]) * sign
    force = np.zeros(3) if pure else np.array([128 + lane, -64 * sign, 256 if sign > 0 else 1024])
    torque = np.array([32, 16 * sign, 140])
    change = np.cross(shift, force)
    if case in ('corrected', 'uncorrected', 'wrong_sign'):
        state.xipos[2] += shift
    if case != 'unloaded':
        state.xfrc_applied[2, :3] = force
        factor = {'corrected': -1, 'wrong_sign': 1}.get(case, 0)
        state.xfrc_applied[2, 3:] = torque + factor * change
    mujoco.mj_rnePostConstraint(scene, state)
    expected = np.zeros_like(state.cfrc_ext)
    if case != 'unloaded':
        expected[2, :3] = torque + np.cross(point - origin, force)
        expected[2, 3:] = force
        if case in ('uncorrected', 'wrong_sign'):
            expected[2, :3] += change * (2 if case == 'wrong_sign' else 1)
    np.testing.assert_array_equal(state.cfrc_ext, expected)
    return state, change


def _inputs(scene, nenv, pure, case):
    states, changes = zip(*(_frame(scene, lane, pure, case) for lane in range(nenv)), strict=True)
    lanes = np.arange(128 * ((nenv + 127) // 128)) % nenv
    inputs = [np.array([getattr(state, name) for state in states], np.float32)[lanes, None] for name in READS]
    external = np.stack([state.cfrc_ext for state in states])
    total = np.stack([state.cfrc_int for state in states])
    local = total.copy()
    for child in range(1, scene.nbody):
        local[:, scene.body_parentid[child]] -= total[:, child]
    return inputs, (external, local, total), np.stack(changes)


def _run(probe, inputs, reference, label):
    from tests.support import kernel_contract_checks as _testing

    probe.bind(*inputs)
    elapsed = probe.launch()
    nenv = len(reference[0])
    assert len(elapsed) == (nenv + 127) // 128 and min(elapsed) > 0
    actual = []
    errors = {}
    for name, output, expected in zip(WRITES, probe.read(), reference, strict=True):
        valid = output[:nenv, 0]
        np.testing.assert_array_equal(output[:, 0], valid[np.arange(len(output)) % nenv])
        if name != 'net_force':
            testing.assert_fields({name: valid}, {name: expected}, POST, dtype=np.float32)
            _testing.assert_kernel_fields(POST, '*', {name: valid}, {name: expected.astype(np.float32)})
        np.testing.assert_array_equal(valid, expected)
        errors[name] = float(abs(valid - expected).max())
        actual.append(valid)
    return tuple(actual)


@pytest.fixture(scope='module')
def setup():
    scene = mujoco.MjModel.from_xml_string(XML)
    assert scene.body_parentid.tolist() == [0, 0, 1, 1]
    assert scene.body_dofnum.tolist() == [0, 1, 0, 0]
    probe = Probe(_build(loader.put_model(scene)))
    return scene, probe


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('pure', [False, True], ids=['force', 'couple'])
def test_shift(setup, nenv, pure):
    scene, probe = setup
    runs = {}
    for case in ('unloaded', 'original', 'corrected', 'uncorrected'):
        inputs, reference, changes = _inputs(scene, nenv, pure, case)
        label = ('couple' if pure else 'force') + '_' + case
        external, local, total = runs[case] = _run(probe, inputs, reference, label)
        _, base_local, base_total = runs['unloaded']
        np.testing.assert_array_equal(local - base_local, -external)
        delta = total - base_total
        np.testing.assert_array_equal(delta[:, :3], np.broadcast_to(-external[:, 2:3], delta[:, :3].shape))
        np.testing.assert_array_equal(delta[:, 3], 0)
    for original, corrected in zip(runs['original'], runs['corrected'], strict=True):
        np.testing.assert_array_equal(original, corrected)
    np.testing.assert_array_equal(np.any(changes != 0, axis=1), not pure)
    difference = runs['uncorrected'][2] - runs['original'][2]
    np.testing.assert_array_equal(difference[:, :, 3:], 0)
    for body in (0, 1, 2):
        np.testing.assert_array_equal(difference[:, body, :3], -changes)


@pytest.mark.parametrize('fault', ['wrong_sign', 'double_count'])
def test_reject_fault(setup, fault):
    scene, probe = setup
    inputs, reference, changes = _inputs(scene, 129, False, 'corrected')
    external, local, total = reference
    if fault == 'wrong_sign':
        inputs, wrong, _ = _inputs(scene, 129, False, fault)
        np.testing.assert_array_equal(wrong[0][:, 2, :3] - external[:, 2, :3], 2 * changes)
    else:
        probe = Probe(_build(loader.put_model(scene), double_count=True))
        repeated = total.copy()
        repeated[:, :3] -= external[:, 2:3]
        wrong = (external, local, repeated)
    actual = _run(probe, inputs, wrong, fault)
    for body in (1, 2):
        with pytest.raises(AssertionError, match='cfrc_int: .* > '):
            testing.assert_fields({'cfrc_int': actual[2][:, body]}, {'cfrc_int': total[:, body]},
                                  POST, dtype=np.float32)
