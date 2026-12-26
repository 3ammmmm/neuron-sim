"""Resident local wrenches and inclusive subtree sums on trn2.

Transmit a couple from two welded bodies on trn2.
"""

import json

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.core.postconstraint_body_wrench import postconstraint_body_wrench
from tests.support.chip_probe import Probe
from tests.runtime.test_fixed_subtree_reaction import _frame, _scene

pytestmark = pytest.mark.chip

SUBTREE_INTERNAL_FORCE_READS = ('cinert', 'cvel', 'cacc', 'cfrc_ext')
SUBTREE_INTERNAL_FORCE_WRITES = ('net_force', 'cfrc_int')
SUBTREE_INTERNAL_FORCE_POST = 'rne_postconstraint'
CASES = ('leaf', 'parent', 'peer', 'cancel')


def _subtree_internal_force_build(model):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import post_body_net_force as _post_body_net_force
    from neuron_sim.solver.postconstraint.postconstraint_force_scan import kernel as _postconstraint_force_scan

    context = _conv.Context(1)
    inputs = [context.temp(model.nbody, width) for width in (10, 6, 6, 6)]
    local = _post_body_net_force.emit(context, *inputs)
    total = _postconstraint_force_scan.emit(context, model, local)
    shapes, ops = tuple(context.shapes), tuple(context.ops)
    indices = (local.slot, total.slot)
    context.instructions['DMA'] += len(inputs) + len(indices)

    @nki.jit
    def fused(cinert, cvel, cacc, cfrc_ext):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((cinert, cvel, cacc, cfrc_ext)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        outputs = [nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm) for index in indices]
        for position, index in enumerate(indices):
            nisa.dma_copy(dst=outputs[position], src=slots[index])
        return outputs[0], outputs[1]

    return _conv.Kernel('subtree_internal_force', SUBTREE_INTERNAL_FORCE_READS, SUBTREE_INTERNAL_FORCE_WRITES, 1,
                        context.instructions, context.peak, fused, shapes[:4])


def _cuts(parents):
    membership = np.zeros((len(parents), len(parents)))
    for source in range(1, len(parents)):
        ancestor = source
        while ancestor:
            membership[ancestor, source] = 1
            ancestor = parents[ancestor]
        membership[0, source] = 1
    return membership


def _inputs(scene, leaf, nenv):
    frames = []
    for lane in range(nenv):
        frame = _frame(scene, leaf, lane, np.float64, None)
        mujoco.mj_rnePostConstraint(scene, frame)
        frames.append(frame)
    arrays = [np.array([getattr(frame, name) for frame in frames], np.float32) for name in SUBTREE_INTERNAL_FORCE_READS]
    for array, scale in zip(arrays, (64, 8, 16, 16), strict=True):
        array[-1] = np.rint(array[-1] * scale) / scale
    return arrays


def _check(actual, reference, magnitude, floor):
    from tests.support import kernel_contract_checks as _testing

    expected = {'cfrc_int': reference.astype(np.float32)}
    got = {'cfrc_int': actual}
    _testing.assert_kernel_fields(SUBTREE_INTERNAL_FORCE_POST, '*', got, expected)
    testing.assert_fields(got, expected, SUBTREE_INTERNAL_FORCE_POST, dtype=np.float32)
    error = abs(actual - reference)
    ratio = error / (16 * np.finfo(np.float32).eps * (magnitude + 1))
    assert ratio.max() <= 1, (ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
    rounded = expected['cfrc_int'].astype(np.float64)
    scaled = abs(actual - rounded) / (abs(rounded) + floor)
    return dict(max_abs=float(error.max()), max_scaled_f32=float(scaled.max()), max_bound_ratio=float(ratio.max()))


def _exercise(nenv):
    scene = _scene(reverse=nenv == 129)
    parent, leaf = sorted(scene.body(name).id for name in ('bracket', 'shoe'))
    fork, peer = (scene.body(name).id for name in ('fork', 'peer'))
    np.testing.assert_array_equal(scene.body_parentid[[leaf, parent, peer, fork]], [parent, fork, fork, 0])
    assert scene.body_dofnum[leaf] == scene.body_dofnum[parent] == 0 < scene.body_dofnum[fork]
    cuts = _cuts(scene.body_parentid)
    table = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments']
    floor = testing._entry(table, SUBTREE_INTERNAL_FORCE_POST, '*', 'cfrc_int')['floor']
    arrays = _inputs(scene, leaf, nenv)
    probe = Probe(_subtree_internal_force_build(loader.put_model(scene)))
    lanes = np.arange(128 * ((nenv + 127) // 128))
    lanes[nenv:] = 0
    probe.bind(*(array[lanes, None] for array in arrays))
    wrench = np.array([2, -4, 8, -16, 32, 64], np.float32)
    changes = {'leaf': {leaf: 1}, 'parent': {parent: 1}, 'peer': {peer: 1}, 'cancel': {leaf: 1, peer: -1}}
    runs = {}
    batch_valid = [min(128, nenv - start) for start in range(0, nenv, 128)]
    report = dict(nenv=nenv, parents=scene.body_parentid.tolist(), resources=probe.stats, runs={},
                  batch_valid=batch_valid)
    for case in ('baseline', *CASES, 'restore'):
        external = arrays[-1].copy()
        for body, sign in changes.get(case, {}).items():
            external[-1, body] += sign * wrench
        if case != 'baseline':
            probe.view._store('cfrc_ext', np.array([nenv - 1]), external[-1:, None])
        elapsed = probe.launch()
        assert len(elapsed) == len(batch_valid)
        outputs = tuple(field[:, 0] for field in probe.read())
        for field in outputs:
            np.testing.assert_array_equal(field[nenv:], field[lanes[nenv:]])
        local, total = (field[:nenv] for field in outputs)
        inputs = [array.astype(np.float64) for array in (*arrays[:3], external)]
        raw = postconstraint_body_wrench(*inputs)
        magnitude = abs(raw + inputs[-1]) + abs(inputs[-1])
        change = arrays[-1] - external
        runs[case] = (local, total, change)
        affected = np.flatnonzero(np.any(total[-1] != runs['baseline'][1][-1], axis=-1))
        np.testing.assert_array_equal(affected, np.flatnonzero(np.any(cuts @ change[-1] != 0, axis=-1)))
        report['runs'][case] = dict(execute_us=elapsed, affected=affected.tolist(),
                                    net_force=_check(local, raw, magnitude, floor),
                                    cfrc_int=_check(total, cuts @ raw, cuts @ abs(raw), floor))
    return cuts, runs, report


@pytest.fixture(scope='module', params=[128, 129])
def replay(request):
    cuts, runs, report = _exercise(request.param)
    return cuts, runs


@pytest.mark.parametrize('case', (*CASES, 'restore'))
def test_subtree_response(replay, case):
    cuts, runs = replay
    local, total, change = runs[case]
    base_local, base_total, _ = runs['baseline']
    sources = {'leaf': 1, 'parent': 1, 'peer': 1, 'cancel': 2, 'restore': 0}
    assert np.count_nonzero(change[-1]) == 6 * sources[case]
    if case == 'cancel':
        np.testing.assert_array_equal(total[-1, :2], base_total[-1, :2])
    for actual, base, delta in ((local, base_local, change), (total, base_total, cuts @ change)):
        np.testing.assert_array_equal(actual - base, delta)
        affected = np.any(delta != 0, axis=-1)
        np.testing.assert_array_equal(np.any(actual != base, axis=-1), affected)
        assert actual[~affected].tobytes() == base[~affected].tobytes()


READS = ('cinert', 'cvel', 'cacc', 'xfrc_applied', 'xipos', 'subtree_com')
WRITES = ('cfrc_ext', 'net_force', 'cfrc_int')
POST = 'rne_postconstraint'
LOADS = {'off': (0, 0), 'forward': (1, -1), 'reverse': (-1, 1), 'left': (1, 0), 'right': (0, -1)}


def _build(model):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import post_body_net_force as _post_body_net_force, post_user_wrench as _post_user_wrench
    from neuron_sim.solver.postconstraint.postconstraint_force_scan import kernel as _postconstraint_force_scan

    context = _conv.Context(1)
    inputs = [context.temp(model.nbody, width) for width in (10, 6, 6, 6, 3, 3)]
    external = _post_user_wrench.emit(context, model, *inputs[3:])
    local = _post_body_net_force.emit(context, *inputs[:3], external)
    total = _postconstraint_force_scan.emit(context, model, local)
    shapes, ops = tuple(context.shapes), tuple(context.ops)
    indices = (external.slot, local.slot, total.slot)
    context.instructions['DMA'] += len(READS) + len(WRITES)

    @nki.jit
    def fused(cinert, cvel, cacc, xfrc_applied, xipos, subtree_com):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((cinert, cvel, cacc, xfrc_applied, xipos, subtree_com)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        outputs = [nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm) for index in indices]
        for position, index in enumerate(indices):
            nisa.dma_copy(dst=outputs[position], src=slots[index])
        return outputs[0], outputs[1], outputs[2]

    return _conv.Kernel('force_couple', READS, WRITES, 1, context.instructions, context.peak, fused,
                        shapes[:len(READS)])


@pytest.fixture(scope='module')
def device():
    scene = mujoco.MjModel.from_xml_string('''<mujoco>
      <option gravity="0 0 -8"/>
      <worldbody><body name="carrier"><freejoint/>
        <inertial pos=".125 0 0" mass="2" diaginertia="1 1 1"/>
        <body name="left" pos=".5 .25 -.25">
          <inertial pos=".125 -.125 0" mass="1" diaginertia=".25 .25 .25"/>
        </body>
        <body name="right" pos="-.25 -.5 .5">
          <inertial pos="0 .125 .25" mass="1" diaginertia=".25 .25 .25"/>
        </body>
      </body></worldbody></mujoco>''')
    np.testing.assert_array_equal(scene.body_parentid, [0, 0, 1, 1])
    np.testing.assert_array_equal(scene.body_dofnum, [0, 6, 0, 0])
    probe = Probe(_build(loader.put_model(scene)))
    return scene, probe


def _frames(scene, nenv, signs):
    frames = []
    for lane in range(nenv):
        data = mujoco.MjData(scene)
        data.qpos[:3] = (2 + lane / 16, -1, .5)
        if lane % 2:
            data.qpos[3:] = (.5, .5, .5, .5)
        mujoco.mj_forward(scene, data)
        assert data.ncon == data.nefc == 0
        data.qacc[:] = 0
        data.xfrc_applied[2:, :3] = np.outer(signs, [4 + lane / 8, -8, 16])
        mujoco.mj_rnePostConstraint(scene, data)
        frames.append(data)
    return {name: np.stack([getattr(frame, name) for frame in frames]) for name in (*READS, 'cfrc_ext', 'cfrc_int')}


def _wrench(arms, forces):
    forces = np.broadcast_to(forces, arms.shape)
    return np.concatenate((np.cross(arms, forces), forces), axis=-1)


def _force_couple_check(outputs, frames, scene):
    from tests.support import kernel_contract_checks as _testing

    external, local, total = outputs
    arms = frames['xipos'] - frames['subtree_com'][:, 1:2]
    applied = _wrench(arms, frames['xfrc_applied'][..., :3])
    support = _wrench(arms, -scene.body_mass[:, None] * scene.opt.gravity)
    expected = {name: frames[name].astype(np.float32) for name in ('cfrc_ext', 'cfrc_int')}
    actual = dict(cfrc_ext=external, cfrc_int=total)
    _testing.assert_kernel_fields(POST, '*', actual, expected)
    testing.assert_fields(actual, expected, POST, dtype=np.float32)
    references = (applied, support - applied, frames['cfrc_int'])
    errors = {}
    for name, result, reference in zip(WRITES, outputs, references, strict=True):
        np.testing.assert_array_equal(result, reference, err_msg=name)
        errors[name] = float(np.abs(result - reference).max())
    np.testing.assert_array_equal(external, frames['cfrc_ext'])
    np.testing.assert_array_equal(total[:, 2:], local[:, 2:])
    np.testing.assert_array_equal(total[:, 0], total[:, 1])
    np.testing.assert_array_equal(total[:, 1], local[:, 1:].sum(axis=1))
    return errors


@pytest.fixture(scope='module', params=[1, 7, 129])
def force_couple_replay(device, request):
    scene, probe = device
    nenv = request.param
    lanes = np.arange(128 * ((nenv + 127) // 128))
    lanes[nenv:] = 0
    runs = {}
    report = dict(nenv=nenv, runs={})
    for case, signs in LOADS.items():
        frames = _frames(scene, nenv, signs)
        probe.bind(*(frames[name][lanes, None].astype(np.float32) for name in READS))
        elapsed = probe.launch()
        assert len(elapsed) == len(lanes) // 128
        fields = probe.read()
        for field in fields:
            np.testing.assert_array_equal(field[nenv:], field[lanes[nenv:]])
        outputs = tuple(field[:nenv, 0] for field in fields)
        errors = _force_couple_check(outputs, frames, scene)
        runs[case] = outputs
        report['runs'][case] = dict(execute_us=elapsed, max_abs=errors, carrier=outputs[2][-1, 1].tolist(),
                                    applied=outputs[0][-1, 2:].sum(axis=0).tolist())
    return runs


@pytest.mark.parametrize('case', ['forward', 'reverse', 'left', 'right'])
def test_transmission(force_couple_replay, case):
    external, local, total = force_couple_replay[case]
    _, base_local, base_total = force_couple_replay['off']
    resultant = external[:, 2:].sum(axis=1)
    np.testing.assert_array_equal(local - base_local, -external)
    np.testing.assert_array_equal(total[:, 1] - base_total[:, 1], -resultant)
    assert np.all(np.any(resultant[:, :3] != 0, axis=1))
    if case in ('forward', 'reverse'):
        np.testing.assert_array_equal(resultant[:, 3:], 0)
        np.testing.assert_array_equal(force_couple_replay['reverse'][0], -force_couple_replay['forward'][0])
        np.testing.assert_array_equal(force_couple_replay['forward'][2] + force_couple_replay['reverse'][2],
                                      2 * base_total)
    else:
        assert np.all(np.any(resultant[:, 3:] != 0, axis=1))
        removed = 3 if case == 'left' else 2
        np.testing.assert_array_equal(total[:, removed], base_total[:, removed])
        np.testing.assert_array_equal(force_couple_replay['left'][2] + force_couple_replay['right'][2],
                                      force_couple_replay['forward'][2] + base_total)
