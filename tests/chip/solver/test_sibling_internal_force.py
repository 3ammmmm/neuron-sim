"""Same-anchor connect loads on two fixed branches, measured on trn2."""

import json

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.loader import put_model
from neuron_sim.solver.postconstraint.equality_body_force import equality_body_force
from neuron_sim.rigid.core.postconstraint_body_wrench import postconstraint_body_wrench
from neuron_sim.solver.postconstraint.postconstraint_force_scan.reference import postconstraint_force_scan
from tests.chip.solver.test_postconstraint_equality_force import _check, _launch

pytestmark = pytest.mark.chip

READS = ('efc_force', 'xpos', 'xquat', 'subtree_com', 'xfrc_applied', 'xipos', 'cinert', 'cvel', 'cacc')
WRITES = ('cfrc_ext', 'net_force', 'cfrc_int')
SIZES = (1, 7, 129)
CASES = {'off': (0, 0), 'pair': (1, 0), 'reverse': (-1, 0), 'user': (0, 1), 'both': (1, 1)}
BRANCHES = {
    'left': '''<body name="left" pos=".5 .25 0"><geom/>
      <body name="a" pos=".25 0 -.5"><geom/><site name="p" pos="-.5 -.625 .625"/></body></body>''',
    'right': '''<body name="right" pos="-.5 .25 .125"><geom/>
      <body name="b" pos="0 -.5 .25"><geom/><site name="q" pos=".75 -.125 -.25"/></body></body>''',
}


def _system(order):
    branches = ''.join(BRANCHES[name] for name in order)
    tree = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option gravity="0 0 -1" jacobian="sparse"/>
      <default><geom size=".1" mass=".5" contype="0" conaffinity="0"/></default>
      <worldbody><body name="hub" pos=".125 -.25 .5"><joint axis="1 2 -1"/><geom/>
        {branches}</body></worldbody><equality><connect site1="p" site2="q"/></equality></mujoco>''')
    assert tree.nv == 1 and tree.body('hub').jntnum[0] == 1
    return tree, put_model(tree).cast(np.float32)


def _build(tree, model, fault=None):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.primitives.vector_math import kernel as _math
    from neuron_sim.solver.postconstraint import (
        post_body_net_force as _post_body_net_force,
        post_user_wrench as _post_user_wrench,
        postconstraint_equality_force as _postconstraint_equality_force,
    )
    from neuron_sim.solver.postconstraint.postconstraint_force_scan import kernel as _postconstraint_force_scan

    context = _conv.Context(1)
    rows = context.temp(make_constraint_layout(model).nefc_max, 1)
    xpos, xquat, com, applied, xipos, cinert, cvel, cacc = [
        context.temp(model.nbody, width) for width in (3, 4, 3, 6, 3, 10, 6, 6)]
    pair = _postconstraint_equality_force.emit(context, model, rows, xpos, xquat, com)
    hub, tip = tree.body('hub').id, tree.body('a').id
    endpoint = pair.rows(tip, 1)
    if fault == 'missing':
        context.issue('fill', endpoint, endpoint, 0.)
    elif fault == 'local':
        offset = context.binary('sub', xipos.rows(tip, 1), com.rows(hub, 1))
        shift = _math.emit_cross(context, offset, endpoint.cols(3, 3))
        context.issue('sub', endpoint.cols(0, 3), endpoint.cols(0, 3), shift)
    user = _post_user_wrench.emit(context, model, applied, xipos, com)
    external = context.binary('add', pair, user)
    net = _post_body_net_force.emit(context, cinert, cvel, cacc, external)
    internal = _postconstraint_force_scan.emit(context, model, net)
    if fault == 'duplicate':
        parent = internal.rows(hub, 1)
        context.issue('add', parent, parent, internal.rows(tree.body('left').id, 1))
    targets = (external.slot, net.slot, internal.slot)
    shapes, ops = tuple(context.shapes), tuple(context.ops)
    context.instructions['DMA'] += len(READS) + len(WRITES)

    @nki.jit
    def sibling(efc_force, xpos, xquat, subtree_com, xfrc_applied, xipos, cinert, cvel, cacc):
        sources = (efc_force, xpos, xquat, subtree_com, xfrc_applied, xipos, cinert, cvel, cacc)
        tiles = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=tiles[index], src=source)
        _conv.execute_ops(tiles, ops)
        outputs = []
        for slot in targets:
            output = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=tiles[slot])
            outputs.append(output)
        return tuple(outputs)

    return _conv.Kernel('sibling_' + (fault or 'clean'), READS, WRITES, 1, context.instructions,
                        context.peak, sibling, shapes[:len(READS)])


def _sample(tree, nenv, case):
    direction, independent = CASES[case]
    frames = []
    for lane in range(nenv):
        data = mujoco.MjData(tree)
        data.qpos[:] = .43 - lane / 150
        data.qvel[:] = -.375
        mujoco.mj_forward(tree, data)
        assert data.ne == data.nefc == 3 and not data.ncon
        data.qacc[:] = .625
        scale = 1 + lane / 256
        data.efc_force[:] = direction * scale * np.array([2., -1., 1.5])
        data.body('a').xfrc_applied[:] = independent * scale * np.array([-.5, 1., .75, .25, .125, -.375])
        mujoco.mj_rnePostConstraint(tree, data)
        frames.append(data)
    inputs = {name: np.array([getattr(frame, name) for frame in frames], np.float32) for name in READS}
    reference = {name: np.array([getattr(frame, name) for frame in frames]) for name in ('cfrc_ext', 'cfrc_int')}
    net = reference['cfrc_int'].copy()
    for child in range(1, tree.nbody):
        net[:, tree.body_parentid[child]] -= reference['cfrc_int'][:, child]
    reference['net_force'] = net
    origin = np.array([frame.body('hub').subtree_com for frame in frames])
    delta = np.zeros_like(net)
    for sign, name, site in ((1, 'a', 'p'), (-1, 'b', 'q')):
        body = tree.body(name).id
        point = np.array([frame.site(site).xpos for frame in frames])
        center = np.array([frame.xipos[body] for frame in frames])
        force = sign * inputs['efc_force'].astype(np.float64)
        user = inputs['xfrc_applied'][:, body].astype(np.float64)
        local = np.cross(point - center, force) + user[:, 3:]
        delta[:, body, 3:] = force + user[:, :3]
        delta[:, body, :3] = local + np.cross(center - origin, delta[:, body, 3:])
    np.testing.assert_allclose([frame.site('p').xpos for frame in frames],
                               [frame.site('q').xpos for frame in frames], rtol=0, atol=8 * np.finfo(float).eps)
    cuts = -delta.copy()
    for branch, tip in (('left', 'a'), ('right', 'b')):
        cuts[:, tree.body(branch).id] = cuts[:, tree.body(tip).id]
    cuts[:, tree.body('hub').id] = cuts[:, 0] = -delta.sum(axis=1)
    return inputs, reference, dict(cfrc_ext=delta, net_force=-delta, cfrc_int=cuts)


def _numpy_ref(model, inputs):
    external = equality_body_force(model, inputs['efc_force'], inputs['xpos'], inputs['xquat'], inputs['subtree_com'])
    applied = inputs['xfrc_applied']
    offset = inputs['xipos'] - inputs['subtree_com'][:, model.body_rootid]
    external[..., :3] += applied[..., 3:] + np.cross(offset, applied[..., :3])
    external[..., 3:] += applied[..., :3]
    net = postconstraint_body_wrench(inputs['cinert'], inputs['cvel'], inputs['cacc'], external)
    return dict(cfrc_ext=external, net_force=net, cfrc_int=postconstraint_force_scan(model, net))


def _difference(name, actual, base, reference, unloaded, shifted):
    change = actual.astype(np.float64) - base
    expected = reference - unloaded
    np.testing.assert_allclose(expected, shifted, atol=1e-14, rtol=0)
    bound = 16 * np.finfo(np.float32).eps * (abs(reference) + abs(unloaded) + 1)
    errors = {}
    for part, cols in (('moment', slice(3)), ('force', slice(3, 6))):
        error = np.maximum(abs(change - expected), abs(change - shifted))[..., cols]
        ratio = float((error / bound[..., cols]).max())
        assert ratio <= 1, f'{name}.{part}: {ratio}'
        errors[part] = dict(max_abs=float(error.max()), max_bound_ratio=ratio)
    return errors


def _run(order, nenv):
    from tests.support import kernel_contract_checks as _testing

    tree, model = _system(order)
    kernel = _build(tree, model)
    outputs, records, references, shifts = {}, [], {}, {}
    for case in CASES:
        inputs, reference, shifted = _sample(tree, nenv, case)
        actual, launches = _launch(model, kernel, inputs)
        numpy_ref = _numpy_ref(model, inputs)
        references[case], shifts[case] = reference, shifted
        outputs[case] = actual
        errors, differences = {}, {}
        for name in WRITES:
            errors[name] = _check(name, actual[name], reference[name], numpy_ref[name])
            quiet = np.all(shifted[name] == 0, axis=-1)
            if name == 'cfrc_int' and CASES[case][0]:
                quiet[:, [0, tree.body('hub').id]] = False
            np.testing.assert_array_equal(actual[name][quiet].view(np.uint32),
                                          outputs['off'][name][quiet].view(np.uint32))
        for base in (('off', 'user', 'pair') if case == 'both' else ('off',)):
            if base != case:
                differences[base] = {
                    name: _difference(name, actual[name], outputs[base][name], reference[name],
                                      references[base][name], shifted[name] - shifts[base][name]) for name in WRITES}
        change = actual['cfrc_int'].astype(float) - outputs['off']['cfrc_int']
        witness = {body: change[0, tree.body(body).id].tolist() for body in ('a', 'b', 'left', 'right', 'hub')}
        records.append(dict(case=case, launches=launches, absolute=errors, delta=differences, lane0_cut_delta=witness))
    return tree, outputs, dict(order=order, nenv=nenv, kernel=_testing.instruction_report(kernel), runs=records)


@pytest.fixture(scope='module', params=SIZES)
def samples(request):
    return [_run(order, request.param) for order in (tuple(BRANCHES), tuple(reversed(BRANCHES)))]


@pytest.mark.parametrize('case', ['pair', 'reverse', 'both'])
def test_branch_loads(samples, case):
    for tree, outputs, _ in samples:
        base = outputs['user' if case == 'both' else 'off']
        delta = outputs[case]['cfrc_int'].astype(float) - base['cfrc_int']
        for branch in ('left', 'right', 'a', 'b'):
            change = delta[:, tree.body(branch).id]
            for part in np.split(change, 2, axis=-1):
                assert np.all(np.linalg.norm(part, axis=1) > 0)
        hub = tree.body('hub').id
        if case == 'both':
            assert np.all(np.linalg.norm(base['cfrc_int'][:, hub] - outputs['off']['cfrc_int'][:, hub], axis=1) > 0)


def test_declaration_order(samples):
    (first, forward, _), (second, backward, _) = samples
    permutation = [second.body(first.body(index).name).id for index in range(first.nbody)]
    assert permutation != list(range(first.nbody))
    for case in CASES:
        for name in WRITES:
            left = forward[case][name].astype(float)
            right = backward[case][name][:, permutation]
            np.testing.assert_array_less(abs(left - right), 16 * np.finfo(np.float32).eps * (abs(left) + 1))


@pytest.mark.parametrize('fault', ['missing', 'duplicate', 'local'])
def test_reject_fault(fault):
    tree, model = _system(tuple(BRANCHES))
    kernel = _build(tree, model, fault)
    inputs, unloaded, _ = _sample(tree, 7, 'off')
    base, _ = _launch(model, kernel, inputs)
    inputs, reference, shifted = _sample(tree, 7, 'pair')
    actual, _ = _launch(model, kernel, inputs)
    name = 'cfrc_int' if fault == 'duplicate' else 'cfrc_ext'
    if fault == 'local':
        np.testing.assert_array_equal(actual[name][..., 3:], reference[name][..., 3:])
    with pytest.raises(AssertionError, match=rf'{name}\.moment:'):
        _difference(name, actual[name], base[name], reference[name], unloaded[name], shifted[name])


def report():
    return json.dumps(dict(target='trn2', reads=READS, writes=WRITES,
                           batches=[_run(order, size)[2] for order in (tuple(BRANCHES), tuple(reversed(BRANCHES)))
                                    for size in SIZES]), indent=2, allow_nan=False)
