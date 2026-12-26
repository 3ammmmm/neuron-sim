"""Resident equality endpoints -> body balance -> subtree cuts.

Simultaneous eccentric connect and unilateral load across two roots.

Two eccentric connects sharing a tip, with only one leaving the measured subtree.
"""

import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.loader import put_model
from neuron_sim.solver.postconstraint.equality_body_force import equality_body_force
from neuron_sim.rigid.core.postconstraint_body_wrench import postconstraint_body_wrench
from neuron_sim.solver.postconstraint.postconstraint_force_scan.reference import postconstraint_force_scan
from neuron_sim.types import Binding
from tests.runtime.test_postconstraint_sensor_handoff import _inertia

pytestmark = pytest.mark.chip

PORTS = Binding('equality_subtree_load_chain',
                ('efc_active', 'efc_force', 'xpos', 'xquat', 'subtree_com', 'cinert', 'cvel', 'cacc'),
                ('cfrc_ext', 'net_force', 'cfrc_int'))
CASES = {'both': (1, 1), 'reverse': (-1, -1), 'connect_only': (1, 0), 'weld_only': (0, 1), 'off': (0, 0)}
FAULTS = ('drop_tip', 'double_arm')
SIZES = (1, 7, 129)
XML = """<mujoco>
  <option gravity="0 0 -1"/>
  <default><geom size=".1" mass=".5" contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="hub" pos=".125 -.25 .5"><joint axis="1 2 -1"/><geom/>
      <site name="upper" pos=".25 -.375 .125"/>
      <body name="fixed" pos=".5 .25 0"><geom/><site name="lower" pos="-.125 .25 .25"/>
        <body name="tip" pos=".25 0 -.5"><geom/><site name="end" pos=".375 .125 -.25"/></body>
      </body>
      <body name="side" pos="-.5 .25 .125"><joint axis="0 1 1"/><geom/>
        <site name="peer" pos=".25 -.25 .375"/>
      </body>
      <body name="quiet" pos="0 -.5 .25"><geom/></body>
    </body>
  </worldbody>
  <equality>
    <weld name="weld" site1="upper" site2="lower" torquescale="1.5"/>
    <connect name="connect" site1="end" site2="peer"/>
  </equality>
</mujoco>"""


def _build(model, tip, fault):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import (
        post_body_net_force as _post_body_net_force,
        postconstraint_equality_force as _postconstraint_equality_force,
    )
    from neuron_sim.solver.postconstraint.postconstraint_force_scan import kernel as _postconstraint_force_scan

    context = _conv.Context(1)
    count = make_constraint_layout(model).nefc_max
    active, force = context.temp(count, 1, nl.int32), context.temp(count, 1)
    bodies = [context.temp(model.nbody, width) for width in (3, 4, 3, 10, 6, 6)]
    rows = context.select(active, force, 0.)
    external = _postconstraint_equality_force.emit(context, model, rows, *bodies[:3])
    context.release(rows)
    load = external
    if fault:
        load = context.temp(model.nbody, 6)
        context.issue('copy', load, external)
        endpoint = load.rows(tip, 1)
        if fault == 'drop_tip':
            context.issue('fill', endpoint, endpoint, 0.)
        else:
            assert fault == 'double_arm'
            moment = endpoint.cols(0, 3)
            context.issue('add', moment, moment, moment)
    net = _post_body_net_force.emit(context, *bodies[3:], load)
    internal = _postconstraint_force_scan.emit(context, model, net)
    targets = (external.slot, net.slot, internal.slot)
    shapes, types, ops = tuple(context.shapes), tuple(context.dtypes), tuple(context.ops)
    context.instructions['DMA'] += len(PORTS.reads) + len(targets)

    @nki.jit
    def chain(efc_active, efc_force, xpos, xquat, subtree_com, cinert, cvel, cacc):
        sources = (efc_active, efc_force, xpos, xquat, subtree_com, cinert, cvel, cacc)
        tiles = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=tiles[index], src=source)
        _conv.execute_ops(tiles, ops)
        outputs = []
        for slot in targets:
            target = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=tiles[slot])
            outputs.append(target)
        return tuple(outputs)

    segment = PORTS.segment + ('_' + fault if fault else '')
    return _conv.Kernel(segment, PORTS.reads, PORTS.writes, 1, context.instructions, context.peak,
                        chain, shapes[:len(PORTS.reads)], (np.int32,) + (np.float32,) * 7)


def _launch(model, kernel, inputs):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    nenv = len(inputs['efc_force'])
    state = _device.DeviceData(nenv, np.dtype('float32'), {}, {}, {})
    batches = (nenv + 127) // 128
    for name, shape, dtype in zip(kernel.reads, kernel.shapes, kernel.dtypes, strict=True):
        array = inputs[name]
        assert array.dtype == dtype
        state.fields[name] = (array.shape[1:], array.dtype)
        padded = array[np.arange(batches * 128) % nenv].reshape(batches, *shape)
        state.tensors[name] = [_device._upload_batch(batch, name, None) for batch in padded]
    for name in kernel.writes:
        state.fields[name] = ((model.nbody, 6), np.dtype('float32'))
        state.tensors[name] = [None] * batches
    launches = []
    _device._launch(model, state, kernel, launches)
    assert [item['nenv'] for item in launches] == [min(128, nenv - start) for start in range(0, nenv, 128)]
    assert all(item['executed'] == 'chip' and item['kernel'] == kernel.segment for item in launches)
    assert state.written == set(kernel.writes)
    return _testing.resident_view(model, state).read(*kernel.writes), launches


def _frames(tree, nenv):
    frames = []
    for lane in range(nenv):
        state = mujoco.MjData(tree)
        state.qpos[:] = (.35 - lane / 180, -.21 + lane / 220)
        state.qvel[:] = (.25, -.375)
        mujoco.mj_forward(tree, state)
        assert state.nefc == state.ne == 9 and not state.ncon
        state.qacc[:] = (.625, -.25)
        state.efc_force[:] = 0
        mujoco.mj_rnePostConstraint(tree, state)
        frames.append(state)
    return frames


def _sample(tree, model, frames, case):
    layout = make_constraint_layout(model)
    nenv = len(frames)
    inputs = {name: np.array([getattr(frame, name) for frame in frames], np.float32) for name in PORTS.reads[2:]}
    active = inputs['efc_active'] = np.zeros((nenv, layout.nefc_max), np.int32)
    force = inputs['efc_force'] = np.zeros(active.shape, np.float32)
    root = tree.body('hub').id
    origin = np.array([frame.subtree_com[root] for frame in frames])
    external = np.zeros_like(inputs['cacc'], dtype=np.float64)
    inertia = np.array([frame.cfrc_int for frame in frames])
    baseline = inertia.copy()
    for child in range(1, tree.nbody):
        inertia[:, tree.body_parentid[child]] -= baseline[:, child]
    scale = 1 + np.arange(nenv)[:, None] / 256
    for name, direction, values in zip(('connect', 'weld'), CASES[case],
                                       ((2, -1, 3), (-2, 1, -3, .5, -.75, 1)), strict=True):
        index = tree.equality(name).id
        slots = np.flatnonzero(layout.efc_id == index)
        assert len(slots) == len(values)
        active[:, slots] = int(bool(direction))
        force[:, slots] = scale * values * (direction or 7)
        linear = direction * scale * values[:3]
        torque = 0.
        if name == 'weld':
            first, second = tree.eq_obj1id[index], tree.eq_obj2id[index]
            rotation = np.array([frame.site_xmat[first] for frame in frames]).reshape(-1, 3, 3)
            np.testing.assert_array_equal(rotation.reshape(-1, 9), [frame.site_xmat[second] for frame in frames])
            torque = .5 * tree.eq_data[index, 10] * (rotation @ (direction * scale * values[3:])[..., None])[..., 0]
        for sign, site in ((1, tree.eq_obj1id[index]), (-1, tree.eq_obj2id[index])):
            body = tree.site_bodyid[site]
            assert tree.body_rootid[body] == root
            arm = np.array([frame.site_xpos[site] for frame in frames]) - origin
            external[:, body, :3] += sign * (np.cross(arm, linear) + torque)
            external[:, body, 3:] += sign * linear
    net = inertia - external
    internal = np.zeros_like(net)
    cuts = [[] for _ in range(tree.nbody)]
    for body in range(1, tree.nbody):
        ancestor = body
        while ancestor:
            cuts[ancestor].append(body)
            ancestor = tree.body_parentid[ancestor]
        cuts[0].append(body)
    for cut, members in enumerate(cuts):
        internal[:, cut] = net[:, members].sum(axis=1)
    for lane, frame in enumerate(frames):
        loaded = copy.copy(frame)
        for index in range(tree.neq):
            slots = layout.efc_id == index
            loaded.efc_force[loaded.efc_id == index] = force[lane, slots] * active[lane, slots]
        mujoco.mj_rnePostConstraint(tree, loaded)
        testing.assert_fields({'cfrc_ext': external[lane], 'cfrc_int': internal[lane]},
                              {'cfrc_ext': loaded.cfrc_ext, 'cfrc_int': loaded.cfrc_int}, 'rne_postconstraint')
    return inputs, dict(cfrc_ext=external, net_force=net, cfrc_int=internal)


def _numpy_ref(model, inputs):
    rows = np.where(inputs['efc_active'], inputs['efc_force'], 0.)
    external = equality_body_force(model, rows, inputs['xpos'], inputs['xquat'], inputs['subtree_com'])
    net = postconstraint_body_wrench(inputs['cinert'], inputs['cvel'], inputs['cacc'], external)
    return dict(cfrc_ext=external, net_force=net, cfrc_int=postconstraint_force_scan(model, net))


def _check(name, actual, reference, numpy_ref):
    from tests.support import kernel_contract_checks as _testing

    assert actual.shape == reference.shape and actual.dtype == np.float32
    assert np.isfinite(actual).all()
    field = 'cfrc_int' if name == 'net_force' else name
    _testing.assert_kernel_fields('rne_postconstraint', '*', {field: actual}, {field: numpy_ref})
    testing.assert_fields({field: actual}, {field: reference}, 'rne_postconstraint', '*', np.float32)
    errors = {}
    for part, cols in (('moment', slice(3)), ('force', slice(3, 6))):
        expected = reference[..., cols]
        error = abs(actual[..., cols] - expected)
        ratio = (error / (16 * np.finfo(np.float32).eps * (abs(expected) + 1))).max()
        assert ratio <= 1, f'{name}.{part}: {ratio}'
        errors[part] = dict(max_abs=float(error.max()), max_bound_ratio=float(ratio),
                            max_abs_reference=float(abs(actual[..., cols] - numpy_ref[..., cols]).max()))
    return errors


def _run(tree, model, frames, case, fault=None):
    inputs, expected = _sample(tree, model, frames, case)
    kernel = model.cache((PORTS.segment, fault), lambda: _build(model, tree.body('tip').id, fault))
    actual, launches = _launch(model, kernel, inputs)
    numpy_ref = _numpy_ref(model, inputs)
    errors = {}
    for name in PORTS.writes:
        if fault and name != 'cfrc_ext':
            with pytest.raises(AssertionError, match=rf'{name}\.moment') as caught:
                _check(name, actual[name], expected[name], numpy_ref[name])
            errors[name] = str(caught.value).splitlines()[0]
        else:
            errors[name] = _check(name, actual[name], expected[name], numpy_ref[name])
    np.testing.assert_array_equal(actual['cfrc_ext'][expected['cfrc_ext'] == 0], 0)
    return actual, dict(case=case, fault=fault, nenv=len(frames), launches=launches, errors=errors)


@pytest.fixture(scope='module')
def system():
    tree = mujoco.MjModel.from_xml_string(XML)
    return tree, put_model(tree).cast(np.float32)


@pytest.fixture(scope='module', params=SIZES)
def samples(system, request):
    tree, model = system
    frames = _frames(tree, request.param)
    return {case: _run(tree, model, frames, case)[0] for case in CASES}


@pytest.mark.parametrize('source,unchanged', [('connect_only', ('tip', 'side', 'quiet')), ('weld_only', ('quiet',))])
def test_release(samples, system, source, unchanged):
    tree, _ = system
    released = samples[source]
    for body in unchanged:
        index = tree.body(body).id
        for field in PORTS.writes:
            np.testing.assert_array_equal(released[field][:, index].view(np.uint32),
                                          samples['both'][field][:, index].view(np.uint32))
    fixed = tree.body('fixed').id
    delta = samples['both']['cfrc_int'][:, fixed] - released['cfrc_int'][:, fixed]
    assert np.all(np.linalg.norm(delta[:, :3], axis=1) > 0)
    assert np.all(np.linalg.norm(delta[:, 3:], axis=1) > 0)


def test_opposed_loads(samples):
    np.testing.assert_array_equal(samples['both']['cfrc_ext'], -samples['reverse']['cfrc_ext'])
    for field in PORTS.writes:
        assert np.any(samples['both'][field] != samples['off'][field])


@pytest.mark.parametrize('fault', FAULTS)
def test_reject_fault(system, fault):
    tree, model = system
    frames = _frames(tree, 7)
    actual, _ = _run(tree, model, frames, 'both', fault)
    clean, _ = _run(tree, model, frames, 'both')
    np.testing.assert_array_equal(actual['cfrc_ext'], clean['cfrc_ext'])
    for name in ('net_force', 'cfrc_int'):
        if fault == 'double_arm':
            np.testing.assert_array_equal(actual[name][..., 3:], clean[name][..., 3:])
        else:
            assert np.any(actual[name][..., 3:] != clean[name][..., 3:])


def report():
    tree = mujoco.MjModel.from_xml_string(XML)
    model = put_model(tree).cast(np.float32)
    runs = []
    for nenv in SIZES:
        frames = _frames(tree, nenv)
        runs.extend(_run(tree, model, frames, case)[1] for case in CASES)
    runs.extend(_run(tree, model, _frames(tree, 7), 'both', fault)[1] for fault in FAULTS)
    return json.dumps(dict(target='trn2', core=0, reads=PORTS.reads, writes=PORTS.writes, runs=runs), indent=2)


CROSS_TREE_WRENCH_XML = '''<mujoco>
  <option gravity="0 0 -2"/>
  <default><geom size=".1" mass=".75" contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="hub" pos="-.75 0 .25"><joint axis="1 2 -1"/><geom/>
      <body name="a" pos=".5 .25 0"><geom pos="0 .125 -.25"/>
        <site name="p" pos=".25 -.125 .375"/>
      </body>
    </body>
    <body name="peer" pos=".875 -.25 .5"><joint axis="0 -1 2"/><geom mass="1.25"/>
      <body name="b" pos="-.5 .125 .25"><geom pos=".125 .25 0"/>
        <site name="q" pos="-.375 .25 -.125"/>
      </body>
    </body>
  </worldbody>
  <equality><connect site1="p" site2="q"/></equality>
</mujoco>'''
CROSS_TREE_WRENCH_CASES = {'both': (1, 1), 'reverse_user': (1, -1), 'reverse_pair': (-1, 1),
                           'turned_force': (1, 1), 'pair_only': (1, 0), 'user_only': (0, 1), 'off': (0, 0)}
CROSS_TREE_WRENCH_FAULTS = ('double_pair', 'missing_arm')
ROOTS = (1, 3)


def _system():
    scene = mujoco.MjModel.from_xml_string(CROSS_TREE_WRENCH_XML)
    assert scene.body_parentid.tolist() == [0, 0, 1, 0, 3]
    assert scene.body_rootid.tolist() == [0, 1, 1, 3, 3]
    assert scene.site_bodyid.tolist() == [2, 4]
    return scene, put_model(scene).cast(np.float32)


def _kernel(scene, model, fault):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import postconstraint_equality_force as _postconstraint_equality_force
    from tests.chip.solver.test_sibling_internal_force import _build as _cross_tree_wrench_build

    emit = _postconstraint_equality_force.emit

    def corrupt(context, *args):
        pair = emit(context, *args)
        if fault == 'double_pair':
            context.issue('add', pair, pair, pair)
        else:
            assert fault == 'missing_arm'
            moment = pair.cols(0, 3)
            context.issue('fill', moment, moment, 0.)
        return pair

    with pytest.MonkeyPatch.context() as patch:
        if fault:
            patch.setattr(_postconstraint_equality_force, 'emit', corrupt)
        kernel = _cross_tree_wrench_build(scene, model)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    return replace(kernel, segment='cross_tree_wrench_' + (fault or 'clean'))


def _frame(scene, lane, case):
    pair, user = CROSS_TREE_WRENCH_CASES[case]
    state = mujoco.MjData(scene)
    state.qpos[:] = (.25 - lane / 256, -.125 + lane / 512)
    state.qvel[:] = (.375, -.25)
    mujoco.mj_forward(scene, state)
    assert state.nefc == state.ne == 3 and not state.ncon
    state.qacc[:] = (.625, -.375)
    scale = 1 + lane / 256
    state.efc_force[:] = pair * scale * np.array([2., -1., 1.5])
    load = [1., .5, 0., 0., 0., 0.] if case == 'turned_force' else [-.5, 1., .75, .25, -.375, .125]
    state.xfrc_applied[2] = user * scale * np.array(load)
    mujoco.mj_rnePostConstraint(scene, state)
    return state


def _balance(scene, state):
    external = np.zeros_like(state.cfrc_ext)
    for site, root, tip, sign in ((0, 1, 2, 1), (1, 3, 4, -1)):
        origin = state.subtree_com[root]
        force = sign * state.efc_force
        moment = np.cross(state.site_xpos[site] - origin, force)
        applied, torque = np.split(state.xfrc_applied[tip], 2)
        external[tip, :3] = moment + torque + np.cross(state.xipos[tip] - origin, applied)
        external[tip, 3:] = force + applied
    net = _inertia(scene, state) - external
    internal = net.copy()
    internal[1] = net[1] + net[2]
    internal[3] = net[3] + net[4]
    internal[0] = internal[1] + internal[3]
    return dict(cfrc_ext=external, net_force=net, cfrc_int=internal)


def _cross_tree_wrench_run(system, case, nenv, fault=None):
    from tests.chip.solver.test_sibling_internal_force import READS, _numpy_ref as _cross_tree_wrench_reference

    scene, model = system
    states = [_frame(scene, lane, case) for lane in range(nenv)]
    inputs = {name: np.array([getattr(state, name) for state in states], np.float32) for name in READS}
    kernel = model.cache(('cross_tree_wrench', fault), lambda: _kernel(scene, model, fault))
    actual, launches = _launch(model, kernel, inputs)
    assert all(item['seconds'] > 0 for item in launches)
    balances = [_balance(scene, state) for state in states]
    reference = {name: np.stack([frame[name] for frame in balances]) for name in kernel.writes}
    direct = {name: np.stack([getattr(state, name) for state in states]) for name in ('cfrc_ext', 'cfrc_int')}
    testing.assert_fields({name: reference[name] for name in direct}, direct, 'rne_postconstraint')
    numpy_ref = _cross_tree_wrench_reference(model, inputs)
    record = dict(case=case, nenv=nenv, fault=fault, launches=launches)
    record['first_input'] = dict(efc_force=inputs['efc_force'][0].tolist(),
                                 xfrc_applied_a=inputs['xfrc_applied'][0, 2].tolist())
    cuts = actual['cfrc_int'][:, ROOTS]
    expected = reference['cfrc_int'][:, ROOTS]
    assert cuts.shape == (nenv, 2, 6) and np.isfinite(cuts).all()
    ratio = abs(cuts - expected) / (16 * np.finfo(np.float32).eps * (abs(expected) + 1))
    record['root_max_ratio'] = ratio.max(axis=(0, 2)).tolist()
    record['first_root_wrenches'] = cuts[0].tolist()
    if fault:
        for index in range(2):
            assert ratio[:, index, :3].max() > 1
            if fault == 'missing_arm':
                assert ratio[:, index, 3:].max() <= 1
            else:
                assert ratio[:, index, 3:].max() > 1
            with pytest.raises(AssertionError, match=r'cfrc_int[:.]'):
                _check('cfrc_int', cuts[:, index], expected[:, index], numpy_ref['cfrc_int'][:, ROOTS[index]])
    else:
        assert ratio.max() <= 1, record['root_max_ratio']
        testing.assert_fields({name: actual[name] for name in direct}, direct, 'rne_postconstraint', '*', np.float32)
        record['errors'] = {name: _check(name, actual[name], reference[name], numpy_ref[name])
                            for name in kernel.writes}
    return record


@pytest.fixture(scope='module')
def cross_tree_wrench_system():
    return _system()


@pytest.mark.parametrize('case', CROSS_TREE_WRENCH_CASES)
def test_cross_tree(cross_tree_wrench_system, case):
    _cross_tree_wrench_run(cross_tree_wrench_system, case, 129)


@pytest.mark.parametrize('nenv', [1, 7])
def test_short_batch(cross_tree_wrench_system, nenv):
    _cross_tree_wrench_run(cross_tree_wrench_system, 'both', nenv)


@pytest.mark.parametrize('fault', CROSS_TREE_WRENCH_FAULTS)
def test_reject_wrong_cut(cross_tree_wrench_system, fault):
    _cross_tree_wrench_run(cross_tree_wrench_system, 'both', 7, fault)


def cross_tree_wrench_report():
    from tests.chip.solver.test_sibling_internal_force import READS

    system = _system()
    runs = [_cross_tree_wrench_run(system, case, 129) for case in CROSS_TREE_WRENCH_CASES]
    runs.extend(_cross_tree_wrench_run(system, 'both', nenv) for nenv in (1, 7))
    runs.extend(_cross_tree_wrench_run(system, 'both', 7, fault) for fault in CROSS_TREE_WRENCH_FAULTS)
    return json.dumps(dict(target='trn2', core=0, reads=READS, roots=ROOTS, runs=runs), indent=2, allow_nan=False)


SHARED_CUT_LOAD_XML = """<mujoco>
  <option gravity="0 0 -1"/>
  <default><geom size=".1" mass=".5" contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="root" pos=".125 -.25 .5"><joint axis="1 2 -1"/><geom/>
      <body name="cut" pos=".25 .125 0"><geom/><site name="gauge" pos=".125 .25 0"/>
        <body name="tip" pos=".25 0 -.25"><geom/>
          <site name="inner" pos="-.125 .125 .375"/><site name="outer" pos=".25 -.25 .125"/>
        </body>
        <body name="mate" pos="-.125 .25 0"><joint type="slide" axis="1 1 0"/><geom/>
          <site name="pair" pos=".25 -.125 .125"/>
        </body>
      </body>
      <body name="side" pos="-.25 .25 .125"><joint axis="0 1 1"/><geom/>
        <site name="peer" pos=".125 -.25 .25"/>
      </body>
      <body name="quiet" pos="0 -.5 .25"><geom/></body>
    </body>
  </worldbody>
  <equality>{connections}</equality>
  <sensor><force site="gauge"/><torque site="gauge"/></sensor>
</mujoco>"""
LINKS = {'inside': ('inner', 'pair', (1, -2, .5)), 'cross': ('outer', 'peer', (-1.5, .75, 2))}
SHARED_CUT_LOAD_CASES = {'off': (0, 0), 'inside': (1, 0), 'cross': (0, 1), 'both': (1, 1), 'reverse': (1, -1)}
SHARED_CUT_LOAD_FAULTS = ('count_inside', 'lose_moment')


def _shared_cut_load_system(order):
    connections = ''.join(f'<connect name="{name}" site1="{LINKS[name][0]}" site2="{LINKS[name][1]}"/>'
                          for name in order)
    xml = SHARED_CUT_LOAD_XML.format(connections=connections)
    tree = mujoco.MjModel.from_xml_string(xml)
    assert tuple(tree.equality(index).name for index in range(tree.neq)) == order
    return xml, tree, put_model(tree).cast(np.float32)


def _shared_cut_load_frames(tree, nenv):
    frames = []
    for lane in range(nenv):
        frame = mujoco.MjData(tree)
        frame.qpos[:] = (.35 - lane / 180, 0, -.21 + lane / 220)
        frame.qvel[:] = (.25, .125, -.375)
        mujoco.mj_forward(tree, frame)
        assert frame.nefc == frame.ne == 6 and not frame.ncon
        frame.qacc[:] = (.625, .375, -.25)
        frame.efc_force[:] = 0
        mujoco.mj_rnePostConstraint(tree, frame)
        frames.append(frame)
    return frames


def _shared_cut_load_sample(tree, model, frames, case):
    layout = make_constraint_layout(model)
    inputs = {name: np.array([getattr(frame, name) for frame in frames], np.float32) for name in PORTS.reads[2:]}
    active = inputs['efc_active'] = np.zeros((len(frames), layout.nefc_max), np.int32)
    force = inputs['efc_force'] = np.zeros(active.shape, np.float32)
    rows = [copy.copy(frame) for frame in frames]
    applied = [copy.copy(frame) for frame in frames]
    scale = 1 + np.arange(len(frames))[:, None] / 256
    cut = tree.body('cut').id
    balance = np.stack([frame.cfrc_int[cut] for frame in frames])
    for (name, (first, second, vector)), sign in zip(LINKS.items(), SHARED_CUT_LOAD_CASES[case], strict=True):
        index = tree.equality(name).id
        slots = np.flatnonzero(layout.efc_id == index)
        assert slots.size == 3
        active[:, slots] = int(bool(sign))
        force[:, slots] = (sign or 7) * scale * vector
        for lane, linear in enumerate(sign * scale * vector):
            state, body_load = rows[lane], applied[lane]
            state.efc_force[state.efc_id == index] = linear
            point = state.site(first).xpos
            if name == 'inside':
                np.testing.assert_allclose(point, state.site(second).xpos, atol=1e-15, rtol=0)
            else:
                arm = point - state.subtree_com[tree.body('root').id]
                balance[lane] -= np.r_[np.cross(arm, linear), linear]
            for site, load in ((first, linear), (second, -linear)):
                body = tree.site(site).bodyid.item()
                body_load.xfrc_applied[body, :3] += load
                body_load.xfrc_applied[body, 3:] += np.cross(state.site(site).xpos - state.xipos[body], load)
    for state in rows + applied:
        mujoco.mj_rnePostConstraint(tree, state)
        mujoco.mj_sensorAcc(tree, state)

    def batch(states, names):
        return {name: np.stack([getattr(state, name) for state in states]) for name in names}

    expected = batch(rows, ('cfrc_ext', 'cfrc_int'))
    testing.assert_fields(batch(applied, expected), expected, 'rne_postconstraint')
    testing.assert_fields(batch(applied, ('sensordata',)), batch(rows, ('sensordata',)), 'forward')
    testing.assert_fields({'cfrc_int': expected['cfrc_int'][:, cut]}, {'cfrc_int': balance}, 'rne_postconstraint')
    net = expected['cfrc_int'].copy()
    for child in range(1, tree.nbody):
        net[:, tree.body_parentid[child]] -= expected['cfrc_int'][:, child]
    expected['net_force'] = net
    return inputs, expected, balance, batch(rows, ('sensordata',))


def _check_gauge(tree, frames, cut, sensors):
    root = tree.body('root').id
    arm = np.stack([frame.site('gauge').xpos - frame.subtree_com[root] for frame in frames])
    rotation = np.stack([frame.site('gauge').xmat.reshape(3, 3).T for frame in frames])
    moment, force = np.split(cut.astype(np.float64), 2, axis=-1)
    local = np.concatenate((np.matvec(rotation, force), np.matvec(rotation, moment - np.cross(arm, force))), axis=1)
    testing.assert_fields({'sensordata': local.astype(np.float32)}, sensors, 'forward', dtype=np.float32)


def _shared_cut_load_build(tree, model, fault):
    from neuron_sim.solver.postconstraint import post_body_net_force as _post_body_net_force

    original = _post_body_net_force.emit

    def damaged(context, cinert, cvel, cacc, external):
        load = context.temp(tree.nbody, 6)
        context.issue('copy', load, external)
        if fault == 'count_inside':
            target = load.rows(tree.body('mate').id, 1)
        else:
            assert fault == 'lose_moment'
            target = load.rows(tree.body('tip').id, 1).cols(0, 3)
        context.issue('fill', target, target, 0.)
        return original(context, cinert, cvel, cacc, load)

    with patch.object(_post_body_net_force, 'emit', damaged if fault else original):
        kernel = _build(model, tree.body('tip').id, None)
    kernel.segment = 'shared_cut_' + (fault or 'clean')
    return kernel


def _check_cut(actual, balance):
    ratio = abs(actual - balance) / (16 * np.finfo(np.float32).eps * (abs(balance) + 1))
    assert ratio[:, 3:].max() <= 1, 'cut force'
    assert ratio[:, :3].max() <= 1, 'cut moment'
    return float(ratio.max())


def _shared_cut_load_run(tree, model, frames, case, fault=None):
    inputs, expected, balance, sensors = _shared_cut_load_sample(tree, model, frames, case)
    kernel = model.cache(('shared_cut_load', fault), lambda: _shared_cut_load_build(tree, model, fault))
    actual, launches = _launch(model, kernel, inputs)
    numpy_ref = _numpy_ref(model, inputs)
    record = dict(case=case, fault=fault, nenv=len(frames), launches=launches, errors={})
    cut = actual['cfrc_int'][:, tree.body('cut').id]
    if fault:
        reason = 'cut force' if fault == 'count_inside' else 'cut moment'
        with pytest.raises(AssertionError, match=reason):
            _check_cut(cut, balance)
        record['rejected'] = reason
    else:
        record['cut_ratio'] = _check_cut(cut, balance)
        _check_gauge(tree, frames, cut, sensors)
    for name in PORTS.writes:
        if fault and name != 'cfrc_ext':
            with pytest.raises(AssertionError, match=rf'{name}\.moment') as caught:
                _check(name, actual[name], expected[name], numpy_ref[name])
            record['errors'][name] = str(caught.value).splitlines()[0]
        else:
            record['errors'][name] = _check(name, actual[name], expected[name], numpy_ref[name])
    return actual, record


@pytest.fixture(scope='module')
def systems():
    return [_shared_cut_load_system(order) for order in (tuple(LINKS), tuple(reversed(LINKS)))]


@pytest.fixture(scope='module', params=SIZES)
def shared_cut_load_samples(systems, request):
    results = []
    for _, tree, model in systems:
        frames = _shared_cut_load_frames(tree, request.param)
        results.append({case: _shared_cut_load_run(tree, model, frames, case)[0] for case in SHARED_CUT_LOAD_CASES})
    return results


def test_order(shared_cut_load_samples):
    first, swapped = shared_cut_load_samples
    for case in SHARED_CUT_LOAD_CASES:
        for name in PORTS.writes:
            np.testing.assert_array_equal(first[case][name], swapped[case][name])


def test_cut_response(systems, shared_cut_load_samples):
    _, tree, _ = systems[0]
    cut, mate, quiet = (tree.body(name).id for name in ('cut', 'mate', 'quiet'))
    for runs in shared_cut_load_samples:
        for case in SHARED_CUT_LOAD_CASES:
            for name in PORTS.writes:
                np.testing.assert_array_equal(runs[case][name][:, quiet].view(np.uint32),
                                              runs['off'][name][:, quiet].view(np.uint32))
        for case in ('reverse', 'both'):
            np.testing.assert_array_equal(runs[case]['cfrc_ext'][:, mate], runs['inside']['cfrc_ext'][:, mate])
        baseline = runs['off']['cfrc_int'][:, cut].astype(np.float64)
        delta = runs['cross']['cfrc_int'][:, cut] - baseline
        for part in (delta[:, :3], delta[:, 3:]):
            assert np.all(np.linalg.norm(part, axis=1) > 0)
        assert np.all(np.linalg.norm(runs['inside']['cfrc_ext'][:, mate, 3:], axis=1) > 0)
        for case, sign in (('inside', 0), ('both', 1), ('reverse', -1)):
            _check_cut(runs[case]['cfrc_int'][:, cut], baseline + sign * delta)


@pytest.mark.parametrize('fault', SHARED_CUT_LOAD_FAULTS)
def test_reject_fault_shared_cut_load(systems, fault):
    _, tree, model = systems[0]
    frames = _shared_cut_load_frames(tree, 7)
    clean, _ = _shared_cut_load_run(tree, model, frames, 'both')
    broken, _ = _shared_cut_load_run(tree, model, frames, 'both', fault)
    np.testing.assert_array_equal(clean['cfrc_ext'], broken['cfrc_ext'])
    if fault == 'lose_moment':
        for name in ('net_force', 'cfrc_int'):
            np.testing.assert_array_equal(clean[name][..., 3:], broken[name][..., 3:])


def _leaf_hashes():
    from neuron_sim.solver.postconstraint import (
        post_body_net_force as _post_body_net_force,
        postconstraint_equality_force as _postconstraint_equality_force,
    )
    from neuron_sim.solver.postconstraint.postconstraint_force_scan import kernel as _postconstraint_force_scan

    LEAVES = (_postconstraint_equality_force, _post_body_net_force, _postconstraint_force_scan)
    return {leaf.__name__ + '.emit': hashlib.sha256(Path(leaf.__file__).read_bytes()).hexdigest() for leaf in LEAVES}


def shared_cut_load_report():
    from neuron_sim.runtime import device as _device

    models = []
    for order in (tuple(LINKS), tuple(reversed(LINKS))):
        xml, tree, model = _shared_cut_load_system(order)
        runs = []
        for nenv in SIZES:
            frames = _shared_cut_load_frames(tree, nenv)
            runs.extend(_shared_cut_load_run(tree, model, frames, case)[1] for case in SHARED_CUT_LOAD_CASES)
            if nenv == 7 and order == tuple(LINKS):
                runs.extend(_shared_cut_load_run(tree, model, frames, 'both', fault)[1]
                            for fault in SHARED_CUT_LOAD_FAULTS)
        models.append(dict(order=order, xml_sha256=hashlib.sha256(xml.encode()).hexdigest(), nbody=tree.nbody,
                           efc_id=make_constraint_layout(model).efc_id.tolist(), runs=runs))
    return json.dumps(dict(target='trn2', core=_device._CORE, leaf_sha256=_leaf_hashes(), reads=PORTS.reads,
                           writes=PORTS.writes, models=models), indent=2, allow_nan=False)
