"""Observe both scans and the intervening local wrench in one resident RNE chain."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.loader import put_model

_TREE = """<mujoco>
  <compiler fusestatic="false"/>
  <default><geom type="box" size=".12 .08 .15" mass="1.2" contype="0" conaffinity="0"/></default>
  <worldbody><body name="base"><freejoint/><geom/>
    <body name="parent" pos=".4 .1 .2"><joint axis="1 2 -1"/><geom pos=".1 0 .2"/>
      <body name="fixed" pos=".1 -.3 .4"><geom/>
        <body name="leaf" pos="-.2 .3 .2"><joint type="ball"/><geom pos=".1 .2 .1"/></body>
      </body>
    </body>
    <body name="sibling" pos="-.4 .2 -.1"><joint axis="0 1 1"/><geom pos=".2 -.1 0"/></body>
  </body></worldbody>
</mujoco>"""
_FIELDS = ('cdof', 'cdof_dot', 'qvel', 'qacc', 'cinert', 'cvel', 'cfrc_ext')
_RULES = ('cacc', 'cfrc_int', 'cfrc_int')


def _chain(model, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import post_body_net_force as _post_body_net_force, post_cacc_motion as _post_cacc_motion
    from neuron_sim.solver.postconstraint.postconstraint_force_scan import kernel as _postconstraint_force_scan

    cx = _conv.Context(group)
    motion = [cx.temp(model.nv, width) for width in (6, 6, 1, 1)]
    inertia, velocity, external = [cx.temp(model.nbody, width) for width in (10, 6, 6)]
    cacc = _post_cacc_motion.emit(cx, model, *motion)
    net = _post_body_net_force.emit(cx, inertia, velocity, cacc, external)
    internal = _postconstraint_force_scan.emit(cx, model, net)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    destinations = cacc.slot, net.slot, internal.slot
    assert cx.peak <= _conv.CAPACITY and cx.instructions['DMA'] == 0

    @nki.jit
    def kernel(cdof, cdof_dot, qvel, qacc, cinert, cvel, cfrc_ext):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((cdof, cdof_dot, qvel, qacc, cinert, cvel, cfrc_ext)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        outputs = [nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm) for slot in destinations]
        for index, slot in enumerate(destinations):
            nisa.dma_copy(dst=outputs[index], src=slots[slot])
        return outputs[0], outputs[1], outputs[2]

    return kernel


def _cases(scene, count):
    parent = scene.body('parent').dofadr.item()
    sibling = scene.body('sibling').dofadr.item()
    leaf = scene.body('leaf').id
    states = []
    for lane in range(count):
        block, variant = divmod(lane, 7)
        rng = np.random.default_rng(1230 + block)
        data = mujoco.MjData(scene)
        mujoco.mj_integratePos(scene, data.qpos, rng.normal(size=scene.nv), .3)
        data.qvel[:] = rng.uniform(-1, 1, scene.nv)
        if variant == 3:
            data.qvel[sibling] += 1.5
        mujoco.mj_forward(scene, data)
        assert data.nefc == data.ncon == 0
        data.qacc[:] = rng.uniform(-2, 2, scene.nv)
        if variant == 1:
            data.qacc[parent] -= 2.5
        elif variant == 2:
            data.xfrc_applied[leaf] = (2, -3, 1, -1, 4, 2)
        elif variant == 4:
            data.cvel[scene.body('sibling').id] += (1, -2, .5, 0, .5, 1)
        elif variant == 5:
            data.qvel[sibling] -= 1.25
        mujoco.mj_rnePostConstraint(scene, data)
        states.append(data)

    def batch(name):
        return np.stack([getattr(state, name) for state in states])

    inputs = {name: batch(name).astype(np.float32) for name in _FIELDS[:-1]}
    force, torque = np.split(batch('xfrc_applied'), 2, axis=-1)
    arm = batch('xipos') - batch('subtree_com')[:, scene.body_rootid]
    external = np.concatenate((torque + np.cross(arm, force), force), axis=-1)
    inputs['cfrc_ext'] = external.astype(np.float32)
    inputs['cfrc_ext'][6::7, 0] = (9, -8, 7, -6, 5, -4)
    internal = batch('cfrc_int')
    net = internal.copy()
    for child in range(1, scene.nbody):
        net[:, scene.body_parentid[child]] -= internal[:, child]
    net[:, 0] = -inputs['cfrc_ext'][:, 0]
    return inputs, (batch('cacc'), net, internal)


def _reference(scene, inputs):
    cdof, derivative, qvel, qacc, inertia, velocity, external = (inputs[name] for name in _FIELDS)
    cacc = np.zeros_like(velocity)
    cacc[:, 0, 3:] = -scene.opt.gravity
    for body in range(1, scene.nbody):
        cacc[:, body] = cacc[:, scene.body_parentid[body]]
        dofs = np.flatnonzero(scene.dof_bodyid == body)
        for dof in dofs:
            cacc[:, body] += derivative[:, dof] * qvel[:, dof, None] + cdof[:, dof] * qacc[:, dof, None]
    assert np.all(np.any(derivative * qvel[..., None] != 0, axis=(1, 2)))

    matrix = np.zeros((*inertia.shape[:2], 6, 6), np.float32)
    matrix[..., :3, :3] = inertia[..., [[0, 3, 4], [3, 1, 5], [4, 5, 2]]]
    matrix[..., 3:, 3:] = inertia[..., 9, None, None] * np.eye(3, dtype=np.float32)
    shift = np.cross(inertia[..., None, 6:9], np.eye(3, dtype=np.float32))
    matrix[..., 3:, :3] = shift
    matrix[..., :3, 3:] = -shift
    momentum = np.matvec(matrix, velocity)
    spin, speed = np.split(velocity, 2, axis=-1)
    angular, linear = np.split(momentum, 2, axis=-1)
    bias = np.concatenate((np.cross(spin, angular) + np.cross(speed, linear), np.cross(spin, linear)), axis=-1)
    assert np.all(np.any(bias != 0, axis=(1, 2)))
    inertial = np.matvec(matrix, cacc)
    net = inertial + bias - external
    terms = abs(inertial) + abs(bias) + abs(external)
    subtree_terms = terms.copy()
    subtree_terms[:, 0] = 0
    internal = net.copy()
    internal[:, 0] = 0
    for child in reversed(range(1, scene.nbody)):
        internal[:, scene.body_parentid[child]] += internal[:, child]
        subtree_terms[:, scene.body_parentid[child]] += subtree_terms[:, child]
    return (cacc, net, internal), (terms, subtree_terms)


def _balance(actual, expected, terms):
    bound = 16 * np.finfo(np.float32).eps * (terms.astype(np.float64) + 1)
    ratio = np.max(abs(actual.astype(np.float64) - expected) / bound)
    assert ratio <= 1, f'wrench imbalance: {ratio}'


def _execute(scene, inputs, compiled, directory):
    import nki

    from tests.support import kernel_contract_checks as _testing

    count = len(inputs['qacc'])
    group = (count + 127) // 128
    lanes = np.arange(128 * group)
    lanes[count:] = 0
    args = [inputs[name][lanes].reshape(128, group, -1, width)
            for name, width in zip(_FIELDS, (6, 6, 1, 1, 10, 6, 6), strict=True)]
    model = put_model(scene).cast(np.float32)
    if compiled:
        from tests.support import compiled as compiled_support
        compiler = compiled_support.fresh()
        neff, outputs = compiler.compile_trn2(_chain(model, group), *args, artifacts_dir=str(directory),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            outputs = nki.simulate(_chain(model, group))(*args)
    assert len(outputs) == 3 and all(output.shape == args[-1].shape for output in outputs)
    return tuple(output.reshape(-1, scene.nbody, 6)[:count] for output in outputs)


def _compare(metrics, bounds, field, actual, expected, level):
    limits = bounds.lookup('rne_postconstraint', field, level)
    result = metrics.check_array(field, actual, expected.astype(np.float64), *limits, np.float32)
    assert result.ok and result.n == expected.size, result.line()


def _run(count, gravity, compiled, directory):
    from tests.support.mujoco_reference.kernel_compare import metrics

    scene = mujoco.MjModel.from_xml_string(_TREE)
    scene.opt.gravity[:] = gravity
    inputs, mujoco_reference = _cases(scene, count)
    reference, scales = _reference(scene, inputs)
    actual = _execute(scene, inputs, compiled, directory)
    bounds = metrics.Tolerances.load().for_model('tree')
    for field, got, replay, answer in zip(_RULES, actual, reference, mujoco_reference, strict=True):
        _compare(metrics, bounds, field, got, replay, 'kernel')
        _compare(metrics, bounds, field, got, answer, 'float32')
    for got, replay, answer, scale in zip(actual[1:], reference[1:], mujoco_reference[1:], scales, strict=True):
        _balance(got, replay, scale)
        _balance(got, answer, scale)
    return scene, actual, reference, scales


@pytest.fixture(scope='module', params=[pytest.param(False, marks=pytest.mark.simulator),
                                        pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def compiled(request):
    return request.param


def test_single_environment(compiled, tmp_path):
    _run(1, (0, 0, 0), compiled, tmp_path)


@pytest.fixture(scope='module', params=[(7, (2, -4, -9)), (129, (-8, 3, 1))], ids=['oblique', 'tail'])
def chain(request, compiled, tmp_path_factory):
    return _run(*request.param, compiled, tmp_path_factory.mktemp('rne'))


def test_world_and_fixed(chain):
    scene, (cacc, net, internal), _, _ = chain
    fixed = scene.body('fixed').id
    assert scene.body_dofnum[fixed] == 0 and scene.body_dofnum[scene.body('leaf').id] == 3
    np.testing.assert_array_equal(cacc[:, fixed], cacc[:, scene.body_parentid[fixed]])
    np.testing.assert_array_equal(cacc[:, 0], np.broadcast_to(np.r_[np.zeros(3), -scene.opt.gravity], cacc[:, 0].shape))
    np.testing.assert_array_equal(internal[:, 0], internal[:, scene.body('base').id])
    assert np.all(net[6::7, 0] != 0)


@pytest.mark.parametrize('variant', [1, 2, 3, 4, 5, 6], ids=['parent', 'load', 'speed', 'cvel', 'qvel', 'world'])
def test_influence(chain, variant):
    scene, actual, _, _ = chain
    branch = ('parent', 'fixed', 'leaf')
    ancestors = ('world', 'base')
    sibling = ('sibling',)
    affected = {
        1: (branch, branch, ancestors + branch),
        2: ((), ('leaf',), ancestors + branch),
        3: (sibling, sibling, ancestors + sibling),
        4: ((), sibling, ancestors + sibling),
        5: (sibling, sibling, ancestors + sibling),
        6: ((), ('world',), ()),
    }
    for values, names in zip(actual, affected[variant], strict=True):
        changed = values[variant::7]
        baseline = values[::7][:len(changed)]
        mask = np.isin(np.arange(scene.nbody), [scene.body(name).id for name in names])
        np.testing.assert_array_equal(changed[:, ~mask], baseline[:, ~mask])
        assert np.all(np.any(changed[:, mask] != baseline[:, mask], axis=-1))


@pytest.mark.parametrize('fault', ['drop_fixed', 'double_scan'])
def test_reject_bad_scan(chain, fault):
    from tests.support import kernel_contract_checks as _testing

    scene, actual, reference, scales = chain
    if fault == 'drop_fixed':
        wrong = actual[0].copy()
        fixed = scene.body('fixed').id
        wrong[:, [fixed, scene.body('leaf').id]] -= wrong[:, fixed, None]
        with pytest.raises(AssertionError, match='cacc: .* > '):
            _testing.assert_kernel_fields('rne_postconstraint', '*', {'cacc': wrong}, {'cacc': reference[0]})
    else:
        wrong = actual[2].copy()
        wrong[:, 0] = 0
        for child in reversed(range(1, scene.nbody)):
            wrong[:, scene.body_parentid[child]] += wrong[:, child]
        with pytest.raises(AssertionError, match='wrench imbalance'):
            _balance(wrong, reference[2], scales[1])
