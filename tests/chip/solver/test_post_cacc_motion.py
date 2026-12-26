"""Re-reduce inertial loads after isolated resident acceleration updates."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from tests.chip.solver.test_post_body_net_force import _cuts
from tests.support.chip_probe import Probe
from tests.solver.postconstraint.test_rne_tree_chain import _FIELDS, _reference

pytestmark = pytest.mark.chip

POST = 'rne_postconstraint'
OUTPUTS = ('cacc', 'net_force', 'cfrc_int')
TREE = """<mujoco>
  <compiler fusestatic="false"/>
  <option gravity="1 -2 -5"/>
  <default><geom type="box" contype="0" conaffinity="0"/></default>
  <worldbody><body name="hub"><joint axis="1 2 3"/><geom mass="2" size=".2 .1 .15"/>
    <body name="left" pos=".4 .1 .2"><joint axis="2 -1 1"/>
      <geom pos=".1 -.2 .05" mass="1.25" size=".12 .15 .2"/>
      <body name="left_tip" pos=".2 .3 -.1"><geom pos=".1 .1 .2" mass=".75" size=".1 .2 .08"/></body>
    </body>
    <body name="right" pos="-.3 .2 -.1"><joint axis="1 2 -1"/>
      <geom pos="-.05 .1 .2" mass="3.5" size=".24 .1 .18"/>
      <body name="right_tip" pos="-.1 -.3 .2"><geom pos="-.2 .15 .1" mass="2.5" size=".2 .3 .1"/></body>
    </body>
  </body></worldbody>
</mujoco>"""


def _build(model):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import post_body_net_force as _post_body_net_force, post_cacc_motion as _post_cacc_motion
    from neuron_sim.solver.postconstraint.postconstraint_force_scan import kernel as _postconstraint_force_scan

    context = _conv.Context(1)
    motion = [context.temp(model.nv, width) for width in (6, 6, 1, 1)]
    inertia, velocity, external = [context.temp(model.nbody, width) for width in (10, 6, 6)]
    acceleration = _post_cacc_motion.emit(context, model, *motion)
    local = _post_body_net_force.emit(context, inertia, velocity, acceleration, external)
    total = _postconstraint_force_scan.emit(context, model, local)
    targets = acceleration.slot, local.slot, total.slot
    shapes, ops = tuple(context.shapes), tuple(context.ops)
    assert context.peak <= _conv.CAPACITY and not context.instructions['DMA']
    context.instructions['DMA'] += len(_FIELDS) + len(targets)

    @nki.jit
    def fused(cdof, cdof_dot, qvel, qacc, cinert, cvel, cfrc_ext):
        tiles = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((cdof, cdof_dot, qvel, qacc, cinert, cvel, cfrc_ext)):
            nisa.dma_copy(dst=tiles[index], src=source)
        _conv.execute_ops(tiles, ops)
        outputs = [nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm) for slot in targets]
        for index, slot in enumerate(targets):
            nisa.dma_copy(dst=outputs[index], src=tiles[slot])
        return outputs[0], outputs[1], outputs[2]

    return _conv.Kernel('subtree_inertial_load', _FIELDS, OUTPUTS, 1, context.instructions, context.peak, fused,
                        shapes[:len(_FIELDS)])


def _frames(scene, count):
    rng = np.random.default_rng(1562)
    frames = []
    for _ in range(count):
        frame = mujoco.MjData(scene)
        frame.qpos[:] = rng.uniform(-.7, .7, scene.nq)
        frame.qvel[:] = rng.uniform(-1, 1, scene.nv)
        frame.xfrc_applied[1:] = (2, -1, 3, -.5, .75, 1.25)
        mujoco.mj_forward(scene, frame)
        assert frame.ncon == frame.nefc == 0
        frame.qacc[:] = rng.uniform(-2, 2, scene.nv).astype(np.float32)
        frames.append(frame)
    return frames


def _snapshot(scene, frames):
    for frame in frames:
        mujoco.mj_rnePostConstraint(scene, frame)

    def stack(name):
        return np.stack([getattr(frame, name) for frame in frames])

    inputs = {name: stack(name).astype(np.float32) for name in _FIELDS}
    internal = stack('cfrc_int')
    local = internal.copy()
    for child in range(1, scene.nbody):
        local[:, scene.body_parentid[child]] -= internal[:, child]
    return inputs, (stack('cacc'), local, internal)


def _check(name, actual, replay, reference, scale):
    from tests.support import kernel_contract_checks as _testing

    field = 'cacc' if name == 'cacc' else 'cfrc_int'
    _testing.assert_kernel_fields(POST, '*', {field: actual}, {field: replay})
    testing.assert_fields({field: actual}, {field: reference}, POST, dtype=np.float32)
    errors = np.stack([abs(actual.astype(np.float64) - ref) for ref in (replay, reference)])
    metrics = dict(max_abs_replay=float(errors[0].max()), max_abs_c=float(errors[1].max()))
    if scale is not None:
        ratio = float((errors / (16 * np.finfo(np.float32).eps * (1 + scale.astype(np.float64)))).max())
        assert ratio <= 1, f'{name} imbalance: {ratio}'
        metrics['max_balance_ratio'] = ratio
    return metrics


def _tile(array):
    if array.ndim == 2:
        array = array[..., None]
    return array[:, None]


def _exercise(probe, scene, count):
    frames = _frames(scene, count)
    initial = frames[-1].qacc.copy()
    cuts = _cuts(scene.body_parentid).astype(bool)
    lanes = np.arange(128 * ((count + 127) // 128))
    lanes[count:] = 0
    baseline = {}
    runs = {}
    for case, delta in (('baseline', 0), ('left', 4), ('right', -4), ('restore', 0)):
        frames[-1].qacc[:] = initial
        branch = scene.body(case).id if delta else 0
        if delta:
            frames[-1].qacc[scene.body_dofadr[branch]] += delta
        inputs, reference = _snapshot(scene, frames)
        replay, scales = _reference(scene, inputs)
        if case == 'baseline':
            bound = {name: _tile(inputs[name][lanes]) for name in _FIELDS}
            probe.bind(*bound.values())
        else:
            bound['qacc'][count - 1:count] = _tile(inputs['qacc'][-1:])
            probe.view._store('qacc', np.array([count - 1]), bound['qacc'][count - 1:count])
        elapsed = probe.launch()
        assert len(elapsed) == len(lanes) // 128
        resident = probe.view.read(*_FIELDS)
        for name in _FIELDS:
            np.testing.assert_array_equal(resident[name].view('I'), bound[name].view('I'))
            np.testing.assert_array_equal(bound[name][:count], _tile(inputs[name]))
        record = runs[case] = dict(execute_us=elapsed, qacc=inputs['qacc'][-1].tolist())
        fields = zip(OUTPUTS, probe.read(), replay, reference, (None, *scales), strict=True)
        for name, output, ref, answer, scale in fields:
            actual = output[:count, 0]
            stats = record[name] = _check(name, actual, ref, answer, scale)
            if case == 'baseline':
                baseline[name] = actual.copy()
            np.testing.assert_array_equal(output[count:, 0].view('I'), baseline[name][lanes[count:]].view('I'))
            mask = np.zeros(actual.shape[:2], bool)
            if delta:
                mask[-1] = cuts[branch]
                if name == 'cfrc_int':
                    mask[-1] |= cuts[:, branch]
            changed = np.any(actual != baseline[name], axis=-1)
            np.testing.assert_array_equal(changed, mask)
            assert actual[~mask].tobytes() == baseline[name][~mask].tobytes()
            stats['affected'] = np.flatnonzero(changed[-1]).tolist()
    return runs


@pytest.fixture(scope='module')
def chain():
    scene = mujoco.MjModel.from_xml_string(TREE)
    probe = Probe(_build(loader.put_model(scene)))
    return scene, probe


@pytest.fixture(scope='module', params=[1, 7, 129])
def replay(chain, request):
    scene, probe = chain
    runs = _exercise(probe, scene, request.param)
    return runs


@pytest.mark.parametrize('case', ['left', 'right', 'restore'])
def test_branch_response(replay, case):
    run = replay[case]
    changed = np.subtract(run['qacc'], replay['baseline']['qacc'])
    assert np.count_nonzero(changed) == (case != 'restore')
    assert len(run['cfrc_int']['affected']) == (0 if case == 'restore' else 4)


@pytest.mark.parametrize('fault', ['drop_offset', 'swap_mass', 'stale_acceleration'])
def test_reject_fault(chain, fault):
    scene, probe = chain
    frames = _frames(scene, 1)
    previous = frames[0].qacc.copy()
    frames[0].qacc[scene.body('left').dofadr.item()] += 4
    inputs, reference = _snapshot(scene, frames)
    replay, scales = _reference(scene, inputs)
    inertia = inputs['cinert']
    if fault == 'drop_offset':
        inertia[..., 6:9] = 0
    elif fault == 'swap_mass':
        inertia[:, 2:, 9] = inertia[:, [4, 5, 2, 3], 9]
    else:
        inputs['qacc'][0] = previous
    probe.bind(*(np.repeat(_tile(inputs[name]), 128, axis=0) for name in _FIELDS))
    probe.launch()
    for index, output in enumerate(probe.read()):
        if index == 0 and fault != 'stale_acceleration':
            continue
        pattern = 'cacc: .* > ' if index == 0 else f'{OUTPUTS[index]} imbalance:'
        with pytest.raises(AssertionError, match=pattern):
            _check(OUTPUTS[index], output[:1, 0], replay[index], reference[index], (None, *scales)[index])
