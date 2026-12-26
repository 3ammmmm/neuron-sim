"""Public one-step cases with an indexed reset event and two restart frames."""

import mujoco
import numpy as np

from neuron_sim.runtime import loader
from neuron_sim.sim import Sim
from neuron_sim.io.reset.indexed_reset_step.reference import indexed_reset_step
from tests.support.cases.index_reset_step_reference import STATE, XML, Frame, _pose

SOURCE = XML.replace('</mujoco>', '''
  <keyframe><key time=".375" act="-.25" ctrl=".75" qpos=".5 .625 0" qvel="-.25 0 0"/></keyframe>
</mujoco>''')
ASSEMBLY = ('efc_J', 'efc_pos', 'efc_active', 'efc_type', 'efc_id')
FIELDS = (*STATE, 'ctrl', *ASSEMBLY)


def replay(inputs):
    """Replay one actual entry in C, mapping compact limits to lower/upper slots."""
    model = mujoco.MjModel.from_xml_string(SOURCE)
    row = mujoco.MjData(model)
    size = len(inputs['time'])
    result = {name: np.empty((size, *np.shape(getattr(row, name)))) for name in (*STATE, 'ctrl')}
    joints = np.flatnonzero(model.jnt_limited)
    shape = (size, 2 * len(joints))
    result.update(efc_J=np.zeros((*shape, model.nv)), efc_pos=np.zeros(shape), efc_active=np.zeros(shape, bool),
                  efc_id=np.tile(joints.repeat(2).astype(np.int32), (size, 1)),
                  efc_type=np.full(shape, mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT, np.int32))
    for env in range(size):
        mujoco.mj_resetData(model, row)
        for name, values in inputs.items():
            setattr(row, name, values[env])
        mujoco.mj_step(model, row)
        assert not row.warning.number.any()
        for name in (*STATE, 'ctrl'):
            result[name][env] = getattr(row, name)
        for index, jacobian in enumerate(row.efc_J.reshape(row.nefc, model.nv)):
            joint = row.efc_id[index]
            slot = 2 * np.searchsorted(joints, joint) + int(jacobian[model.jnt_dofadr[joint]] < 0)
            assert result['efc_id'][env, slot] == joint and result['efc_type'][env, slot] == row.efc_type[index]
            result['efc_active'][env, slot] = True
            result['efc_J'][env, slot] = jacobian
            result['efc_pos'][env, slot] = row.efc_pos[index]
    return result


def reference(inputs):
    expected = replay(inputs)
    rules = {}
    for name, values in expected.items():
        if values.dtype.kind == 'f':
            expected[name] = values.astype(np.float32)
        rules[name] = dict(kind='float' if name in (*STATE, 'efc_pos', 'efc_J') else 'exact')
    return expected, rules


def cases(capability, seed):
    """The case runner measures warm-up step one; sequence() also exercises the event."""
    rng = np.random.default_rng(seed)
    for size in (128, 129, 1024):
        envs = np.arange(size)
        edges = np.arange(128, size, 128)
        ids = np.unique(np.r_[0, 17, 127, edges - 1, edges, size - 1])[::-1].copy()
        for mode in ('pose', 'keyframe', 'default', 'empty'):
            order = rng.permutation(envs)
            initial = _pose(order, 0, np.float32)
            initial.update(time=(order + 1).astype(np.float32) / 64,
                           act=(order[:, None] + 1).astype(np.float32) / 1024,
                           ctrl=(envs[:, None] + 33).astype(np.float32) / 512)
            event = dict(env_ids=ids.copy() if mode != 'empty' else ids[:0].copy())
            if mode == 'pose':
                event.update(_pose(ids, 1, np.float32))
            elif mode == 'keyframe':
                event.update(keyframe=0)
            yield dict(name=f'{mode}-{size}', capability=capability, nenv=size, source=SOURCE,
                       inputs=initial, reset=event,
                       segments=('constraint_assemble', 'integrate_euler'),
                       models=dict(constraint_assemble='constraints', integrate_euler='constraints'),
                       outputs=FIELDS, reference=reference)


def sequence(case):
    """Yield calls and detached full-batch expectations; neither control receives the event."""
    size, event = case['nenv'], case['reset']
    ids = event['env_ids']
    running = Sim(case['source'], nenv=size, device='reference')
    running.write(**case['inputs'])
    running.step()
    before = running.read(*FIELDS)
    yield Frame('step', {}, before)

    source = loader.compile_source(case['source'])
    model = loader.put_model(source)
    data = loader.make_data(model, size, np.float32).replace(**before)
    reset = indexed_reset_step(model, data, **event)
    selected = np.zeros(size, bool)
    selected[ids] = True
    np.testing.assert_array_equal(reset.selected, selected)

    fresh = Sim(case['source'], nenv=size, device='reference')
    if 'keyframe' in event:
        row = mujoco.MjData(source)
        mujoco.mj_resetDataKeyframe(source, row, event['keyframe'])
        fresh.write(env_ids=ids, **{name: np.repeat(np.asarray(getattr(row, name), np.float32)[None], len(ids), axis=0)
                                    for name in ('time', 'qpos', 'qvel', 'act', 'ctrl')})
    elif 'qpos' in event:
        fresh.write(**event)
    restored = {name: getattr(reset.data, name).copy() for name in FIELDS}
    for name, values in fresh.read(*FIELDS, env_ids=ids).items():
        np.testing.assert_array_equal(restored[name][ids], values, strict=True, err_msg=name)
        np.testing.assert_array_equal(restored[name][~selected], before[name][~selected], strict=True, err_msg=name)
    yield Frame('reset', event, restored)

    for step in range(2):
        ctrl = case['inputs']['ctrl'] + np.float32((step + 1) / 8)
        for branch in (running, fresh):
            branch.write(ctrl=ctrl)
            branch.step()
        expected = running.read(*FIELDS)
        for name, values in fresh.read(*FIELDS, env_ids=ids).items():
            expected[name][ids] = values
        yield Frame('step', dict(ctrl=ctrl), expected)
