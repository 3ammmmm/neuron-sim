"""Exercise the device plan's actual leaves and compare each pose with mj_collision."""

from dataclasses import replace
from functools import cache

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.rigid.integrators.integrate_rk4.static import stage_model
from neuron_sim.contact.core.contact_assemble import reference as numpy_ref
from tests.support.segment_chip_measure import harness_path, metrics, mjref, runner, segments

MODELS = ('humanoid', 'boxstack')
CASES = ('sequence', 'nested', 'boundary', 'random')
WRITES = numpy_ref.BINDING.writes
OFFSETS = (0., -.00390625, .5, .00390625)


@cache
def scene(name, dtype=np.float32):
    source = testing.model(name)
    if dtype == np.float32:
        source = mjref.round_model_f32(source)
    return source, loader.put_model(source).cast(dtype)


def frames(name, case, dtype=np.float32):
    source, model = scene(name, dtype)
    count = dict(sequence=128, nested=129, boundary=49, random=37, empty=1)[case]
    data = loader.make_data(model, count, dtype)
    state = mujoco.MjData(source)
    mujoco.mj_kinematics(source, state)
    pos = np.repeat(state.geom_xpos[None], count, axis=0).astype(dtype)
    mat = np.repeat(state.geom_xmat.reshape(1, -1, 3, 3), count, axis=0).astype(dtype)
    data = data.replace(geom_xpos=pos, geom_xmat=mat, flags=data.flags + 1,
                        overflow_count=data.overflow_count + 3, ncon=data.ncon + 7,
                        cand_dist=data.cand_dist * 0 - 9, cand_pos=data.cand_pos + 77,
                        cand_frame=data.cand_frame + 88)
    if case == 'empty':
        return [data]
    box = name == 'boxstack'
    target = 1 if box else 8
    if box:
        pos[:, 2:, 2] += np.arange(1, 4)
    pos[:, 1:, 2] -= .01
    pos[::3, 1:, 2] += .125
    if case in ('sequence', 'nested'):
        result = []
        for offset in OFFSETS:
            shifted = pos.copy()
            shifted[:, 1:, 2] += offset
            result.append(data.replace(geom_xpos=shifted))
        return result
    if case == 'boundary':
        if box:
            pos[:, 2, 2] = .285
        angles = np.r_[np.zeros(24), np.linspace(-.05, .05, 25)]
        quats = np.zeros((count, 4))
        quats[:, 0], quats[:, 2] = np.cos(angles / 2), np.sin(angles / 2)
        gaps = np.r_[np.linspace(-.002, .002, 24), np.full(25, -.0002)]
    else:
        rng = np.random.default_rng(152154)
        quats = rng.normal(size=(count, 4))
        quats /= np.linalg.norm(quats, axis=1, keepdims=True)
        gaps = rng.uniform(-.03, .01, count)
    size = source.geom_size[target]
    for env, quat in enumerate(quats):
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, quat)
        mat[env, target] = rotation.reshape(3, 3)
        vertical = abs(mat[env, target, 2])
        height = vertical @ size if box else size[0] + vertical[2] * size[1]
        pos[env, target, 2] = height + gaps[env]
    return [data]


def pose_leaf(model):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(1)
    original = cx.temp(model.ngeom, 3)
    poses = []
    for offset in OFFSETS[1:]:
        pose = cx.temp(model.ngeom, 3)
        cx.issue('copy', pose, original)
        height = pose.rows(1, model.ngeom - 1).cols(2)
        cx.issue('offset', height, height, offset)
        poses.append(pose.slot)
    shapes, ops, slots = tuple(cx.shapes), tuple(cx.ops), tuple(poses)
    cx.instructions['DMA'] += 4

    @nki.jit
    def kernel(position):
        buffers = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=buffers[0], src=position)
        _conv.execute_ops(buffers, ops)
        outputs = []
        for slot in slots:
            result = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=buffers[slot])
            outputs.append(result)
        return tuple(outputs)

    return _conv.Kernel('shift_poses', ('geom_xpos',), ('pose1', 'pose2', 'pose3'), 1,
                        cx.instructions, cx.peak, kernel, shapes[:1])


def nested(model):
    from neuron_sim.runtime import resident_plan as _resident_plan
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    child = contact_assemble.build_resident(model)
    half = stage_model(replace(model, opt=replace(model.opt, timestep=model.opt.timestep / 2)))
    shift = pose_leaf(model)
    values = dict.fromkeys(shift.writes, 'geom_xpos')
    steps = [_resident_plan.Stage('shift', shift, dict(geom_xpos='geom_xpos'),
                                  {key: key for key in values}, auxiliary=values.copy())]
    inputs = child.inputs.copy()
    for index, current in enumerate((model, half, half, model)):
        outputs = {key: f'{key}_{index}' for key in child.outputs}
        values.update((version, key) for key, version in outputs.items())
        steps.append(_resident_plan.Stage(f'stage{index}', child, inputs, outputs, current))
        inputs = dict(geom_xpos=f'pose{index + 1}', geom_xmat='geom_xmat', flags=outputs['flags'],
                      overflow_count=outputs['overflow_count'])
    return _resident_plan.Plan(child.inputs, values, tuple(steps), outputs)


def simulate(model, data, plan):
    from neuron_sim.runtime import resident_plan as _resident_plan

    program = _resident_plan.build(model, plan)
    arrays = {key: getattr(data, key) for key in plan.inputs}
    for step in program.steps:
        leaf = step.kernel
        state = data.replace(**{port: arrays[key] for port, key in step.inputs.items()})
        batches = [leaf.simulate_batch(*args) for args in leaf.batches(state)]
        for key, parts in zip(step.outputs.values(), zip(*batches, strict=True), strict=True):
            spec = program.specs[key]
            arrays[key] = np.concatenate(parts).reshape(-1, *spec.shape)[:data.nenv]
    return arrays


def check_candidates(model, got):
    params = make_contact_params(model)
    valid = got['cand_dist'] < params.includemargin
    selected = got['contact_cand']
    active = got['contact_dist'] < got['contact_includemargin']
    np.testing.assert_array_equal(active.sum(axis=1), got['ncon'])
    np.testing.assert_array_equal(selected[~active], -1)
    rows, slots = np.nonzero(active)
    ids = selected[rows, slots]
    assert np.all((ids >= 0) & (ids < valid.shape[1]))
    used = np.zeros(valid.shape, np.int32)
    np.add.at(used, (rows, ids), 1)
    np.testing.assert_array_equal(used, valid)
    np.testing.assert_array_equal(got['contact_geom'][active], params.geom[ids])
    for field in ('dist', 'pos', 'frame'):
        np.testing.assert_array_equal(got['contact_' + field][active], got['cand_' + field][rows, ids])
    inactive = got['cand_dist'] == CONTACT_INACTIVE_DIST
    for field in ('cand_pos', 'cand_frame'):
        np.testing.assert_array_equal(got[field][inactive], 0)


def case_rules(name, data):
    """Calibrate C's model rounding on these exact poses, independently of the device results."""
    table = metrics.Tolerances.load().for_model(name)
    if data.dtype == np.float64:
        return table
    source = scene(name, np.float64)[0]
    segment = segments.get('contact_assemble')
    inputs, expected = [], []
    for pos, mat in zip(data.geom_xpos, data.geom_xmat, strict=True):
        state = mujoco.MjData(source)
        mujoco.mj_kinematics(source, state)
        state.geom_xpos[:] = pos
        state.geom_xmat[:] = mat.reshape(-1, 9)
        mujoco.mj_collision(source, state)
        expected.append(runner.snapshot(segment, source, state, None))
        mjref.scrub(state, segment.scrub)
        inputs.append(state)
    batch = runner.Case(segment, segment.name, name, name, '', data.nenv, 152154, 0, 1,
                        source, source, inputs, expected, {})
    return runner.case_tolerances(batch, table, 'float32')


@harness_path()
def check(name, data, got):
    source, model = scene(name, data.dtype.type)
    state = mujoco.MjData(source)
    mujoco.mj_kinematics(source, state)
    records, replay = [], []
    for pos, mat in zip(data.geom_xpos, data.geom_xmat, strict=True):
        state.geom_xpos[:] = pos
        state.geom_xmat[:] = mat.reshape(-1, 9)
        mujoco.mj_collision(source, state)
        records.append(mjref.contacts(source, state))
        if data.dtype == np.float32:
            replay.append(metrics.replay32_source(source, state.geom_xpos.copy(), state.geom_xmat.copy(), records[-1]))
    match = metrics.match_contacts(source, records, got, 'contact_assemble', case_rules(name, data),
                                   data.dtype.name, data.dtype.type, params=True,
                                   pointwise=not replay, replay=replay or None)
    for result in match.results:
        assert result.ok, result.line()
    np.testing.assert_array_equal(got['flags'], data.flags)
    np.testing.assert_array_equal(got['overflow_count'], data.overflow_count)
    check_candidates(model, got)


def verify(name, history, snapshots):
    for frame, got in zip(history, snapshots, strict=True):
        check(name, frame, got)
    if len(history) == 4:
        for index in (0, 1, 3):
            assert snapshots[index]['ncon'].max() > 0 == snapshots[index]['ncon'].min()
        assert not snapshots[2]['ncon'].any()
        with pytest.raises(AssertionError):
            check_candidates(scene(name)[1], dict(snapshots[1], cand_dist=snapshots[0]['cand_dist']))
        with pytest.raises(AssertionError):
            check(name, history[2], snapshots[1])


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize('case', CASES)
def test_resident(name, case):
    from neuron_sim.runtime import resident_plan as _resident_plan
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    model = scene(name)[1]
    history = frames(name, case)
    snapshots = []
    if case == 'nested':
        plan = nested(model)
        _, first, second, third, fourth = _resident_plan.build(model, plan).steps
        assert first.model is fourth.model is model and second.model is third.model is not model
        assert first.kernel is fourth.kernel and second.kernel is third.kernel is not first.kernel
        arrays = simulate(model, history[0], plan)
        snapshots = [{key: arrays[f'{key}_{index}'] for key in WRITES} for index in range(4)]
    else:
        plan = contact_assemble.build_resident(model)
        for data in history:
            arrays = simulate(model, data.replace(**snapshots[-1]) if snapshots else data, plan)
            snapshots.append({key: arrays[value] for key, value in plan.outputs.items()})
    verify(name, history, snapshots)


@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize('case', ('boundary', 'random'))
def test_double(name, case):
    data, = frames(name, case, np.float64)
    actual = numpy_ref.run(scene(name, np.float64)[1], data)
    check(name, data, {key: getattr(actual, key) for key in WRITES})


@pytest.mark.simulator
def test_empty():
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    model = scene('pendula')[1]
    data, = frames('pendula', 'empty')
    plan = contact_assemble.build_resident(model)
    assert not contact_assemble.build(model).steps
    arrays = simulate(model, data, plan)
    for key, value in plan.outputs.items():
        np.testing.assert_array_equal(arrays[value], 0 if key == 'ncon' else getattr(data, key))


@pytest.mark.simulator
def test_family_split(monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    source, _ = scene('boxstack')
    model = loader.put_model(source)
    part = contact_assemble._part

    def separate(model, group, stages, *args, **kwargs):
        if len(stages) > 1:
            raise _conv.CapacityError('force family split')
        return part(model, group, stages, *args, **kwargs)

    monkeypatch.setattr(contact_assemble, '_part', separate)
    plan = contact_assemble.build_resident(model)
    assert len(plan.steps) == 4 and not set(plan.inputs).intersection(contact_assemble._CAND)
    data, = frames('boxstack', 'boundary')
    arrays = simulate(model, data, plan)
    got = {key: arrays[value] for key, value in plan.outputs.items()}
    check('boxstack', data, got)
    assert set(map(tuple, got['contact_geom'][got['contact_cand'] >= 0])) == {(0, 1), (1, 2)}
