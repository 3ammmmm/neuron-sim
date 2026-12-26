"""Independent point Jacobian and virtual-work checks on a mixed forest, then the kernel against the reference.

The kernel cases run one mixed forest with independent world loads at both device execution levels.
"""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.coupling.exchange.coupling_generalized_load.static import BINDING, Projection
from neuron_sim.rigid.core.com_pos import reference as com_pos
from neuron_sim.rigid.core.kinematics import reference as kinematics
from neuron_sim.coupling.exchange.coupling_generalized_load import reference as projection
from neuron_sim.coupling.exchange.coupling_generalized_load import reference as numpy_ref

XML = '''<mujoco><default><geom size=".05" mass="1" pos=".1 -.1 .05"/></default>
<worldbody>
  <body name="base"><freejoint/><geom/></body>
  <body name="hinge" pos="1 0 0"><joint axis="1 2 3"/><geom/>
    <body name="slide" pos="0 .4 0"><joint type="slide" axis="2 -1 1"/><geom/>
      <body name="tool" pos="0 0 .3"><geom/></body>
    </body>
    <body name="branch" pos=".3 0 0"><joint axis="0 1 1"/><geom/></body>
  </body>
  <body name="support" pos="0 0 -1"><geom/></body>
</worldbody></mujoco>'''
PATHS = {'base': range(6), 'hinge': [6], 'slide': [6, 7], 'tool': [6, 7], 'branch': [6, 8], 'support': []}


def _batch(dtype, names, count):
    mjm = mujoco.MjModel.from_xml_string(XML)
    model = loader.put_model(mjm).cast(dtype)
    rng = np.random.default_rng(87)
    frames = [mujoco.MjData(mjm) for _ in range(count)]
    ids = np.array([mjm.body(name).id for name in names], dtype=np.int32)
    bodies = np.stack([rng.permutation(ids) for _ in frames])
    for frame in frames:
        mujoco.mj_integratePos(mjm, frame.qpos, rng.normal(size=mjm.nv), .4)
        frame.qvel[:] = rng.uniform(-1, 1, mjm.nv).astype(dtype)
        frame.qfrc_applied[:] = rng.uniform(1, 2, mjm.nv).astype(dtype)
        mujoco.mj_forward(mjm, frame)
    data = loader.put_data(mjm, frames, model, dtype)
    shape = bodies.shape
    centers = np.stack([frame.xipos[row] for frame, row in zip(frames, bodies, strict=True)])
    inputs = dict(cdof=data.cdof, subtree_com=data.subtree_com, body_id=bodies,
                  source_id=(100003 + np.arange(bodies.size)).reshape(shape),
                  linear_impulse=rng.uniform(-.1, .1, centers.shape).astype(dtype),
                  angular_impulse=rng.uniform(-.1, .1, centers.shape).astype(dtype),
                  reference_point=(centers + rng.uniform(-.5, .5, centers.shape)).astype(dtype),
                  dt=rng.uniform(.04, .2, count).astype(dtype), valid=np.ones(shape, bool),
                  fixed=np.zeros(shape, bool), kinematic=np.zeros(shape, bool))
    return mjm, model, frames, data, inputs


def _reference_check(actual, terms):
    expected = terms.sum(axis=(1, 2))
    bound = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(terms).sum(axis=(1, 2)))
    ratio = np.abs(actual - expected) / bound
    assert np.all(ratio <= 1), ratio.max()


def _reference(mjm, frames, data, inputs, result):
    shape = inputs['body_id'].shape
    projected = np.zeros(shape, bool)
    connected = np.zeros(data.qvel.shape, bool)
    loads = np.zeros((*shape, 6, mjm.nv))
    power = np.zeros((*shape, 6))
    for env, frame in enumerate(frames):
        for slot, body in enumerate(inputs['body_id'][env]):
            index = env, slot
            if not inputs['valid'][index] or inputs['fixed'][index] or inputs['kinematic'][index]:
                continue
            path = PATHS[mjm.body(body).name]
            projected[index] = bool(path)
            connected[env, path] = True
            point = inputs['reference_point'][index].astype(float)
            force = inputs['linear_impulse'][index].astype(float) / inputs['dt'][env]
            torque = inputs['angular_impulse'][index].astype(float) / inputs['dt'][env]
            jac = np.empty((6, mjm.nv))
            mujoco.mj_jac(mjm, frame, jac[:3], jac[3:], point, body)
            loads[index] = jac * np.r_[force, torque][:, None]
            twist = np.empty(6)
            mujoco.mj_objectVelocity(mjm, frame, mujoco.mjtObj.mjOBJ_BODY, body, twist, 0)
            velocity = twist[3:] + np.cross(twist[:3], point - frame.xipos[body])
            power[index] = np.r_[force * velocity, torque * twist[:3]]
    np.testing.assert_array_equal(result.projected, projected, strict=True)
    np.testing.assert_array_equal(result.dof_valid, connected, strict=True)
    for actual, key in [(result.source_body_id, 'body_id'), (result.projected_source_id, 'source_id')]:
        np.testing.assert_array_equal(actual, np.where(projected, inputs[key], -1), strict=True)
    assert result.qfrc_coupling.dtype == data.qvel.dtype
    assert np.all(result.qfrc_coupling[~connected] == 0)
    _reference_check(result.qfrc_coupling, loads)
    _reference_check((result.qfrc_coupling * data.qvel).sum(axis=1), power)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case,names', [
    ('free', ['base']), ('hinge', ['hinge']), ('slide', ['slide']), ('weld', ['tool']),
    ('shared', ['tool', 'branch']), ('eccentric', ['base', 'branch']), ('couple', ['base', 'slide']),
    ('support', ['support']), ('masked', ['base', 'tool', 'branch']), ('zero', ['slide']),
    ('empty', []), ('mixed', list(PATHS)),
])
def test_reference_projection(dtype, case, names):
    count = 129 if case == 'mixed' else 1 if case == 'free' else 7
    mjm, model, frames, data, inputs = _batch(dtype, names, count)
    if case in ('eccentric', 'zero'):
        inputs['angular_impulse'].fill(0)
    if case in ('couple', 'zero'):
        inputs['linear_impulse'].fill(0)
    if case in ('masked', 'mixed'):
        rows = slice(None) if case == 'masked' else slice(1, None, 3)
        inputs['valid'][rows, 0] = False
        inputs['body_id'][rows, 0] = -99
        inputs['fixed'][rows, 1] = True
        inputs['kinematic'][rows, 2] = True
        inputs['linear_impulse'][rows, :3] = np.nan
    assert projection.BINDING is BINDING and tuple(inputs) == BINDING.reads
    assert 'qfrc_applied' not in BINDING.reads + BINDING.writes
    history = data.qfrc_applied.copy()
    for array in inputs.values():
        array.flags.writeable = False
    result = projection.run(model, **inputs)
    assert result._fields == BINDING.writes
    _reference(mjm, frames, data, inputs, result)
    np.testing.assert_array_equal(data.qfrc_applied, history)
    if case == 'mixed':
        order = np.random.default_rng(129).permutation(count)
        shuffled = projection.run(model, **{name: value[order] for name, value in inputs.items()})
        for reference, actual in zip(result, shuffled, strict=True):
            np.testing.assert_array_equal(actual, reference[order], strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_interval_and_shift(dtype):
    mjm, model, frames, data, inputs = _batch(dtype, ['base', 'tool', 'branch'], 7)
    inputs['reference_point'].fill(0)
    inputs['linear_impulse'][:] = [.125, -.25, .125]
    inputs['angular_impulse'].fill(0)
    inputs['dt'].fill(.125)
    initial = projection.run(model, **inputs)
    _reference(mjm, frames, data, inputs, initial)
    inputs['dt'] *= 2
    inputs['reference_point'][:] = [1, 0, 0]
    inputs['angular_impulse'][:] = [0, .125, .25]
    shifted = projection.run(model, **inputs)
    _reference(mjm, frames, data, inputs, shifted)
    np.testing.assert_array_equal(shifted.qfrc_coupling[:, :3], initial.qfrc_coupling[:, :3] / 2)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_formal_snapshot_and_cancellation(dtype):
    mjm, model, frames, data, inputs = _batch(dtype, ['slide', 'tool'], 7)
    snapshot = com_pos.run(model, kinematics.run(model, data))
    inputs.update(cdof=snapshot.cdof, subtree_com=snapshot.subtree_com)
    inputs['reference_point'][:, 1] = inputs['reference_point'][:, 0]
    inputs['linear_impulse'][:, 1] = -inputs['linear_impulse'][:, 0]
    inputs['angular_impulse'][:, 1] = -inputs['angular_impulse'][:, 0]
    cancelled = projection.run(model, **inputs)
    _reference(mjm, frames, data, inputs, cancelled)
    assert np.all(cancelled.qfrc_coupling == 0) and cancelled.projected.all()
    inputs['valid'][:, 1] = False
    single = projection.run(model, **inputs)
    _reference(mjm, frames, data, inputs, single)
    assert np.all(single.qfrc_coupling[:, 6] != 0)


@pytest.mark.parametrize('key,value', [('dt', 0), ('dt', -1), ('dt', np.nan), ('dt', np.inf),
                                       ('source_id', -1), ('body_id', 99), ('body_id', 1)])
def test_reject_invalid_interval_or_identity(key, value):
    _, model, _, _, inputs = _batch(np.float64, ['base', 'slide'], 1)
    inputs[key].fill(value)
    with pytest.raises(ValueError):
        projection.run(model, **inputs)


def _compiled(kernel, data, directory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.coupling.exchange.coupling_generalized_load import kernel as device
    from tests.support import compiled

    from tests.support.chip_probe import resources

    compile_bir = compiled._compile_bir_to_neff

    def report(graph, options, inputs):
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_bir(graph, replace(options, neuronx_cc_args=flags), inputs)

    chunks = {name: [] for name in kernel.output_names}
    for batch, args in enumerate(kernel.batches(data)):
        folder = directory / str(batch)
        folder.mkdir()
        with patch.object(compiled, '_compile_bir_to_neff', report):
            neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
        stats = resources(folder)
        assert Path(neff).stat().st_size and 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        for name, raw in zip(kernel.output_names, outputs, strict=True):
            target = getattr(data, name)
            assert raw.dtype == (np.float32 if target.dtype.kind == 'f' else np.int32)
            assert raw.shape[:2] == (128, kernel.G)
            if target.dtype == np.bool_:
                assert np.isin(raw, [0, 1]).all()
            chunks[name].append(raw.reshape(128 * kernel.G, *target.shape[1:]).astype(target.dtype))
    return device.unpack(data.replace(**{name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()}))


@pytest.fixture(scope='module', params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    import nki

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.coupling.exchange.coupling_generalized_load import kernel as device

    with pytest.MonkeyPatch.context() as settings:
        settings.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        settings.setenv('NEURON_LOGICAL_NC_CONFIG', '1')

        def launch(model, inputs, group=1):
            expected = numpy_ref.run(model, **inputs)
            with patch.object(numpy_ref, 'run', side_effect=AssertionError('host fallback')):
                kernel = device.build(model, inputs['body_id'].shape[1], G=group)
                assert device.BINDING is BINDING and kernel.reads == BINDING.reads and kernel.writes == BINDING.writes
                assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
                data = device.pack(model, **inputs)
                if request.param == 'trn2':
                    actual = _compiled(kernel, data, tmp_path_factory.mktemp('projection'))
                else:
                    with patch.object(nki, 'simulate', wraps=nki.simulate) as simulate:
                        actual = device.unpack(kernel.simulate(data))
                        assert simulate.call_count == (data.nenv + 128 * group - 1) // (128 * group)
            return actual, expected

        yield launch


def _kernel_check(actual, expected, rows=slice(None)):
    assert isinstance(actual, Projection)
    for name in BINDING.writes[1:]:
        np.testing.assert_array_equal(getattr(actual, name)[rows], getattr(expected, name)[rows], strict=True)
    value, reference = actual.qfrc_coupling[rows], expected.qfrc_coupling[rows]
    assert value.shape == reference.shape and value.dtype == reference.dtype == np.float32
    inactive = ~expected.dof_valid[rows]
    np.testing.assert_array_equal(value[inactive].view(np.uint32), reference[inactive].view(np.uint32))
    error = abs(value.astype(float) - reference)
    ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(reference.astype(float))))
    assert (ratio <= 1).all(), ('qfrc_coupling', ratio.max())


CASES = ('linear_x', 'linear_y', 'linear_z', 'angular_x', 'angular_y', 'angular_z', 'eccentric', 'pure_couple',
         'zero', 'fixed', 'kinematic', 'invalid', 'mixed_masks', 'shared', 'weld', 'support', 'hinge', 'slide',
         'base', 'branch', 'cancel', 'short_interval', 'long_interval', 'world', 'sparse', 'forest', 'tail')


@pytest.fixture(scope='module')
def mixed(execute):
    mjm, model, frames, state, inputs = _batch(np.float32, list(PATHS), 129)
    original = state.qfrc_applied.copy()
    assert 'qfrc_applied' not in BINDING.reads + BINDING.writes
    owners, valid = inputs['body_id'], inputs['valid']
    linear, angular = inputs['linear_impulse'], inputs['angular_impulse']
    inputs['source_id'] += 2**29
    linear[:6] = angular[:6] = 0
    for axis in range(3):
        linear[axis, :, axis] = np.arange(1, 7) / 16
        angular[axis + 3, :, axis] = -np.arange(1, 7) / 8
    angular[6] = 0
    inputs['reference_point'][6] = [.25, -1, 2]
    linear[7] = 0
    linear[8] = angular[8] = 0
    inputs['fixed'][9] = True
    inputs['dt'][9] = np.finfo(np.float32).smallest_subnormal
    inputs['kinematic'][10] = True
    valid[11] = False
    owners[11] = -99
    inputs['source_id'][11] = -1
    valid[12, 0] = False
    inputs['fixed'][12, 1] = inputs['kinematic'][12, 2] = True
    for array in (linear, angular, inputs['reference_point']):
        array[9:12] = np.nan
        array[12, :3] = np.nan
    for row, names in enumerate((('tool', 'branch'), ('tool',), ('support',), ('hinge',), ('slide',), ('base',),
                                 ('branch',), ('slide', 'tool')), 13):
        valid[row] = np.isin(owners[row], [mjm.body(name).id for name in names])
    first, second = np.flatnonzero(valid[20])
    inputs['reference_point'][20, second] = inputs['reference_point'][20, first]
    for array in (linear, angular):
        array[20, second] = -array[20, first]
    inputs['dt'][21:23] = [.003, 2.5]
    owners[23, 0] = 0
    valid[24:100:2, ::2] = False
    inputs['kinematic'][25:100:3, 1::2] = True
    inputs['source_id'][-1, :] = 2147483647
    inputs['dt'][-1] = .03125
    for array in inputs.values():
        array.flags.writeable = False
    actual, expected = execute(model, inputs)
    np.testing.assert_array_equal(state.qfrc_applied, original)
    return actual, expected, mjm, frames, state, inputs


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_kernel_projection(mixed, case):
    actual, expected = mixed[:2]
    index = CASES.index(case)
    rows = {'tail': slice(128, 129), 'forest': slice(25, 128)}.get(case, slice(index, index + 1))
    _kernel_check(actual, expected, rows)
    if case in ('cancel', 'zero'):
        assert actual.projected[index].any() and actual.dof_valid[index].any()
        np.testing.assert_array_equal(actual.qfrc_coupling[index], 0)


@pytest.mark.simulator
def test_point_jacobian_and_power(mixed):
    actual, _, mjm, frames, state, inputs = mixed
    with patch.dict(PATHS, world=[]):
        _reference(mjm, frames, state, inputs, actual)


@pytest.mark.simulator
@pytest.mark.parametrize('names,count,group', [(['base'], 1, 1), (['tool', 'branch'], 7, 2), ([], 7, 1)])
def test_capacity(execute, names, count, group):
    _, model, _, _, inputs = _batch(np.float32, names, count)
    inputs.update(dt=.087, fixed=False, kinematic=False)
    _kernel_check(*execute(model, inputs, group))


@pytest.mark.simulator
def test_stationary(execute):
    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco><worldbody/></mujoco>')).cast(np.float32)
    _, _, _, _, inputs = _batch(np.float32, ['base'], 1)
    inputs.update(cdof=inputs['cdof'][:, :0], subtree_com=inputs['subtree_com'][:, :1])
    inputs['body_id'].fill(0)
    _kernel_check(*execute(model, inputs))


@pytest.mark.simulator
@pytest.mark.parametrize('key,value', [('dt', 0.), ('dt', np.inf), ('dt', np.nan), ('body_id', 1),
                                       ('body_id', -1), ('source_id', -1), ('source_id', 2**31)])
def test_nki_invalid_snapshot(key, value):
    from neuron_sim.coupling.exchange.coupling_generalized_load import kernel as device

    _, model, _, _, inputs = _batch(np.float32, ['base', 'tool'], 1)
    inputs[key].fill(value)
    with pytest.raises(ValueError):
        device.pack(model, **inputs)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['reverse_arm', 'drop_slot', 'double_slot'])
def test_nki_mutation(monkeypatch, fault):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.coupling.exchange.coupling_generalized_load import kernel as device

    _, model, _, _, inputs = _batch(np.float32, ['tool', 'branch'], 7)
    expected = numpy_ref.run(model, **inputs)
    if fault == 'reverse_arm':
        cross = device._math.emit_cross
        monkeypatch.setattr(device._math, 'emit_cross', lambda cx, arm, impulse: cross(cx, impulse, arm))
    else:
        issue = _conv.Context.issue

        def mutate(cx, op, dst, left, right=None):
            if op == 'add' and dst == left and dst.shape == (1, 1) and right.first == 1:
                if fault == 'drop_slot':
                    return
                issue(cx, op, dst, left, right)
            issue(cx, op, dst, left, right)

        monkeypatch.setattr(_conv.Context, 'issue', mutate)
    actual = device.run(model, **inputs)
    with pytest.raises(AssertionError, match='qfrc_coupling'):
        _kernel_check(actual, expected)
