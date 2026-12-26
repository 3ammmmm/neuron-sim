"""Exercise the same standalone ledger on NKI and compiler-side trn2 simulation."""

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.sensors.observation.joint_work_ledger.reference import joint_work_ledger
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


def _scene(size, reverse=False):
    first, second = ('ball', 'hinge') if reverse else ('hinge', 'ball')
    source = mujoco.MjModel.from_xml_string(f"""
    <mujoco><worldbody>
      <body><freejoint/><geom size=".1"/></body>
      <body pos="2 0 0"><joint type="{first}"/><geom size=".1"/>
        <body pos=".5 0 0"><joint type="{second}"/><geom size=".1" pos=".25 0 0"/></body>
      </body>
      <body><joint type="slide"/><geom size=".1"/></body>
    </worldbody></mujoco>""")
    model = loader.put_model(source).cast(np.float32)
    sample = mujoco.MjData(source)
    mujoco.mj_forward(source, sample)
    data = loader.put_data(source, [sample] * size, model, dtype=np.float32)
    rng = np.random.default_rng(172 + size)
    for name in ('qvel', 'qfrc_actuator', 'qfrc_passive', 'qfrc_applied'):
        getattr(data, name)[:] = rng.uniform(-1, 1, data.qvel.shape)
    return model, data


@pytest.fixture(params=['nki', 'trn2'])
def level(request, monkeypatch, tmp_path):
    from neuron_sim.runtime import conv as _conv
    launches = []
    simulate = _conv.Kernel.simulate_batch
    if request.param == 'trn2':
        compiler = compiled_support.fresh()
        compile_neff = compiler._compile_bir_to_neff

        def collect(graph, options, inputs):
            flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
            compiled = compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)
            assert compiled.target == 'trn2'
            return compiled

        monkeypatch.setattr(compiler, '_compile_bir_to_neff', collect)

    def launch(kernel, *args):
        assert kernel.writes == ('power', 'positive', 'negative', 'net', 'final_positive', 'final_negative',
                                 'final_net', 'final_valid')
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            outputs = simulate(kernel, *args)
        else:
            folder = tmp_path / str(len(launches))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            stats = resources(folder)
            assert stats['instructions'] == kernel.instructions
            assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
        launches.append((kernel, tuple(field.copy() for field in outputs)))
        return outputs

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)
    return launches


def _check(level, model, data, dt, **options):
    from neuron_sim.sensors.observation.joint_work_ledger import kernel as device
    history = options.get('state', ())
    inputs = [getattr(data, name) for name in device.BINDING.reads[:8]] + list(history)
    original = [field.copy() for field in inputs]
    expected = joint_work_ledger(model, data, dt, **options)
    before = len(level)
    kernel = device.build(model)
    actual = device.joint_work_ledger(model, data, dt, **options)
    assert len(level) - before == (data.nenv + 127) // 128
    assert all(leaf is kernel for leaf, _ in level[before:])
    fields = (actual.power, *actual.state, *actual.final, actual.final_valid)
    for index, field in enumerate(fields):
        raw = np.concatenate([outputs[index] for _, outputs in level[before:]])
        np.testing.assert_array_equal(raw.reshape(-1, *field.shape[1:])[:data.nenv], field)
    for field, old in zip(inputs, original, strict=True):
        np.testing.assert_array_equal(field, old)
    assert actual._fields == expected._fields
    assert actual.state._fields == actual.final._fields == expected.state._fields
    np.testing.assert_array_equal(actual.final_valid, expected.final_valid, strict=True)
    maximum = 0.
    for result, target in zip((actual.power, *actual.state, *actual.final),
                              (expected.power, *expected.state, *expected.final), strict=True):
        assert result.shape == target.shape and result.dtype == target.dtype == np.float32
        exact = (target == 0) | ~np.isfinite(target)
        np.testing.assert_array_equal(result[exact], target[exact])
        ref = target[~exact].astype(np.float64)
        ratio = abs(result[~exact] - ref) / (16 * np.finfo(np.float32).eps * (abs(ref) + 1))
        assert np.all(ratio <= 1), ratio.max()
        maximum = max(maximum, ratio.max(initial=0.))
    return actual


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('size', [1, 7, 129])
def test_batch(level, size):
    model, data = _scene(size)
    rows = np.arange(size)
    _check(level, model, data, (rows + 1) / 256, valid=rows % 3 != 1, done=rows % 5 == 3, reset_ids=[0])


@pytest.mark.simulator
@pytest.mark.compiled
def test_switch_and_commit(level):
    model, data = _scene(7)
    first = _check(level, model, data, .25)
    data.qvel[:] *= -1
    data.qvel[2:4] = np.nan
    valid = np.array([True, True, False, False, True, True, True])
    done = np.array([True, False, True, True, True, False, False])
    second = _check(level, model, data, np.where(valid, .125, np.nan), state=first.state,
                    valid=valid, done=done, reset_ids=[1, 2, 4, 4])
    for old, current in zip(first.state, second.state, strict=True):
        np.testing.assert_array_equal(current[3], old[3])
        assert not current[[0, 1, 2, 4]].any()
        assert not np.shares_memory(current, old)
    np.testing.assert_array_equal(second.power[valid], -first.power[valid])
    _check(level, model, data, 0., state=second.state, valid=valid, done=valid)


@pytest.mark.simulator
@pytest.mark.compiled
def test_same_build_new_routing(level):
    from neuron_sim.sensors.observation.joint_work_ledger import kernel as device
    model, data = _scene(7)
    other, changed = _scene(7, reverse=True)
    assert device.build(model) is device.build(other)
    assert not np.array_equal(model.jnt_dofadr, other.jnt_dofadr)
    first = _check(level, model, data, .5)
    second = _check(level, other, changed, .25, state=first.state)
    assert not np.array_equal(first.power[:, 1], second.power[:, 1])


@pytest.mark.simulator
@pytest.mark.compiled
def test_cancellation(level):
    model, data = _scene(1)
    data.qvel[:] = 1
    data.qfrc_actuator[:] = data.qfrc_passive[:] = data.qfrc_applied[:] = 0
    data.qfrc_actuator[0, :3] = [5, -7, 3]
    data.qfrc_passive[0, 0] = -1
    result = _check(level, model, data, .5, done=[True])
    np.testing.assert_array_equal(result.final.positive[0, 0], [.5, 0, 0, 0])
    np.testing.assert_array_equal(result.final.negative[0, 0], [0, -.5, 0, 0])


@pytest.mark.simulator
@pytest.mark.compiled
def test_body_wrench(level):
    model, data = _scene(7)
    data.xfrc_applied[:, 0] = 100
    data.xfrc_applied[:, 3] = [0, 4, 0, 1, -2, 3]
    data.xfrc_applied[1, 1] = [-1, 2, 3, 0, 1, 0]
    _check(level, model, data, .375, done=np.arange(7) % 2 == 0)


@pytest.mark.simulator
@pytest.mark.compiled
def test_invalid_reset_only(level):
    from neuron_sim.sensors.observation.joint_work_ledger import kernel as device
    source = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><joint/><geom size=".1"/></body></worldbody></mujoco>')
    model = loader.put_model(source).cast(np.float32)
    data = loader.make_data(model, 7, np.float32)
    data.qvel[:] = np.nan
    seed = np.arange(1, 29, dtype=np.float32).reshape(7, 1, 4)
    state = device.JointWork(seed, -2 * seed, -seed)
    result = _check(level, model, data, np.nan, state=state, valid=np.zeros(7, bool), done=np.ones(7, bool),
                    reset_ids=[1, 6])
    for old, current in zip(state, result.state, strict=True):
        kept = old.copy()
        kept[[1, 6]] = 0
        np.testing.assert_array_equal(current.view(np.uint32), kept.view(np.uint32))


@pytest.fixture(params=[np.float32, np.float64])
def batch(request):
    source = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <body><freejoint/><geom size=".125"/></body>
      <body><joint type="hinge"/><geom size=".125"/></body>
      <body><joint type="ball"/><geom size=".125" pos=".5 0 0"/></body>
      <body><joint type="slide"/><geom size=".125"/></body>
    </worldbody></mujoco>""")
    return source, loader.put_model(source).cast(request.param), request.param


def _scalar(data, dt, valid, done, reset_ids, history):
    power = np.zeros((data.nenv, 4, 4))
    final = np.zeros_like(history)
    for row in range(data.nenv):
        if valid[row]:
            for joint, dofs in enumerate((range(6), [6], range(7, 10), [10])):
                for dof in dofs:
                    velocity = float(data.qvel[row, dof])
                    for index, force in enumerate((data.qfrc_actuator, data.qfrc_passive, data.qfrc_applied)):
                        term = float(force[row, dof]) * velocity
                        power[row, joint, index] += term
                        power[row, joint, 3] += term
                for index, watts in enumerate(power[row, joint]):
                    work = watts * float(dt[row])
                    history[0 if work > 0 else 1, row, joint, index] += work
                    history[2, row, joint, index] += work
            if done[row]:
                final[:, row] = history[:, row]
                history[:, row] = 0
        if row in reset_ids:
            history[:, row] = 0
    return power, final


@pytest.mark.parametrize("size", [1, 7, 129])
def test_three_frames(batch, size):
    _, model, dtype = batch
    data = loader.make_data(model, size, dtype)
    rng = np.random.default_rng(72)
    rows = np.arange(size)
    history = np.zeros((3, size, 4, 4))
    state = None
    for frame in range(3):
        valid = (rows + frame) % 5 != 4
        done = (rows + frame) % 7 == 3
        if size == 129 and frame == 2:
            done[128] = True
        reset_ids = [1, size - 2] if frame == 1 and size > 1 else []
        dt = ((rows % 9 + frame + 1) / 64).astype(dtype)
        dt[~valid] = np.nan
        for field in (data.qvel, data.qfrc_actuator, data.qfrc_passive, data.qfrc_applied):
            field[:] = rng.integers(-16, 17, field.shape) / 8
            field[~valid] = np.nan
        expected, final = _scalar(data, dt, valid, done, reset_ids, history)
        result = joint_work_ledger(model, data, dt, state=state, valid=valid, done=done, reset_ids=reset_ids)
        np.testing.assert_array_equal(result.final_valid, valid & done, strict=True)
        for actual, reference in ((result.power, expected), (result.state, history), (result.final, final)):
            np.testing.assert_array_equal(np.asarray(actual), reference.astype(dtype), strict=True)
        np.testing.assert_array_equal(result.power[..., 3], result.power[..., :3].sum(axis=-1))
        for work in (result.state, result.final):
            np.testing.assert_array_equal(work.positive + work.negative, work.net)
            np.testing.assert_array_equal(work.net[..., :3].sum(axis=-1), work.net[..., 3])
            for field in work:
                field.flags.writeable = False
        state = result.state


def test_zero_velocity(batch):
    _, model, dtype = batch
    data = loader.make_data(model, 1, dtype)
    data.qfrc_actuator.fill(3)
    data.qfrc_passive.fill(-1)
    data.qfrc_applied.fill(8)
    result = joint_work_ledger(model, data, 1)
    for field in (result.power, *result.state):
        np.testing.assert_array_equal(field, 0)


def test_reverse_and_cancel(batch):
    _, model, dtype = batch
    data = loader.make_data(model, 1, dtype)
    data.qvel[0, 7:10] = [2, -3, 1]
    data.qfrc_actuator[0, 7:10] = [4, 1, 1]
    data.qfrc_passive[0, 8] = 3
    data.qfrc_applied[0, 9] = 3
    first = joint_work_ledger(model, data, .5)
    np.testing.assert_array_equal(first.power[0, 2], [6, -9, 3, 0])
    data.qvel[:] *= -1
    second = joint_work_ledger(model, data, .25, state=first.state, done=[True])
    np.testing.assert_array_equal(second.final.positive[0, 2], [3, 2.25, 1.5, 0])
    np.testing.assert_array_equal(second.final.negative[0, 2], [-1.5, -4.5, -.75, 0])
    np.testing.assert_array_equal(second.final.net[0, 2], [1.5, -2.25, .75, 0])
    np.testing.assert_array_equal(second.state, 0)
    np.testing.assert_array_equal(first.state.net[0, 2], [3, -4.5, 1.5, 0])


def test_cartesian_and_generalized_load(batch):
    source, model, dtype = batch
    sample = mujoco.MjData(source)
    mujoco.mj_forward(source, sample)
    sample.qvel[:] = np.arange(1, 12)
    sample.qfrc_applied[7] = 2
    sample.xfrc_applied[0] = 100
    sample.xfrc_applied[3] = [0, 4, 0, 1, -2, 3]
    data = loader.put_data(source, [sample, sample], model, dtype=dtype)
    for name in ("qvel", "qfrc_actuator", "qfrc_passive", "qfrc_applied", "xfrc_applied"):
        getattr(data, name).flags.writeable = False
    forces = sample.qfrc_applied.copy()
    wrench = sample.xfrc_applied[3]
    mujoco.mj_applyFT(source, sample, wrench[:3], wrench[3:], sample.xipos[3], 3, forces)
    expected = sum(forces[dof] * sample.qvel[dof] for dof in range(7, 10))
    assert expected == 56
    result = joint_work_ledger(model, data, .5, valid=[False, True])
    np.testing.assert_array_equal(result.power[..., 2], [[0] * 4, [0, 0, expected, 0]])
    np.testing.assert_array_equal(result.state.net[1, 2, 2], expected / 2)


def test_reset_only_selected_history(batch):
    _, model, dtype = batch
    data = loader.make_data(model, 129, dtype)
    data.qvel.fill(1)
    data.qfrc_passive[:] = np.arange(1, 130)[:, None]
    old = joint_work_ledger(model, data, .25).state
    old.negative.fill(-0.0)
    original = np.array(old)
    result = joint_work_ledger(model, data, np.nan, state=old, valid=np.zeros(129, bool),
                               done=np.ones(129, bool), reset_ids=[128, 0])
    np.testing.assert_array_equal(result.final_valid, False)
    np.testing.assert_array_equal(result.final, 0)
    for before, after in zip(old, result.state, strict=True):
        assert not np.shares_memory(before, after)
        assert before[1:128].tobytes() == after[1:128].tobytes()
        np.testing.assert_array_equal(after[[128, 0]], 0)
    np.testing.assert_array_equal(old, original)


@pytest.mark.parametrize("options, error", [
    ({"dt": -1}, ValueError), ({"dt": np.inf}, ValueError), ({"dt": [1, 2]}, ValueError),
    ({"dt": 1, "valid": [1]}, ValueError), ({"dt": 1, "done": [True, False]}, ValueError),
    ({"dt": 1, "reset_ids": [-1]}, IndexError), ({"dt": 1, "reset_ids": [1]}, IndexError),
])
def test_invalid_request(batch, options, error):
    _, model, dtype = batch
    with pytest.raises(error):
        joint_work_ledger(model, loader.make_data(model, 1, dtype), **options)
