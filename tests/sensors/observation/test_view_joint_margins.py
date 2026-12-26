"""Exercise the same runtime observation requests at both NKI levels."""

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.sensors.observation.view_joint_margins.reference import run
from neuron_sim.sensors.observation.view_joint_margins.reference import run as reference
from neuron_sim.types import make_data_class
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources

State = make_data_class(('qpos', 'qvel'))


@pytest.fixture(params=[np.float32, np.float64])
def model(request):
    source = mujoco.MjModel.from_xml_string('''
    <mujoco><compiler angle="radian"/><worldbody>
      <body><freejoint/><geom size=".1"/></body>
      <body><joint type="ball"/><geom size=".1"/></body>
      <body><joint type="hinge" range="-1 2"/><geom size=".1"/></body>
      <body><joint type="slide" range="-3 1"/><geom size=".1"/></body>
      <body><joint type="slide" range="-2 1"/><geom size=".1"/></body>
      <body><joint type="hinge" range="-1 3"/><geom size=".1"/></body>
      <body><joint limited="false" range="-1 1"/><geom size=".1"/></body>
    </worldbody></mujoco>''')
    source.jnt_range[4, 1] = np.inf
    source.jnt_range[5, 0] = -np.inf
    return loader.put_model(source).cast(request.param)


def batch(model, count):
    qpos = np.full((count, model.nq), 41, model.dtype)
    qvel = np.full((count, model.nv), -53, model.dtype)
    qpos[:, 11:] = [0.5, -2, -3, 4, 7]
    qvel[:, 9:] = [4, -3, 6, -2, -10]
    return State(count, model.dtype, qpos, qvel), np.full(count, 0.5, model.dtype)


def test_mixed_addresses_and_sides(model):
    data, horizon = batch(model, 1)
    before = [array.copy() for array in (data.qpos, data.qvel, horizon, model.jnt_range)]
    result = run(model, data, horizon)
    for field in (result.margin, result.approach_speed, result.predicted_qpos):
        assert field.dtype == model.dtype
    assert result.valid.dtype == result.predicted_violation.dtype == np.bool_
    np.testing.assert_array_equal(result.valid, [[[1, 1], [1, 1], [1, 0], [0, 1], [0, 0]]])
    np.testing.assert_array_equal(result.margin, [[[1.5, 1.5], [1, 3], [-1, np.inf], [np.inf, -1], [np.inf, np.inf]]])
    np.testing.assert_array_equal(result.approach_speed, [[[-4, 4], [3, -3], [-6, 0], [0, -2], [0, 0]]])
    np.testing.assert_array_equal(result.predicted_qpos, [[2.5, -3.5, 0, 3, 2]])
    np.testing.assert_array_equal(result.predicted_violation, [[[0, 1], [1, 0], [0, 0], [0, 0], [0, 0]]])
    for field in result:
        field.fill(0)
    for original, current in zip(before, (data.qpos, data.qvel, horizon, model.jnt_range), strict=True):
        np.testing.assert_array_equal(current, original)


def test_zero_horizon_stationary_and_endpoints(model):
    data, horizon = batch(model, 3)
    horizon[0] = 0
    data.qvel[1] = 0
    data.qpos[2, 11:13] = [-1, 1]
    data.qvel[2, 9:11] = [6, -8]
    result = run(model, data, horizon)
    np.testing.assert_array_equal(result.predicted_qpos[:2], data.qpos[:2, 11:])
    np.testing.assert_array_equal(result.predicted_violation[:2], [[[0, 0], [0, 0], [1, 0], [0, 1], [0, 0]]] * 2)
    np.testing.assert_array_equal(result.approach_speed[1], 0)
    np.testing.assert_array_equal(result.margin[2, :2], [[0, 3], [4, 0]])
    np.testing.assert_array_equal(result.predicted_qpos[2, :2], [2, -3])
    assert not result.predicted_violation[2].any()


@pytest.mark.parametrize('count', [1, 7, 129])
def test_batch_reference(model, count):
    data, horizon = batch(model, count)
    for row in range(count):
        data.qpos[row, 11] = (row - 64) / 32 + 1 / 128
        data.qvel[row, 9] = row % 7 - 3
        horizon[row] = (row % 5) / 4
    result = run(model, data, horizon, joint_ids=[2])
    assert result.predicted_qpos.shape == (count, 1)
    for row in range(count):
        position = float(data.qpos[row, 11])
        speed = float(data.qvel[row, 9])
        end = position + speed * float(horizon[row])
        np.testing.assert_array_equal(result.margin[row, 0], [position + 1, 2 - position])
        np.testing.assert_array_equal(result.approach_speed[row, 0], [-speed, speed])
        assert result.predicted_qpos[row, 0] == end
        np.testing.assert_array_equal(result.predicted_violation[row, 0], [end < -1, end > 2])


def test_reordered_repeated_selection(model):
    data, horizon = batch(model, 129)
    horizon[[128, 0, 127]] = [1, 0, 0.25]
    data.qpos[127, 12] = 0
    data.qvel[128, 9] = -5
    result = run(model, data, horizon, env_ids=[128, 0, 127, 128], joint_ids=[3, 2, 3])
    expected = [[-5, -4.5, -5], [-2, 0.5, -2], [-0.75, 1.5, -0.75], [-5, -4.5, -5]]
    np.testing.assert_array_equal(result.predicted_qpos, expected)
    np.testing.assert_array_equal(result.predicted_violation[..., 0], [[1] * 3, [0] * 3, [0] * 3, [1] * 3])
    assert not result.predicted_violation[..., 1].any()


def test_fractional_reference(model):
    data, horizon = batch(model, 129)
    rng = np.random.default_rng(27)
    data.qpos[:, 11] = rng.uniform(-3, 3, data.nenv)
    data.qvel[:, 9] = rng.uniform(-5, 5, data.nenv)
    horizon[:] = rng.uniform(0, 1, data.nenv)
    result = run(model, data, horizon, joint_ids=[2])
    position = data.qpos[:, 11].astype(np.float64)
    speed = data.qvel[:, 9].astype(np.float64)
    end = position + speed * horizon
    expected = np.column_stack((position + 1, 2 - position, end))
    observed = np.column_stack((result.margin[:, 0], result.predicted_qpos))
    if model.dtype == np.float32:
        bound = 16 * np.finfo(np.float32).eps * (np.abs(expected) + 1)
        ratios = (np.abs(observed - expected) / bound).max(axis=0)
        assert np.all(ratios <= 1)
        near = np.abs(end[:, None] - [-1, 2]) < 16 * np.finfo(np.float32).eps * np.array([2, 3])
        assert not near.any()
    else:
        np.testing.assert_array_equal(observed, expected)
    np.testing.assert_array_equal(result.approach_speed[:, 0], np.column_stack((-speed, speed)))
    np.testing.assert_array_equal(result.predicted_violation[:, 0], np.column_stack((end < -1, end > 2)))


@pytest.mark.parametrize('envs,joints,shape', [([], None, (0, 5)), (None, [], (3, 0)), ([], [], (0, 0))])
def test_empty_selection(model, envs, joints, shape):
    result = run(model, *batch(model, 3), env_ids=envs, joint_ids=joints)
    assert result.predicted_qpos.shape == shape
    for field in (result.valid, result.margin, result.approach_speed, result.predicted_violation):
        assert field.shape == (*shape, 2)


@pytest.mark.parametrize('selection,error', [
    ({'joint_ids': [2, 0]}, ValueError), ({'joint_ids': [1]}, ValueError),
    ({'joint_ids': [-1]}, IndexError), ({'joint_ids': [7]}, IndexError),
    ({'env_ids': [-1]}, IndexError), ({'env_ids': [3]}, IndexError),
    ({'joint_ids': [2.0]}, ValueError), ({'env_ids': [1, False]}, ValueError),
    ({'env_ids': [[1]]}, ValueError), ({'joint_ids': 2}, ValueError),
])
def test_invalid_selection(model, selection, error):
    with pytest.raises(error):
        run(model, *batch(model, 3), **selection)


@pytest.mark.parametrize('values', [[-1, 0], [0, np.nan], [np.inf, 1], [0], [[0], [1]]])
def test_invalid_horizon(model, values):
    data, _ = batch(model, 2)
    with pytest.raises(ValueError, match='horizon'):
        run(model, data, np.array(values, model.dtype))


mixed_model = model
EPS = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def level(request, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv

    original = _conv.Kernel.simulate_batch
    launches = []
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        compiler = compiled_support.fresh()
        compile_neff = compiler._compile_bir_to_neff

        def with_stats(graph, options, inputs):
            flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
            compiled = compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)
            assert compiled.target == 'trn2'
            return compiled

        monkeypatch.setattr(compiler, '_compile_bir_to_neff', with_stats)

    def launch(program, *args):
        launches.append(program)
        assert 0 < program.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            outputs = original(program, *args)
        else:
            folder = tmp_path / str(len(launches))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(program.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            stats = resources(folder)
            assert 0 < stats['sbuf_bytes_per_partition'] <= program.sbuf_peak
        for bits in (outputs[0], outputs[4]):
            assert bits.dtype == np.int32 and np.isin(bits, (0, 1)).all()
        return outputs

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)
    return request.param, launches


def _check(level, program, model, data, horizon, **selection):
    from neuron_sim.sensors.observation.view_joint_margins import kernel as device
    from tests.support import kernel_contract_checks as _testing

    name, launches = level
    before = len(launches)
    expected = reference(model, data, horizon, **selection)
    inputs = (data.qpos, data.qvel, horizon, model.jnt_range, model.jnt_limited)
    snapshots = [array.copy() for array in inputs]
    with _testing.simulator_only() if name == 'nki' else nullcontext():
        actual = device.run(model, data, horizon, kernel=program, **selection)
    assert len(launches) > before and all(item is program for item in launches)
    for array, snapshot in zip(inputs, snapshots, strict=True):
        np.testing.assert_array_equal(array, snapshot)
    for field in expected._fields:
        got, want = getattr(actual, field), getattr(expected, field)
        assert got.shape == want.shape and got.dtype == want.dtype
        if want.dtype == bool:
            np.testing.assert_array_equal(got, want)
            continue
        finite = np.isfinite(want)
        np.testing.assert_array_equal(got[~finite], want[~finite])
        error = np.abs(got[finite].astype(float) - want[finite])
        ratio = error / (EPS * (np.abs(want[finite].astype(float)) + 1))
        assert np.all(ratio <= 1)
    joints = selection.get('joint_ids', [2, 3, 4, 5, 6])
    bounds = model.jnt_range[joints].astype(float)
    distance = np.abs(expected.predicted_qpos[..., None] - bounds)
    near = expected.valid & (distance < EPS * (np.abs(bounds) + 1))
    assert near.sum() <= .01 * near.size
    np.testing.assert_array_equal(actual.approach_speed[~expected.valid], 0)
    return actual


@pytest.mark.parametrize('mixed_model', [np.float32], indirect=True)
@pytest.mark.parametrize('case,count', [('directions', 1), ('stationary', 7), ('tail', 129), ('fractional', 31),
                                        ('endpoints', 128), ('unselected', 129), ('repeat', 7), ('reuse', 13),
                                        ('grouped', 129)])
def test_margins(level, mixed_model, case, count):
    from neuron_sim.sensors.observation.view_joint_margins import kernel as device

    model = mixed_model
    data, horizon = batch(model, count)
    data.qvel[:, 12] = -3
    group = 2 if case == 'grouped' else 1
    program = device.build(model, G=group)
    assert device.build(model, G=group) is program
    selection = {}
    if case == 'stationary':
        horizon[::2] = 0
        data.qvel[1::2] = 0
    elif case in ('tail', 'fractional', 'grouped'):
        rng = np.random.default_rng(127 + count)
        data.qpos[:] = rng.uniform(-5, 5, data.qpos.shape)
        data.qvel[:] = rng.uniform(-9, 9, data.qvel.shape)
        horizon[:] = rng.uniform(0, 2, count)
        selection = dict(joint_ids=[5, 3, 6, 2, 4])
    elif case == 'endpoints':
        data.qvel[0, 12] = -2
        data.qpos[0, 11:13] = [-1, 1]
        data.qvel[0, 9:11] = [6, -8]
        data.qpos[1, 11:13] = [2, -3]
        horizon[1] = 0
    elif case == 'unselected':
        data.qpos[:, 13:] = np.nan
        data.qvel[:, 11:] = np.inf
        horizon[1:127] = np.nan
        data.qvel[128, 9] = -7
        horizon[127] = 0
        selection = dict(env_ids=[128, 0, 127, 128], joint_ids=[3, 2, 3])
    elif case == 'repeat':
        selection = dict(joint_ids=[4, 3, 2, 2, 5, 6, 3, 4, 2])
    elif case == 'reuse':
        _check(level, program, model, data, horizon)
        arrays = dict(model.arrays)
        for field in ('jnt_range', 'jnt_limited', 'jnt_qposadr', 'jnt_dofadr'):
            arrays[field] = arrays[field].copy()
        arrays['jnt_range'][2:4] = [[-4, -.5], [-np.inf, 1.5]]
        arrays['jnt_limited'][6] = True
        arrays['jnt_qposadr'][[2, 3]] = [12, 11]
        arrays['jnt_dofadr'][[3, 4]] = [11, 10]
        model = replace(model, arrays=arrays)
        horizon[:] = np.linspace(.03, .83, count)
        selection = dict(joint_ids=[6, 3, 4, 2, 5])
    result = _check(level, program, model, data, horizon, **selection)
    if case == 'directions':
        np.testing.assert_array_equal(result.approach_speed[0, :2], [[-4, 4], [3, -3]])
        np.testing.assert_array_equal(result.predicted_violation[0, :2], [[False, True], [True, False]])
    if case == 'endpoints':
        assert not result.predicted_violation[:2, :2].any()
        np.testing.assert_array_equal(result.margin[0, :2], [[0, 3], [4, 0]])


@pytest.mark.simulator
@pytest.mark.parametrize('mixed_model', [np.float32], indirect=True)
def test_selection_validation(mixed_model):
    from neuron_sim.sensors.observation.view_joint_margins import kernel as device

    data, horizon = batch(mixed_model, 7)
    for selection in (dict(env_ids=[]), dict(joint_ids=[])):
        actual = device.run(mixed_model, data, horizon, **selection)
        expected = reference(mixed_model, data, horizon, **selection)
        for got, want in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(got, want, strict=True)
    for ids, error in (([0], ValueError), ([1], ValueError), ([True], ValueError), ([-1], IndexError)):
        with pytest.raises(error):
            device.run(mixed_model, data, horizon, joint_ids=ids)
    data.qvel[0, 9] = np.nan
    with pytest.raises(ValueError, match='state'):
        device.run(mixed_model, data, horizon)
