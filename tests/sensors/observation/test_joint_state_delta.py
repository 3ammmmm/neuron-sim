"""Independent state binding, simulated directly and after trn2 lowering."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.sensors.observation.joint_state_delta.reference import joint_state_delta
from neuron_sim.sensors.observation.joint_state_delta.reference import joint_state_delta as reference
from tests.support import compiled
from tests.support.chip_probe import resources


def _compiled(program, data, folder):
    from neuron_sim.runtime import conv as _conv
    compile_trn2 = compiled.namespace()['compile_trn2']
    lower = compile_trn2.__globals__['_compile_bir_to_neff']

    def report(graph, options, inputs):
        args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return lower(graph, replace(options, neuronx_cc_args=args), inputs)

    chunks = []
    for batch, inputs in enumerate(program.batches(data)):
        path = folder / str(batch)
        path.mkdir()
        with patch.dict(compile_trn2.__globals__, _compile_bir_to_neff=report):
            neff, outputs = compile_trn2(program.function, *inputs, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        metrics = resources(path)
        assert 0 < metrics['sbuf_bytes_per_partition'] <= program.sbuf_peak <= _conv.CAPACITY
        assert metrics['instructions']['DMA'] == program.instructions['DMA']
        chunks.append(outputs)
    return tuple(np.concatenate(parts).reshape(-1, parts[0].shape[-1])[:data.nenv]
                 for parts in zip(*chunks, strict=True))


def _model(shuffled=False):
    return SimpleNamespace(njnt=4, nq=13, nv=11, jnt_type=np.arange(4, dtype=np.int32),
                           jnt_qposadr=np.array([1, 8, 0, 12] if shuffled else [0, 7, 11, 12]),
                           jnt_dofadr=np.array([4, 1, 10, 0] if shuffled else [0, 6, 9, 10]))


def _inputs(case, count):
    model = _model(case in ('addresses', 'dynamic'))
    rng = np.random.default_rng(153)
    start, end = rng.normal(size=(2, count, model.nq)).astype('f')
    prior = rng.normal(size=(count, model.nv)).astype('f')
    duration = np.linspace(.25, 1.75, count, dtype='f')
    ids = joint_id = None
    if case == 'addresses':
        start[:] = [1, 2, 3, 4, 1, 0, 0, 0, 1, 0, 0, 0, 5]
        end[:] = [-1, 3, 5, 7, 0, 1, 0, 0, 0, 0, 0, 1, 9]
        duration = 2.
        prior = None
    if case == 'cover':
        end[:] = start
        end[:, 3:7] *= -1
        end[:, 7:11] *= -2
        end[:, 12] -= 4 * np.pi
    if case == 'half':
        start[:, 7:11] = [1, 0, 0, 0]
        end[:, 7:11] = [[0, -1, 1, 0], [0, 1, -1, 0], [0, 1, -2, 1], [0, 1, 0, -3]]
    if case == 'near':
        angle = np.array([1e-7, np.pi - 1e-4, np.pi + 1e-4, 2*np.pi - .25])
        start[:, 7:11] = [0, 1, 0, 0]
        end[:, 7:11] = np.stack((np.zeros(4), np.cos(angle/2), np.zeros(4), np.sin(angle/2)), axis=1)
        end[1::2, 7:11] *= -3
    if case == 'zero':
        duration[::2] = 0
    if case == 'dynamic':
        joint_id = np.arange(count) % 4
    if case in ('tail', 'empty'):
        ids = [128, 0, 127, 3, 3] if case == 'tail' else []
        inactive = ~np.isin(np.arange(count), ids)
        end[inactive] = np.nan
        duration[inactive] = np.nan
        prior[inactive, 2] = np.inf
        start[inactive, 0] = -0.
    for array in (start, end, prior, duration):
        if isinstance(array, np.ndarray):
            array.flags.writeable = False
    return model, start, end, duration, dict(qvel0=prior, env_ids=ids), joint_id


def _expected(model, start, end, duration, options, joint_id):
    expected = reference(model, start, end, duration, **options)
    selected = np.ones(len(start), bool)
    if options['env_ids'] is not None:
        selected = np.isin(np.arange(len(start)), options['env_ids'])
    active = [np.broadcast_to(selected[:, None], array.shape).copy() for array in expected]
    if joint_id is not None:
        for index, (pos, dof) in enumerate(zip(model.jnt_qposadr, model.jnt_dofadr, strict=True)):
            for mask in active[:2]:
                mask[joint_id != index, dof:dof + (6, 3, 1, 1)[index]] = False
            active[2][joint_id != index, pos:pos + (7, 4, 1, 1)[index]] = False
        for mask, output, initial in zip(active, expected, (np.zeros_like(expected[0]), options['qvel0'], start),
                                         strict=True):
            output[~mask] = initial[~mask]
    active[1][np.broadcast_to(duration, (len(start),)) == 0] = False
    return expected, active


def _kernel_check(name, actual, want, active, terms=None):
    assert actual.dtype == want.dtype == np.float32 and actual.shape == want.shape
    np.testing.assert_array_equal(actual[~active].view('I'), want[~active].view('I'))
    error = abs(actual[active].astype(float) - want[active])
    scale = abs(want[active].astype(float)) if terms is None else terms[active]
    ratio = error / (16 * np.finfo(np.float32).eps * (1 + scale))
    assert (ratio <= 1).all(), ratio.max()


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count', [('addresses', 1), ('mixed', 129), ('cover', 7), ('near', 4), ('half', 4),
                                        ('zero', 9), ('dynamic', 17), ('tail', 129), ('empty', 7)])
def test_delta(level, case, count, tmp_path):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.sensors.observation.joint_state_delta import kernel
    model, start, end, duration, options, joint_id = _inputs(case, count)
    expected, active = _expected(model, start, end, duration, options, joint_id)
    if case == 'addresses':
        _kernel_check('analytic', expected[0], np.array([[4, 0, 0, np.pi, 1, 2, 3, np.pi, 0, 0, -2]], 'f'), active[0])
    data = kernel.bind(model, start, end, duration, **options, joint_id=joint_id)
    if case == 'dynamic':
        tables = data.joints.copy()
        reverse = np.arange(count) % 8 >= 4
        tables[reverse] = tables[reverse, ::-1]
        data = data.replace(joints=tables, joint_id=np.where(reverse, 3-joint_id, joint_id).astype(np.int32))
    program = kernel.build(_model(), G=2 if case == 'dynamic' else 1)
    if level == 'nki':
        with _testing.simulator_only():
            result = program.simulate(data)
        outputs = tuple(getattr(result, name) for name in program.writes)
    else:
        outputs = _compiled(program, data, tmp_path)
    terms = abs(expected[0].astype(float))
    for index, width in ((0, 3), (2, 1), (3, 1)):
        pos, dof = model.jnt_qposadr[index], model.jnt_dofadr[index]
        terms[:, dof:dof + width] = abs(start[:, pos:pos + width].astype(float)) + abs(end[:, pos:pos + width])
    for name, actual, want, mask in zip(program.writes, outputs, expected, active, strict=True):
        _kernel_check(name, actual, want, mask, terms if name == 'delta' else None)


@pytest.mark.simulator
def test_nki_single_hinge():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.sensors.observation.joint_state_delta import kernel
    model = SimpleNamespace(njnt=1, nq=1, nv=1, jnt_type=np.array([3]),
                            jnt_qposadr=np.array([0]), jnt_dofadr=np.array([0]))
    start = np.array([[7.], [-3.]], 'f')
    end = np.array([[-7.], [9.]], 'f')
    with _testing.simulator_only():
        delta, velocity, rebuilt = kernel.joint_state_delta(model, start, end, [2., 0.])
    np.testing.assert_array_equal(delta, end - start)
    np.testing.assert_array_equal(velocity, [[-7.], [0.]])
    np.testing.assert_array_equal(rebuilt, end)


@pytest.mark.simulator
def test_invalid_binding():
    from neuron_sim.sensors.observation.joint_state_delta import kernel
    model = _model()
    start = np.ones((2, model.nq), 'f')
    end = start.copy()
    for name, value in [('dt', -1), ('dt', np.nan), ('joint_id', 4), ('qvel0', start)]:
        with pytest.raises(ValueError):
            kernel.bind(model, start, end, **{'dt': 1, name: value})
    with pytest.raises(IndexError):
        kernel.bind(model, start, end, 1, env_ids=[2])
    end[0, 3:7] = 0
    with pytest.raises(ValueError, match='zero quaternion'):
        kernel.bind(model, start, end, 1)
    model.jnt_dofadr[2] = 6
    with pytest.raises(ValueError, match='overlapping'):
        kernel.bind(model, start, start, 1)


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


@pytest.fixture
def model():
    return mujoco.MjModel.from_xml_string('''
    <mujoco><worldbody>
      <body><freejoint/><geom size=".1"/></body>
      <body><joint type="ball"/><geom size=".1"/></body>
      <body><joint type="slide" range="-1 1"/><joint type="hinge"/><geom size=".1"/></body>
    </worldbody></mujoco>''')


def _reference_check(actual, reference, terms=None):
    scale = np.abs(reference) if terms is None else terms
    ratio = np.abs(actual.astype(np.float64) - reference) / (16 * np.finfo(actual.dtype).eps * (1 + scale))
    assert np.all(ratio <= 1), ratio.max()


@pytest.mark.parametrize('nenv,ids', [(1, None), (7, []), (129, None), (129, [128, 3, 127, 0, 3])])
def test_mixed_replay(model, dtype, nenv, ids):
    rng = np.random.default_rng(530)
    dt = np.linspace(0.25, 1.5, nenv, dtype=dtype)
    start = np.tile(model.qpos0, (nenv, 1))
    end = start.copy()
    for row in range(nenv):
        mujoco.mj_integratePos(model, start[row], rng.normal(size=model.nv), 1.)
        end[row] = start[row]
        mujoco.mj_integratePos(model, end[row], rng.uniform(-1, 1, model.nv), dt[row])
    end[::2, 3:7] *= -1
    start[::3, 7:11] *= -1
    start, end = start.astype(dtype), end.astype(dtype)
    prior = rng.normal(size=(nenv, model.nv)).astype(dtype)
    selected = np.ones(nenv, bool) if ids is None else np.isin(np.arange(nenv), ids)
    start[~selected, 0] = -0.
    end[~selected] = np.nan
    prior[~selected, 0] = np.inf
    dt[~selected] = np.nan
    for array in (start, end, prior, dt):
        array.flags.writeable = False
    delta, velocity, rebuilt = joint_state_delta(model, start, end, dt, qvel0=prior, env_ids=ids)
    for result, original in ((delta, np.zeros_like(prior)), (velocity, prior), (rebuilt, start)):
        assert result.shape == original.shape and result.dtype == dtype
        assert result[~selected].tobytes() == original[~selected].tobytes()
        assert not np.shares_memory(result, original)

    expected = np.empty_like(delta, dtype=np.float64)
    replay = start.astype(np.float64)
    target = end.astype(np.float64)
    for row in np.flatnonzero(selected):
        mujoco.mj_normalizeQuat(model, replay[row])
        mujoco.mj_normalizeQuat(model, target[row])
        mujoco.mj_differentiatePos(model, expected[row], 1., replay[row], target[row])
        mujoco.mj_integratePos(model, replay[row], velocity[row].astype(np.float64), float(dt[row]))
        for quat in (slice(3, 7), slice(7, 11)):
            if target[row, quat] @ start[row, quat] < 0:
                target[row, quat] *= -1
    terms = np.abs(expected[selected])
    linear = [0, 1, 2, 11, 12]
    terms[:, [0, 1, 2, 9, 10]] = np.abs(start[selected][:, linear].astype(float)) + np.abs(target[selected][:, linear])
    _reference_check(delta[selected], expected[selected], terms)
    _reference_check(velocity[selected], expected[selected] / dt[selected, None])
    _reference_check(rebuilt[selected], target[selected])
    _reference_check(rebuilt[selected], replay[selected])


@pytest.mark.parametrize('angle', [0., 1e-7, np.pi - 1e-4, np.pi + 1e-4, 2*np.pi - .25])
def test_local_arc(model, dtype, angle):
    start = np.tile(model.qpos0, (4, 1)).astype(dtype)
    start[:, 7:11] = [0, 1, 0, 0]
    end = start.copy()
    end[:, 7:11] = [0, np.cos(angle/2), 0, np.sin(angle/2)]
    start[1::2, 7:11] *= -2
    end[2:, 7:11] *= -3
    delta, velocity, rebuilt = joint_state_delta(model, start, end, .5)
    arc = angle if angle <= np.pi else angle - 2*np.pi
    expected = np.zeros((4, model.nv))
    expected[:, 7] = arc
    _reference_check(delta, expected)
    _reference_check(velocity, 2 * expected)
    signs = np.array([1, -1, 1, -1])[:, None]
    _reference_check(rebuilt[:, 7:11], signs * [0, np.cos(arc/2), 0, np.sin(arc/2)])


def test_half_turn_and_zero_duration(model, dtype):
    start = np.tile(model.qpos0, (2, 1)).astype(dtype)
    end = start.copy()
    end[:, 3:7] = [[0, 0, -1, 0], [0, 0, 1, 0]]
    end[:, 11] = 1
    delta, velocity, rebuilt = joint_state_delta(model, start, end, [0, 2], qvel0=np.ones((2, model.nv), dtype))
    expected = np.zeros((2, model.nv))
    expected[:, [4, 9]] = [np.pi, 1]
    _reference_check(delta, expected)
    np.testing.assert_array_equal(velocity[0], np.zeros(model.nv, dtype), strict=True)
    _reference_check(velocity[1], expected[1] / 2)
    _reference_check(rebuilt, np.tile(end[1].astype(float), (2, 1)))


def test_independent_addresses(model, dtype):
    model.jnt_qposadr[:] = [1, 8, 0, 12]
    model.jnt_dofadr[:] = [4, 1, 10, 0]
    start = np.array([[1, 2, 3, 4, 1, 0, 0, 0, 1, 0, 0, 0, 5]], dtype=dtype)
    end = np.array([[-1, 3, 5, 7, 0, 1, 0, 0, 0, 0, 0, 1, 9]], dtype=dtype)
    expected = np.array([[4, 0, 0, np.pi, 1, 2, 3, np.pi, 0, 0, -2]])
    delta, velocity, rebuilt = joint_state_delta(model, start, end, 2)
    _reference_check(delta, expected)
    _reference_check(velocity, expected / 2)
    _reference_check(rebuilt, end.astype(float))


def test_hinge_turns_and_quaternion_cover(model, dtype):
    start = model.qpos0[None].astype(dtype)
    start[0, 12] = np.pi - .125
    start[0, 3:7] = [.5, -.5, .5, .5]
    end = start.copy()
    end[0, 12] = -3*np.pi + .125
    end[0, 3:7] *= -1
    delta, velocity, rebuilt = joint_state_delta(model, start, end, 2.)
    expected = np.zeros((1, model.nv))
    expected[0, 10] = float(end[0, 12]) - float(start[0, 12])
    _reference_check(delta, expected)
    _reference_check(velocity, expected / 2)
    np.testing.assert_array_equal(delta[:, :10], 0)
    np.testing.assert_array_equal(rebuilt[:, :12], start[:, :12])
    _reference_check(rebuilt[:, 12], end[:, 12].astype(float))


@pytest.mark.parametrize('field,index,value', [('jnt_type', 2, 99), ('jnt_qposadr', 1, 6),
                                               ('jnt_dofadr', 2, -1), ('jnt_dofadr', 3, 11)])
def test_bad_layout(model, field, index, value):
    getattr(model, field)[index] = value
    with pytest.raises(ValueError):
        joint_state_delta(model, model.qpos0[None], model.qpos0[None], 1)


@pytest.mark.parametrize('bad', ['zero', 'nan', 'inf', 'shape', 'dtype', 'velocity'])
def test_bad_frame(model, bad):
    start = np.tile(model.qpos0, (2, 1))
    end = start.copy()
    prior = np.zeros((2, model.nv))
    if bad == 'zero':
        end[1, 7:11] = 0
    elif bad == 'nan':
        start[1, 0] = np.nan
    elif bad == 'inf':
        end[1, 3] = np.inf
    elif bad == 'shape':
        end = end[:, :-1]
    elif bad == 'dtype':
        end = end.astype(np.float32)
    else:
        prior = prior[:, :-1]
    with pytest.raises(ValueError):
        joint_state_delta(model, start, end, 1, qvel0=prior)


@pytest.mark.parametrize('dt,ids,error', [(-1, None, ValueError), (np.inf, None, ValueError),
                                          (np.nan, None, ValueError),
                                          ([1, 2], None, ValueError), (1, [False], TypeError),
                                          (1, [0.5], TypeError), (1, [-1], IndexError), (1, [1], IndexError)])
def test_bad_request(model, dt, ids, error):
    with pytest.raises(error):
        joint_state_delta(model, model.qpos0[None], model.qpos0[None], dt, env_ids=ids)
