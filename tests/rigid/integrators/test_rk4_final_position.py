"""Replay the step-start position and tangent displacement through the final position kernel."""

import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.types import JointType
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.rk4_final_position.reference import rk4_final_position


@pytest.fixture(scope='module', params=[('zero', 1), ('translation', 7), ('rotation', 129)],
                ids=lambda case: case[0])
def packet(request, tmp_path_factory):
    from tests.support import fixtures as testing
    from neuron_sim.rigid.integrators.rk4_final_position.reference import rk4_final_position

    case, nenv = request.param
    mjm = testing.model('pendula')
    model = loader.put_model(mjm).cast(np.float32)
    start = np.stack([state.qpos for state in testing.states(mjm, nenv, seed=24)]).astype(np.float32)
    increment = np.zeros((nenv, model.nv), dtype=np.float32)
    scale = np.linspace(0.25, 1, nenv, dtype=np.float32)[:, None]
    for kind, pos, dof in zip(model.jnt_type, model.jnt_qposadr, model.jnt_dofadr, strict=True):
        if kind == JointType.FREE:
            if case == 'translation':
                increment[:, dof:dof + 3] = scale * [0.5, -0.125, 0.25]
            pos, dof = pos + 3, dof + 3
        if kind in (JointType.BALL, JointType.FREE):
            start[:, pos:pos + 4] = [0.5, 0.5, 0.5, 0.5]
            if case == 'rotation':
                increment[:, dof:dof + 3] = scale * [0, 0.5, -0.25]

    directory = tmp_path_factory.mktemp(case)
    binary = np.empty(mujoco.mj_sizeModel(mjm), dtype=np.uint8)
    mujoco.mj_saveModel(mjm, buffer=binary)
    np.savez(directory / 'inputs.npz', mjb=binary, qpos=start, increment=increment)
    np.savez(directory / 'reference.npz', qpos=rk4_final_position(model, start, increment))
    return directory


def replay(path, backend, directory):
    import nki

    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as inputs:
        assert set(inputs.files) == {'mjb', 'qpos', 'increment'}
        mjm = mujoco.MjModel.from_binary_path('model.mjb', {'model.mjb': inputs['mjb'].tobytes()})
        start, increment = inputs['qpos'], inputs['increment']
    model = loader.put_model(mjm).cast(np.float32)
    nenv = len(start)
    group = (nenv + 127) // 128
    assert start.shape == (nenv, model.nq) and increment.shape == (nenv, model.nv)
    assert start.dtype == increment.dtype == np.float32
    lanes = np.arange(128 * group) % nenv
    states = np.zeros((128, group, 2, model.nq), dtype=np.float32)
    states[:, :, 0] = start[lanes].reshape(128, group, model.nq)
    delta = increment[lanes].reshape(128, group, 1, model.nv)
    kernel, context = _wrapper(model, group)
    if backend == 'nki':
        with _testing.simulator_only():
            output = nki.simulate(kernel)(states, delta)
    elif backend == 'compiled':
        from tests.support.compiled import compile_trn2

        neff, output = compile_trn2(kernel, states, delta, artifacts_dir=str(directory), simulate_compiled=True)
        size = Path(neff).stat().st_size
        assert size > 0
    else:
        raise ValueError(backend)
    assert output.shape == (128, group, 1, model.nq) and output.dtype == np.float32
    np.savez(directory / 'actual.npz', qpos=output.reshape(-1, model.nq)[:nenv])


@pytest.mark.simulator
@pytest.mark.parametrize('backend', ['nki', pytest.param('compiled', marks=pytest.mark.compiled)])
def test_replay(packet, backend, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    command = ('import sys; from pathlib import Path; '
               'from tests.rigid.integrators.test_rk4_final_position import replay; '
               'replay(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))')
    subprocess.run([sys.executable, '-c', command,
                    str(packet / 'inputs.npz'), backend, str(tmp_path)],
                   cwd=Path(__file__).resolve().parents[3], check=True)
    with np.load(tmp_path / 'actual.npz') as actual, np.load(packet / 'reference.npz') as expected:
        _testing.assert_kernel_fields('integrate_rk4', 'pendula', actual, expected)


def _wrapper(model, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators.rk4_final_position import kernel as _rk4_final_position

    cx = _conv.Context(group)
    positions = cx.temp(2, model.nq)
    increment = cx.temp(1, model.nv)
    result = _rk4_final_position.emit(cx, model, positions.rows(0, 1), increment)
    assert cx.live == 4 * group * (3 * model.nq + model.nv)
    assert cx.peak <= _conv.CAPACITY and cx.instructions['DMA'] == 0
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    output_slot = result.slot

    @nki.jit
    def kernel(states, displacement):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=states)
        nisa.dma_copy(dst=slots[1], src=displacement)
        _conv.execute_ops(slots, ops)
        out = nl.ndarray(shapes[output_slot], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[output_slot])
        return out

    return kernel, cx


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('name,nenv,group', [('actuator', 1, 1), ('pendula', 7, 1),
                                             ('pendula', 129, 2)])
def test_final_position(name, nenv, group, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model('actuator/general_dyntype.xml' if name == 'actuator' else name)
    mjm.opt.timestep = 0.125
    model = loader.put_model(mjm).cast(np.float32)
    states = testing.states(mjm, nenv, seed=139)
    start = np.stack([state.qpos for state in states]).astype(np.float32)
    trial = start.astype(np.float64)
    for position, state in zip(trial, states, strict=True):
        mujoco.mj_integratePos(mjm, position, state.qvel, mjm.opt.timestep)
    trial = trial.astype(np.float32)
    delta = np.random.default_rng(39).uniform(-0.5, 0.5, (nenv, model.nv)).astype(np.float32)
    if nenv > 1:
        delta[::3] = 0
    expected = {'qpos': rk4_final_position(model, start, delta)}
    with pytest.raises(AssertionError, match='qpos:'):
        wrong = {'qpos': rk4_final_position(model, trial, delta)}
        _testing.assert_kernel_fields('integrate_rk4', name, wrong, expected)
    lanes = np.arange(128 * group) % nenv
    inputs = (np.stack((start, trial), axis=1)[lanes].reshape(128, group, 2, model.nq),
              delta[lanes].reshape(128, group, 1, model.nv))
    kernel, cx = _wrapper(model, group)
    if compiled:
        compiler = compiled_support.fresh()
        neff, out = compiler.compile_trn2(kernel, *inputs, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            out = nki.simulate(kernel)(*inputs)
    assert out.shape == (128, group, 1, model.nq)
    actual = out.reshape(128 * group, model.nq)[:nenv]
    _testing.assert_kernel_fields('integrate_rk4', name, {'qpos': actual}, expected)


def _integrate(mjm, qpos, increment, dt=1.0):
    result = qpos.astype(np.float64)
    for position, displacement in zip(result, increment.astype(np.float64), strict=True):
        mujoco.mj_integratePos(mjm, position, displacement, dt)
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case', ['zero', 'mixed', 'last_trial'])
def test_from_step_start(dtype, case):
    name = 'pendula'
    mjm = testing.model(name)
    mjm.opt.timestep = 0.125
    model = loader.put_model(mjm).cast(dtype)
    sources = testing.states(mjm, 3, seed=39)
    qpos = np.stack([source.qpos for source in sources]).astype(dtype)
    qpos[:, 3:7] = [0.5, 0.5, 0.5, 0.5]
    increment = np.random.default_rng(29).uniform(-0.4, 0.4, (len(sources), mjm.nv)).astype(dtype)
    increment[:, 3:6] = [0, 0.25, -0.125]
    if case == 'zero':
        increment.fill(0)
    original, original_increment = qpos.copy(), increment.copy()
    want = {'qpos': _integrate(mjm, original, increment)}
    if case == 'last_trial':
        stage_rate = np.stack([source.qvel for source in sources])
        trial = _integrate(mjm, original, stage_rate, mjm.opt.timestep).astype(dtype)
        wrong = _integrate(mjm, trial, increment).astype(dtype)
        with pytest.raises(AssertionError, match='qpos:'):
            testing.assert_fields({'qpos': wrong}, want, 'integrate_rk4', name, dtype)
    got = rk4_final_position(model, qpos, increment)
    testing.assert_fields({'qpos': got}, want, 'integrate_rk4', name, dtype)
    if case == 'zero':
        testing.assert_fields({'qpos': got}, {'qpos': original}, 'integrate_rk4', name, dtype)
    np.testing.assert_array_equal(qpos, original)
    np.testing.assert_array_equal(increment, original_increment)
