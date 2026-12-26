"""Replay the final velocity kernel from its two frozen caller tiles; grade against the reference in the parent."""

import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support import compiled as compiled_support
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.rk4_final_velocity.reference import rk4_final_velocity
from neuron_sim.rigid.integrators.rk4_increment import rk4_increment

PORTS = ('qvel', 'delta_qvel')


@pytest.fixture(scope='module', params=[1, 7, 129], ids=['zero', 'shared-increment', 'tail-only'])
def packet(request, tmp_path_factory):
    from tests.support import fixtures as testing
    from neuron_sim.rigid.integrators.rk4_final_velocity.reference import rk4_final_velocity

    nenv = request.param
    width = testing.model('actuator', index=1).nv
    base = np.arange(1, width + 1, dtype=np.float32)
    start = np.tile(base, (nenv, 1))
    increment = np.zeros_like(start)
    if nenv == 7:
        start += np.arange(nenv, dtype=np.float32)[:, None]
        increment[:] = -0.25 * base
    elif nenv == 129:
        increment[128] = -2 * base

    directory = tmp_path_factory.mktemp('final-velocity')
    group = (nenv + 127) // 128
    lanes = np.zeros(128 * group, dtype=int)
    lanes[:nenv] = np.arange(nenv)
    tiles = {name: field[lanes].reshape(128, group, 1, width)
             for name, field in zip(PORTS, (start, increment), strict=True)}
    np.savez(directory / 'inputs.npz', **tiles)
    np.savez(directory / 'reference.npz', qvel=rk4_final_velocity(start, increment))
    return directory


def replay(path, backend, directory):
    import nki

    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as packet:
        assert set(packet.files) == set(PORTS)
        args = [packet[name] for name in PORTS]
    partitions, group, rows, width = args[0].shape
    assert (partitions, rows) == (128, 1)
    assert all(field.shape == args[0].shape and field.dtype == np.float32 for field in args)
    kernel, peak = _wrapper(group, width)
    assert peak <= _conv.CAPACITY
    if backend == 'nki':
        with _testing.simulator_only():
            output = nki.simulate(kernel)(*args)
    elif backend == 'compiled':
        from tests.support.compiled import compile_trn2

        neff, output = compile_trn2(kernel, *args, artifacts_dir=str(directory), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        raise ValueError(backend)
    assert output.shape == args[0].shape and output.dtype == np.float32
    np.savez(directory / 'actual.npz', qvel=output.reshape(-1, width))


@pytest.mark.simulator
@pytest.mark.parametrize('backend', ['nki', pytest.param('compiled', marks=pytest.mark.compiled)])
def test_final_velocity_replay(packet, backend, tmp_path):
    from tests.support.kernel_contract_checks import assert_kernel_fields

    command = ('import sys; from pathlib import Path; '
               'from tests.rigid.integrators.test_rk4_final_velocity import replay; '
               'replay(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))')
    subprocess.run([sys.executable, '-c', command,
                    str(packet / 'inputs.npz'), backend, str(tmp_path)],
                   cwd=Path(__file__).resolve().parents[3], check=True)
    with np.load(packet / 'reference.npz') as expected, np.load(tmp_path / 'actual.npz') as output:
        actual = {'qvel': output['qvel'][:len(expected['qvel'])]}
        assert_kernel_fields('integrate_rk4', 'actuator', actual, expected)


def _wrapper(group, width):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators.rk4_final_velocity import kernel as _rk4_final_velocity

    cx = _conv.Context(group)
    start, increment = cx.temp(1, width), cx.temp(1, width)
    velocity = _rk4_final_velocity.emit(cx, start, increment)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    output_slot = velocity.slot

    @nki.jit
    def kernel(qvel, delta_qvel):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=qvel)
        nisa.dma_copy(dst=slots[1], src=delta_qvel)
        _conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[output_slot], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[output_slot])
        return output

    return kernel, cx.peak


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['sim', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_final_velocity(nenv, compiled, tmp_path):
    import nki

    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    width = testing.model('actuator', index=1).nv
    group = (nenv + 127) // 128
    rng = np.random.default_rng(145)
    start = rng.uniform(-3, 3, (nenv, width)).astype(np.float32)
    increment = np.zeros_like(start)
    changed = slice(-1, None) if nenv == 129 else slice(None, None, 2)
    increment[changed] = -np.copysign(rng.uniform(0.5, 4, start[changed].shape), start[changed])
    expected = rk4_final_velocity(start, increment)
    lanes = np.zeros(128 * group, dtype=int)
    lanes[:nenv] = np.arange(nenv)
    args = [field[lanes].reshape(128, group, 1, width) for field in (start, increment)]
    kernel, peak = _wrapper(group, width)
    assert peak <= _conv.CAPACITY
    if compiled:
        compiler = compiled_support.fresh()
        neff, actual = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        compiler.instruction_counts(tmp_path)
    else:
        with _testing.simulator_only():
            actual = nki.simulate(kernel)(*args)
    assert actual.shape == args[0].shape
    actual = actual.reshape(-1, width)
    expected = expected[lanes]
    _testing.assert_kernel_fields('integrate_rk4', 'actuator', {'qvel': actual}, {'qvel': expected})


def _check(qvel, delta_qvel, expected):
    original = qvel.copy()
    increment = delta_qvel.copy()
    result = rk4_final_velocity(qvel, delta_qvel)
    testing.assert_fields({"qvel": result}, {"qvel": expected}, "integrate_rk4", dtype=qvel.dtype)
    np.testing.assert_array_equal(original, qvel)
    np.testing.assert_array_equal(increment, delta_qvel)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_constant_acceleration_c_step(dtype):
    model = mujoco.MjModel.from_xml_string('''<mujoco>
      <option integrator="RK4" timestep="0.125" gravity="0 0 -4"/>
      <worldbody><body><joint type="slide" axis="0 0 1"/>
        <inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/>
      </body></worldbody></mujoco>''')
    sources = testing.states(model, 7, seed=45)
    qvel = np.stack([source.qvel for source in sources]).astype(dtype)
    for source in sources:
        source.qfrc_applied[:] = 0
        source.xfrc_applied[:] = 0
        mujoco.mj_step(model, source)
        assert source.ncon == 0
    delta_qvel = np.full_like(qvel, -4 * model.opt.timestep)
    _check(qvel, delta_qvel, np.stack([source.qvel for source in sources]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_step_start_not_last_trial(dtype):
    timestep = 0.25
    qvel = np.array([[2.0]], dtype=dtype)
    qacc = np.array([0, 0, 6, 0], dtype=dtype).reshape(1, 4, 1)
    trial = qvel + timestep * qacc[:, 2]
    stage_qvel = np.stack([qvel, qvel, qvel, trial], axis=1)
    _, delta_qvel, _ = rk4_increment(stage_qvel, qacc, np.empty((1, 4, 0), dtype=dtype), timestep)
    _check(stage_qvel[:, 0], delta_qvel, np.array([[2.5]]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mixed_batch_with_zero_increment(dtype):
    qvel = np.array([[3, -2], [-1, 0], [4, 7]], dtype=dtype)
    delta_qvel = np.array([[0, 0], [1, -5], [-7, 2]], dtype=dtype)
    _check(qvel, delta_qvel, np.array([[3., -2.], [0., -5.], [-3., 9.]]))
