"""Compare each derivative clock with its own observation during one C RK4 step.

Freeze the kernel's caller inputs; grade the replay against the reference in the parent.
"""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.rk4_stage_time.reference import rk4_stage_time
from tests.constraint.core.test_efc_jac import compile_program


def replay(path, backend, directory):
    from neuron_sim.rigid.integrators.rk4_stage_time import kernel as _rk4_stage_time
    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as packet:
        assert set(packet.files) == {'time', 'timestep', 'stages'}
        starts = packet['time']
        stages = packet['stages'].tolist()
        model = SimpleNamespace(opt=SimpleNamespace(timestep=packet['timestep'].item()))

    assert starts.ndim == 1 and starts.dtype == np.float32
    group = (starts.size + 127) // 128
    tile = np.pad(starts, (0, 128 * group - starts.size), mode='edge').reshape(128, group, 1, 1)
    clocks = {}
    for stage in stages:
        kernel = _rk4_stage_time.build(model, group, stage=stage)
        if backend == 'nki':
            with _testing.simulator_only():
                result = kernel.simulate_batch(tile)
        elif backend == 'trn2':
            from tests.constraint.core.test_efc_jac import compile_program

            result, _, _ = compile_program(kernel, (tile,), directory / f'stage_{stage}')
        else:
            raise ValueError(backend)
        assert result.shape == tile.shape
        clocks[f'stage_{stage}'] = result.ravel()[:starts.size].copy()
    np.savez(directory / 'actual.npz', **clocks)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,origin,timestep', [(1, 0.75, 1 / 512), (7, 0.125, 3 / 64), (129, 1.5, 1 / 512)])
@pytest.mark.parametrize('backend', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def test_stage_time_replay(nenv, origin, timestep, backend, tmp_path):
    from neuron_sim.rigid.integrators.rk4_stage_time.reference import rk4_stage_time

    starts = origin + np.arange(nenv, dtype=np.float32) / 8
    path = tmp_path / 'inputs.npz'
    np.savez(path, time=starts, timestep=timestep, stages=[2, 0, 3, 1])
    command = ('import sys; from pathlib import Path; '
               'from tests.rigid.integrators.test_rk4_stage_time import replay; '
               'replay(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))')
    subprocess.run([sys.executable, '-c', command,
                    path, backend, tmp_path], cwd=Path(__file__).resolve().parents[3], check=True)

    with np.load(tmp_path / 'actual.npz', allow_pickle=False) as clocks:
        assert set(clocks.files) == {f'stage_{stage}' for stage in range(4)}
        for stage in range(4):
            expected = rk4_stage_time(starts, timestep, stage)
            np.testing.assert_array_equal(clocks[f'stage_{stage}'], expected, strict=True, err_msg=f'stage {stage}')
        np.testing.assert_array_equal(clocks['stage_1'], clocks['stage_2'], strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('stage', range(4))
@pytest.mark.parametrize('nenv,timestep', [(1, 1 / 512), (7, 3 / 64), (129, 1 / 512)])
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def test_derivative_clock(stage, nenv, timestep, level, tmp_path):
    from neuron_sim.rigid.integrators.rk4_stage_time import kernel as _rk4_stage_time
    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model('pendula')
    mjm.opt.timestep = timestep
    group = (nenv + 127) // 128
    kernel = _rk4_stage_time.build(loader.put_model(mjm), group, stage=stage)
    starts = (np.arange(nenv, dtype=np.float32) + 1) / 8
    expected = rk4_stage_time(starts, timestep, stage)
    padded = np.pad(starts, (0, 128 * group - nenv), constant_values=starts[0]).reshape(128, group, 1, 1)
    if level == 'nki':
        with _testing.simulator_only():
            actual = kernel.simulate_batch(padded)
    else:
        actual, _, _ = compile_program(kernel, (padded,), tmp_path)
    assert actual.shape == padded.shape
    np.testing.assert_array_equal(actual.ravel()[:nenv], expected, strict=True)


@pytest.mark.compiled
def test_compile_and_capacity():
    from neuron_sim.rigid.integrators.rk4_stage_time import kernel as _rk4_stage_time
    from tests.support import kernel_contract_checks as _testing

    segment = _rk4_stage_time.BINDING.segment
    assert _testing.check_compiles(segment, 'pendula') > 0
    for group in (1, 2, 4):
        assert _testing.check_capacity(segment, 'pendula', group) == 8 * group


@pytest.fixture(scope="module", params=[1 / 512, 3 / 64])
def clocks(request):
    model = testing.model("pendula")
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
    model.opt.timestep = request.param
    starts = np.array([0.75, 0.125, 1.5])
    traces = []
    previous = mujoco.get_mjcb_control()
    try:
        for start in starts:
            data = mujoco.MjData(model)
            data.time = start
            trace = []
            mujoco.set_mjcb_control(lambda model, data, trace=trace: trace.append(data.time))
            mujoco.mj_step(model, data)
            assert len(trace) == 4
            traces.append(trace)
    finally:
        mujoco.set_mjcb_control(previous)
    return starts, model.opt.timestep, np.array(traces)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("stage", range(4))
def test_derivative_time(clocks, stage, dtype):
    starts, timestep, traces = clocks
    time = starts.astype(dtype)
    actual = rk4_stage_time(time, timestep, stage)
    assert actual.dtype == time.dtype
    np.testing.assert_array_equal(actual, traces[:, stage])
    np.testing.assert_array_equal(time, starts)
