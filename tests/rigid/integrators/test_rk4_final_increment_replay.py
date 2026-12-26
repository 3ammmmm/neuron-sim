"""Replay a frozen final-increment wrapper invocation in a fresh interpreter."""

import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support import compiled
from tests.rigid.integrators.test_rk4_final_increment import _final_state, _wrapper

FIELDS = ('qpos', 'qvel', 'act')
RATES = ('qvel_stage', 'qacc_stage', 'act_dot_stage')
MODULE = 'tests.rigid.integrators.test_rk4_final_increment_replay'


@pytest.fixture(scope='module', params=[1, 7, 129])
def packet(request, tmp_path_factory):
    from tests.support import fixtures as testing
    from neuron_sim.rigid.integrators.rk4_increment import rk4_increment

    nenv = request.param
    model = testing.model('actuator', index=1)
    states = testing.states(model, nenv, seed=79)
    initial = {key: np.stack([getattr(state, key) for state in states]) for key in FIELDS}
    rng = np.random.default_rng(246 + nenv)
    rates = [rng.uniform(-4, 4, (nenv, 4, width)).astype(np.float32) for width in (model.nv, model.nv, model.na)]
    assert model.na and all(np.any(rate[:, 1]) and not np.array_equal(rate[:, 0], rate[:, 1]) for rate in rates)
    expected = _final_state(model, initial, rk4_increment(*rates, model.opt.timestep))
    binary = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, buffer=binary)
    folder = tmp_path_factory.mktemp(f'rk4-{nenv}')
    stages = dict(zip(RATES, rates, strict=True))
    np.savez(folder / 'inputs.npz', mjb=binary, group=(nenv + 127) // 128, **initial, **stages)
    np.savez(folder / 'reference.npz', **expected)
    return folder


def replay(path, backend, folder):
    import nki

    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as inputs:
        model = mujoco.MjModel.from_binary_path('model.mjb', {'model.mjb': inputs['mjb'].tobytes()})
        initial = {name: inputs[name] for name in FIELDS}
        group = int(inputs['group'])
        nenv = len(initial['act'])
        assert 0 < nenv <= 128 * group
        lanes = np.arange(128 * group) % nenv
        widths = (model.nv, model.nv, model.na)
        args = []
        for name, width in zip(RATES, widths, strict=True):
            rates = inputs[name]
            assert rates.shape == (nenv, 4, width) and rates.dtype == np.float32
            args.append(rates[lanes].reshape(128, group, 4, width))
    kernel, peak = _wrapper(model, group)
    assert peak <= _conv.CAPACITY
    if backend == 'nki':
        with _testing.simulator_only():
            outputs = nki.simulate(kernel)(*args)
    elif backend == 'compiled':
        compiler = compiled.fresh()
        neff, outputs = compiler.compile_trn2(kernel, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        raise ValueError(backend)
    increments = []
    for out, width in zip(outputs, widths, strict=True):
        assert out.shape == (128, group, 1, width) and out.dtype == np.float32
        increments.append(out.reshape(-1, width)[:nenv])
    np.savez(folder / 'actual.npz', **_final_state(model, initial, increments))


def run_worker(path, backend, folder):
    command = ('import sys; from pathlib import Path; '
               f'from {MODULE} import replay; '
               'replay(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))')
    subprocess.run([sys.executable, '-c', command, str(path), backend, str(folder)],
                   cwd=Path(__file__).resolve().parents[3], check=True)


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('compiled', marks=pytest.mark.compiled)])
def test_replay(packet, backend, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    run_worker(packet / 'inputs.npz', backend, tmp_path)
    with np.load(tmp_path / 'actual.npz') as actual, np.load(packet / 'reference.npz') as expected:
        assert set(actual.files) == set(expected.files) == set(FIELDS)
        _testing.assert_kernel_fields('integrate_rk4', 'actuator', actual, expected)


@pytest.mark.simulator
def test_missing_middle_stage(packet, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    with np.load(packet / 'inputs.npz') as archive:
        damaged = dict(archive)
    for name in RATES:
        assert np.any(damaged[name][:, 1])
        damaged[name][:, 1] = 0
    path = tmp_path / 'missing-stage.npz'
    np.savez(path, **damaged)
    run_worker(path, 'nki', tmp_path)
    with np.load(tmp_path / 'actual.npz') as actual, np.load(packet / 'reference.npz') as expected:
        for key in FIELDS:
            with pytest.raises(AssertionError, match=rf'^{key}: .* > .*'):
                _testing.assert_kernel_fields('integrate_rk4', 'actuator', actual, {key: expected[key]})
