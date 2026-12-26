"""Replay the final activation writeback, not the RK4 stages that supplied its delta."""

import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import compiled


def _run(packet, backend, folder):
    command = ('import sys; from pathlib import Path; '
               'from tests.rigid.integrators.test_rk4_final_activation_replay import replay; '
               'replay(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))')
    subprocess.run([sys.executable, '-c', command,
                    str(packet), backend, str(folder)], cwd=Path(__file__).resolve().parents[3], check=True)


@pytest.fixture(scope='module', params=[1, 7, 129], ids=['zero', 'shared', 'tail'])
def packet(request, tmp_path_factory):
    from tests.rigid.integrators.test_rk4_finish_act import _model

    model = _model()
    binary = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, buffer=binary)
    nenv = request.param
    offset = np.arange(nenv, dtype=np.float32) / 512
    act = np.column_stack((0.25 + offset, -0.5 + offset))
    delta = np.zeros_like(act)
    if nenv == 7:
        delta[:] = (-0.125, 0.25)
    elif nenv == 129:
        act[[0, -1], 0] = (-0.625, 0.625)
        delta[[0, -1]] = [(-0.25, 0.125), (0.25, -0.125)]
    directory = tmp_path_factory.mktemp('activation')
    path = directory / 'inputs.npz'
    np.savez(path, mjb=binary, act=act, act_increment=delta)
    _run(path, 'reference', directory)
    return path


def replay(path, backend, directory):
    with np.load(path, allow_pickle=False) as inputs:
        assert set(inputs.files) == {'mjb', 'act', 'act_increment'}
        mjm = mujoco.MjModel.from_binary_path('model.mjb', {'model.mjb': inputs['mjb'].tobytes()})
        act, delta = inputs['act'], inputs['act_increment']
    model = loader.put_model(mjm).cast(np.float32)
    nenv = len(act)
    assert act.shape == delta.shape == (nenv, model.na) and act.dtype == delta.dtype == np.float32
    if backend == 'reference':
        from neuron_sim.rigid.integrators.rk4_finish_act import rk4_finish_act

        np.savez(directory / 'reference.npz', act=rk4_finish_act(model, act, delta))
        return

    import nki

    from tests.support.kernel_contract_checks import simulator_only
    from tests.rigid.integrators.test_rk4_commit_activation import _wrapper

    group = (nenv + 127) // 128
    shape = (128, group, 1, model.na)
    lanes = np.arange(128 * group) % nenv
    args = [field[lanes].reshape(shape) for field in (act, delta)]
    kernel = _wrapper(model, group)
    if backend == 'nki':
        with simulator_only():
            output = nki.simulate(kernel)(*args)
    elif backend == 'compiled':
        compile_trn2 = compiled.namespace()['compile_trn2']
        neff, output = compile_trn2(kernel, *args, artifacts_dir=str(directory), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        raise ValueError(backend)
    assert output.shape == shape and output.dtype == np.float32
    np.savez(directory / 'actual.npz', act=output.reshape(-1, model.na)[:nenv])


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('compiled', marks=pytest.mark.compiled)])
def test_final_activation_replay(packet, backend, tmp_path):
    from tests.support.kernel_contract_checks import assert_kernel_fields

    _run(packet, backend, tmp_path)
    with np.load(packet.parent / 'reference.npz') as expected, np.load(tmp_path / 'actual.npz') as actual:
        assert_kernel_fields('integrate_rk4', 'actuator', actual, expected)
