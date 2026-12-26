"""Freeze the trial gradient's physical input tiles; replay without a stored gradient."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.newton.newton_generalized_gradient import newton_generalized_gradient
from tests.constraint.core.test_efc_jac import compile_program

MODEL_XML = '''<mujoco><option gravity="0 0 0"/><worldbody><body>
  <joint name="base" type="slide"/><geom size=".1" mass="1"/>
  <body><joint name="tip" type="slide"/><geom size=".1" mass="2"/></body>
  </body></worldbody><equality><joint joint1="base" joint2="tip"/>
  <joint joint1="base"/></equality></mujoco>'''
PORTS = ('M', 'qacc', 'qfrc_smooth', 'efc_J', 'efc_force')


def freeze(path, nenv):
    from neuron_sim.solver.newton import newton_trial_gradient as gradient

    if nenv < 1:
        raise ValueError('nenv must be positive')
    mjm = mujoco.MjModel.from_xml_string(MODEL_XML)
    source = mujoco.MjData(mjm)
    source.qfrc_applied[:] = [1, -2]
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, [source] * nenv, model, np.float32)
    assert data.efc_active.all() and source.nefc == 2
    block, phase = np.divmod(np.arange(nenv), 3)
    trial = np.column_stack((1 + block, 2 + (phase == 2))).astype(np.float32)
    force = np.column_stack((2 + 3 * (phase >= 1), 3 - block)).astype(np.float32)
    kernel = gradient.build(model, (nenv + 127) // 128)
    assert kernel.input_names == PORTS
    args, = kernel.batches(data.replace(qacc=trial, efc_force=force))
    np.savez(path, xml=MODEL_XML, nenv=nenv, **dict(zip(PORTS, args, strict=True)))


def launch(kernel, ports, level, records):
    import nki

    from tests.support import kernel_contract_checks as _testing

    args = tuple(ports[name] for name in kernel.input_names)
    if level == 'nki':
        with _testing.simulator_only():
            return nki.simulate(kernel.function)(*args)
    if level != 'compiled':
        raise ValueError(level)
    records.mkdir(parents=True, exist_ok=True)
    outputs, seconds, counts = compile_program(kernel, args, records)
    return outputs


def replay(path, level, records):
    from neuron_sim.solver.newton import newton_trial_gradient as gradient

    with np.load(path, allow_pickle=False) as packet:
        assert set(packet.files) == {'xml', 'nenv', *PORTS}
        mjm = mujoco.MjModel.from_xml_string(packet['xml'].item())
        nenv = int(packet['nenv'])
        ports = {name: packet[name] for name in PORTS}
    model = loader.put_model(mjm)
    kernel = gradient.build(model, (nenv + 127) // 128)
    logical = {}
    for name, shape in zip(PORTS, kernel.shapes, strict=True):
        tile = ports[name]
        assert tile.shape == shape and tile.dtype == np.float32
        field = tile.reshape(-1, *shape[2:])[:nenv]
        logical[name] = field if name == 'efc_J' else field[..., 0]
    data = SimpleNamespace(**logical)
    numpy_ref = newton_generalized_gradient(model, data, data.qacc, data.efc_force)
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    mass = np.empty((nenv, model.nv), np.float64)
    constraint = np.empty_like(mass)
    for env in range(nenv):
        mujoco.mj_mulM(mjm, source, mass[env], data.qacc[env].astype(np.float64))
        mujoco.mj_mulJacTVec(mjm, source, constraint[env], data.efc_force[env].astype(np.float64))

    outputs = launch(kernel, ports, level, records)
    actual = {}
    for name, output in zip(kernel.writes, outputs, strict=True):
        assert output.shape == ports['qacc'].shape and output.dtype == np.float32
        actual[name] = output.reshape(-1, model.nv)[:nenv]
        np.testing.assert_array_equal(actual[name], getattr(numpy_ref, name), strict=True, err_msg=name)
    testing.assert_fields({'qfrc_smooth': actual['Ma']}, {'qfrc_smooth': mass}, 'acceleration', dtype=np.float32)
    testing.assert_fields(actual, {'qfrc_constraint': constraint}, 'solve_newton@training', dtype=np.float32)
    np.testing.assert_array_equal(actual['grad'], mass - data.qfrc_smooth - constraint)

    for base in range(0, nenv - 2, 3):
        for field in ('M', 'efc_J', 'qfrc_smooth'):
            assert (logical[field][base:base + 3] == logical[field][base]).all(), field
        force_delta, acc_delta = (np.diff(value[base:base + 3], axis=0) for value in (data.efc_force, data.qacc))
        np.testing.assert_array_equal(force_delta, [[3, 0], [0, 0]])
        np.testing.assert_array_equal(acc_delta, [[0, 0], [0, 1]])
        np.testing.assert_array_equal(np.diff(actual['Ma'][base:base + 3], axis=0), [[0, 0], [2, 2]])
        np.testing.assert_array_equal(np.diff(actual['qfrc_constraint'][base:base + 3], axis=0), [[3, -3], [0, 0]])
        np.testing.assert_array_equal(np.diff(actual['grad'][base:base + 3], axis=0), [[-3, 3], [2, 2]])


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_frozen_replay(tmp_path, nenv):
    path = tmp_path / 'inputs.npz'
    freeze(path, nenv)
    path.chmod(0o444)
    command = ('import sys; from pathlib import Path; '
               'from tests.solver.newton.test_newton_gradient_replay import replay; '
               'replay(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))')
    for level in ('nki', 'compiled'):
        subprocess.run([sys.executable, '-c', command,
                        path, level, tmp_path / level], cwd=Path(__file__).resolve().parents[3], check=True)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('field,error', [('efc_force', 'qfrc_constraint'), ('qacc', 'Ma')])
def test_bad_operand(tmp_path, monkeypatch, level, field, error):
    path = tmp_path / 'inputs.npz'
    freeze(path, 7)
    original = launch

    def bad_launch(kernel, ports, level, records):
        operand = ports[field].copy()
        if field == 'efc_force':
            operand[:, :, 0] = 0
        else:
            operand[:] = operand[0, 0].copy()
        return original(kernel, {**ports, field: operand}, level, records)

    monkeypatch.setattr(sys.modules[__name__], 'launch', bad_launch)
    with pytest.raises(AssertionError, match=rf'\n{error}\nMismatched elements:'):
        replay(path, level, tmp_path / level)
