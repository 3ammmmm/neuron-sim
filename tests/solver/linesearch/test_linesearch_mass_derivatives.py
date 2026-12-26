# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: replay mass derivatives.
"""Freeze both caller interfaces, without putting reference outputs in either packet."""

import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.linesearch.search_mass_delta import search_mass_delta
from neuron_sim.solver.linesearch.search_mass_derivatives import search_mass_derivatives
from neuron_sim.types import Model, Option, make_data_class
from tests.constraint.core.test_efc_jac import compile_program

MODULE = 'tests.solver.linesearch.test_linesearch_mass_derivatives'
CSR = ('M_rowadr', 'M_rownnz', 'M_colind')
PORTS = ('M', 'offset', 'search', 'alpha')


def freeze(directory, count):
    from neuron_sim.solver.linesearch import linesearch_mass_derivatives as derivatives

    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
      <joint type="slide"/><geom size=".1" mass="2"/>
      <body><joint type="slide"/><geom size=".1" mass="1"/></body>
      </body></worldbody></mujoco>''')
    state = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, state)
    dense = np.empty((2, 2))
    mujoco.mj_fullM(mjm, state, dense)
    np.testing.assert_array_equal(dense, [[3, 1], [1, 1]])
    index = np.arange(count)
    scale = (1 + index // 2 % 2).astype(np.float32)
    alpha = np.array([-.5, 1, 1, -.5], np.float32)[index % 4]
    offset = np.column_stack((2 + index // 4, np.ones(count))).astype(np.float32)
    search = np.tile(np.array([1, -2], np.float32), (count, 1))
    np.savez(directory / 'reference.npz', mass=scale[:, None, None] * dense.astype(np.float32),
             offset=offset, search=search, alpha=alpha)
    model = loader.put_model(mjm)
    data = make_data_class(PORTS)(nenv=count, dtype=np.float32, M=scale[:, None] * state.M.astype(np.float32),
                                  offset=offset, search=search, alpha=alpha)
    kernel = derivatives.build(model, (count + 127) // 128)
    assert kernel.reads == PORTS and kernel.writes == ('slope', 'curvature')
    ports, = kernel.batches(data)
    np.savez(directory / 'kernel.npz', **dict(zip(PORTS, ports, strict=True)),
             **{key: getattr(model, key) for key in CSR}, nenv=count)


def replay(packet, backend, destination):
    from neuron_sim.solver.linesearch import linesearch_mass_derivatives as derivatives
    from tests.support import kernel_contract_checks as _testing

    with np.load(packet, allow_pickle=False) as saved:
        if backend == 'reference':
            slope, curvature = search_mass_derivatives(**saved)
        else:
            assert set(saved.files) == {*PORTS, *CSR, 'nenv'}
            ports = tuple(saved[key] for key in PORTS)
            count = int(saved['nenv'])
            group = (count + 127) // 128
            assert all(port.shape == (128, group, width, 1) and port.dtype == np.float32
                       for port, width in zip(ports, (3, 2, 2, 1), strict=True))
            model = Model(opt=Option(), sizes=dict(nv=2, nC=3), arrays={key: saved[key] for key in CSR},
                          stat={}, dtype=np.float32)
            kernel = derivatives.build(model, group)
            if backend == 'nki':
                with _testing.simulator_only():
                    outputs = kernel.simulate_batch(*ports)
            elif backend == 'compiled':
                outputs, seconds, counts = compile_program(kernel, ports, destination)
            else:
                raise ValueError(backend)
            assert all(output.shape == (128, group, 1, 1) for output in outputs)
            slope, curvature = (output.ravel()[:count] for output in outputs)
    np.savez(destination / 'outputs.npz', slope=slope, curvature=curvature)


def compare(directory, destination):
    from tests.support import kernel_contract_checks as _testing

    with (np.load(directory / 'reference.npz') as inputs, np.load(destination / 'outputs.npz') as result,
          np.load(directory / 'reference' / 'outputs.npz') as reference):
        mass, offset, search, alpha = (inputs[key] for key in ('mass', 'offset', 'search', 'alpha'))
        slope, curvature = result['slope'], result['curvature']
        np.testing.assert_array_equal(slope, reference['slope'], strict=True, err_msg='slope')
        np.testing.assert_array_equal(curvature, reference['curvature'], strict=True, err_msg='curvature')
        fixed = min(len(alpha), 4)
        np.testing.assert_array_equal(slope[:fixed], [-.5, 4, 8, -1][:fixed])
        np.testing.assert_array_equal(curvature[:fixed], [3, 3, 6, 6][:fixed])
        for probe in (-1.5, 0, .5, 2):
            step = np.full_like(alpha, probe)
            rebuilt = step * (slope - alpha * curvature) + step**2 * (curvature / 2)
            cost = search_mass_delta(mass, offset, search, step)
            _testing.assert_kernel_fields('solve_newton@training', '*', {'solver_cost': rebuilt}, {'solver_cost': cost})


def run_worker(packet, backend, destination):
    command = ('import sys; from pathlib import Path; '
               f'from {MODULE} import replay; '
               'replay(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))')
    subprocess.run([sys.executable, '-c', command, str(packet), backend, str(destination)],
                   cwd=Path(__file__).resolve().parents[3], check=True)


@pytest.fixture(scope='module', params=[1, 7, 129])
def frozen(request, tmp_path_factory):
    directory = tmp_path_factory.mktemp('mass-derivatives')
    freeze(directory, request.param)
    reference = directory / 'reference'
    reference.mkdir()
    run_worker(directory / 'reference.npz', 'reference', reference)
    return directory


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('compiled', marks=pytest.mark.compiled)])
def test_frozen_replay(frozen, backend, tmp_path):
    run_worker(frozen / 'kernel.npz', backend, tmp_path)
    compare(frozen, tmp_path)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['swap', 'initial_slope'])
def test_rejects_wrong_outputs(fault, tmp_path, monkeypatch):
    from neuron_sim.solver.linesearch import linesearch_mass_derivatives as derivatives

    freeze(tmp_path, 7)
    reference = tmp_path / 'reference'
    reference.mkdir()
    replay(tmp_path / 'reference.npz', 'reference', reference)
    emit = derivatives.emit_mass_derivatives

    def faulty_emit(cx, model, mass, offset, search, alpha):
        if fault == 'initial_slope':
            alpha = cx.binary('sub', alpha, alpha)
        outputs = emit(cx, model, mass, offset, search, alpha)
        return outputs[::-1] if fault == 'swap' else outputs

    monkeypatch.setattr(derivatives, 'emit_mass_derivatives', faulty_emit)
    replay(tmp_path / 'kernel.npz', 'nki', tmp_path)
    with pytest.raises(AssertionError, match='slope'):
        compare(tmp_path, tmp_path)


def evaluate(model, level, data, tmp_path):
    from neuron_sim.solver.linesearch import linesearch_mass_derivatives as derivatives
    from tests.support import kernel_contract_checks as _testing

    group = (data.nenv + 127) // 128
    kernel = derivatives.build(model, group)
    args, = kernel.batches(data)
    if level == 'nki':
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)
    else:
        outputs, seconds, counts = compile_program(kernel, args, tmp_path)
    assert len(outputs) == 2
    for output in outputs:
        assert output.shape == (128, group, 1, 1)
    return tuple(output.ravel()[:data.nenv] for output in outputs)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_derivatives(level, count, tmp_path):
    from neuron_sim.solver.linesearch import linesearch_mass_derivatives as derivatives
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
      <joint type="slide"/><geom size=".1" mass="2"/>
      <body><joint type="slide"/><geom size=".1" mass="1"/></body>
      </body></worldbody></mujoco>''')
    state = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, state)
    dense = np.empty((2, 2))
    mujoco.mj_fullM(mjm, state, dense)
    np.testing.assert_array_equal(dense, [[3, 1], [1, 1]])
    rng = np.random.default_rng(177)
    offset, search = (rng.integers(-8, 9, (count, 2)).astype(np.float32) for _ in range(2))
    alpha = rng.integers(-8, 9, count).astype(np.float32) / 4
    scale = rng.integers(1, 5, count).astype(np.float32)
    fixed = min(count, 5)
    scale[:fixed], offset[:fixed], search[:fixed] = 1, (2, 1), (1, -2)
    alpha[:fixed] = [-.5, 0, 1, 1, 2][:fixed]
    search[3:4] *= -1
    search[4:5] = 0
    batch = make_data_class(derivatives.BINDING.reads)(
        nenv=count, dtype=np.float32, offset=offset, search=search,
        alpha=alpha, M=scale[:, None] * state.M.astype(np.float32))
    slope, curvature = evaluate(loader.put_model(mjm), level, batch, tmp_path)
    matrices = scale[:, None, None] * dense.astype(np.float32)
    expected = search_mass_derivatives(matrices, offset, search, alpha)
    for actual, reference in zip((slope, curvature), expected, strict=True):
        np.testing.assert_array_equal(actual, reference, strict=True)
    np.testing.assert_array_equal(slope[:fixed], [-.5, 1, 4, 2, 0][:fixed])
    np.testing.assert_array_equal(curvature[:fixed], [3, 3, 3, 3, 0][:fixed])
    for probe in (-1.5, 0, .5, 2):
        step = np.full_like(alpha, probe)
        rebuilt = step * (slope - alpha * curvature) + step**2 * (curvature / 2)
        cost = search_mass_delta(matrices, offset, search, step)
        _testing.assert_kernel_fields('solve_newton@training', '*', {'solver_cost': rebuilt}, {'solver_cost': cost})


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_no_dofs(level, tmp_path):
    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    data = make_data_class(('alpha',))(nenv=1, dtype=np.float32, alpha=np.array([-2], np.float32))
    for value in evaluate(model, level, data, tmp_path):
        np.testing.assert_array_equal(value, np.zeros(1, np.float32), strict=True)


@pytest.mark.compiled
def test_compile_and_capacity():
    from neuron_sim.solver.linesearch import linesearch_mass_derivatives as derivatives
    from tests.support import kernel_contract_checks as _testing

    segment = derivatives.BINDING.segment
    _testing.check_compiles(segment, 'pendula')
    for group in (1, 2, 4):
        _testing.check_capacity(segment, 'pendula', group)
