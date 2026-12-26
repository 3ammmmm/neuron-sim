# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: replay frozen ports.
"""Replay both signs of a shared direction component without saving solver outputs."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.linesearch.search_row_slope import search_row_slope
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.linesearch.test_search_row_slope import XML, jac_vec

MODULE = 'tests.solver.linesearch.test_linesearch_row_rate'
PORTS = ('efc_J', 'efc_active', 'search')
BASE = np.array([0.25, -1, 1], np.float32)


def freeze(path, nenv):
    if nenv < 1:
        raise ValueError('expected at least one environment')
    model = mujoco.MjModel.from_xml_string(XML)
    lane = np.arange(nenv)
    active = np.array([[1, 1], [0, 1], [1, 0], [0, 0], [1, 1]], bool)[lane % 5]
    active[-1] = True
    search = np.column_stack((1 + lane / 8, -2 - lane / 4, 0.5 - lane / 2)).astype(np.float32)
    search[lane % 5 == 4] = 0
    jac = np.full((nenv, model.neq, model.nv), 8, np.float32)
    state = mujoco.MjData(model)
    for env, mask in enumerate(active):
        model.eq_data[0, 1] = 2 + env % 4
        state.eq_active[:] = mask
        mujoco.mj_forward(model, state)
        jac[env, state.efc_id] = state.efc_J.reshape(-1, model.nv)
    np.savez(path, efc_J=jac, efc_active=active, search=search)


def endpoints(model, jac, active, direction):
    """Load the archived active rows into MuJoCo's dense J for two independent C products."""
    state = mujoco.MjData(model)
    expected = np.zeros((2, *active.shape), np.float64)
    for env, mask in enumerate(active):
        state.eq_active[:] = mask
        mujoco.mj_forward(model, state)
        rows = state.efc_id
        np.testing.assert_array_equal(np.sort(rows), np.flatnonzero(mask))
        state.efc_J[:] = jac[env, rows].ravel()
        for index, vector in enumerate((BASE, BASE + direction[env])):
            expected[index, env, rows] = jac_vec(model, state, vector) - state.efc_aref
    return expected


def pack(jac, active, direction, group):
    lanes = np.arange(128 * group).reshape(128, group)
    lanes = np.where(lanes < len(jac), lanes, 0)
    return jac[lanes], active[lanes, :, None].astype(np.int32), direction[lanes, :, None]


def replay(path, backend):
    import nki

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.linesearch import linesearch_row_rate as _linesearch_row_rate
    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as packet:
        assert set(packet.files) == set(PORTS)
        jac, active, search = (packet[name] for name in PORTS)
    model = mujoco.MjModel.from_xml_string(XML)
    count, rows, dofs = jac.shape
    assert (rows, dofs) == (model.neq, model.nv) and rows != dofs
    assert active.shape == (count, rows) and search.shape == (count, dofs)
    assert jac.dtype == search.dtype == np.float32 and active.dtype == np.bool_
    group = (count + 127) // 128
    kernel = _linesearch_row_rate.build(loader.put_model(model).cast(np.float32), group)
    assert kernel.reads == PORTS and kernel.sbuf_peak <= _conv.CAPACITY
    from tests.support.mujoco_reference import metrics
    bounds = metrics.Tolerances.load(metrics.assets_dir() / 'tolerances_extra.json').lookup(
        'solve_cg@training', 'Jaref', 'float32')
    rates = []
    flipped = search.copy()
    flipped[:, 1] *= -1
    for direction in (search, flipped):
        reference = search_row_slope(jac, active, direction)
        start, end = endpoints(model, jac, active, direction)
        initial = np.where(active, jac @ BASE, 0)
        args = pack(jac, active, direction, group)
        if backend == 'nki':
            with _testing.simulator_only():
                output = nki.simulate(kernel.function)(*args)
        else:
            with TemporaryDirectory() as directory:
                output, seconds, counts = compile_program(kernel, args, Path(directory))
        assert output.shape == (128, group, rows, 1) and output.dtype == np.float32
        actual = output.reshape(-1, rows)[:count]
        for got, want in ((initial, start), (initial + actual, end)):
            result = metrics.check_array('Jaref', got, want, *bounds, np.float32)
            assert result.ok, result.line()
            np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(actual, reference, strict=True)
        rates.append(actual)
    delta = np.where(active, jac[:, :, 1] * (-2 * search[:, 1:2]), 0)
    np.testing.assert_array_equal(rates[1] - rates[0], delta)
    witness = (delta != 0) & (rates[0] != 0) & (rates[1] != 0)
    assert witness.all(axis=1).any(), 'one shared component must change two nonzero active rates'


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('count', [1, 7, 129])
def test_frozen_row_rates(tmp_path, count):
    path = tmp_path / 'inputs.npz'
    freeze(path, count)
    command = ('import sys\nfrom pathlib import Path\n'
               f'from {MODULE} import replay\n'
               "for backend in ('nki', 'compiled'):\n"
               '    replay(Path(sys.argv[1]), backend)\n')
    subprocess.run([sys.executable, '-c', command, str(path)], check=True,
                   cwd=Path(__file__).resolve().parents[3])


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('fault', ['swap_rows', 'broadcast_search'])
def test_rejects_wrong_ports(tmp_path, monkeypatch, backend, fault):
    path = tmp_path / 'inputs.npz'
    freeze(path, 7)
    original = pack

    def faulty(jac, active, direction, group):
        if fault == 'swap_rows':
            jac, active = jac[:, ::-1], active[:, ::-1]
        else:
            direction = np.broadcast_to(direction[:1], direction.shape)
        return original(jac, active, direction, group)

    monkeypatch.setattr(sys.modules[__name__], 'pack', faulty)
    with pytest.raises(AssertionError, match=r'Jaref\s+FAIL\s+max error'):
        replay(path, backend)


def case(nenv):
    mjm = mujoco.MjModel.from_xml_string(XML)
    mjm.eq_data[:, 2] = [0.5, 0.25]
    model = loader.put_model(mjm).cast(np.float32)
    lane = np.arange(nenv)
    search = np.column_stack((1 + lane / 8, -2 - lane / 4, 0.5 - lane / 2)).astype(np.float32)
    search[lane % 5 == 4] = 0
    enabled = np.array([[1, 1], [0, 1], [1, 0], [0, 0], [1, 1]])[lane % 5]
    enabled[-1] = [1, 1]
    base = np.array([0.25, -1, 1], np.float32)
    reference = np.zeros((2, nenv, mjm.neq))
    states = []
    for env, flags in enumerate(enabled):
        state = mujoco.MjData(mjm)
        zpos = env % 4
        ypos = -0.5 * zpos + 0.25 * zpos**2
        state.qpos[:] = [2 * ypos + 0.5 * ypos**2, ypos, zpos]
        state.eq_active[:] = flags
        mujoco.mj_forward(mjm, state)
        for step in (0, 1):
            reference[step, env, state.efc_id] = jac_vec(mjm, state, base + step * search[env]) - state.efc_aref
        states.append(state)
    data = loader.put_data(mjm, states, model, np.float32)
    np.testing.assert_array_equal(data.efc_active, enabled)
    jac = np.where(data.efc_active[..., None], data.efc_J, np.float32(8))
    initial = np.where(data.efc_active, data.efc_J @ base - data.efc_aref, 0)
    return model, jac, data.efc_active, search, initial, reference


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_row_rate(nenv, compiled, tmp_path, monkeypatch):
    import nki

    from neuron_sim.solver.linesearch import linesearch_row_rate as _linesearch_row_rate
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference import metrics

    model, jac, active, search, initial, reference = case(nenv)
    group = (nenv + 127) // 128
    lanes = np.arange(128 * group) % nenv
    fields = jac, active.astype(np.int32)[..., None], search[..., None]
    args = [field[lanes].reshape(128, group, *field.shape[1:]) for field in fields]
    kernel = _linesearch_row_rate.build(model, group)
    if compiled:
        output, seconds, counts = compile_program(kernel, args, tmp_path)
    else:
        with _testing.simulator_only():
            output = nki.simulate(kernel.function)(*args)
    assert output.shape == (128, group, jac.shape[1], 1)
    actual = output.reshape(-1, jac.shape[1])[:nenv]
    bounds = metrics.Tolerances.load(metrics.assets_dir() / 'tolerances_extra.json').lookup(
        'solve_cg@training', 'Jaref', 'float32')
    for step in (0, 1):
        result = metrics.check_array('Jaref', initial + step * actual, reference[step], *bounds, np.float32)
        assert result.ok, result.line()
        np.testing.assert_array_equal(initial + step * actual, reference[step])
    np.testing.assert_array_equal(actual, search_row_slope(jac, active, search), strict=True)


@pytest.mark.simulator
def test_empty_row_tile():
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.linesearch import linesearch_row_rate as _linesearch_row_rate

    cx = _conv.Context(1)
    jac, active, search = cx.temp(0, 3), cx.temp(0, 1, nl.int32), cx.temp(3, 1)
    rate = _linesearch_row_rate.emit(cx, jac, active, search)
    assert rate.shape == (0, 1) and not cx.ops
    for tile in (rate, jac, active, search):
        cx.release(tile)
    assert cx.live == 0
