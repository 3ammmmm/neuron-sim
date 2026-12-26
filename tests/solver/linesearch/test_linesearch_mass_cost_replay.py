# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c.
# Changes: replay signed trials from frozen mass inputs.
"""Replay the relative mass cost without a solver state or saved answers."""

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.solver.linesearch.search_mass_delta import search_mass_delta
from neuron_sim.primitives.support.reference import full_m
from neuron_sim.types import Model, Option, make_data_class
from tests.solver.linesearch.test_ls_mass_delta import compiled

PORTS = ('M', 'offset', 'search', 'alpha')
CSR = ('M_rowadr', 'M_rownnz', 'M_colind')
SEGMENT = 'solve_newton@training'


def freeze(path, count):
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
        <joint type="slide" axis="1 0 0"/><geom size=".1" mass="2"/>
        <body><joint type="slide" axis="1 0 0"/><geom size=".1" mass="1"/></body>
        </body></worldbody></mujoco>''')
    state = mujoco.MjData(model)
    mujoco.mj_fwdPosition(model, state)
    offset = np.tile(np.array([128, 64], np.float32), (count, 1))
    search = np.tile(np.array([-128, 32], np.float32), (count, 1))
    alpha = np.resize(np.array([0., .5, -.5], np.float32), count)
    if count == 1:
        alpha[0] = -.5
    else:
        search[-1] *= -1
        alpha[-1] = alpha[1]
    np.savez(path, M=np.tile(state.M.astype(np.float32), (count, 1)), offset=offset, search=search, alpha=alpha,
             **{key: getattr(model, key) for key in CSR})


def replay(path, level, records):
    from neuron_sim.solver.linesearch import ls_mass_delta as _ls_mass_delta
    from tests.support import kernel_contract_checks as _testing
    with np.load(path, allow_pickle=False) as packet:
        assert set(packet.files) == {*PORTS, *CSR}
        fields = {key: packet[key] for key in PORTS}
        topology = {key: packet[key] for key in CSR}
    count, nv = fields['search'].shape
    model = Model(opt=Option(), sizes={'nv': nv, 'nC': fields['M'].shape[1]}, arrays=topology, stat={},
                  dtype=np.float32)
    data = make_data_class((*PORTS, 'mass_delta'))(nenv=count, dtype=np.float32, **fields,
                                                   mass_delta=np.full(count, np.nan, np.float32))
    dense = full_m(model, data)
    reference = search_mass_delta(dense, data.offset, data.search, data.alpha)
    direction = data.search.astype(np.float64)
    linear = np.einsum('ei,eij,ej->e', direction, dense, data.offset)
    quadratic = .5 * np.einsum('ei,eij,ej->e', direction, dense, direction)
    assert np.all(linear != 0) and np.all(quadratic > 0)
    step = data.alpha.astype(np.float64)
    expected = step * linear + step**2 * quadratic

    kernel = _ls_mass_delta.build(model, (count + 127) // 128)
    assert kernel.reads == PORTS
    if level == 'nki':
        with _testing.simulator_only():
            actual = kernel.simulate(data).mass_delta
    else:
        actual = compiled(kernel, data, records)
    got = {'solver_cost': actual}
    _testing.assert_kernel_fields(SEGMENT, '*', got, {'solver_cost': reference})
    testing.assert_fields(got, {'solver_cost': expected}, SEGMENT, dtype=np.float32)
    assert np.all(actual[step == 0] == 0)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_signed_mass_cost(tmp_path, count, level):
    path = tmp_path / 'mass.npz'
    freeze(path, count)
    replay(path, level, tmp_path)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('fault', ['no_quadratic', 'absolute_step'])
def test_rejects_wrong_cost(tmp_path, monkeypatch, fault, level):
    from neuron_sim.solver.linesearch import ls_mass_delta as _ls_mass_delta
    original = _ls_mass_delta.emit_mass_delta

    def faulty(context, offset, search, mass_search, alpha):
        if fault == 'no_quadratic':
            search = context.binary('scale', search, 0.)
        else:
            alpha = context.binary('abs', alpha)
        return original(context, offset, search, mass_search, alpha)

    monkeypatch.setattr(_ls_mass_delta, 'emit_mass_delta', faulty)
    path = tmp_path / 'mass.npz'
    freeze(path, 7)
    with pytest.raises(AssertionError, match='solver_cost: .* > '):
        replay(path, level, tmp_path)
