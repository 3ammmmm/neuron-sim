from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.linesearch.search_mass_delta import search_mass_delta
from neuron_sim.types import make_data_class
from tests.support import fixtures as testing


def batch(count):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
        <joint type="slide" axis="1 0 0"/><geom size=".1" mass="2"/>
        <body><joint type="slide" axis="1 0 0"/><geom size=".1" mass="1"/></body>
        </body></worldbody></mujoco>''')
    state = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, state)
    dense = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, state, dense)
    assert dense[0, 1] != 0
    rng = np.random.default_rng(166)
    offset, search = (rng.uniform(-100, 100, (count, mjm.nv)).astype(np.float32) for _ in range(2))
    alpha = rng.uniform(0, 5, count).astype(np.float32)
    if count == 1:
        offset[0], search[0], alpha[0] = (2**20, 0), (-1, 1), 2**-6
    else:
        offset[:4], search[:4], alpha[:4] = (96, 32), (-64, 16), (0, 0.5, 1, 5)
        offset[4], search[4], alpha[4] = offset[1], -search[1], alpha[1]
    data = make_data_class(('M', 'offset', 'search', 'alpha', 'mass_delta'))(
        nenv=count, dtype=np.float32, M=np.tile(state.M.astype(np.float32), (count, 1)),
        offset=offset, search=search, alpha=alpha, mass_delta=np.full(count, np.nan, np.float32))
    return loader.put_model(mjm), data, np.broadcast_to(dense, (count, *dense.shape))


def compiled(program, data, folder):
    from tests.support.compiled import fresh

    compiler = fresh()
    args, = program.batches(data)
    neff, result = compiler.compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    return result.reshape(-1)[:data.nenv]


@pytest.mark.parametrize('level', [pytest.param(1, marks=pytest.mark.simulator),
                                   pytest.param(2, marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count,group', [(1, 1), (7, 1), (129, 2)])
def test_mass_delta(count, group, level, tmp_path):
    from neuron_sim.solver.linesearch import ls_mass_delta as _ls_mass_delta
    from tests.support import kernel_contract_checks as _testing

    model, data, dense = batch(count)
    program = _ls_mass_delta.build(model, group)
    if level == 1:
        with _testing.simulator_only():
            actual = program.simulate(data).mass_delta
    else:
        actual = compiled(program, data, tmp_path)
    reference = search_mass_delta(dense.astype(np.float32), data.offset, data.search, data.alpha)
    _testing.assert_kernel_fields('solve_newton@training', '*', {'solver_cost': actual}, {'solver_cost': reference})
    trial = data.alpha.astype(np.float64)[:, None] * data.search
    mass_trial = (dense @ trial[..., None])[..., 0]
    expected = ((data.offset + 0.5 * trial) * mass_trial).sum(axis=1)
    testing.assert_fields({'solver_cost': actual}, {'solver_cost': expected}, 'solve_newton@training', dtype=np.float32)
    if count > 1:
        assert actual[0] == 0


@pytest.mark.compiled
def test_compiles():
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles('_ls_mass_delta', 'pendula') > 0


@pytest.mark.parametrize('level', [pytest.param(1, marks=pytest.mark.simulator),
                                   pytest.param(2, marks=pytest.mark.compiled)])
def test_empty_direction(level, tmp_path):
    from neuron_sim.solver.linesearch import ls_mass_delta as _ls_mass_delta
    from tests.support import kernel_contract_checks as _testing

    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    data = make_data_class(('alpha', 'mass_delta'))(nenv=1, dtype=np.float32, alpha=np.ones(1, np.float32),
                                                    mass_delta=np.full(1, np.nan, np.float32))
    program = _ls_mass_delta.build(model)
    if level == 1:
        with _testing.simulator_only():
            actual = program.simulate(data).mass_delta
    else:
        actual = compiled(program, data, tmp_path)
    np.testing.assert_array_equal(actual, np.zeros(1, np.float32), strict=True)
