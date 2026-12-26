"""Term constants that size term fields at attach cannot change that size through ``Sim.configure``."""

import numpy as np
import pytest

from neuron_sim import fem, ops
from neuron_sim.errors import OptionsError
from neuron_sim.fem import solver
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML
from tests.fem.wiring.test_fem_relaxation_heat import CONSTANTS


def _check(name, current, **constants):
    solver.Solver.check_configure(None, name, current, constants)


def test_size_table_names_real_constants_and_sizes():
    sizes = {size for spec in solver.MODEL_FIELDS + solver.TERM_FIELDS for size in spec.shape
             if isinstance(size, str)}
    assert solver.Solver.TERM_SIZES is solver.TERM_SIZES
    for term, constants in solver.TERM_SIZES.items():
        assert set(constants) <= set(solver.OPERATORS[term].constants), term
        assert set(constants.values()) <= sizes, term


def test_a_new_cavity_count_is_refused():
    current = dict(cavity=np.array([0, 0, 1]))
    _check('fem_chamber_heat', current, cavity=np.array([1, 1, 0]))
    with pytest.raises(OptionsError, match='cavity gives nfem_cavity 3, attached with 2'):
        _check('fem_chamber_heat', current, cavity=np.array([0, 1, 2]))


def test_a_new_pair_count_is_refused_on_either_side():
    nodes = np.zeros((2, 3), np.int32)
    current = dict(nodes_a=nodes, nodes_b=nodes)
    _check('fem_open_interface_heat', current, nodes_a=nodes + 1, nodes_b=nodes + 2)
    for side in ('nodes_a', 'nodes_b'):
        with pytest.raises(OptionsError, match=f'{side} gives nfem_pair 3, attached with 2'):
            _check('fem_open_interface_heat', current, **{side: np.zeros((3, 3), np.int32)})


def test_a_new_branch_count_is_refused():
    current = {name: CONSTANTS[name] for name in ('branch_lambda', 'branch_mu', 'tau')}
    _check('fem_relaxation_heat', current, tau=CONSTANTS['tau'] * 2)
    with pytest.raises(OptionsError, match='tau gives nfem_branch 3, attached with 1'):
        _check('fem_relaxation_heat', dict(branch_lambda=np.float32(1), branch_mu=np.float32(1),
                                           tau=np.float32(1)), tau=np.ones(3, np.float32))
    with pytest.raises(OptionsError, match='attached with 2'):
        _check('fem_relaxation_heat', current, branch_lambda=np.ones((2, 3), np.float32),
               branch_mu=np.ones((2, 3), np.float32), tau=np.ones((2, 3), np.float32))


def test_other_constants_are_not_checked():
    _check('fem_relaxation_heat', {}, heat_capacity=np.float32(2))
    _check('fem_surface_load', {}, pressure=np.float32(2))


def test_options_say_configure_refuses_a_new_size():
    text = ' '.join(solver.Options.__doc__.split())
    assert 'ns.fem.Solver.TERM_SIZES' in text
    for term, constants in solver.TERM_SIZES.items():
        assert term in text and all(constant in text for constant in constants)


def test_sim_configure_refuses_a_new_branch_count():
    # Sim.configure calls the topic's Solver.check_configure before it stores new term constants.
    mesh, data = _case()
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data, terms=(ops.Use('fem_relaxation_heat', **CONSTANTS),)))
    sim.configure('fem_relaxation_heat', tau=CONSTANTS['tau'] * 2)
    with pytest.raises(OptionsError, match='nfem_branch'):
        sim.configure('fem_relaxation_heat', **{name: np.ones((2, 3), np.float32)
                                                for name in ('branch_lambda', 'branch_mu', 'tau')})
    sim.step()
    assert np.all(np.isfinite(sim.solver('fem').read('temperature')['temperature']))
