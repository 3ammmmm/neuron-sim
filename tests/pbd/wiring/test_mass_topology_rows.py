"""PBD terms that change node masses or chain topology, and one environment that cannot step.

pbd_mass_ports, pbd_mass_transfer and pbd_chain_collapse hold a row whose nodes went non-finite, or
whose per-step request is not finite (or negative, for a transfer), and the other rows step on; a
NaN in environment 0 is covered, because pbd_mass_ports once built its shared binding from that row.
Also here: the constants that name the slots of these terms are checked at the first step, and
``sim.configure`` refuses the constants that name the items their history belongs to.
"""

import numpy as np
import pytest

from neuron_sim import ops
from tests.pbd.wiring import test_pbd_chain_collapse as chain_collapse
from tests.pbd.wiring import test_pbd_mass_ports as mass_ports
from tests.pbd.wiring import test_pbd_mass_transfer as mass_transfer
from tests.pbd.wiring.test_pbd_axial_creep import attached
from tests.pbd.wiring.test_term_rows import BAD, _mixed, check_rows

TERMS = {
    'pbd_chain_collapse': chain_collapse,
    'pbd_mass_ports': mass_ports,
    'pbd_mass_transfer': mass_transfer,
}


@pytest.mark.parametrize('name', sorted(TERMS))
def test_a_diverged_row_keeps_its_state_and_the_others_step_on(name):
    module = TERMS[name]
    term = (ops.Use(name, **module.CONSTANTS),)
    held, clean, plain = _mixed(term, module.CARRIED, poison=True), _mixed(term, module.CARRIED), _mixed(poison=True)
    for _ in range(2):
        for sim in (held, clean, plain):
            sim.step()
    assert np.isnan(held.solver('pbd').read('position')['position'][BAD]).any()
    check_rows(held, clean, plain, ('position', 'velocity', *module.CARRIED), dict(module.CARRIED))


@pytest.mark.parametrize('name, field, value', [
    ('pbd_mass_ports', 'port_request', np.nan),
    ('pbd_mass_ports', 'port_request', np.inf),
    ('pbd_mass_transfer', 'transfer_requested', np.nan),
    ('pbd_mass_transfer', 'transfer_requested', -1.),
])
def test_a_row_with_a_bad_request_keeps_its_state_and_the_others_step_on(name, field, value):
    module = TERMS[name]
    term = (ops.Use(name, **module.CONSTANTS),)
    held, clean, plain = _mixed(term, module.CARRIED), _mixed(term, module.CARRIED), _mixed()
    request = np.array(module.CARRIED[field], copy=True)
    request[BAD, 0] = value
    held.solver('pbd').write(**{field: request})
    for sim in (held, clean, plain):
        sim.step()
    check_rows(held, clean, plain, ('position', 'velocity', *module.CARRIED), dict(module.CARRIED, **{field: request}))


def test_mass_ports_hold_a_row_whose_inflow_velocity_is_not_finite():
    term = (ops.Use('pbd_mass_ports', **mass_ports.CONSTANTS),)
    held, clean, plain = _mixed(term, mass_ports.CARRIED), _mixed(term, mass_ports.CARRIED), _mixed()
    inflow = np.array(mass_ports.CARRIED['port_inflow_velocity'], copy=True)
    inflow[BAD, 0] = np.nan                      # port 0 takes mass in (positive request)
    held.solver('pbd').write(port_inflow_velocity=inflow)
    for sim in (held, clean, plain):
        sim.step()
    kept = dict(mass_ports.CARRIED, port_inflow_velocity=inflow)
    check_rows(held, clean, plain, ('position', 'velocity', *mass_ports.CARRIED), kept)


@pytest.mark.parametrize('nodes', [[0, 1, 1, 2], [-1, 1, 2, 3], [0, 1, 2, 9], [[0, 1, 2, 3]], [0., 1., 2., 3.]])
def test_mass_ports_refuse_nodes_that_are_not_distinct_pbd_nodes(nodes):
    constants = dict(mass_ports.CONSTANTS, nodes=np.array(nodes))
    sim = attached(ops.Use('pbd_mass_ports', **constants), carried=mass_ports.CARRIED)
    with pytest.raises(ValueError, match='pbd_mass_ports: nodes must be'):
        sim.step()


@pytest.mark.parametrize('chains', [[[0, 1, 3, 9]], [[0, -2, 3, 2]], [0, 1, 3, 2], [[0., 1., 3., 2.]]])
def test_chain_collapse_refuses_chains_outside_the_pbd_nodes(chains):
    constants = dict(chain_collapse.CONSTANTS, chains=np.array(chains))
    sim = attached(ops.Use('pbd_chain_collapse', **constants), carried=chain_collapse.CARRIED)
    with pytest.raises(ValueError, match='pbd_chain_collapse: chains must be'):
        sim.step()


def test_chain_collapse_still_refuses_a_node_listed_twice():
    constants = dict(chain_collapse.CONSTANTS, chains=np.array([[0, 1, 1, 2]]))
    sim = attached(ops.Use('pbd_chain_collapse', **constants), carried=chain_collapse.CARRIED)
    with pytest.raises(ValueError, match='appears twice in chains'):
        sim.step()


# term -> (constants naming its history slots, fields that clear it)
IDENTITY = {
    'pbd_chain_collapse': (('chains',), 'collapse_rest_length, collapse_compliance, collapse_multiplier'),
    'pbd_mass_ports': (('nodes', 'endpoints'), 'port_mass, port_multiplier, port_history_valid'),
    'pbd_mass_transfer': (('endpoints', 'rest_length', 'compliance'),
                          'transfer_history_valid, transfer_history_multiplier'),
}


@pytest.mark.parametrize('name', sorted(IDENTITY))
def test_configure_refuses_the_constants_that_name_history_slots(name):
    from neuron_sim.errors import OptionsError

    module = TERMS[name]
    constants, fields = IDENTITY[name]
    sim = attached(ops.Use(name, **module.CONSTANTS), carried=module.CARRIED)
    for constant in constants:
        with pytest.raises(OptionsError, match=f'{constant}.*{fields}'):
            sim.configure(name, **{constant: module.CONSTANTS[constant]})
    sim.configure(name, iterations=1)
