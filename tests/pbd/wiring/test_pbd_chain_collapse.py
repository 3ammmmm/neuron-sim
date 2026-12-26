"""pbd_chain_collapse as a term of the PBD step, against the operator on the continued step.

The chain runs through nodes 0, 1, 3 and 2; node 1 is removed, its mass and momentum go to node 3
(node 0 is fixed), the link from node 0 now reaches node 3, and node 1 leaves the step state.
"""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import masses
from tests.pbd.wiring.test_pbd_axial_creep import NENV, advanced, attached, compare, rows, start

CHAINS = np.array([[0, 1, 3, 2]])
CONSTANTS = dict(chains=CHAINS, iterations=2)
CARRIED = dict(collapse_rest_length=rows([[1, 1.5, 1, 0]]), collapse_compliance=rows([[.25, 0, .1, 0]]),
               collapse_multiplier=rows([[0, 0, 0, 0]]), collapse_requests=rows([[1]], np.int64))


def test_chain_collapse_continues_the_step():
    state = advanced()
    sim = attached(ops.Use('pbd_chain_collapse', **CONSTANTS), carried=CARRIED)
    sim.step()
    inputs = start(state)
    mass, _ = masses(state['inv_mass'], state['valid'])
    chain = ops.reference('pbd_chain_collapse', 'ChainState')(
        np.repeat(CHAINS, NENV, axis=0), inputs['position'][:, CHAINS[0]], inputs['velocity'][:, CHAINS[0]],
        mass[:, CHAINS[0]], CARRIED['collapse_rest_length'][:, 0], CARRIED['collapse_compliance'][:, 0],
        CARRIED['collapse_multiplier'][:, 0])
    result = ops.reference('pbd_chain_collapse')(inputs['timestep'], chain, inputs['acceleration'][:, CHAINS[0]],
                                                 CARRIED['collapse_requests'][:, 0], 2)
    assert result.accepted.all()
    kept = [0, 2, 3]
    position, velocity = state['position'].copy(), state['velocity'].copy()
    position[:, CHAINS[0, kept]] = result.state.position[:, kept]
    velocity[:, CHAINS[0, kept]] = result.state.velocity[:, kept]
    inv_mass = state['inv_mass'].copy()
    inv_mass[:, 1] = 0
    inv_mass[:, 3] = 1 / result.state.mass[:, 2]
    valid = state['valid'].copy()
    valid[:, 1] = False
    compare(sim, {'position': position, 'velocity': velocity, 'inv_mass': inv_mass, 'valid': valid,
                  'fixed': valid & (inv_mass == 0), 'dynamic': valid & (inv_mass > 0),
                  'collapse_rest_length': result.state.rest_length[:, None],
                  'collapse_compliance': result.state.compliance[:, None],
                  'collapse_multiplier': result.state.multiplier[:, None],
                  'collapse_requests': np.full_like(CARRIED['collapse_requests'], -1)},
            {'position': state['position'], 'velocity': state['velocity'], 'inv_mass': state['inv_mass'],
             'valid': state['valid'], 'fixed': state['fixed'], 'dynamic': state['dynamic'], **CARRIED})


def test_chain_collapse_needs_its_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        attached(ops.Use('pbd_chain_collapse', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        attached(ops.Use('pbd_chain_collapse'), carried=CARRIED)
