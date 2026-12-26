"""pbd_hinge_plastic as a term of the PBD step, against the operator on the continued step."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.pbd.wiring.test_pbd_axial_creep import HINGES, advanced, attached, compare, rows, start

CONSTANTS = dict(rest_angle=rows([.5]), yield_min=rows([-.1]), yield_max=rows([.1]), compliance=rows([1e-3]),
                 hinges=HINGES, constraint_valid=rows([True], bool), iterations=2, substeps=1,
                 hinge_id=np.array([7]))
CARRIED = dict(hinge_active=rows([False], bool), hinge_angle=rows([0]), hinge_rest_angle=rows([0]))


def test_hinge_plastic_continues_the_step():
    state = advanced()
    sim = attached(ops.Use('pbd_hinge_plastic', **CONSTANTS), carried=CARRIED)
    sim.step()
    history = ops.reference('pbd_hinge_plastic', 'HingeHistory')(
        rows([7], np.int64), HINGES, CARRIED['hinge_active'], CARRIED['hinge_angle'], CARRIED['hinge_rest_angle'])
    result = ops.reference('pbd_hinge_plastic')(**start(state), **CONSTANTS, history=history)
    compare(sim, {'position': result.position, 'velocity': result.velocity,
                  'hinge_active': result.history.active, 'hinge_angle': result.history.angle,
                  'hinge_rest_angle': result.history.rest_angle},
            {'position': state['position'], 'velocity': state['velocity'], **CARRIED})


def test_hinge_plastic_needs_its_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        attached(ops.Use('pbd_hinge_plastic', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        attached(ops.Use('pbd_hinge_plastic'), carried=CARRIED)


def test_configure_refuses_the_hinge_identity_and_names_the_history():
    from neuron_sim.errors import OptionsError

    sim = attached(ops.Use('pbd_hinge_plastic', **CONSTANTS), carried=CARRIED)
    sim.step()
    for constant, value in (('hinge_id', np.array([8])), ('hinges', HINGES[:, ::-1].copy())):
        with pytest.raises(OptionsError, match=f'{constant}.*hinge_active'):
            sim.configure('pbd_hinge_plastic', **{constant: value})
    sim.configure('pbd_hinge_plastic', yield_max=rows([.2]))
