"""A pbd write that refuses one field stores none: the masks stay as they were next to a bad carried field."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops


def _attached():
    from tests.pbd.wiring.test_pbd_anchor_budget import CARRIED, CONSTANTS
    from tests.pbd.wiring.test_pbd_axial_creep import attached

    return attached(ops.Use('pbd_anchor_budget', **CONSTANTS), carried=CARRIED)


def test_masks_are_kept_when_a_carried_field_is_refused():
    sim = _attached()
    solver = sim.solver('pbd')
    before = solver.read('enabled', 'anchor_balance')
    wrong = before['anchor_balance'].astype(np.float32 if before['anchor_balance'].dtype == np.float64 else np.float64)
    with pytest.raises(ValueError, match='anchor_balance: expected shape'):
        solver.write(enabled=np.ones_like(before['enabled']), anchor_balance=wrong)
    after = solver.read('enabled', 'anchor_balance')
    assert_array_equal(after['enabled'], before['enabled'])
    assert_array_equal(after['anchor_balance'], before['anchor_balance'])
    solver.write(enabled=np.ones_like(before['enabled']), anchor_balance=before['anchor_balance'])
    assert solver.read('enabled')['enabled'].all()


def test_carried_fields_are_kept_when_a_mask_is_refused():
    sim = _attached()
    solver = sim.solver('pbd')
    before = solver.read('enabled', 'anchor_balance')
    with pytest.raises(ValueError, match='invalid mask'):
        solver.write(enabled=np.ones(before['enabled'].shape, np.int8), anchor_balance=before['anchor_balance'] + 1)
    after = solver.read('enabled', 'anchor_balance')
    assert_array_equal(after['enabled'], before['enabled'])
    assert_array_equal(after['anchor_balance'], before['anchor_balance'])
