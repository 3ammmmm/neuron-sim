"""A write on Trainium of a grid with a NaN row follows the same rule as on the simulator: a NaN row whose commit is
finite is a user error and is refused, naming the environment; a row whose commit diverged keeps the frame it was
last bound with, and the batch steps on."""

import numpy as np
import pytest

from neuron_sim.runtime import attach
from tests.cable.test_solver_reset_fork import MOVING, _advance, attached

pytestmark = pytest.mark.chip

BAD = 1


def test_write_refuses_a_nan_row_whose_commit_is_finite():
    sim = attached('trainium')
    solver = sim.solver('cable')
    _advance(sim)
    sim.step()
    target = solver.read()
    ids = target['node_id'][BAD]
    cable, slot = np.argwhere(ids >= 0)[0]
    target['position'][BAD, cable, slot, 0] = np.nan     # a user error: the commit of that row is finite

    with pytest.raises(ValueError, match=r'environments \[1\]'):
        solver.write(target=target)
    solver.write()                                       # nothing was bound: the frame can still be written
    sim.step()
    committed = solver.committed()
    for name in MOVING:
        assert np.isfinite(committed[name]).all(), name
    assert not solver.diverged().any()


def test_write_of_a_grid_read_from_a_diverged_row_keeps_that_row():
    sim = attached('trainium')
    solver = sim.solver('cable')
    _advance(sim)
    sim.step()
    field = solver._cable._field('restored')
    restored = np.array(sim.read(field)[field], copy=True)
    commit = solver.committed('node_id', 'fixed')
    # the first live free node: the step takes a fixed node's position from its support, not from the commit, so
    # a NaN there would be gone after the next step and the row would no longer be diverged
    cable, slot = np.argwhere((commit['node_id'][BAD] >= 0) & ~commit['fixed'][BAD])[0]
    restored[BAD, cable, slot, 1] = np.nan               # the commit of that row diverged
    attach.write_state(sim, **{field: restored})         # the commit is step-written state, not a sim.write input
    assert solver.diverged()[BAD]

    solver.write(target=solver.read())                   # the read holds the diverged row as it is
    sim.step()
    committed = solver.committed()
    for name in MOVING:
        assert np.isfinite(committed[name][[0, 2]]).all(), name
    assert solver.diverged()[BAD]
