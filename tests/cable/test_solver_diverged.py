"""A cable that diverges (NaN or Inf) in one environment stops only that environment: the handle reads the
batch, binds the next frame for the other rows, keeps the diverged row as it is, and Sim.reset recovers it."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from tests.cable.test_solver_reset_fork import MOVING, _advance, attached

BAD = 1


def _poison(sim, env=BAD):
    """Put a NaN into the committed position of the first live node of ``env``."""
    restored = np.array(sim._data.restored, copy=True)
    ids = sim.solver('cable').committed('node_id')['node_id'][env]
    cable, slot = np.argwhere(ids >= 0)[0]
    restored[env, cable, slot, 1] = np.nan
    sim._data = sim._data.replace(restored=restored)


@pytest.mark.simulator
def test_diverged_row_does_not_stop_the_batch():
    sim = attached('sim')
    solver = sim.solver('cable')
    _advance(sim)
    sim.step()
    _poison(sim)
    equal(solver.diverged(), [False, True, False])
    snapshot = solver.read()
    assert np.isnan(snapshot['position'][BAD]).any()
    assert np.isfinite(snapshot['position'][[0, 2]]).all()
    kept = {name: np.array(getattr(sim._data, name), copy=True) for name in ('initial', 'controls', 'restored')}

    solver.write()       # binds rows 0 and 2, keeps the diverged row
    for name, value in kept.items():
        equal(getattr(sim._data, name)[BAD], value[BAD], err_msg=name)
    assert not np.array_equal(sim._data.initial[0], kept['initial'][0])
    sim.step()
    assert np.isfinite(solver.committed('position')['position'][[0, 2]]).all()

    sim.reset([BAD])
    assert not solver.diverged().any()
    _advance(sim)
    after = solver.committed()
    for name in MOVING:
        assert np.isfinite(after[name]).all(), name


@pytest.mark.simulator
def test_load_adds_nothing_to_a_diverged_row():
    """Loads (from the cable terms or a joined link) go to the other rows; the diverged row keeps its controls, so
    they do not pile up in it from step to step."""
    sim = attached('sim')
    solver = sim.solver('cable')
    _advance(sim)
    sim.step()
    _poison(sim)
    solver.write()
    snapshot = solver.committed()
    before = np.array(sim._data.controls, copy=True)
    solver.load(snapshot['node_id'], force=np.ones(snapshot['position'].shape, np.float32),
                mass=np.full(snapshot['node_id'].shape, 2, np.float32))
    after = sim._data.controls
    equal(after[BAD], before[BAD])
    assert not np.array_equal(after[[0, 2]], before[[0, 2]])


@pytest.mark.simulator
def test_write_refuses_a_nan_row_whose_commit_is_finite():
    """A NaN target row in an environment whose commit is finite is a user error: the write is refused, naming the
    environment, and nothing is bound (the same rule as on trainium)."""
    sim = attached('sim')
    solver = sim.solver('cable')
    _advance(sim)
    sim.step()
    target = solver.read()
    ids = target['node_id'][BAD]
    cable, slot = np.argwhere(ids >= 0)[0]
    target['position'][BAD, cable, slot, 0] = np.nan
    kept = {name: np.array(getattr(sim._data, name), copy=True) for name in ('initial', 'controls', 'restored')}

    with pytest.raises(ValueError, match=r'environments \[1\]'):
        solver.write(target=target)
    for name, value in kept.items():
        equal(getattr(sim._data, name), value, err_msg=name)
    solver.write()
    sim.step()
    assert not solver.diverged().any()


@pytest.mark.simulator
def test_write_of_a_grid_read_from_a_diverged_row_keeps_that_row():
    sim = attached('sim')
    solver = sim.solver('cable')
    _advance(sim)
    sim.step()
    _poison(sim)
    kept = {name: np.array(getattr(sim._data, name), copy=True) for name in ('initial', 'controls', 'restored')}

    solver.write(target=solver.read())     # the read holds the diverged row as it is; no refusal
    for name, value in kept.items():
        equal(getattr(sim._data, name)[BAD], value[BAD], err_msg=name)
    equal(solver.diverged(), [False, True, False])
