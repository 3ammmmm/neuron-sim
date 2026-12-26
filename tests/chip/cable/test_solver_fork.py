"""The cable handle on Trainium: a Sim.fork branch binds its own frames, and a reset row reads its reset state."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from tests.cable.core import test_cable_step_entry as cases
from tests.cable.test_solver_reset_fork import COUNT, MOVING, _advance, attached

pytestmark = pytest.mark.chip


def test_fork_branch_controls_never_reach_the_template(tmp_path):
    sim = attached('trainium')
    _advance(sim)
    path = tmp_path / 'state.bin'
    sim.save(path)
    branch = sim.fork(path)
    template, handle = sim.solver('cable'), branch.solver('cable')
    assert handle._cable._frames is not template._cable._frames
    stiffness = cases.inputs(COUNT, 0, None)[1]['stiffness']
    branch.step()
    handle.write(stiffness=np.float32(4.0), speed=np.float32(-0.625))
    assert template._cable._frames._controls['stiffness'] == stiffness
    assert handle._cable._frames._controls['stiffness'] == np.float32(4.0)

    # The template's next frame keeps its own controls: it steps like a Sim that was never forked.
    other = attached('trainium')
    _advance(other)
    _advance(sim)
    _advance(other)
    for name in MOVING:
        equal(template.committed(name)[name], other.solver('cable').committed(name)[name], err_msg=name)


def test_committed_after_reset_is_the_reset_state():
    sim = attached('trainium')
    solver = sim.solver('cable')
    initial = solver.committed()
    _advance(sim, 2)
    moved = solver.committed()
    sim.reset([1])
    after = solver.committed()
    for name, value in initial.items():
        equal(after[name][1], value[1], err_msg=name)
        equal(after[name][[0, 2]], moved[name][[0, 2]], err_msg=name)
