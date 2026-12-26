"""The cable handle refuses a bad control in ``write`` as ``Options.attach`` does, and binds nothing."""

import numpy as np
import pytest

from neuron_sim.errors import OptionsError
from tests.cable.test_solver_reset_fork import attached

pytestmark = pytest.mark.simulator


@pytest.mark.parametrize('controls, message', [
    (dict(stifness=1.), r"unknown controls \['stifness'\]"),
    (dict(stiffness=np.nan), r"controls\['stiffness'\] must be finite and nonnegative"),
    (dict(damping=-1.), r"controls\['damping'\] must be finite and nonnegative"),
    (dict(min_length=2., max_length=1.), 'controls min_length must not exceed max_length'),
    (dict(min_length=2.), 'controls min_length must not exceed max_length'),     # max_length 1.5 is bound
    (dict(stiffness=np.ones(7)), r"controls\['stiffness'\] must be float values that broadcast"),
])
def test_a_bad_control_is_refused_and_nothing_is_bound(controls, message):
    sim = attached('sim')
    sim.step()
    solver = sim.solver('cable')
    kept = {name: np.array(value, copy=True) for name, value in solver._cable._controls.items()}
    with pytest.raises(OptionsError, match=message):
        solver.write(**controls)
    assert solver._cable._controls.keys() == kept.keys()
    for name, value in kept.items():
        np.testing.assert_array_equal(solver._cable._controls[name], value, err_msg=name)
    # nothing was bound, so the frame still counts as advanced and the next write binds it
    solver.write()
    with pytest.raises(RuntimeError, match='not advanced'):
        solver.write()
