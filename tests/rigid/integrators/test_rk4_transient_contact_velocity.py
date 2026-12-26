"""rk4_transient_contact_velocity: the free-sphere contact RK4 program against the C RK4 step.

The program is launched port by port (``ns.ops.launch``) on a centred free sphere above a plane, the shape its
build accepts, entering, leaving and away from the contact.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from tests.rigid.integrators.test_rk4_contact_stage_handoffs import _inputs, _scene
from tests.rigid.integrators.test_rk4_final_state_behaviour import CASES
from tests.support import fixtures as testing


@pytest.mark.simulator
def test_end_velocity_and_contact_counts_match_the_c_step():
    from neuron_sim.rigid.integrators import rk4_transient_contact_velocity as unit

    mjm, model, sources, initial = _scene(np.float32, len(CASES))
    kernel = unit.build(model)
    assert kernel.segment == unit.BINDING.segment and kernel.writes == unit.BINDING.writes
    state = _inputs(model, initial)
    names = kernel.reads if kernel.input_names is None else kernel.input_names
    ports = {name: np.ascontiguousarray(getattr(state, name), np.float32) for name in names}
    result = ops.launch(kernel, device='simulator', **ports)
    for source in sources:
        mujoco.mj_step(mjm, source)
    expected = np.stack([source.qvel for source in sources])
    qvel = np.asarray(result['qvel']).reshape(initial.nenv, mjm.nv)
    testing.assert_fields({'qvel': qvel}, {'qvel': expected}, 'integrate_rk4', dtype=np.float32)
    counts = np.asarray(result['ncon']).reshape(initial.nenv, 4)
    np.testing.assert_array_equal(counts, [case[2] for case in CASES])
