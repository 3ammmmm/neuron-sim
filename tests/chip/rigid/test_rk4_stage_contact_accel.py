"""Trainium: the four RK4 stages re-detect contact and solve for each stage acceleration; the stage traces are checked
against MuJoCo C stage by stage and against the NumPy reference with the simulator test's tolerances."""

import mujoco
import numpy as np
import pytest

from tests.rigid.integrators.test_rk4_contact_stage_handoffs import (STATE, _c_stages, _check_links, _check_state,
                                                                    _inputs, _kernel, _numpy_ref, _scene, _trace)
from tests.rigid.integrators import test_rk4_contact_stage_handoffs as simulated
from tests.rigid.integrators.test_rk4_final_state_behaviour import CASES

pytestmark = pytest.mark.chip


@pytest.fixture(scope='module')
def batch():
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference import metrics

    mjm, model, sources, initial = _scene(np.float32, 129)
    kernel = _kernel(model, (initial.nenv + 127) // 128)
    assert kernel.sbuf_peak <= 212984
    args, = kernel.batches(_inputs(model, initial))
    with _testing.trainium_only() as scope:
        outputs = kernel.simulate_batch(*args)
    assert scope.launches == 1
    trace = _trace(model, kernel, outputs, initial)
    _check_links(trace, mjm.opt.timestep)
    numpy_refs, final = _numpy_ref(model, initial)
    reference = list(zip(*(_c_stages(mjm, source, np.float32) for source in sources), strict=True))
    for source in sources:
        mujoco.mj_step(mjm, source)
    expected = {key: np.stack([getattr(source, key) for source in sources]) for key in STATE}
    _check_state(vars(final), expected)
    return mjm, model, trace, numpy_refs, reference, metrics.Tolerances.load()


@pytest.mark.parametrize('path', range(len(CASES)), ids=['enter', 'release', 'separated'])
def test_stage_handoffs_on_trainium(batch, path):
    simulated.test_stage_handoffs(batch, path)
