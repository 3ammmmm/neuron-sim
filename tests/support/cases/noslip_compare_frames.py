"""Single-environment C frames and checks for the Newton → NoSlip → Euler boundaries."""

from copy import copy
from dataclasses import dataclass

import mujoco
import numpy as np

from neuron_sim.runtime import loader
from tests.support.cases import noslip_step_reference as ref
from tests.solver.sleep.test_newton_islands_reference import runner

STATE = ('qpos', 'qvel', 'qacc_warmstart', 'qfrc_applied', 'time')
OUTPUT = ('efc_force', 'qfrc_constraint', 'qacc')


@dataclass(frozen=True)
class Frame:
    entry: mujoco.MjData
    source: mujoco.MjData
    newton: mujoco.MjData
    post_source: mujoco.MjData
    solved: mujoco.MjData
    integration: mujoco.MjData
    advanced: mujoco.MjData


def _reference(model, entry, dtype, iterations):
    assert model.opt.noslip_iterations == 0 and iterations in (0, 1)
    if dtype == np.float32:
        ref.mjref.round_data_f32(entry)
    source, newton = ref.c_reference(model, entry, dtype)
    active = copy(model)
    active.opt.noslip_iterations = iterations
    post_source, solved = ref.c_reference(active, entry, dtype) if iterations else (source, copy(newton))
    integration = copy(solved)
    if dtype == np.float32:
        ref.mjref.round_data_f32(integration)
    advanced = copy(integration)
    mujoco.mj_Euler(active, advanced)
    return active, Frame(entry, source, newton, post_source, solved, integration, advanced)


def paired_frames(case='moving', dtype=np.float32, steps=6):
    """Return the disabled C model and independent off/on histories indexed by iteration count."""
    model, initial = ref._scene(case, dtype)
    histories = ([], [])
    for iterations, history in enumerate(histories):
        state = initial
        for index in range(steps):
            entry = runner.state_only(model, state)
            entry.qfrc_applied[-1] = 1000 if case == 'release' and index == 2 else 0
            _, frame = _reference(model, entry, dtype, iterations)
            history.append(frame)
            state = frame.advanced
    return model, histories


def check_frame(model, iterations, entry, newton, solved, integration, advanced):
    """Score one measured engine Data row per stage, using only this step's actual entry.

    Newton and solved may be segment outputs. Integration is the full pre-Euler snapshot;
    supply its static layout tags when the schedule does not materialize them.
    """
    dtype = entry.dtype
    assert entry.qpos.shape == (1, model.nq)
    state = mujoco.MjData(model)
    for field in STATE:
        setattr(state, field, getattr(entry, field)[0])
        np.testing.assert_array_equal(getattr(integration, field), getattr(entry, field), err_msg=field)
    active, frame = _reference(model, state, dtype, iterations)
    engine = loader.put_model(model).cast(dtype)
    owners = integration.efc_id[integration.efc_active]
    assert np.all((owners >= 0) & (owners < integration.contact_dist.shape[1]))
    rows = ref._rows(model, frame.source, integration)
    assert integration.ncon[0] == frame.source.ncon and not integration.overflow_count.any()
    ratios = []
    for config, source, result in ((model, frame.source, newton), (active, frame.post_source, solved)):
        np.testing.assert_array_equal(result.efc_active, integration.efc_active)
        assert result.qacc.dtype == dtype
        assert not result.efc_force[~integration.efc_active].any()
        ref._check_solve(config, source, result, rows)
        joint = result.efc_force[:, rows] @ integration.efc_J[0, rows]
        ratios.append(ref._ratio('J.T @ efc_force', result.qfrc_constraint, joint, dtype))
    seed = integration.replace(**{field: getattr(newton, field) for field in OUTPUT})
    corrected = ref._correct(engine, seed, rows, iterations)
    for field in OUTPUT:
        value = getattr(solved, field)
        ratios.append(ref._ratio(field, value, getattr(corrected, field), dtype))
        np.testing.assert_array_equal(getattr(integration, field), value, err_msg=f'Euler input {field}')
    replay = copy(frame.integration)
    replay.qacc[:] = integration.qacc[0]
    mujoco.mj_Euler(active, replay)
    ref._fields(advanced, replay, 'integrate_euler', ('qpos', 'qvel', 'time', 'qacc_warmstart'))
    np.testing.assert_array_equal(advanced.qacc_warmstart, integration.qacc)
    return max(ratios)
