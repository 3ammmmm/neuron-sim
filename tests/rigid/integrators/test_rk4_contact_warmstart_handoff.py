# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_forward.c (MuJoCo 4.1.0).
"""Adapted from MuJoCo 4.1.0 engine_forward.c: mj_step and mj_RungeKutta."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.rk4_stage_state import reference as _rk4_stage_state
from neuron_sim.rigid.integrators.rk4_increment import rk4_increment
from tests.rigid.integrators.test_rk4_final_state_behaviour import CASES as TRANSIENT_CASES
from tests.rigid.integrators.test_rk4_final_state_behaviour import _c_stages, _forward

CASES = (*TRANSIENT_CASES, (.2421875, 1., (1, 0, 0, 0)), (.21875, 0., (1, 1, 1, 1)))


def handoff_case(dtype, case):
    """Return NumPy reference inputs and the independent C step exit, before any next forward."""
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference import segments

    cg = segments.get('solve_cg')
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <option timestep=".03125" gravity="0 0 -8" cone="pyramidal" integrator="RK4"/>
      <worldbody><geom type="plane" size="1 1 .1"/>
        <body><joint name="z" type="slide" axis="0 0 1"/><geom type="sphere" size=".25" mass="1"/></body>
      </worldbody>
      <actuator><general joint="z" dyntype="filter" dynprm=".0625"/></actuator></mujoco>''')
    mjm = mjref.with_options(mjm, {**cg.opt, **cg.variants['validation']})
    height, speed, _ = case
    source = mujoco.MjData(mjm)
    source.qpos[0], source.qvel[0] = dtype(height), dtype(speed)
    source.act[0], source.ctrl[0] = .25, .75
    model = loader.put_model(mjm).cast(dtype)
    initial = loader.put_data(mjm, [source], model, dtype)
    stepped, = testing.staged(mjm, [source], mujoco.mj_step)
    assert stepped.time == source.time + mjm.opt.timestep and not stepped.warning.number.any()
    return mjm, source, model, initial, stepped


def assert_handoff(actual, expected, dtype):
    """Use the warmstart copy rule; integrate_rk4 only lists state fields."""
    testing.assert_fields({'qacc_warmstart': actual}, {'qacc_warmstart': expected},
                          'integrate_euler', dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('case', CASES, ids=['enter', 'transient', 'separated', 'release', 'contact'])
def test_rk4_contact_warmstart_handoff(dtype, case):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm, source, model, initial, stepped = handoff_case(dtype, case)
    expected = stepped.qacc_warmstart[None].copy()
    stages = list(_c_stages(mjm, source, np.float64))
    matches = [index for index, ref in enumerate(stages) if np.array_equal(ref.qacc[None], expected)]
    assert matches == [3]
    tolerances = metrics.Tolerances.load()
    derivatives = []
    for index, ref in enumerate(_c_stages(mjm, source, dtype)):
        state = _rk4_stage_state.run(model, initial, derivatives, stage=index) if index else initial
        fields = ('qpos', 'qvel', 'act')
        testing.assert_fields({name: getattr(state, name) for name in fields},
                              {name: getattr(ref, name)[None] for name in fields}, 'integrate_rk4', dtype=dtype)
        state = _forward(model, state)
        assert ref.ncon == stages[index].ncon == case[2][index]
        contacts = mjref.contacts(mjm, ref)
        replay = [metrics.replay32_source(mjm, ref.geom_xpos, ref.geom_xmat, contacts)] if dtype == np.float32 else []
        matched = metrics.match_contacts(mjm, [contacts], loader.get_data(model, state), 'contact_assemble',
                                         tolerances, np.dtype(dtype).name, dtype, replay=replay)
        for result in matched.results:
            assert result.ok, f'stage {index + 1}: {result.line()}'
        testing.assert_fields({'qacc': state.qacc}, {'qacc': ref.qacc[None]}, 'solve_cg@validation', dtype=dtype)
        derivatives.append((state.qvel.copy(), state.qacc.copy(), state.act_dot.copy()))

    rates = (np.stack(field, axis=1) for field in zip(*derivatives, strict=True))
    _, delta, _ = rk4_increment(*rates, timestep=model.opt.timestep)
    testing.assert_fields({'qvel': initial.qvel + delta}, {'qvel': stepped.qvel[None]}, 'integrate_rk4', dtype=dtype)
    weighted = delta / dtype(model.opt.timestep)
    accelerations = [qacc for _, qacc, _ in derivatives]
    assert_handoff(accelerations[matches[0]], expected, dtype)
    for wrong in (initial.qacc_warmstart, *accelerations[:-1], weighted, stepped.qacc[None].astype(dtype)):
        with pytest.raises(AssertionError, match=r'^qacc_warmstart: .* > '):
            assert_handoff(wrong, expected, dtype)
