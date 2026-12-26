# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_forward.c (MuJoCo 4.1.0).
"""Adapted from MuJoCo 4.1.0 engine_forward.c: mj_RungeKutta and mj_fwdActuation."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.rigid.integrators import rk4_final_state as _rk4_final_state
from neuron_sim.rigid.integrators.rk4_stage_state import reference as _rk4_stage_state
from tests.rigid.integrators.test_rk4_stage_rows import _geometry, _rows


def _c_stages(mjm, source, dtype):
    previous = source
    for fraction in (0., .5, .5, 1.):
        ref = mujoco.MjData(mjm)
        step = fraction * mjm.opt.timestep
        ref.time = dtype(source.time + step)
        ref.ctrl[:] = source.ctrl
        ref.qpos[:] = (source.qpos + step * previous.qvel).astype(dtype)
        ref.qvel[:] = (source.qvel + step * previous.qacc).astype(dtype)
        ref.act[:] = (source.act + step * previous.act_dot).astype(dtype)
        mujoco.mj_forward(mjm, ref)
        yield ref
        previous = ref


def _forward(model, state):
    state = _geometry(model, state)
    for segment in ('crb', 'factor_m', 'transmission', 'com_vel', 'velocity', 'passive', 'rne',
                    'actuation', 'acceleration'):
        state = run_segment(model, state, segment, device='reference')
    return run_segment(model, _rows(model, state), 'solve_cg', device='reference')


CASES = (
    (.2578125, -1., (0, 1, 1, 1)),
    (.265, -1., (0, 1, 1, 0)),
    (.5, 0., (0, 0, 0, 0)),
)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cases', [(case,) for case in CASES] + [CASES], ids=['enter', 'release', 'separated', 'mixed'])
def test_rk4_contact_activation(dtype, cases):
    from tests.support.mujoco_reference import metrics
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
    model = loader.put_model(mjm).cast(dtype)
    sources = []
    for lane, (height, speed, _) in enumerate(cases):
        source = mujoco.MjData(mjm)
        source.qpos[0], source.qvel[0] = dtype(height), dtype(speed)
        source.act[0], source.ctrl[0] = .25, .75 + lane / 8
        sources.append(source)
    initial = loader.put_data(mjm, sources, model, dtype)
    tolerances = metrics.Tolerances.load()

    def check(actual, references, segment, *fields):
        testing.assert_fields({name: getattr(actual, name) for name in fields},
                              {name: np.stack([getattr(ref, name) for ref in references]) for name in fields},
                              segment, dtype=dtype)

    derivatives = []
    state = initial
    trajectories = [_c_stages(mjm, source, dtype) for source in sources]
    for index, refs in enumerate(zip(*trajectories, strict=True)):
        if index:
            stage = _rk4_stage_state.run(model, initial, derivatives, stage=index)
            state = state.replace(qpos=stage.qpos, qvel=stage.qvel, act=stage.act, time=stage.time)
        check(state, refs, 'integrate_rk4', 'qpos', 'qvel', 'act')
        state = _forward(model, state)
        check(state, refs, 'actuation', 'act_dot', 'qfrc_actuator')
        check(state, refs, 'solve_cg@validation', 'qacc', 'qfrc_constraint')
        contacts = []
        replay = []
        for lane, ref in enumerate(refs):
            assert ref.ncon == cases[lane][2][index]
            assert np.any(state.qfrc_constraint[lane]) == bool(ref.ncon)
            contacts.append(mjref.contacts(mjm, ref))
            if dtype == np.float32:
                replay.append(metrics.replay32_source(mjm, ref.geom_xpos, ref.geom_xmat, contacts[-1]))
        matched = metrics.match_contacts(mjm, contacts, loader.get_data(model, state), 'contact_assemble',
                                         tolerances, np.dtype(dtype).name, dtype, replay=replay)
        for result in matched.results:
            assert result.ok, f'stage {index + 1}: {result.line()}'
        derivatives.append((state.qvel.copy(), state.qacc.copy(), state.act_dot.copy()))

    for lane, source in enumerate(sources):
        assert np.unique([rate[lane] for _, _, rate in derivatives]).size == 4
        mujoco.mj_step(mjm, source)
    final = _rk4_final_state.run(model, initial, derivatives)
    check(final, sources, 'integrate_rk4', 'qpos', 'qvel', 'act')
    stale = [(velocity, acceleration, derivatives[0][2]) for velocity, acceleration, _ in derivatives]
    wrong = _rk4_final_state.run(model, initial, stale)
    with pytest.raises(AssertionError, match='^act:'):
        check(wrong, sources, 'integrate_rk4', 'act')
