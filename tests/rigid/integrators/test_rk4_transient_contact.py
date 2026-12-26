# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_forward.c (MuJoCo 4.1.0).
"""Stage-by-stage reference adapted from MuJoCo 4.1.0 engine_forward.c, mj_RungeKutta."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.rigid.integrators.rk4_stage_state import reference as _rk4_stage_state
from neuron_sim.rigid.integrators.rk4_increment import rk4_increment
from tests.rigid.integrators.test_rk4_contact_acceleration import _assembled


def _c_stages(mjm, source, dtype):
    previous = source
    for fraction in (0., .5, .5, 1.):
        ref = mujoco.MjData(mjm)
        step = fraction * mjm.opt.timestep
        ref.qpos[:] = source.qpos
        mujoco.mj_integratePos(mjm, ref.qpos, previous.qvel, step)
        ref.qpos[:] = ref.qpos.astype(dtype)
        ref.qvel[:] = (source.qvel + step * previous.qacc).astype(dtype)
        ref.time = dtype(source.time + step)
        mujoco.mj_forward(mjm, ref)
        yield ref
        previous = ref


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('height', 'speed', 'counts'), [
    (.2578125, -1., (0, 1, 1, 1)),
    (.265, -1., (0, 1, 1, 0)),
    (.5, 0., (0, 0, 0, 0)),
], ids=['enter', 'release', 'separated'])
def test_transient_contact(dtype, height, speed, counts):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference import segments

    cg = segments.get('solve_cg')
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option timestep=".03125" gravity="0 0 -8" cone="pyramidal"/>
      <worldbody><geom type="plane" size="1 1 .1"/>
        <body><freejoint/><geom type="sphere" size=".25" mass="1"/></body></worldbody></mujoco>''')
    mjm = mjref.with_options(mjm, {**cg.opt, **cg.variants['validation']})
    model = loader.put_model(mjm).cast(dtype)
    source = mujoco.MjData(mjm)
    source.qpos[2], source.qvel[2] = dtype(height), dtype(speed)
    initial = loader.put_data(mjm, [source], model, dtype)
    tolerances = metrics.Tolerances.load()

    def check(label, key, field, got, want):
        rule = tolerances.lookup(key, field, np.dtype(dtype).name) if want.dtype.kind == 'f' else (0, 0)
        result = metrics.check_array(field, got, want, *rule, dtype)
        assert result.ok, f'{label}: {result.line()}'

    derivatives = []
    reference_acc = []
    state = initial
    for index, ref in enumerate(_c_stages(mjm, source, dtype)):
        if index:
            stage = _rk4_stage_state.run(model, initial, derivatives, stage=index)
            state = state.replace(qpos=stage.qpos, qvel=stage.qvel, act=stage.act, time=stage.time)
        for field in ('qpos', 'qvel'):
            check(index, 'integrate_rk4', field, getattr(state, field), getattr(ref, field)[None, :])
        state = run_segment(model, _assembled(model, state), cg.name, device='reference')
        assert ref.ncon == counts[index]
        check(index, 'contact_assemble', 'ncon', state.ncon, np.array([ref.ncon]))
        active = np.arange(state.efc_active.shape[1])[None, :] < ref.nefc
        check(index, 'constraint_assemble', 'efc_active', state.efc_active, active)
        for field in ('qacc', 'qfrc_constraint'):
            check(index, 'solve_cg@validation', field, getattr(state, field), getattr(ref, field)[None, :])
        assert np.any(state.qfrc_constraint) == np.any(ref.qfrc_constraint) == bool(ref.ncon)
        derivatives.append((state.qvel, state.qacc, state.act_dot))
        reference_acc.append(ref.qacc.copy())

    rates = [np.stack(values, axis=1) for values in zip(*derivatives, strict=True)]
    _, delta, _ = rk4_increment(*rates, mjm.opt.timestep)
    expected = mjm.opt.timestep * np.average(reference_acc, axis=0, weights=(1, 2, 2, 1))[None, :]
    check('increment', 'integrate_rk4', 'qvel', delta, expected)
    check('final', 'integrate_rk4', 'qvel', initial.qvel + delta, source.qvel + expected)
