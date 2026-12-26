# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_forward.c (MuJoCo 4.1.0).
"""RK4 handoff against MuJoCo 4.1.0 engine_forward.c, mj_RungeKutta."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.rigid.integrators import rk4_final_state as _rk4_final_state
from neuron_sim.rigid.integrators.rk4_stage_state import reference as _rk4_stage_state
from tests.rigid.integrators.test_rk4_contact_acceleration import _assembled
from tests.constraint.core.test_efc_jac import compile_program
from tests.rigid.integrators.test_rk4_transient_contact import _c_stages
from tests.rigid.integrators.test_rk4_contact_warmstart_handoff import assert_handoff

CASES = (
    (.2578125, -1., (0, 1, 1, 1)),
    (.265, -1., (0, 1, 1, 0)),
    (.5, 0., (0, 0, 0, 0)),
    (.2421875, 1., (1, 0, 0, 0)),
    (.21875, 0., (1, 1, 1, 1)),
)


def _scene(count, offset, dtype):
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference import segments

    cg = segments.get('solve_cg')
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <option timestep=".03125" gravity="0 0 -8" cone="pyramidal" integrator="RK4"/>
      <default><geom solimp=".875 .875 .001" solref=".0625 1"/></default>
      <worldbody><geom type="plane" size="1 1 .1"/>
        <body><freejoint/><geom type="sphere" size=".25" mass="1"/></body></worldbody></mujoco>''')
    mjm = mjref.with_options(mjm, {**cg.opt, **cg.variants['validation']})
    sources, paths = [], []
    for lane in range(count):
        index = (lane + offset) % len(CASES)
        height, speed, path = CASES[index]
        source = mujoco.MjData(mjm)
        source.qpos[2], source.qvel[2] = dtype(height), dtype(speed)
        source.qacc_warmstart[2] = -64 - lane
        sources.append(source)
        paths.append(path)
    return mjm, sources, np.array(paths)


def _reference(mjm, sources, paths, dtype):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    model = loader.put_model(mjm).cast(dtype)
    initial = loader.put_data(mjm, sources, model, dtype)
    stepped = testing.staged(mjm, sources, mujoco.mj_step)
    expected = {name: np.stack([getattr(frame, name) for frame in stepped])
                for name in ('qpos', 'qvel', 'qacc_warmstart', 'qacc')}
    stages = zip(*(_c_stages(mjm, source, dtype) for source in sources), strict=True)
    tolerances = metrics.Tolerances.load()
    derivatives, reference = [], []
    for stage, frames in enumerate(stages):
        state = _rk4_stage_state.run(model, initial, derivatives, stage=stage) if stage else initial
        assembled = _assembled(model, state)
        if not stage:
            first = assembled
        contacts = [mjref.contacts(mjm, frame) for frame in frames]
        replay = [metrics.replay32_source(mjm, frame.geom_xpos, frame.geom_xmat, records)
                  for frame, records in zip(frames, contacts, strict=True)] if dtype == np.float32 else []
        matched = metrics.match_contacts(mjm, contacts, loader.get_data(model, assembled), 'contact_assemble',
                                         tolerances, np.dtype(dtype).name, dtype, replay=replay)
        for result in matched.results:
            assert result.ok, f'stage {stage + 1}: {result.line()}'
        np.testing.assert_array_equal([frame.ncon for frame in frames], paths[:, stage])
        solved = run_segment(model, assembled, 'solve_cg', device='reference')
        reference.append(np.stack([frame.qacc for frame in frames]))
        testing.assert_fields(dict(qacc=solved.qacc), dict(qacc=reference[-1]), 'solve_cg@validation', dtype=dtype)
        derivatives.append((solved.qvel, solved.qacc, solved.act_dot))
    final = _rk4_final_state.run(model, initial, derivatives)
    numpy_ref = dict(qpos=final.qpos, qvel=final.qvel, qacc_warmstart=derivatives[-1][1])
    testing.assert_fields(numpy_ref, {name: expected[name] for name in ('qpos', 'qvel')}, 'integrate_rk4', dtype=dtype)
    assert_handoff(numpy_ref['qacc_warmstart'], expected['qacc_warmstart'], dtype)
    assert_handoff(reference[-1].astype(dtype), expected['qacc_warmstart'], dtype)
    if len(sources) > len(CASES):
        repeat = len(CASES)
        assert first.qacc_warmstart[0, 2] != first.qacc_warmstart[repeat, 2]
        np.testing.assert_array_equal(expected['qacc_warmstart'][0], expected['qacc_warmstart'][repeat])
        for wrong in (initial.qacc_warmstart, *reference[:-1], expected['qacc']):
            with pytest.raises(AssertionError, match=r'^qacc_warmstart: .* > '):
                assert_handoff(wrong[:1].astype(dtype), expected['qacc_warmstart'][:1], dtype)
    return model, first, expected, numpy_ref, reference


@pytest.mark.parametrize('backend,count,offset', [
    ('float64', 7, 0), ('float64', 1, 1),
    pytest.param('nki', 1, 0, marks=pytest.mark.simulator), pytest.param('nki', 1, 1, marks=pytest.mark.simulator),
    pytest.param('nki', 1, 2, marks=pytest.mark.simulator), pytest.param('nki', 1, 3, marks=pytest.mark.simulator),
    pytest.param('nki', 7, 0, marks=pytest.mark.simulator), pytest.param('nki', 129, 0, marks=pytest.mark.simulator),
    pytest.param('trn2', 129, 0, marks=pytest.mark.compiled),
])
def test_commit(monkeypatch, tmp_path, backend, count, offset):
    dtype = np.float64 if backend == 'float64' else np.float32
    mjm, sources, paths = _scene(count, offset, dtype)
    model, first, expected, numpy_ref, reference = _reference(mjm, sources, paths, dtype)
    if backend == 'float64':
        return
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.integrators import rk4_warmstart_commit

    kernel = rk4_warmstart_commit.build(model, (count + 127) // 128)
    assert not {'qacc', 'qacc_warmstart', 'ncon'} & set(kernel.reads)
    assert kernel.writes == ('qpos', 'qvel', 'qacc_warmstart')
    if backend == 'nki' and count == 7:
        with _testing.simulator_only():
            result = kernel.simulate(first)
        for target in (expected, numpy_ref):
            assert_handoff(result.qacc_warmstart, target['qacc_warmstart'], dtype)
        np.testing.assert_array_equal(result.qacc_warmstart[0], result.qacc_warmstart[len(CASES)])
        return
    args, = kernel.batches(first)
    if backend == 'nki':
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)
    else:
        outputs, _, _ = compile_program(kernel, args, tmp_path)
    actual = {name: array.reshape(128 * kernel.G, -1)[:count]
              for name, array in zip(kernel.output_names, outputs, strict=True)}
    testing.assert_fields(dict(ncon=actual['stage_ncon']), dict(ncon=paths), 'contact_assemble')
    history = actual['stage_qacc'].reshape(count, 4, model.nv)
    for stage, rates in enumerate(reference):
        testing.assert_fields(dict(qacc=history[:, stage]), dict(qacc=rates), 'solve_cg@validation', dtype=dtype)
    warmstart = actual['qacc_warmstart']
    np.testing.assert_array_equal(warmstart, history[:, 3])
    for target in (expected, numpy_ref):
        testing.assert_fields(actual, {name: target[name] for name in ('qpos', 'qvel')}, 'integrate_rk4', dtype=dtype)
        assert_handoff(warmstart, target['qacc_warmstart'], dtype)
