# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/forward_test.py (MuJoCo 4.1.0).
# Changes: batched C comparisons.
"""RK4 stage and writeback tests against MuJoCo, and the public RK4 dispatch from an evaluated first stage."""

from collections import Counter
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

import neuron_sim
from neuron_sim import ops
from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.integrate_rk4 import reference as integrate_rk4
from neuron_sim.contact.narrowphase.narrowphase_plane_sphere import reference as narrowphase_plane_sphere
from tests.rigid.integrators import test_rk4_contact_activation_preflight as contact
from tests.rigid.integrators import test_rk4_free_rotation_stage_chain as rotation
from tests.rigid.integrators.test_rk4_smooth_stages_behaviour import _spring

SEGMENT = 'integrate_rk4'


def _run(mjm, sources):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan
    from neuron_sim.rigid.integrators.integrate_rk4 import kernel as integrate_rk4
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference import kernel_compare
    from tests.support.mujoco_reference import mjref

    model = loader.put_model(mjm).cast(np.float32)
    for source in sources:
        for name in contact.STATE + ('ctrl',):
            if name == 'time':
                source.time = np.float32(source.time)
            else:
                field = getattr(source, name)
                field[:] = field.astype(np.float32)
        mujoco.mj_forward(mjm, source)
        mjref.round_data_f32(source)
    initial = loader.put_data(mjm, sources, model, np.float32)
    for source in sources:
        mujoco.mj_RungeKutta(mjm, source, 4)
    expected = contact._stack(sources, *contact.END)
    frames = [initial]
    bind = _rk4_plan._bind

    def observe(leaf, data, launch, **ports):
        if leaf.segment == 'check_state':
            frames.append(data)
        return bind(leaf, data, launch, **ports)

    with kernel_compare.SimWatch(str(Path(__file__).resolve().parents[3])) as watch, patch.object(_rk4_plan, '_bind', observe):
        result = launcher.run_segment(model, initial, SEGMENT, device='sim')
    for check in watch.verdict():
        assert check.ok, check.line()
    record = launcher.last_run()
    assert len(record['steps']) == watch.sim_calls
    assert record['kernel_module'] == ops.label('integrate_rk4', 'kernel')
    assert record['sbuf_peak'] == integrate_rk4.sbuf_bytes(model) <= _conv.CAPACITY
    counts = Counter(step['kernel'] for step in record['steps'])
    batches = (initial.nenv + 127) // 128
    assert counts['rk4_stage_state'] == counts['acceleration'] == 3 * batches
    assert counts['rk4_commit'] == counts['rk4_finish'] == batches
    assert len(frames) == 4
    for frame, fraction in zip(frames, (0., .5, .5, 1.), strict=True):
        np.testing.assert_array_equal(frame.time, initial.time + np.float32(fraction * mjm.opt.timestep))
    np.testing.assert_array_equal(result.qacc_warmstart, frames[-1].qacc)
    np.testing.assert_array_equal(result.act_dot, frames[-1].act_dot)
    weighted = sum(frame.qacc * weight for frame, weight in zip(frames, (1 / 6, 1 / 3, 1 / 3, 1 / 6), strict=True))
    np.testing.assert_array_equal(result.qacc, weighted)
    testing.assert_fields(vars(result), {key: expected[key] for key in contact.STATE}, SEGMENT, dtype=np.float32)
    numpy_ref = launcher.run_segment(model, initial, SEGMENT, device='reference')
    _testing.assert_kernel_fields(SEGMENT, '*', vars(result), {key: getattr(numpy_ref, key) for key in contact.STATE})
    return model, frames, result, counts


@pytest.mark.simulator
@pytest.mark.parametrize('speed', [0., 1.])
def test_spring(speed):
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan
    from tests.support import kernel_contract_checks as _testing

    mjm, source = _spring(speed)
    model, frames, result, _ = _run(mjm, [source])
    assert not np.array_equal(frames[0].qacc, frames[-1].qacc)
    bind = _rk4_plan._bind

    def freeze(leaf, data, launch, **ports):
        outputs = bind(leaf, data, launch, **ports)
        if leaf.segment == 'acceleration':
            outputs['qacc_smooth'] = frames[0].qacc
        return outputs

    with _testing.simulator_only(), patch.object(_rk4_plan, '_bind', freeze):
        frozen = launcher.run_segment(model, frames[0], SEGMENT, device='sim')
    with pytest.raises(AssertionError):
        _testing.assert_kernel_fields(SEGMENT, '*', vars(frozen), {'qvel': result.qvel})


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 7, 129])
def test_rotation(count):
    _, frames, _, counts = _run(*rotation._scene(count))
    assert counts['rk4_position_rate'] == counts['acceleration']
    assert all(np.any(frame.qacc != frames[0].qacc) for frame in frames[1:])


@pytest.mark.simulator
def test_momentum():
    from tests.support.mujoco_reference import props

    mjm, sources = props.clean_states(neuron_sim.asset('props/momentum.xml'), 4, 0)
    assert mjm.opt.integrator == mujoco.mjtIntegrator.mjINT_RK4
    _run(mjm, sources)


def _contacts(count, dtype):
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference import segments

    solver = segments.get('solve_cg')
    mjm = mjref.with_options(mujoco.MjModel.from_xml_string(contact.XML),
                             {**solver.opt, **solver.variants['validation']})
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    sources = [mujoco.MjData(mjm) for _ in range(count)]
    for lane, source in enumerate(sources):
        source.qpos[2], source.qvel[2] = contact.PATHS[(lane + lane // 128) % len(contact.PATHS)]
        source.act[0], source.ctrl[0] = contact.DRIVES[lane % len(contact.DRIVES)]
        source.time = (lane + 1) / 8
    return mjm, sources


def test_contact_reference():
    from tests.support.mujoco_reference import metrics

    mjm, sources = _contacts(7, np.float64)
    model = loader.put_model(mjm)
    frames, result = contact._numpy_ref(model, loader.put_data(mjm, sources, model))
    tolerances = metrics.Tolerances.load()
    for frame in frames:
        contact._check_frame(mjm, frame, tolerances)
    for source in sources:
        mujoco.mj_step(mjm, source)
    testing.assert_fields(result, contact._stack(sources, *contact.STATE), SEGMENT)


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 129])
def test_contact_activation(count):
    from tests.support.mujoco_reference import metrics

    mjm, sources = _contacts(count, np.float32)
    model, frames, result, counts = _run(mjm, sources)
    assert counts['constraint_assemble'] == counts['cg_start'] == counts['acceleration']
    tolerances = metrics.Tolerances.load()
    for frame in frames[1:]:
        assert np.all(frame.act_dot != frames[0].act_dot)
        contact._check_frame(mjm, loader.get_data(model, frame), tolerances)
    trace = {key: np.stack([getattr(frame, key) for frame in frames], axis=1)
             for key in ('qvel', 'qpos', 'qacc', 'qfrc_constraint', 'ncon', 'time')}
    contact.mixed._check_isolation(trace, mjm.opt.timestep)
    contact.mixed._check_reduction(trace, vars(result), mjm.opt.timestep)
    assert np.any(np.diff(trace['ncon'], axis=1) > 0)
    if count > 1:
        assert np.any(np.diff(trace['ncon'], axis=1) < 0)


def _model(xml):
    model = mujoco.MjModel.from_xml_string(xml)
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND
    return model


def _compare(mjm, sources, dtype):
    sources = testing.staged(mjm, sources, "mj_forward")
    model = loader.put_model(mjm).cast(dtype)
    initial = loader.put_data(mjm, sources, model, dtype=dtype)
    original = {name: getattr(initial, name).copy() for name in integrate_rk4.BINDING.reads}
    stages = []

    def forward(model, state):
        evaluated = launcher.run_plan(model, state, device="reference", nstep=0)
        stages.append(evaluated)
        return evaluated

    result = integrate_rk4.run(model, initial, forward=forward)
    assert len(stages) == 3
    for stage, fraction in zip(stages, (.5, .5, 1.), strict=True):
        np.testing.assert_array_equal(stage.time, initial.time + fraction * dtype(mjm.opt.timestep))
    np.testing.assert_array_equal(result.qacc_warmstart, stages[-1].qacc)
    np.testing.assert_array_equal(result.act_dot, stages[-1].act_dot)
    expected = testing.staged(mjm, sources, lambda model, state: mujoco.mj_RungeKutta(model, state, 4))
    for segment, fields in (("integrate_rk4", ("qpos", "qvel", "act", "time")),
                            ("kinematics", ("xpos",)), ("forward", ("qacc", "act_dot")),
                            ("transmission", ("actuator_length",))):
        testing.assert_fields({name: getattr(result, name) for name in fields},
                              {name: np.stack([getattr(state, name) for state in expected]) for name in fields},
                              segment, dtype=dtype)
    for name, value in original.items():
        np.testing.assert_array_equal(getattr(initial, name), value, err_msg=name)
    return initial, result, expected


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_rk4(dtype):
    mjm = _model("""
    <mujoco>
      <option integrator="RK4"><flag constraint="disable"/></option>
      <worldbody>
        <geom type="plane" size="1 1 .01" pos="0 0 -1"/>
        <body pos=".15 0 0">
          <joint type="hinge" axis="0 1 0"/>
          <geom type="capsule" size=".02" fromto="0 0 0 .1 0 0"/>
          <body pos=".1 0 0">
            <joint type="slide" axis="1 0 0" stiffness="200"/>
            <geom type="capsule" size=".015" fromto="-.1 0 0 .1 0 0"/>
          </body>
        </body>
      </worldbody>
    </mujoco>""")
    source = mujoco.MjData(mjm)
    source.qvel[:] = [.2, -.1]
    mujoco.mj_step(mjm, source, 10)
    _compare(mjm, [source], dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_rk4_rotation(dtype):
    mjm = _model("""
    <mujoco>
      <option integrator="RK4" timestep=".01"><flag contact="disable"/></option>
      <worldbody>
        <body><freejoint/><inertial pos="0 0 0" mass="1" diaginertia=".1 .2 .3"/></body>
        <body pos="1 0 0">
          <joint type="ball"/><inertial pos=".02 .01 .1" mass="1" diaginertia=".01 .01 .02"/>
        </body>
      </worldbody>
    </mujoco>""")
    source = mujoco.MjData(mjm)
    source.qvel[:] = [0, 0, 0, 20, -35, 25, 5, -10, 40]
    _compare(mjm, [source], dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_rk4_sensordata(dtype):
    mjm = _model("""
    <mujoco>
      <option integrator="RK4" timestep=".01"/>
      <worldbody>
        <body pos="0 0 1">
          <joint name="j0" type="hinge" axis="0 1 0" limited="true" range="-2 2"/>
          <geom size=".1" pos=".3 0 0" contype="0" conaffinity="0"/>
          <site name="s0" pos=".3 0 0"/>
        </body>
      </worldbody>
      <sensor><jointpos joint="j0"/><jointvel joint="j0"/><accelerometer site="s0"/></sensor>
    </mujoco>""")
    source = mujoco.MjData(mjm)
    source.qvel[0] = 3
    model = loader.put_model(mjm).cast(dtype)
    initial = loader.put_data(mjm, [source], model, dtype=dtype)
    result = launcher.run_plan(model, initial, device="reference")
    mujoco.mj_step(mjm, source)
    assert np.abs(result.sensordata).max() > 1
    testing.assert_fields({"sensordata": result.sensordata}, {"sensordata": source.sensordata[None]},
                          "forward", dtype=dtype)
    fields = ("cacc", "cfrc_int", "cfrc_ext")
    testing.assert_fields({name: getattr(result, name) for name in fields},
                          {name: getattr(source, name)[None] for name in fields}, "rne_postconstraint", dtype=dtype)


def _contact_model():
    return _model("""
    <mujoco>
      <option integrator="RK4" timestep=".004"/>
      <worldbody>
        <geom type="plane" size="1 1 .01"/>
        <body pos="0 0 .1">
          <joint type="slide" axis="0 0 1"/>
          <geom size=".1" mass="1"/><site name="foot" size=".12"/>
        </body>
      </worldbody>
      <sensor><touch site="foot"/></sensor>
    </mujoco>""")


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_contact_transition_keeps_initial_touch(dtype):
    mjm = _contact_model()
    sources = []
    for height, speed in ((.001, -1), (-.001, 1), (-.002, -.5)):
        source = mujoco.MjData(mjm)
        source.qpos[0] = height
        source.qvel[0] = speed
        sources.append(source)
    initial, result, expected = _compare(mjm, sources, dtype)
    assert initial.sensordata[2, 0] > 0
    np.testing.assert_array_equal(result.sensordata, initial.sensordata)
    np.testing.assert_array_equal(result.ncon, [state.ncon for state in expected])
    assert result.ncon[0] == 1 and result.ncon[1] == 0


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_missing_collision_candidates(dtype, monkeypatch):
    mjm = _contact_model()
    model = loader.put_model(mjm).cast(dtype)
    sources = testing.staged(mjm, [mujoco.MjData(mjm)], "mj_forward")
    initial = loader.put_data(mjm, sources, model, dtype=dtype)
    monkeypatch.delattr(narrowphase_plane_sphere, "candidates")
    with pytest.raises(NotImplementedError, match=r"narrowphase_plane_sphere\.reference\.candidates") as caught:
        launcher.run_segment(model, initial, "integrate_rk4", device="reference")
    assert isinstance(caught.value.__cause__, AttributeError)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_rk4_qacc_and_actuator_state(dtype):
    mjm = _model("""
    <mujoco>
      <option integrator="RK4" timestep=".02" gravity="0 0 0"><flag contact="disable"/></option>
      <worldbody>
        <body>
          <joint name="slide" type="slide" axis="1 0 0" stiffness="4" damping=".5"/>
          <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
        </body>
        <body pos="1 0 0">
          <joint name="ball" type="ball"/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
        </body>
      </worldbody>
      <actuator><general joint="ball" dyntype="integrator" gaintype="fixed"
                         biastype="affine" gainprm="1" biasprm="0 -1 0" gear="1 0 0"/></actuator>
    </mujoco>""")
    source = mujoco.MjData(mjm)
    source.qpos[0] = 1
    source.qvel[1] = 20
    source.act[0] = np.pi + .1
    initial, result, expected = _compare(mjm, [source], dtype)
    testing.assert_fields({"qacc_warmstart": result.qacc_warmstart},
                          {"qacc_warmstart": expected[0].qacc_warmstart[None]}, "integrate_euler", dtype=dtype)
    np.testing.assert_array_equal(result.qvel, initial.qvel + dtype(mjm.opt.timestep) * result.qacc)
    assert result.qacc[0, 0] != result.qacc_warmstart[0, 0]
    assert result.act[0, 0] < 0


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_unconstrained_batch(dtype):
    mjm = _model("""
    <mujoco>
      <option integrator="RK4" timestep=".03"><flag constraint="disable"/></option>
      <worldbody><body><joint name="axis" type="slide" axis="1 0 0" stiffness="8"/>
        <geom size=".1" mass="1"/></body></worldbody>
      <actuator><general joint="axis" dyntype="filter" dynprm=".06" actrange="-.5 .5"/></actuator>
    </mujoco>""")
    sources = []
    for scale in (-1, 0, 2):
        source = mujoco.MjData(mjm)
        source.time = 1 + scale
        source.ctrl[0] = scale
        source.qfrc_applied[0] = .3 * scale
        source.xfrc_applied[1, 0] = .2 * scale
        sources.append(source)
    initial, result, _ = _compare(mjm, sources, dtype)
    for name in ("ctrl", "qfrc_applied", "xfrc_applied"):
        np.testing.assert_array_equal(getattr(result, name), getattr(initial, name))
