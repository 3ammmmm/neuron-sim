"""Fixed-tendon null space and two independent force paths on Trainium.

Opposite transmissions on one spatial tendon, resident across four chip stages.

Resident spatial tendon sweep.

Fixed tendon: scalar force clipping precedes projection and joint clipping.
"""

import copy
import json
from dataclasses import dataclass
from functools import cache
from statistics import median
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, layout, loader
from tests.support import fixtures as testing
from neuron_sim.actuation.core.actuation import reference as actuation
from neuron_sim.rigid.core.passive import reference as passive
from neuron_sim.rigid.tendons.tendon import reference as tendon
from neuron_sim.actuation.core.transmission import reference as transmission
from neuron_sim.rigid.core.velocity import reference as velocity
from neuron_sim.rigid.tendons.tendon.static import MECHANICS_WRITES, PATH_WRITES
from neuron_sim.rigid.tendons.tendon.static import STAGES as TENDON_STAGES
from tests.chip.actuation.test_transmission import chip_result, launch, overwrite
from tests.chip.rigid.test_tendon_armature_bias_chain import _compare, _ratio, _reject
from tests.support.chip_probe import SIZES, Probe, empty_launch, run_inline
from tests.chip.primitives.test_prim_trig import trig_errors
from tests.rigid.tendons.test_shared_tendon_power import _reference
from tests.rigid.tendons.test_tendon import check_sphere
from tests.rigid.tendons import test_tendon_chain as chain
from tests.rigid.tendons import test_tendon as spool
from tests.actuation.core.test_transmission import INLINE
from tests.support.segment_chip_measure import kernel_compare, metrics, mjref, runner, segments

pytestmark = pytest.mark.chip

XML = """<mujoco><worldbody><body>
  <joint name="left" type="slide" axis="1 0 0"/>
  <joint name="right" type="slide" axis="0 1 0"/><geom size=".1"/>
</body></worldbody><tendon><fixed name="diff" damping="{damping}">
  <joint joint="left" coef="1.5"/><joint joint="right" coef="-.75"/>
</fixed></tendon><actuator>
  <general tendon="diff" gear="-2" gainprm="2" biastype="affine" biasprm="0 0 {bias}"/>
</actuator></mujoco>"""
CONFIGS = {'base': (1.25, -.5), 'damper': (2.5, -.5), 'drive': (1.25, -1.5)}
STAGES = (tendon, transmission, velocity, passive, actuation)
FIELDS = tuple(name for stage in STAGES for name in stage.BINDING.writes if name != 'act_dot')
JAC = np.array([1.5, -.75])
GEAR = -2.


@pytest.fixture(scope='module')
def models():
    result = {}
    for key, (damping, bias) in CONFIGS.items():
        source = mujoco.MjModel.from_xml_string(XML.format(damping=damping, bias=bias))
        result[key] = source, loader.put_model(source).cast(np.float32)
    return result, metrics.Tolerances.load().for_model('*')


def frame(source, model, qvel):
    states = []
    for speed in qvel:
        state = mujoco.MjData(source)
        state.qpos[:] = (.25, -.125)
        state.qvel[:] = speed
        state.ctrl[:] = .375
        states.append(state)
    entry = testing.staged(source, states, 'mj_kinematics', 'mj_comPos')
    reference = testing.staged(source, states, 'mj_fwdPosition', 'mj_fwdVelocity', 'mj_fwdActuation')
    return loader.put_data(source, entry, model, np.float32), loader.put_data(source, reference, model, np.float64)


def compare(model, data, reference, actual, rules):
    errors = {}
    for stage in STAGES:
        segment = stage.BINDING.segment
        replay = stage.run(model, data)
        got = {name: actual[name] for name in stage.BINDING.writes if name in actual}
        expected = {name: getattr(reference, name) for name in got}
        testing.assert_fields(got, expected, segment, '*', np.float32)
        for name, value in got.items():
            numpy_ref = getattr(replay, name)
            if value.dtype.kind != 'f':
                np.testing.assert_array_equal(value, numpy_ref)
                continue
            check = chip_result(rules, segment, name, value, numpy_ref)
            assert check.ok, check.line()
            errors[name] = [float(np.max(abs(value - expected[name]))), float(check.err / check.tol)]
        data = data.replace(**got)
    return errors


def projection(actual, qvel, damping, bias):
    speed = qvel @ JAC
    motor = GEAR * speed
    force = .75 + bias * motor
    np.testing.assert_array_equal(actual['ten_velocity'][:, 0], speed)
    np.testing.assert_array_equal(actual['actuator_velocity'][:, 0], motor)
    np.testing.assert_array_equal(actual['actuator_force'][:, 0], force)
    powers = {}
    for name, load, power in (
        ('qfrc_damper', -damping * speed, -damping * speed**2),
        ('qfrc_actuator', GEAR * force, motor * force),
    ):
        np.testing.assert_array_equal(actual[name], load[:, None] * JAC)
        measured = np.sum(qvel * actual[name], axis=1)
        np.testing.assert_array_equal(measured, power)
        powers[name] = float(measured[-1])
    np.testing.assert_array_equal(actual['qfrc_passive'], actual['qfrc_damper'])
    return powers


def reject_single_joint(model, view, reference, qvel, joint, rules):
    single = qvel[:, joint:joint + 1].astype(np.float32)
    overwrite(view, 'ten_velocity', single)
    overwrite(view, 'actuator_velocity', GEAR * single)
    records = launch(model, view, (passive, actuation))
    wrong = view.read('ten_velocity', 'actuator_velocity', 'qfrc_damper', 'qfrc_passive',
                      'actuator_force', 'qfrc_actuator')
    rejected = {}
    for stage in (velocity, passive, actuation):
        for name in stage.BINDING.writes:
            if name in wrong:
                segment = stage.BINDING.segment
                target = getattr(reference, name)
                with pytest.raises(AssertionError, match=name):
                    testing.assert_fields(wrong, {name: target}, segment, '*', np.float32)
                check = chip_result(rules, segment, name, wrong[name], target.astype(np.float32))
                assert not check.ok and np.isfinite(check.err) and check.err > check.tol, check.line()
                rejected[name] = float(check.err / check.tol)
    return dict(joint=joint, rejected=rejected, launches=records)


def check_isolation(outputs, moving):
    base = outputs['base']
    for key, changed in [('damper', {'qfrc_damper', 'qfrc_passive'}), ('drive', {'actuator_force', 'qfrc_actuator'})]:
        for name, value in outputs[key].items():
            if moving and name in changed:
                assert np.all(value != base[name]), name
            else:
                assert value.tobytes() == base[name].tobytes(), name


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('joint', [0, 1])
@pytest.mark.parametrize('sign', [1, -1])
def test_null_response(models, nenv, joint, sign):
    from tests.support import kernel_contract_checks as _testing

    variants, rules = models
    rows = np.arange(nenv)
    null = (.5 + rows[:, None] / 512) * np.array([1., 2.])
    step = sign * (.125 + rows / 1024)
    perturbed = null.copy()
    perturbed[:, joint] += step
    assert np.all(null != 0) and np.all(null @ JAC == 0)
    report = dict(nenv=nenv, joint=joint, sign=sign, frames=[])
    baseline = {}
    for direction, qvel in ((0, null), (1, perturbed), (-1, -perturbed)):
        outputs = {}
        for key, (source, model) in variants.items():
            data, reference = frame(source, model, qvel)
            view = _testing.resident_view(model, data)
            launches = launch(model, view, STAGES)
            actual = view.read(*FIELDS)
            errors = compare(model, data, reference, actual, rules)
            damping, bias = CONFIGS[key]
            power = projection(actual, qvel, damping, bias)
            outputs[key] = actual
            if not direction:
                baseline[key] = actual
            delta = direction * step[:, None] * JAC[joint] * JAC
            for name, scale in [('qfrc_damper', -damping), ('qfrc_actuator', bias * GEAR**2)]:
                change = actual[name] - baseline[key][name]
                np.testing.assert_array_equal(change, scale * delta)
                np.testing.assert_array_equal(np.sum(change * qvel, axis=1), scale * (qvel @ JAC)**2)
            tail = {name: actual[name][-1].tolist() for name in ('ten_velocity', 'actuator_velocity',
                    'actuator_force', 'qfrc_damper', 'qfrc_actuator')}
            report['frames'].append(dict(config=key, direction=direction, qvel=qvel[-1].tolist(), tail=tail,
                                         power=power, errors=errors, launches=launches))
            if nenv == 129 and sign == 1 and key == 'base' and direction >= 0:
                fault = reject_single_joint(model, view, reference, qvel, joint, rules)
                report.setdefault('faults', []).append(dict(direction=direction, **fault))
        check_isolation(outputs, direction != 0)


TABLE = metrics.CaseTolerances(metrics.Tolerances.load(), {})
SPEEDS = {'left': (1, 0), 'right': (0, 1), 'add': (1, 2), 'oppose': (-1, 1),
          'cancel': (1, -2), 'rest': (0, 0)}
FAULTS = {'omitted': 1, 'repeated': 16}
SIZE = 129


def __getattr__(name):
    if name == 'CHAIN':
        from tests.rigid.tendons.test_tendon_dual_force_acceleration import STAGES as PULLEY_POWER_STAGES

        return {stage.BINDING.segment: (stage, numpy_ref) for stage, numpy_ref in PULLEY_POWER_STAGES
                if stage.BINDING.segment in ('tendon', 'transmission', 'velocity', 'actuation')}
    raise AttributeError(name)


def _source(divisor=4):
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option><flag contact="disable" gravity="disable"/></option>
      <worldbody>
        <site name="a" pos="0 0 0"/><site name="b" pos="0 1 0"/>
        <body pos=".5 0 0"><joint type="slide" axis="0 0 1"/>
          <geom type="sphere" size=".05"/><site name="left"/></body>
        <body pos="-.5 1 0"><joint type="slide" axis="0 0 1"/>
          <geom type="sphere" size=".05"/><site name="right"/></body>
      </worldbody>
      <tendon><spatial name="split">
        <pulley divisor="2"/><site site="a"/><site site="left"/>
        <pulley divisor="{divisor}"/><site site="b"/><site site="right"/>
      </spatial></tendon>
      <actuator><general tendon="split" gear="-1.5" gainprm="1.25"
        biastype="affine" biasprm="0 -.25 -.5"/></actuator>
    </mujoco>''')


def _build():
    CHAIN = __getattr__('CHAIN')
    assert tuple(CHAIN) == ('tendon', 'transmission', 'velocity', 'actuation')
    source = _source()
    model = loader.put_model(source).cast(np.float32)
    probes = {name: Probe(stage.build(model)) for name, (stage, _) in CHAIN.items()}
    return source, model, probes


def _inputs(source, model, mode):
    from neuron_sim.rigid.tendons.tendon import kernel as tendon

    data = loader.make_data(model, SIZE, np.float32)
    rows = np.arange(SIZE)
    data.qpos[:, 0] = .25 + rows % 17 / 64
    data.qpos[:, 1] = data.qpos[:, 0] if mode == 'cancel' else .375 + rows % 11 / 32
    data.qvel[:] = np.outer(np.where(rows % 2, -1, 1) * (.25 + rows / 512), SPEEDS[mode])
    data.ctrl[:, 0] = np.where(rows % 3, -.875, .75)
    states = _reference(source, data)
    pose = {name: np.stack([getattr(state, name) for state in states]).astype(np.float32)
            for name in tendon.build(model).input_names}
    return data.replace(**pose), states


def _execute(model, probes, inputs):
    from tests.support import kernel_contract_checks as _testing

    fields = [key for probe in probes.values() for key in probe.kernel.writes]
    poisoned = {key: np.full_like(getattr(inputs, key), 17) for key in fields}
    view = _testing.resident_view(model, inputs.replace(**poisoned))
    for probe in probes.values():
        probe.view = view
        assert len(probe.launch()) == (SIZE + 127) // 128
    outputs = view.read(*fields)
    assert all(np.isfinite(value).all() for value in outputs.values())
    return inputs.replace(**outputs)


def _geometry(inputs):
    heights = inputs.qpos.astype(np.float64)
    chords = np.hypot(.5, heights)
    divisors = np.array([2., 4.])
    length = (chords / divisors).sum(axis=1, keepdims=True)
    gradient = heights / chords / divisors
    rates = gradient * inputs.qvel
    speed = rates.sum(axis=1, keepdims=True)
    gear = -1.5
    force = 1.25 * inputs.ctrl.astype(np.float64) - .25 * gear * length - .5 * gear * speed
    expected = dict(ten_length=length, ten_J=gradient[:, None], ten_velocity=speed,
                    actuator_length=gear * length, actuator_moment=gear * gradient[:, None],
                    actuator_velocity=gear * speed, actuator_force=force, qfrc_actuator=gear * force * gradient)
    return expected, gear * force * rates


def _checks(source, model, inputs, states, actual):
    CHAIN = __getattr__('CHAIN')
    expected, _ = _geometry(inputs)
    local = inputs
    results = {}
    for name, (_, numpy_ref) in CHAIN.items():
        spec = segments.get(name)
        records = [runner.snapshot(spec, source, state, {}) for state in states]
        case = runner.Case(spec, name, '*', 'inline', None, SIZE, 1492, 0, 1, source, source, states, records, {})
        got = {field: getattr(actual, field) for field in spec.writes}
        reference = numpy_ref.run(model, local)
        want = {field: getattr(reference, field) for field in spec.writes}
        local = local.replace(**got)
        checks = runner.compare(case, got, TABLE, 'float32', np.float32)
        assert {item.field for item in checks} == set(spec.writes)
        results[name] = checks
        results[name + '/reference'] = kernel_compare.kernel_vs_reference(case, got, want, TABLE, 'chip')
        geometry = []
        for field in got.keys() & expected.keys():
            floor, tol = TABLE.for_model('*').lookup(name, field, 'float32', None)
            geometry.append(metrics.check_array(field, got[field], expected[field], floor, tol, np.float32))
        results[name + '/geometry'] = geometry
    return results


def _power(inputs, actual):
    _, work = _geometry(inputs)
    joint = actual.qfrc_actuator.astype(np.float64) * inputs.qvel
    motor = actual.actuator_force[:, 0].astype(np.float64) * actual.actuator_velocity[:, 0]
    tendon_power = -1.5 * actual.actuator_force[:, 0].astype(np.float64) * actual.ten_velocity[:, 0]

    def ratio(value, terms):
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(terms).sum(axis=-1))
        return float(np.max(np.abs(value - terms.sum(axis=-1)) / bound))

    return dict(branch=ratio(joint, work[..., None]), joints=ratio(joint.sum(axis=1), work),
                actuator=ratio(motor, work), tendon=ratio(tendon_power, work),
                balance=ratio(motor - joint.sum(axis=1), np.column_stack((work.sum(axis=1), -work))))


def _run(bundle, mode):
    source, model, probes = bundle
    inputs, states = _inputs(source, model, mode)
    actual = _execute(model, probes, inputs)
    ratios = {}
    for key, checks in _checks(source, model, inputs, states, actual).items():
        assert checks and all(item.ok for item in checks), [item.line() for item in checks if not item.ok]
        ratios[key] = max(float(item.err / item.tol) for item in checks if item.tol)
    power = _power(inputs, actual)
    assert max(power.values()) <= 1, power
    assert np.all(actual.qfrc_actuator != 0)
    if mode == 'cancel':
        assert np.all(actual.qfrc_actuator * inputs.qvel != 0)
        assert np.all(np.prod(actual.qfrc_actuator * inputs.qvel, axis=1) < 0)
        assert np.all(_geometry(inputs)[0]['ten_velocity'] == 0)
    return dict(fields=ratios, power=power)


def _fault(bundle, fault):
    from neuron_sim.rigid.tendons.tendon import kernel as tendon

    CHAIN = __getattr__('CHAIN')
    source, model, probes = bundle
    inputs, states = _inputs(source, model, 'cancel')
    wrong = loader.put_model(_source(FAULTS[fault])).cast(np.float32)
    actual = _execute(model, dict(probes, tendon=Probe(tendon.build(wrong))), inputs)
    checks = _checks(source, model, inputs, states, actual)
    rejected = {item.field for name in CHAIN for item in checks[name] if not item.ok}
    assert set(_geometry(inputs)[0]) <= rejected, rejected
    power = _power(inputs, actual)
    assert all(power[key] > 1 for key in ('branch', 'actuator', 'tendon', 'joints')), power
    return dict(second_divisor=FAULTS[fault], rejected=sorted(rejected), power=power)


def _resources(bundle):
    return {name: {key: probe.stats[key] for key in ('instructions', 'emitted', 'sbuf_bytes_per_partition',
                                                     'build_sbuf_bytes_per_partition')}
            for name, probe in bundle[2].items()}


@pytest.fixture(scope='module')
def device():
    return _build()


@pytest.mark.parametrize('mode', SPEEDS)
def test_pulley_power(device, mode):
    _run(device, mode)


@pytest.mark.parametrize('fault', FAULTS)
def test_reject_divisor(device, fault):
    _fault(device, fault)


TENDON_INERTIA_REFRESH_XML = """<mujoco><option jacobian="sparse" gravity="0 -2 0"/>
  <worldbody>
    <site name="guide" pos=".5 1 .25"/>
    <body>
      <joint type="hinge" axis="0 0 1"/>
      <inertial pos=".1 .1 0" mass="1" diaginertia=".1 .1 .1"/>
      <site name="left" pos=".5 .375 0"/>
      <body pos="1 0 0">
        <joint type="hinge" axis="0 0 1"/>
        <inertial pos="-.2 .1 0" mass="1" diaginertia=".1 .1 .1"/>
        <site name="right" pos="-.375 -.5 .25"/>
      </body>
    </body>
  </worldbody>
  <tendon><spatial armature="{armature}">
    <site site="left"/><site site="guide"/><site site="right"/>
  </spatial></tendon>
</mujoco>"""
POSES = {'A': (.125, -.25), 'B': (-.625, .75)}
VELOCITY = (1., -.75)
FRAMES = (('A', VELOCITY), ('B', VELOCITY), ('A', VELOCITY), ('A', (-.5, 1.5)), ('A', (0., 0.)))
TENDON_INERTIA_REFRESH_SIZES = (1, 7, 129)
TENDON_INERTIA_REFRESH_FIELDS = ('M', 'qfrc_bias')


@dataclass
class Frame:
    actual: dict
    expected: dict
    numpy_ref: dict
    stats: dict
    stale: dict


def _frame(mjm, model, size, pose, velocity):
    from neuron_sim.rigid.core.crb import kernel as crb
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from neuron_sim.rigid.tendons.tendon_bias import kernel as tendon_bias

    TENDON_INERTIA_REFRESH_STAGES = (tendon, crb, tendon_bias)
    INPUTS = sorted(set().union(*(stage.BINDING.reads for stage in TENDON_INERTIA_REFRESH_STAGES)) - {'ten_J', 'qfrc_bias'})
    states = []
    rigid = np.empty((size, mjm.nv), np.float32)
    for row in range(size):
        state = mujoco.MjData(mjm)
        state.qpos[:] = POSES[pose]
        state.qpos[0] += row / 2048
        state.qvel[:] = velocity
        mujoco.mj_forward(mjm, state)
        force = np.empty(mjm.nv)
        mujoco.mj_rne(mjm, state, 0, force)
        rigid[row] = force
        states.append(state)
    entry = loader.put_data(mjm, states, model, np.float32)
    initial = loader.make_data(model, size, np.float32).replace(
        qfrc_bias=rigid, **{name: getattr(entry, name) for name in INPUTS})
    return states, initial


def _sequence(size, armature):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.core.crb import kernel as crb
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from neuron_sim.rigid.tendons.tendon_bias import kernel as tendon_bias

    TENDON_INERTIA_REFRESH_STAGES = (tendon, crb, tendon_bias)
    OUTPUTS = tuple(field for stage in TENDON_INERTIA_REFRESH_STAGES for field in stage.BINDING.writes)
    INPUTS = sorted(set().union(*(stage.BINDING.reads for stage in TENDON_INERTIA_REFRESH_STAGES)) - {'ten_J', 'qfrc_bias'})
    mjm = mujoco.MjModel.from_xml_string(TENDON_INERTIA_REFRESH_XML.format(armature=armature))
    assert mjm.ntendon == 1 and mjm.tendon_armature[0] == armature
    assert np.all(mjm.wrap_type == mujoco.mjtWrap.mjWRAP_SITE)
    model = loader.put_model(mjm).cast(np.float32)
    frames = []
    for index, (pose, frame_velocity) in enumerate(FRAMES):
        states, initial = _frame(mjm, model, size, pose, frame_velocity)
        if not frames:
            view = _testing.resident_view(model, initial)
        else:
            for name in (*INPUTS, 'qfrc_bias'):
                overwrite(view, name, getattr(initial, name))
        launches = launch(model, view, TENDON_INERTIA_REFRESH_STAGES)
        outputs = view.read(*OUTPUTS)
        assert all(np.isfinite(value).all() for value in outputs.values())
        actual = loader.get_data(model, initial.replace(**outputs))
        reference = initial
        for stage in TENDON_INERTIA_REFRESH_STAGES:
            reference = launcher.run_segment(model, reference, stage.BINDING.segment, device='reference')
        numpy_ref = loader.get_data(model, reference)
        errors = _compare(mjm, states, actual, numpy_ref)
        expected = {field: np.stack([mjref.dense(mjm, state, field) for state in states])
                    for field in TENDON_INERTIA_REFRESH_FIELDS}
        stats = dict(armature=armature, launches=launches, error_over_limit=errors)
        wrong = {}
        if not armature:
            np.testing.assert_array_equal(actual['qfrc_bias'], initial.qfrc_bias)
        elif index and pose != FRAMES[index - 1][0]:
            stale = initial.replace(ten_J=frames[-1].actual['ten_J'])
            probe = _testing.resident_view(model, stale)
            stats['stale_J_launches'] = launch(model, probe, (crb, tendon_bias))
            result = loader.get_data(model, stale.replace(**probe.read(*TENDON_INERTIA_REFRESH_FIELDS)))
            wrong = {field: result[field] for field in TENDON_INERTIA_REFRESH_FIELDS}
        frames.append(Frame({name: actual[name] for name in OUTPUTS}, expected,
                            {name: numpy_ref[name] for name in TENDON_INERTIA_REFRESH_FIELDS}, stats, wrong))
    return frames


@cache
def _measure(size):
    from neuron_sim.rigid.tendons.tendon import kernel as tendon

    off = _sequence(size, 0.)
    on = _sequence(size, 1.5)
    samples = []
    deltas = []
    for index, (pose, frame_velocity) in enumerate(FRAMES):
        base, unarmed = off[index].actual, off[index].expected
        actual, expected, numpy_ref = on[index].actual, on[index].expected, on[index].numpy_ref
        for name in tendon.BINDING.writes:
            np.testing.assert_array_equal(actual[name], base[name])
        jac = actual['ten_J'].astype(np.float64)
        delta = {name: actual[name].astype(np.float64) - base[name] for name in TENDON_INERTIA_REFRESH_FIELDS}
        ratios = {name: _ratio(delta[name], expected[name], unarmed[name]) for name in TENDON_INERTIA_REFRESH_FIELDS}
        ratios['outer'] = _ratio(1.5 * jac.transpose(0, 2, 1) @ jac, expected['M'], unarmed['M'])
        assert max(ratios.values()) <= 1, ratios
        faults = {}
        for field, wrong in on[index].stale.items():
            faults['stale_J_' + field] = _reject(field, wrong, numpy_ref, base, expected, unarmed)
        for field in TENDON_INERTIA_REFRESH_FIELDS:
            if field == 'M' or any(frame_velocity):
                assert np.all(delta[field] != 0)
                faults['missing_' + field] = _reject(field, base[field], numpy_ref, base, expected, unarmed)
        if index >= 3:
            reused = (base['qfrc_bias'] + deltas[-1]['qfrc_bias']).astype(np.float32)
            faults['stale_velocity_bias'] = _reject('qfrc_bias', reused, numpy_ref, base, expected, unarmed)
        if not any(frame_velocity):
            np.testing.assert_array_equal(delta['qfrc_bias'], 0)
        deltas.append(delta)
        samples.append(dict(pose=pose, qpos_row0=POSES[pose], qvel=frame_velocity, off=off[index].stats, on=on[index].stats,
                            delta_error_over_bound=ratios, rejected=faults, length=float(actual['ten_length'][0, 0]),
                            J=jac[0, 0].tolist(), delta={name: value[0].tolist() for name, value in delta.items()},
                            c_delta={name: (expected[name] - unarmed[name])[0].tolist()
                                     for name in TENDON_INERTIA_REFRESH_FIELDS}))
    return [frame.actual for frame in on], deltas, samples


@pytest.mark.parametrize('size', TENDON_INERTIA_REFRESH_SIZES)
def test_pose_refresh(size):
    from neuron_sim.rigid.core.crb import kernel as crb
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from neuron_sim.rigid.tendons.tendon_bias import kernel as tendon_bias

    TENDON_INERTIA_REFRESH_STAGES = (tendon, crb, tendon_bias)
    OUTPUTS = tuple(field for stage in TENDON_INERTIA_REFRESH_STAGES for field in stage.BINDING.writes)
    frames, deltas, samples = _measure(size)
    first, second, returned = frames[:3]
    for name in OUTPUTS:
        np.testing.assert_array_equal(first[name], returned[name])
    for name in ('ten_length', 'ten_J'):
        assert np.all(first[name] != second[name])
    for field in TENDON_INERTIA_REFRESH_FIELDS:
        assert np.all(deltas[0][field] != deltas[1][field])
        np.testing.assert_array_equal(deltas[0][field], deltas[2][field])
        for sample in samples[1:3]:
            assert 'stale_J_' + field in sample['rejected']
    if size > 1:
        assert not np.array_equal(first['ten_J'][0], first['ten_J'][-1])


@pytest.mark.parametrize('size', TENDON_INERTIA_REFRESH_SIZES)
def test_velocity_refresh(size):
    from neuron_sim.rigid.tendons.tendon import kernel as tendon

    frames, deltas, samples = _measure(size)
    for index in (3, 4):
        for field in (*tendon.BINDING.writes, 'M'):
            np.testing.assert_array_equal(frames[2][field], frames[index][field])
        np.testing.assert_array_equal(deltas[2]['M'], deltas[index]['M'])
        assert np.all(deltas[index]['qfrc_bias'] != deltas[index - 1]['qfrc_bias'])
        assert 'stale_velocity_bias' in samples[index]['rejected']


ANTAGONIST_TENDON_XML = """<mujoco>
  <worldbody>
    <site name="anchor"/>
    <body pos="1 .75 0">
      <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>
      <geom size=".05" mass="1"/><site name="end"/>
    </body>
  </worldbody>
  <tendon><spatial name="shared"><site site="anchor"/><site site="end"/></spatial></tendon>
  <actuator>
    <general tendon="shared" gear="2" gainprm="1" biastype="affine" biasprm="0 0 -.5"/>
    <general tendon="shared" gear="-1" gainprm="2" biastype="affine" biasprm="0 0 -1.5"/>
  </actuator>
</mujoco>"""
ANTAGONIST_TENDON_STAGES = (tendon, transmission, velocity, actuation)
ANTAGONIST_TENDON_FIELDS = tuple(name for stage in ANTAGONIST_TENDON_STAGES for name in stage.BINDING.writes
                                 if name != 'act_dot')


@pytest.fixture(scope='module')
def antagonist_tendon_models():
    source = mujoco.MjModel.from_xml_string(ANTAGONIST_TENDON_XML)
    return source, loader.put_model(source).cast(np.float32), metrics.Tolerances.load().for_model('*')


def antagonist_tendon_frame(source, model, size, direction, off):
    states = []
    for row in range(size):
        state = mujoco.MjData(source)
        state.qpos[:] = (row / 512, -row / 1024)
        state.qvel[:] = direction * np.array([.25 + row / 2048, -.125])
        state.ctrl[:] = .5 + row / 1024
        if off is not None:
            state.ctrl[off] = 0
        states.append(state)
    entry = testing.staged(source, states, 'mj_kinematics', 'mj_comPos')
    reference = testing.staged(source, states, 'mj_fwdPosition', 'mj_fwdVelocity', 'mj_fwdActuation')
    return loader.put_data(source, entry, model, np.float32), loader.put_data(source, reference, model, np.float64)


def antagonist_tendon_compare(model, data, reference, actual, rules):
    errors = {}
    for stage in ANTAGONIST_TENDON_STAGES:
        segment = stage.BINDING.segment
        replay = stage.run(model, data)
        outputs = {name: actual[name] for name in stage.BINDING.writes if name in actual}
        for name, value in outputs.items():
            target, numpy_ref = getattr(reference, name), getattr(replay, name)
            if name in ('wrap_obj', 'wrap_xpos'):
                value, target, numpy_ref = value[:, :1], target[:, :1], numpy_ref[:, :1]
            testing.assert_fields({name: value}, {name: target}, segment, '*', np.float32)
            if target.dtype.kind in 'iu':
                np.testing.assert_array_equal(value, numpy_ref)
                continue
            result = chip_result(rules, segment, name, value, numpy_ref)
            assert result.ok, result.line()
            errors[name] = dict(c_abs=float(np.max(abs(value - target))), chip_scaled=float(result.err))
        data = data.replace(**outputs)
    return errors


def power(actual, qvel, reference):
    drive = actual['actuator_force'] * actual['actuator_velocity']
    joint = actual['qfrc_actuator'] * qvel
    expected = reference.actuator_force * reference.actuator_velocity
    projected = reference.qfrc_actuator * reference.qvel
    ratios = {}

    def check(name, got, want, scale):
        bound = 16 * np.finfo(np.float32).eps * (1 + scale)
        ratios[name] = float(np.max(abs(got - want) / bound))
        assert ratios[name] <= 1, ratios

    check('drive', drive, expected, abs(expected))
    check('joint', joint, projected, abs(projected))
    scale = abs(expected).sum(axis=1)
    check('total', drive.sum(axis=1), expected.sum(axis=1), scale)
    check('virtual_work', joint.sum(axis=1), drive.sum(axis=1), scale + abs(projected).sum(axis=1))
    return dict(drive=drive[-1].tolist(), joint=joint[-1].tolist(), total=float(drive[-1].sum()),
                max_bound_ratio=ratios)


def reject(model, view, actual, reference, fault):
    stages = (actuation,)
    if fault == 'shared_velocity':
        speed = actual['actuator_velocity'].copy()
        speed[:, 1] = speed[:, 0]
        overwrite(view, 'actuator_velocity', speed)
    else:
        moment = actual['actuator_moment'].copy()
        if fault == 'unsigned_gear':
            moment[:, 1] *= -1
            stages = (velocity, actuation)
        else:
            moment[:, 1] = moment[:, 0]
        overwrite(view, 'actuator_moment', moment)
    records = launch(model, view, stages)
    wrong = view.read('actuator_force', 'qfrc_actuator')
    if fault == 'sum_first':
        np.testing.assert_array_equal(wrong['actuator_force'], actual['actuator_force'])
    rejected = {}
    for name in ('qfrc_actuator',) if fault == 'sum_first' else wrong:
        assert np.isfinite(wrong[name]).all()
        with pytest.raises(AssertionError, match=name) as failure:
            testing.assert_fields(wrong, {name: getattr(reference, name)}, 'actuation', '*', np.float32)
        rejected[name] = str(failure.value)
    return dict(fault=fault, launches=records, rejected=rejected,
                last_row={name: value[-1].tolist() for name, value in wrong.items()})


@pytest.mark.parametrize('size', [1, 7, 129])
@pytest.mark.parametrize('direction,off', [(0, None), (1, None), (-1, None), (1, 0), (1, 1)])
def test_antagonist(antagonist_tendon_models, size, direction, off):
    from tests.support import kernel_contract_checks as _testing

    source, model, rules = antagonist_tendon_models
    data, reference = antagonist_tendon_frame(source, model, size, direction, off)
    view = _testing.resident_view(model, data)
    records = launch(model, view, ANTAGONIST_TENDON_STAGES)
    actual = view.read(*ANTAGONIST_TENDON_FIELDS)
    errors = antagonist_tendon_compare(model, data, reference, actual, rules)
    np.testing.assert_array_equal(actual['ten_wrapnum'], 2)
    assert np.all(actual['actuator_moment'][:, 0] * actual['actuator_moment'][:, 1] < 0)
    assert np.all(np.sign(actual['actuator_velocity']) == np.array([direction, -direction]))
    force, net = actual['actuator_force'], actual['qfrc_actuator']
    assert np.all(force != 0)
    if not direction:
        np.testing.assert_array_equal(net, 0)
    elif off is None:
        assert np.all(np.sign(net) == -direction)
    else:
        assert np.all(np.sign(net) == (-1 if off == 0 else 1))
    report = dict(size=size, direction=direction, off=off, launches=records, max_error=errors,
                  last_row={name: value[-1].tolist() for name, value in actual.items()},
                  power=power(actual, data.qvel, reference))
    if size == 129 and off is None:
        fault = {0: 'sum_first', 1: 'shared_velocity', -1: 'unsigned_gear'}[direction]
        report['negative'] = reject(model, view, actual, reference, fault)
    json.dumps(report, allow_nan=False)


FIXED_TENDON_MASS_SUM_SIZES = (1, 7, 129)
MODES = {'off': (0, 0), 'first': (2, 0), 'second': (0, 1.5), 'both': (2, 1.5)}
COEF = np.array([[1.25, -.75, 0], [0, 1.5, -.5]])
RHS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [-.5, 2, -1.25]], np.float32)
TOLS = metrics.Tolerances.load().for_model('*')


@cache
def _model(mode):
    first, second = MODES[mode]
    source = mujoco.MjModel.from_xml_string(f'''
    <mujoco><option jacobian="sparse"/><worldbody>
      <body><joint name="base" axis="0 0 1"/>
        <inertial pos=".2 0 0" mass="2" diaginertia=".6 .6 .6"/>
        <body pos=".5 0 0"><joint name="shared" axis="0 0 1"/>
          <inertial pos=".15 0 0" mass="1.5" diaginertia=".4 .4 .4"/>
          <body pos=".35 0 0"><joint name="tip" axis="0 0 1"/>
            <inertial pos=".1 0 0" mass="1" diaginertia=".3 .3 .3"/>
          </body>
        </body>
      </body>
    </worldbody><tendon>
      <fixed armature="{first}"><joint joint="base" coef="1.25"/><joint joint="shared" coef="-.75"/></fixed>
      <fixed armature="{second}"><joint joint="shared" coef="1.5"/><joint joint="tip" coef="-.5"/></fixed>
    </tendon></mujoco>''')
    return source, loader.put_model(source).cast(np.float32)


def _check(segment, field, actual, expected, level='float32'):
    limits = TOLS.lookup(segment, field, level)
    result = metrics.check_array(field, actual, expected, *limits, actual.dtype.type)
    assert result.ok, result.line()
    return float(result.err / result.tol)


def _residual(matrix, solution, rhs, level):
    error = metrics.backward_error(matrix, solution, rhs)
    return _check('solve_m', 'solve_m_residual', error, np.zeros_like(error), level)


def _increment_ratio(matrix, baseline, expected, reference, unarmed):
    bound = 16 * metrics.EPS32 * (1 + abs(reference) + abs(unarmed))
    return float(np.max(abs(matrix.astype(np.float64) - baseline - expected) / bound))


def _mass_checks(size, mode, matrix, reference):
    if mode == 'off':
        return {}
    baseline, unarmed, _ = _fixed_tendon_mass_sum_run(size, 'off')
    parts = [weight * np.outer(row, row) for weight, row in zip(MODES[mode], COEF, strict=True)]
    expected = sum(parts)
    ratio = _increment_ratio(matrix, baseline, expected, reference, unarmed)
    assert ratio <= 1, ratio
    stats = {'delta_over_bound': ratio, 'delta': (matrix[0].astype(np.float64) - baseline[0]).tolist()}
    if mode == 'both':
        first, first_ref, _ = _fixed_tendon_mass_sum_run(size, 'first')
        second, second_ref, _ = _fixed_tendon_mass_sum_run(size, 'second')
        combined = first.astype(np.float64) + second - 2 * baseline.astype(np.float64)
        bound = 16 * metrics.EPS32 * (1 + abs(reference) + abs(unarmed)
                                      + abs(first_ref) + abs(second_ref))
        stats['sum_over_bound'] = float(np.max(abs(matrix.astype(np.float64) - baseline - combined) / bound))
        assert stats['sum_over_bound'] <= 1
        cross = np.outer(COEF[0], COEF[1])
        wrong = {'omit_first': second, 'omit_second': first, 'cross': (matrix + cross + cross.T).astype(np.float32)}
        stats['rejected'] = {}
        for name, candidate in wrong.items():
            check = metrics.check_array('M', candidate, reference, *TOLS.lookup('crb', 'M', 'float32'), np.float32)
            delta = _increment_ratio(candidate, baseline, expected, reference, unarmed)
            assert not check.ok and check.err > check.tol and delta > 1, name
            stats['rejected'][name] = dict(crb=float(check.err / check.tol), delta=delta)
    return stats


@cache
def _fixed_tendon_mass_sum_run(size, mode):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.core.crb import kernel as crb
    from neuron_sim.rigid.core.factor_m import kernel as factor_m
    from neuron_sim.rigid.core.solve_m import kernel as solve_m
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from tests.chip.runtime.test_layout import launch

    source, model = _model(mode)
    positions = np.random.default_rng(1549).uniform(-1.5, 1.5, (size, 3)).astype(np.float32)
    positions[0] = 0
    states = []
    reference = np.empty((size, 3, 3))
    solutions = np.empty((size, len(RHS), 3))
    for index, position in enumerate(positions):
        state = mujoco.MjData(source)
        state.qpos[:] = position
        mujoco.mj_forward(source, state)
        mujoco.mj_fullM(source, state, reference[index])
        mujoco.mj_solveM(source, state, solutions[index], RHS.astype(np.float64))
        states.append(state)

    entry = loader.put_data(source, states, model, np.float32)
    inputs = (*tendon.BINDING.reads, 'cinert')
    initial = loader.make_data(model, size, np.float32).replace(**{name: getattr(entry, name) for name in inputs})
    view = _testing.resident_view(model, initial)
    launches = {name: launch(view, name) for name in ('tendon', 'crb')}
    packed = view.read('M')['M']
    matrix = layout.table(model)['M'].get(model, packed)
    launches['factor_m'] = launch(view, 'factor_m')
    fields = view.read('ten_J', 'ten_length', 'crb', 'qLD', 'qLDiagInv')
    assert all(value.dtype == np.float32 and np.isfinite(value).all() for value in (*fields.values(), matrix))
    ratios = {'M': _check('crb', 'M', matrix, reference)}
    for stage in (tendon, crb, factor_m):
        for name in stage.BINDING.writes:
            if name in fields:
                expected = (np.broadcast_to(COEF, fields[name].shape) if name == 'ten_J'
                            else np.stack([getattr(state, name) for state in states]))
                ratios[name] = _check(stage.BINDING.segment, name, fields[name], expected)
    stats = _mass_checks(size, mode, matrix, reference)
    rows = sorted({0, size - 1})
    outputs = {name: value[rows].tolist() for name, value in dict(fields, M=matrix, qpos=positions).items()}
    solves = []
    for index, vector in enumerate(RHS):
        rhs = np.tile(vector, (size, 1))
        _device.write(view._data, 'qfrc_smooth', np.arange(size), rhs, view._recorder)
        record = launch(view, solve_m.BINDING.segment)
        solution = view.read('qacc_smooth')['qacc_smooth']
        assert solution.dtype == np.float32 and np.isfinite(solution).all()
        solves.append(dict(launch=record, qacc_smooth=solution[rows].tolist(),
                           solution_ratio=_check('solve_m', 'qacc_smooth', solution, solutions[:, index]),
                           chip_residual=_residual(matrix, solution, rhs, 'chip'),
                           c_residual=_residual(reference, solution, rhs, 'float32')))
    stats.update(launches=launches, rows=rows, outputs=outputs, ratios=ratios, solves=solves)
    return matrix, reference, stats


@pytest.mark.parametrize('size', FIXED_TENDON_MASS_SUM_SIZES)
@pytest.mark.parametrize('mode', MODES)
def test_fixed_tendon_mass_sum(size, mode):
    assert TOLS.has_chip()
    _fixed_tendon_mass_sum_run(size, mode)


TENDON_PATH_RANGES_TABLE = metrics.CaseTolerances(metrics.Tolerances.load(), {})
TENDON_PATH_RANGES_SIZES = (1, 7, 129)
SCAN = (.75, .55, .501, .499, .45, .25, .45, .499, .501, .55, .75, .25)
SHIFTS = (1., 1.75, -.625)


def _tendon_path_ranges_build():
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from neuron_sim.actuation.core.transmission import kernel as transmission
    from neuron_sim.rigid.core.velocity import kernel as velocity

    TENDON_PATH_RANGES_STAGES = (tendon, transmission, velocity)
    source = mjref.round_model_f32(mujoco.MjModel.from_xml_string('''
    <mujoco><worldbody>
      <geom name="wrap" type="sphere" size=".5"/>
      <body pos="-1 0 0"><joint type="slide" axis="0 1 0"/>
        <geom size=".05"/><site name="left"/></body>
      <body pos="1 0 0"><joint type="slide" axis="0 1 0"/>
        <geom size=".05"/><site name="right"/></body>
      <site name="anchor" pos="0 0 2"/>
      <body pos="3 0 2"><joint type="slide" axis="0 1 0"/>
        <geom size=".05"/><site name="tip"/></body>
    </worldbody><tendon>
      <spatial name="route"><site site="left"/><geom geom="wrap"/><site site="right"/></spatial>
      <spatial name="line"><site site="anchor"/><site site="tip"/></spatial>
    </tendon><actuator>
      <motor tendon="line" gear="-1.5"/><motor tendon="route" gear=".75"/>
    </actuator></mujoco>'''))
    model = loader.put_model(source).cast(np.float32)
    return source, model, {stage.BINDING.segment: Probe(stage.build(model)) for stage in TENDON_PATH_RANGES_STAGES}


def _tendon_path_ranges_inputs(source, model, size, frame):
    from neuron_sim.rigid.tendons.tendon import kernel as tendon

    rows = np.arange(size)
    height = SCAN[min(frame, len(SCAN) - 1)]
    heights = np.where(rows % 3 == 2, 1 - height, height)
    if size == 129 and frame == 5:
        heights[63] = .5
    shift = SHIFTS[max(0, frame - len(SCAN) + 1)]
    states = []
    for row in rows:
        state = mujoco.MjData(source)
        state.qpos[:] = np.float32([heights[row], heights[row], shift + row / 512])
        state.qvel[:] = np.float32([.75, -.25, .375]) * (-1 if row % 2 else 1)
        if row == 4:
            state.qvel[:] = 0
        mujoco.mj_kinematics(source, state)
        mujoco.mj_comPos(source, state)
        states.append(state)
    inputs = loader.put_data(source, states, model, np.float32)
    for row, state in enumerate(states):
        for key in (*tendon.BINDING.reads, 'qvel'):
            field = getattr(state, key)
            field[:] = getattr(inputs, key)[row].reshape(field.shape)
        mujoco.mj_tendon(source, state)
        mujoco.mj_transmission(source, state)
        mujoco.mj_fwdVelocity(source, state)
    return inputs, states


def _tangent(source, state, count):
    np.testing.assert_array_equal(state.ten_wrapnum, [2, 2])
    start, end = state.wrap_xpos[0].reshape(2, 3)
    np.testing.assert_array_equal([start, end], [[-1, .5, 0], [1, .5, 0]])
    assert count in (2, 4)
    if count == 4:
        geom = source.geom('wrap').id
        point = (start + end) / 2
        state.wrap_xpos[2] = state.wrap_xpos[1]
        state.wrap_obj[2] = state.wrap_obj[1]
        state.wrap_xpos[:2] = np.stack([start, point, point, end]).reshape(2, 6)
        state.wrap_obj[:2] = [[-1, geom], [geom, -1]]
        state.ten_wrapnum[0] = state.ten_wrapadr[1] = 4


def _tendon_path_ranges_compare(source, states, actual, name):
    spec = segments.get(name)
    records = [runner.snapshot(spec, source, state, {}) for state in states]
    case = runner.Case(spec, name, '*', 'inline', '', len(states), 1557, 0, 1, source, source, states, records, {})
    got = {key: actual[key] for key in spec.writes}
    checks = runner.compare(case, got, TENDON_PATH_RANGES_TABLE, 'float32', np.float32)
    assert {item.field for item in checks} == set(spec.writes)
    for item in checks:
        assert item.ok, item.line()
    return {item.field: float(item.err / item.tol) if item.tol else 0. for item in checks}


def _tendon_path_ranges_run(device, size):
    from tests.support import kernel_contract_checks as _testing

    source, model, probes = device
    view = _testing.resident_view(model, loader.make_data(model, size, np.float32))
    outputs = [key for probe in probes.values() for key in probe.kernel.writes]
    times = {name: [] for name in probes}
    history, errors, counts, tangencies = [], {}, [], []
    for frame in range(len(SCAN) + len(SHIFTS) - 1):
        inputs, states = _tendon_path_ranges_inputs(source, model, size, frame)
        for key in (*probes['tendon'].kernel.input_names, 'qvel'):
            view._store(key, np.arange(size), getattr(inputs, key))
        for name, probe in probes.items():
            probe.view = view
            samples = probe.launch()
            assert len(samples) == (size + 127) // 128
            times[name].extend(samples)
        actual = view.read(*outputs)
        tangent = inputs.qpos[:, 0] == .5
        for row in np.flatnonzero(tangent):
            count = int(actual['ten_wrapnum'][row, 0])
            _tangent(source, states[row], count)
            tangencies.append(dict(frame=frame, row=int(row), points=count))
        for name in probes:
            for key, ratio in _tendon_path_ranges_compare(source, states, actual, name).items():
                errors[key] = max(errors.get(key, 0.), ratio)
        history.append(actual)
        counts.append(int(np.count_nonzero(actual['ten_wrapnum'][~tangent, 0] == 4)))
    report = dict(non_tangent_wrapped_rows=counts, tangencies=tangencies, max_error_over_bound=errors,
                  launches={name: len(values) for name, values in times.items()},
                  median_launch_us={name: median(values) for name, values in times.items()})
    return history, report


@pytest.fixture(scope='module')
def tendon_path_ranges_device():
    return _tendon_path_ranges_build()


@pytest.fixture(scope='module', params=TENDON_PATH_RANGES_SIZES)
def runs(tendon_path_ranges_device, request):
    return _tendon_path_ranges_run(tendon_path_ranges_device, request.param)


def _points(actual, index):
    rows = np.arange(len(actual['ten_wrapadr']))[:, None]
    slots = actual['ten_wrapadr'][:, index, None] + np.arange(2)
    return actual['wrap_xpos'].reshape(len(rows), -1, 3)[rows, slots]


@pytest.mark.parametrize('fixed', [0, 1])
def test_isolation(runs, fixed):
    history, _ = runs
    phase = history[len(SCAN) - 1:] if fixed == 0 else history[:len(SCAN)]
    for actual in phase[1:]:
        for key in ('ten_length', 'ten_velocity', 'ten_J', 'actuator_length', 'actuator_moment', 'actuator_velocity'):
            index = fixed if key.startswith('ten_') else 1 - fixed
            np.testing.assert_array_equal(actual[key][:, index], phase[0][key][:, index], err_msg=key)
        if fixed == 1:
            np.testing.assert_array_equal(_points(actual, fixed), _points(phase[0], fixed))
    for key in ('ten_length', 'ten_velocity', 'actuator_moment'):
        index = 1 - fixed if key.startswith('ten_') else fixed
        assert np.any(phase[0][key][:, index] != phase[-1][key][:, index])


@pytest.mark.parametrize('fault', ['ten_wrapadr', 'ten_wrapnum', 'wrap_obj', 'wrap_xpos', 'actuator_moment'])
def test_reject_fault(tendon_path_ranges_device, runs, fault):
    from tests.support import kernel_contract_checks as _testing

    source, model, probes = tendon_path_ranges_device
    history, _ = runs
    actual = history[8].copy()
    size = len(actual['ten_length'])
    inputs, states = _tendon_path_ranges_inputs(source, model, size, 8)
    if fault == 'actuator_moment':
        probe = probes['transmission']
        swapped = {key: actual[key][:, ::-1].copy() for key in ('ten_length', 'ten_J')}
        probe.view = _testing.resident_view(model, inputs.replace(**swapped))
        probe.launch()
        actual.update(probe.view.read(*probe.kernel.writes))
        for key in probe.kernel.writes:
            with pytest.raises(AssertionError, match=key):
                _tendon_path_ranges_compare(source, states, history[8] | {key: actual[key]}, 'transmission')
        return
    actual[fault] = actual[fault].copy()
    if fault == 'ten_wrapadr':
        actual[fault][0, 1] = actual[fault][0, 0]
    elif fault == 'ten_wrapnum':
        actual[fault][0, 1] += 2
        actual['wrap_xpos'] = actual['wrap_xpos'].copy()
        actual['wrap_xpos'][0, 2] = history[7]['wrap_xpos'][0, 2]
    else:
        actual[fault][0, 1] = history[7][fault][0, 1]
    with pytest.raises(AssertionError, match=fault):
        _tendon_path_ranges_compare(source, states, actual, 'tendon')


TENDON_DEADBAND_DAMPING_XML = """<mujoco><worldbody>
  <body><joint type="slide" axis="1 0 0"/><geom size=".05"/><site name="left"/></body>
  <body><joint type="slide" axis="0 1 0"/><geom size=".05"/><site name="right"/></body>
</worldbody><tendon><spatial springlength="1.25 1.875" stiffness="{spring}" damping="{damper}">
  <site site="left"/><site site="right"/>
</spatial></tendon></mujoco>"""
TENDON_DEADBAND_DAMPING_CONFIGS = {'both': (2, 1.5), 'spring': (2, 0), 'damper': (0, 1.5)}
INPUTS = ('qpos', 'qvel', 'site_xpos', 'subtree_com', 'cdof')


def trajectory():
    outward = []
    for scale in (13, 15, 16, 17, 20, 23, 24, 25, 27):
        direction = np.array([-3, 4] if scale < 20 else [-4, 3], dtype=np.float64)
        if scale == 20:
            direction[:] = (-3.52, 3.55)
        outward.append((direction * scale / 64, direction * (.073 if scale == 20 else .0625)))
    turn = [(outward[-1][0], np.zeros(2))]
    return np.array(outward + turn + [(pos, -speed) for pos, speed in reversed(outward)], dtype=np.float32)


@pytest.fixture(scope='module')
def tendon_deadband_damping_models():
    result = {}
    for key, (spring, damper) in TENDON_DEADBAND_DAMPING_CONFIGS.items():
        source = mujoco.MjModel.from_xml_string(TENDON_DEADBAND_DAMPING_XML.format(spring=spring, damper=damper))
        result[key] = source, loader.put_model(source).cast(np.float32)
    return result


def tendon_deadband_damping_frame(source, model, samples):
    states = []
    for qpos, qvel in samples:
        state = mujoco.MjData(source)
        state.qpos[:] = qpos
        state.qvel[:] = qvel
        states.append(state)
    entry = testing.staged(source, states, 'mj_kinematics', 'mj_comPos')
    reference = testing.staged(source, states, 'mj_forward')
    return loader.put_data(source, entry, model, np.float32), loader.put_data(source, reference, model, np.float64)


def tendon_deadband_damping_compare(actual, reference, rules, maxima):
    from neuron_sim.rigid.core.passive import kernel as passive
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from neuron_sim.rigid.core.velocity import kernel as velocity

    TENDON_DEADBAND_DAMPING_STAGES = (tendon, velocity, passive)
    TENDON_DEADBAND_DAMPING_FIELDS = {name: stage.BINDING.segment for stage in TENDON_DEADBAND_DAMPING_STAGES
                                      for name in stage.BINDING.writes if name != 'actuator_velocity'}
    for name, segment in TENDON_DEADBAND_DAMPING_FIELDS.items():
        value = actual[name]
        target = getattr(reference, name)
        if target.dtype.kind != 'f':
            np.testing.assert_array_equal(value, target, err_msg=name)
            continue
        assert value.dtype == np.float32
        floor, limit = rules.lookup(segment, name, 'float32')
        result = metrics.check_array(name, value, target, floor, limit, 'float32')
        assert result.ok, result.line()
        maxima[name] = max(maxima.get(name, 0.), float(result.err / limit))


def isolation(outputs, samples):
    from neuron_sim.rigid.tendons.tendon import kernel as tendon

    both, spring, damper = (outputs[key] for key in ('both', 'spring', 'damper'))
    for name in tendon.BINDING.writes + ('ten_velocity',):
        np.testing.assert_array_equal(both[name], spring[name])
        np.testing.assert_array_equal(both[name], damper[name])
    np.testing.assert_array_equal(spring['qfrc_damper'], 0)
    np.testing.assert_array_equal(damper['qfrc_spring'], 0)
    np.testing.assert_array_equal(both['qfrc_spring'], spring['qfrc_passive'])
    np.testing.assert_array_equal(both['qfrc_damper'], damper['qfrc_passive'])
    np.testing.assert_array_equal(both['qfrc_passive'], spring['qfrc_passive'] + damper['qfrc_passive'])
    power = np.sum(samples[:, 1] * both['qfrc_damper'], axis=1)
    np.testing.assert_array_equal(power < 0, np.any(samples[:, 1] != 0, axis=1))


@pytest.fixture(scope='module', params=[1, 7, 129])
def sweep(tendon_deadband_damping_models, request):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.core.passive import kernel as passive
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from neuron_sim.rigid.core.velocity import kernel as velocity

    TENDON_DEADBAND_DAMPING_STAGES = (tendon, velocity, passive)
    TENDON_DEADBAND_DAMPING_FIELDS = {name: stage.BINDING.segment for stage in TENDON_DEADBAND_DAMPING_STAGES
                                      for name in stage.BINDING.writes if name != 'actuator_velocity'}
    size = request.param
    path = trajectory()
    rules = metrics.Tolerances.load().for_model('*')
    views = {}
    history = []
    maxima = {}
    for index in range(len(path)):
        samples = path[(index + np.arange(size) * 5) % len(path)]
        outputs = {}
        for key, (source, model) in tendon_deadband_damping_models.items():
            data, reference = tendon_deadband_damping_frame(source, model, samples)
            if key not in views:
                views[key] = _testing.resident_view(model, data)
            else:
                for name in INPUTS:
                    overwrite(views[key], name, getattr(data, name))
            launches = launch(model, views[key], TENDON_DEADBAND_DAMPING_STAGES)
            actual = views[key].read(*TENDON_DEADBAND_DAMPING_FIELDS)
            tendon_deadband_damping_compare(actual, reference, rules, maxima)
            outputs[key] = actual
            if key == 'both':
                history.append((actual, reference))
            record = dict(size=size, frame=index, config=key, launches=launches)
            if size == 1:
                record.update(qpos=data.qpos[0].tolist(), qvel=data.qvel[0].tolist(),
                              outputs={name: value[0].tolist() for name, value in actual.items()})
            json.dumps(record, allow_nan=False)
        isolation(outputs, samples)
    json.dumps(dict(size=size, max_error_over_limit=maxima), allow_nan=False)
    return history


@pytest.mark.parametrize('boundary,center', [(1.25, 2), (1.875, 6)])
@pytest.mark.parametrize('sign', [1, -1])
def test_crossing(sweep, boundary, center, sign):
    ordered = sweep if sign > 0 else sweep[::-1]
    before, edge, after = (actual for actual, _ in ordered[center - 1:center + 2])
    reference = ordered[center][1]
    assert before['ten_length'][0, 0] < boundary < after['ten_length'][0, 0]
    assert reference.ten_length[0, 0] == boundary
    np.testing.assert_array_equal(reference.qfrc_spring[0], 0)
    assert sign * edge['ten_velocity'][0, 0] > 0
    for _, adjacent in (ordered[center - 1], ordered[center + 1]):
        np.testing.assert_array_equal(adjacent.qvel[0], reference.qvel[0])
        np.testing.assert_array_equal(adjacent.ten_velocity[0], reference.ten_velocity[0])
    outside, inside = (before, after) if center == 2 else (after, before)
    np.testing.assert_array_equal(inside['qfrc_spring'][0], 0)
    projection = outside['qfrc_spring'][0] * outside['ten_J'][0, 0]
    assert np.all(projection > 0) if center == 2 else np.all(projection < 0)


def test_reversal(sweep):
    outward, inward = sweep[4][0], sweep[-5][0]
    assert 1.25 < outward['ten_length'][0, 0] < 1.875
    assert not np.array_equal(sweep[2][0]['ten_J'][0], sweep[6][0]['ten_J'][0])
    np.testing.assert_array_equal(outward['ten_length'][0], inward['ten_length'][0])
    np.testing.assert_array_equal(outward['qfrc_spring'][0], 0)
    for name in ('ten_velocity', 'qfrc_damper', 'qfrc_passive'):
        assert np.all(outward[name][0] != 0)
        np.testing.assert_array_equal(outward[name][0], -inward[name][0])
    np.testing.assert_array_equal(sweep[9][0]['qfrc_damper'][0], 0)


def test_reject_faults(sweep):
    from neuron_sim.rigid.core.passive import kernel as passive
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from neuron_sim.rigid.core.velocity import kernel as velocity

    TENDON_DEADBAND_DAMPING_STAGES = (tendon, velocity, passive)
    TENDON_DEADBAND_DAMPING_FIELDS = {name: stage.BINDING.segment for stage in TENDON_DEADBAND_DAMPING_STAGES
                                      for name in stage.BINDING.writes if name != 'actuator_velocity'}
    short, short_ref = sweep[0]
    middle, middle_ref = sweep[4]
    long, long_ref = sweep[8]
    for name, wrong, reference in (
        ('qfrc_passive', middle['qfrc_spring'], middle_ref),
        ('qfrc_spring', -short['qfrc_spring'], short_ref),
        ('ten_J', middle['ten_J'], long_ref),
        ('ten_length', sweep[7][0]['ten_length'], long_ref),
        ('qfrc_passive', long['qfrc_passive'] + long['qfrc_spring'], long_ref),
        ('qfrc_passive', long['qfrc_passive'] + long['qfrc_damper'], long_ref),
    ):
        with pytest.raises(AssertionError, match=name):
            target = getattr(reference, name)[:1]
            testing.assert_fields({name: wrong[:1]}, {name: target}, TENDON_DEADBAND_DAMPING_FIELDS[name], '*',
                                  np.float32)


TENDON_LIMIT_SCALE_XML = """<mujoco><worldbody><body>
  <joint name="limited" type="slide" axis="1 0 0" actuatorfrcrange="-1.25 1.75"/>
  <joint name="free" type="slide" axis="0 1 0"/><geom size=".1"/>
</body></worldbody><tendon><fixed name="diff">
  <joint joint="limited" coef="1.5"/><joint joint="free" coef="-.75"/>
</fixed></tendon><actuator>
  <motor tendon="diff" gear="{gear}" forcerange="-1.5 2"/>
</actuator></mujoco>"""
TENDON_LIMIT_SCALE_STAGES = (tendon, transmission, velocity, actuation)
TENDON_LIMIT_SCALE_FIELDS = ('ten_length', 'ten_J', 'actuator_length', 'actuator_moment', 'ten_velocity',
                             'actuator_velocity', 'actuator_force', 'qfrc_actuator')
CONTROLS = np.array([0, .25, -.25, .75, -.75, 2, -1.5, 3, -3, .125, -.125], dtype=np.float32)


@pytest.fixture(scope='module', params=[.5, 2., -2.])
def drive(request):
    source = mujoco.MjModel.from_xml_string(TENDON_LIMIT_SCALE_XML.format(gear=request.param))
    return source, loader.put_model(source).cast(np.float32), metrics.Tolerances.load().for_model('*')


def tendon_limit_scale_compare(model, data, reference, actual, rules, maxima):
    for stage in TENDON_LIMIT_SCALE_STAGES:
        segment = stage.BINDING.segment
        replay = stage.run(model, data)
        got = {name: actual[name] for name in stage.BINDING.writes if name in actual}
        expected = {name: getattr(reference, name) for name in got}
        testing.assert_fields(got, expected, segment, '*', np.float32)
        for name, value in got.items():
            check = chip_result(rules, segment, name, value, getattr(replay, name))
            assert check.ok, check.line()
            maxima['chip_ratio'] = max(maxima['chip_ratio'], float(check.err / check.tol))
            maxima['c_abs'] = max(maxima['c_abs'], float(np.max(abs(value - expected[name]))))
        data = data.replace(**got)


def check_limits(actual, ctrl, gear):
    moment = gear * np.array([1.5, -.75])
    scalar = np.clip(ctrl, -1.5, 2.)
    projected = scalar * moment
    limited = np.clip(projected[:, 0], -1.25, 1.75)
    np.testing.assert_array_equal(actual['actuator_moment'], np.broadcast_to(moment, (len(ctrl), 1, 2)))
    np.testing.assert_array_equal(actual['actuator_force'], scalar)
    np.testing.assert_array_equal(actual['qfrc_actuator'][:, 0], limited)
    np.testing.assert_array_equal(actual['qfrc_actuator'][:, 1], projected[:, 1])
    return set(zip((scalar != ctrl).ravel().tolist(), (limited != projected[:, 0]).tolist(), strict=True))


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_tendon_limit_scale(drive, nenv):
    from tests.support import kernel_contract_checks as _testing

    source, model, rules = drive
    gear = float(source.actuator_gear[0, 0])
    states = [mujoco.MjData(source) for _ in range(nenv)]
    for state in states:
        state.qpos[:] = (.25, -.125)
        state.qvel[:] = (-.125, .25)
    entry = testing.staged(source, states, 'mj_kinematics', 'mj_comPos')
    data = loader.put_data(source, entry, model, np.float32)
    view = _testing.resident_view(model, data)
    maxima = dict(c_abs=0., chip_ratio=0.)
    regimes = set()
    samples = []
    executions = 0
    for frame in range(len(CONTROLS)):
        ctrl = CONTROLS[(frame + np.arange(nenv)) % len(CONTROLS), None]
        for state, control in zip(states, ctrl, strict=True):
            state.ctrl[:] = control
        outputs = testing.staged(source, states, 'mj_fwdPosition', 'mj_fwdVelocity', 'mj_fwdActuation')
        reference = loader.put_data(source, outputs, model, np.float64)
        overwrite(view, 'ctrl', ctrl)
        records = launch(model, view, TENDON_LIMIT_SCALE_STAGES)
        executions += sum(record['execute'] for record in records)
        actual = view.read(*TENDON_LIMIT_SCALE_FIELDS)
        tendon_limit_scale_compare(model, data.replace(ctrl=ctrl), reference, actual, rules, maxima)
        regimes.update(check_limits(actual, ctrl, gear))
        samples.append([float(ctrl[0, 0]), float(actual['actuator_force'][0, 0]),
                        *actual['qfrc_actuator'][0].tolist()])
    expected = {(False, False), (True, False)} if gear == .5 else {(False, False), (False, True), (True, True)}
    assert regimes == expected


BOUNDS = metrics.Tolerances.load().for_model('*')
MODELS = ('sphere', 'sidesite')
TENDON_CONSUMERS_FRAMES = ('wrap', 'clear', 'rewrap', 'scan')


def _tendon_consumers_source(kind):
    from tests.rigid.tendons.test_tendon_dual_force_acceleration import XML

    xml = XML.replace('sphere', 'wrap').replace('left', 'a').replace('right', 'b')
    if kind == 'sidesite':
        xml = xml.replace('<worldbody>', '<worldbody><site name="side" pos="0 1 0"/>')
        xml = xml.replace('geom="wrap"', 'geom="wrap" sidesite="side"')
    return mjref.round_model_f32(mujoco.MjModel.from_xml_string(xml))


def _entry(source, model, frame):
    from neuron_sim.actuation.core.actuation import kernel as actuation
    from neuron_sim.rigid.core.passive import kernel as passive
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from neuron_sim.actuation.core.transmission import kernel as transmission
    from neuron_sim.rigid.core.velocity import kernel as velocity

    TENDON_CONSUMERS_STAGES = (tendon, transmission, velocity, passive, actuation)
    OUTPUTS = {field for stage in TENDON_CONSUMERS_STAGES for field in stage.BINDING.writes}
    INPUTS = sorted({field for stage in TENDON_CONSUMERS_STAGES for field in stage.BINDING.reads} - OUTPUTS)
    rows = np.arange(129)
    poses = np.array([[.125, .25], [.625, 1.125], [.375, .125], [.875, .625]], np.float32)
    positions = poses[(rows + TENDON_CONSUMERS_FRAMES.index(frame)) % len(poses)]
    positions[-1] = positions[1]
    positions[5] = [-.25, -.125]
    if frame == 'scan':
        gaps = np.arange(1, 65) / 1024
        heights = .5 * np.hypot(1, .125) + np.r_[-gaps[::-1], gaps]
        positions[:128] = heights[:, None] + [-.125, .125]
        positions[-1] = .5 if source.wrap_prm[1] == -1 else .375
    states = []
    for index, pose in enumerate(positions):
        state = mujoco.MjData(source)
        state.qpos[:] = pose
        state.qvel[:] = [-.75, .25]
        state.ctrl[:] = .625 if index % 2 == 0 else -.625
        mujoco.mj_forward(source, state)
        states.append(state)
    entry = loader.put_data(source, states, model, np.float32)
    for index, state in enumerate(states):
        for field in tendon.BINDING.reads:
            target = getattr(state, field)
            target[:] = getattr(entry, field)[index].reshape(target.shape)
        mujoco.mj_tendon(source, state)
        mujoco.mj_transmission(source, state)
        mujoco.mj_fwdVelocity(source, state)
        mujoco.mj_fwdActuation(source, state)
    initial = loader.make_data(model, len(states), np.float32)
    return initial.replace(**{field: getattr(entry, field) for field in INPUTS}), states


def _launch(model, view, stage, resources):
    from neuron_sim.runtime import conv as _conv, device as _device

    name = stage.BINDING.segment
    result = launcher.run_segment(model, view._data, name, device='trn')
    record = launcher.last_run()
    assert result is view._data and record['executed'] == 'chip'
    batches = record['launches']
    assert [event['nenv'] for event in batches] == [128, 1]
    for event, allocation in zip(batches, _device.last_allocations(), strict=True):
        assert event['executed'] == 'chip' and event['kernel'] == allocation['kernel'] == name
        assert event['seconds'] > 0 and event['nenv'] == allocation['nenv']
        used = allocation['sbuf_allocated']
        assert 0 < used <= _conv.CAPACITY and 0 < event['sbuf_peak'] <= _conv.CAPACITY
        assert event['instructions']['DMA'] > 0
        stats = dict(sbuf_allocated=used, sbuf_peak=event['sbuf_peak'], instructions=event['instructions'])
        assert resources.setdefault(name, stats) == stats
    return [event['seconds'] for event in batches]


def _tendon_consumers_compare(segment, field, actual, expected, level):
    key = field
    if level == 'float32' and field in ('qfrc_spring', 'qfrc_damper', 'qfrc_passive', 'qfrc_actuator'):
        segment = 'forward'
        if field in ('qfrc_spring', 'qfrc_damper'):
            key = 'qfrc_passive'
    floor, limit = BOUNDS.lookup(segment, key, level)
    result = metrics.check_array(field, actual, expected.astype(np.float64), floor, limit, np.float32)
    assert result.ok, result.line()
    return float(result.err / limit)


def _paths(source, states, actual, local, ratios):
    counts = actual.ten_wrapnum[:, 0]
    for index, state in enumerate(states):
        if source.wrap_prm[1] == -1 and np.all(state.qpos == .5):
            path = {name: getattr(actual, name)[index] for name in PATH_WRITES}
            mechanics = {name: getattr(actual, name)[index] for name in MECHANICS_WRITES}
            check_sphere(source, state, path, mechanics, np.float32)
            continue
        count = state.ten_wrapnum.item()
        assert counts[index] == local.ten_wrapnum[index, 0] == count in (2, 4)
        assert actual.ten_wrapadr[index, 0] == local.ten_wrapadr[index, 0] == state.ten_wrapadr.item() == 0
        for level, reference in [('chip', local), ('float32', state)]:
            objects = reference.wrap_obj[index] if reference is local else state.wrap_obj
            points = reference.wrap_xpos[index] if reference is local else state.wrap_xpos
            np.testing.assert_array_equal(actual.wrap_obj[index].ravel()[:count], objects.ravel()[:count])
            ratio = _tendon_consumers_compare('tendon', 'wrap_xpos', actual.wrap_xpos[index].reshape(-1, 3)[:count],
                                              points.reshape(-1, 3)[:count], level)
            ratios[level]['wrap_xpos'] = max(ratios[level].get('wrap_xpos', 0), ratio)


def _write(view, data, fields):
    from neuron_sim.runtime import device as _device

    for field in fields:
        _device.write(view._data, field, np.arange(data.nenv), getattr(data, field), view._recorder)


def _run_frame(source, model, view, entry, states, resources):
    from neuron_sim.actuation.core.actuation import kernel as actuation
    from neuron_sim.rigid.core.passive import kernel as passive
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from neuron_sim.actuation.core.transmission import kernel as transmission
    from neuron_sim.rigid.core.velocity import kernel as velocity

    TENDON_CONSUMERS_STAGES = (tendon, transmission, velocity, passive, actuation)
    actual = entry
    ratios = {'chip': {}, 'float32': {}}
    times = {}
    for stage in TENDON_CONSUMERS_STAGES:
        name = stage.BINDING.segment
        local = launcher.run_segment(model, actual, name, device='reference')
        times[name] = _launch(model, view, stage, resources)
        outputs = view.read(*stage.BINDING.writes)
        actual = actual.replace(**outputs)
        if stage is tendon:
            _paths(source, states, actual, local, ratios)
        for field, values in outputs.items():
            assert np.isfinite(values).all(), field
            if field in PATH_WRITES or not values.size:
                continue
            expected = np.stack([mjref.dense(source, state, field) for state in states])
            ratios['chip'][field] = _tendon_consumers_compare(name, field, values, getattr(local, field), 'chip')
            ratios['float32'][field] = _tendon_consumers_compare(name, field, values, expected, 'float32')
    return actual, dict(launch_seconds=times, error_over_limit=ratios,
                        wrapped=int(np.count_nonzero(actual.ten_wrapnum == 4)),
                        first={field: getattr(actual, field)[0].tolist() for field in
                               ('ten_wrapnum', 'ten_length', 'ten_J', 'actuator_moment', 'qfrc_actuator',
                                'qfrc_spring', 'qfrc_damper', 'qfrc_passive')})


@cache
def _tendon_consumers_run(kind):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.core.actuation import kernel as actuation
    from neuron_sim.rigid.core.passive import kernel as passive
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from neuron_sim.actuation.core.transmission import kernel as transmission
    from neuron_sim.rigid.core.velocity import kernel as velocity

    TENDON_CONSUMERS_STAGES = (tendon, transmission, velocity, passive, actuation)
    OUTPUTS = {field for stage in TENDON_CONSUMERS_STAGES for field in stage.BINDING.writes}
    INPUTS = sorted({field for stage in TENDON_CONSUMERS_STAGES for field in stage.BINDING.reads} - OUTPUTS)
    source = _tendon_consumers_source(kind)
    model = loader.put_model(source).cast(np.float32)
    resources, frames, results = {}, {}, {}
    for frame in TENDON_CONSUMERS_FRAMES:
        entry, states = _entry(source, model, frame)
        if frame == 'wrap':
            view = _testing.resident_view(model, entry)
        else:
            _write(view, entry, INPUTS)
        results[frame], frames[frame] = _run_frame(source, model, view, entry, states, resources)
    return model, results, dict(resources=resources, frames=frames)


@pytest.mark.parametrize('kind', MODELS)
@pytest.mark.parametrize('frame,count', [('wrap', 4), ('clear', 2), ('rewrap', 4)])
def test_switch(kind, frame, count):
    _, results, _ = _tendon_consumers_run(kind)
    data = results[frame]
    np.testing.assert_array_equal(data.ten_wrapnum[[0, 1, 128], 0], [count, 6 - count, 6 - count])
    for field in ('ten_J', 'actuator_moment', 'qfrc_actuator', 'qfrc_spring', 'qfrc_damper', 'qfrc_passive'):
        assert np.all(getattr(data, field)[0] != 0), field
    assert np.all((data.ten_J[5] < 0) == (kind == 'sidesite'))


@pytest.mark.parametrize('kind', MODELS)
def test_scan(kind):
    _, results, _ = _tendon_consumers_run(kind)
    data = results['scan']
    np.testing.assert_array_equal(data.ten_wrapnum[:64], 4)
    np.testing.assert_array_equal(data.ten_wrapnum[64:128], 2)
    assert np.all(np.diff(data.ten_length[:64, 0]) < 0)
    assert np.all(np.diff(data.ten_J[:64, 0, 0]) > 0)
    assert np.all(data.ten_J[64:128, 0, 0] < 0) and np.all(data.ten_J[64:128, 0, 1] > 0)
    assert np.all(data.qfrc_damper[:128] != 0)


@pytest.mark.parametrize('kind', MODELS)
@pytest.mark.parametrize('stage,fields', [(transmission, ('actuator_length', 'actuator_moment')),
                                          (passive, ('qfrc_spring', 'qfrc_damper', 'qfrc_passive'))])
def test_stale_consumer(kind, stage, fields):
    from tests.support import kernel_contract_checks as _testing

    model, results, report = _tendon_consumers_run(kind)
    source = _tendon_consumers_source(kind)
    for before, after in [('wrap', 'clear'), ('clear', 'rewrap')]:
        _, states = _entry(source, model, after)
        current = results[after]
        view = _testing.resident_view(model, current)
        _write(view, results[before], MECHANICS_WRITES)
        _launch(model, view, stage, report['resources'])
        wrong = view.read(*fields)
        for field in fields:
            expected = np.stack([mjref.dense(source, state, field) for state in states])
            with pytest.raises(AssertionError, match=field):
                _tendon_consumers_compare(stage.BINDING.segment, field, wrong[field], expected, 'float32')
        other = 'actuator_moment' if stage is passive else 'qfrc_passive'
        np.testing.assert_array_equal(view.read(other)[other], getattr(current, other))


@pytest.mark.parametrize('kind', MODELS)
def test_stale_path(kind):
    model, results, _ = _tendon_consumers_run(kind)
    source = _tendon_consumers_source(kind)
    for before, after in [('wrap', 'clear'), ('clear', 'rewrap')]:
        _, states = _entry(source, model, after)
        for field in MECHANICS_WRITES:
            expected = mjref.dense(source, states[0], field)[None]
            with pytest.raises(AssertionError, match=field):
                _tendon_consumers_compare('tendon', field, getattr(results[before], field)[:1], expected, 'float32')


CASES = {'tendon': ('tendon/fixed_site.xml', 'tendon/pulley_site.xml', 'tendon/site_wrap.xml',
                    'tendon/wrap_sidesite.xml', 'chain/slide', 'spool/drum'),
         'transmission': ('pendula', 'humanoid', 'actuator', 'arm')}
TENDON_MODELS = [(segment, name) for segment, names in CASES.items() for name in names]


def fixture(segment, name, size):
    from tests.support import kernel_contract_checks as _testing

    family, _, case = name.partition('/')
    if family in ('chain', 'spool'):
        return (chain if family == 'chain' else spool)._fixture(case, size)
    with patch.dict(_testing.STAGES, transmission=('mj_fwdPosition',)):
        return _testing.fixture(segment, name, size, 421)


def benchmark(segment, name, baseline=None):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from neuron_sim.actuation.core.transmission import kernel as transmission

    MODULES = {'tendon': tendon, 'transmission': transmission}
    runs = {}
    for size in SIZES:
        model, data = fixture(segment, name, size)
        if size == SIZES[0]:
            probe = Probe(MODULES[segment].build(model))
        probe.view = _testing.resident_view(model, data)
        batches = size // 128
        assert len(probe.launch()) == batches
        first = probe.read()
        assert len(probe.launch()) == batches
        for left, right in zip(first, probe.read(), strict=True):
            assert len(left) == size and left.size and np.isfinite(left).all()
            np.testing.assert_array_equal(left.view('I'), right.view('I'))
        if baseline is not None:
            steps = [probe.launch() for _ in range(1000 // batches)]
            times = [duration for step in steps for duration in step]
            launch = median(times)
            runs[str(size)] = dict(launches=len(times), launches_per_step=batches, median_launch_us=launch,
                                   fixed_us=baseline, fixed_fraction=baseline / launch,
                                   us_per_env_step=median(map(sum, steps)) / size)
    return dict(probe.stats, runs=runs)


def field_pairs(model, data, group, segment):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from neuron_sim.actuation.core.transmission import kernel as transmission

    MODULES = {'tendon': tendon, 'transmission': transmission}
    expected = launcher.run_segment(model, data, segment, device='reference')
    kernel = MODULES[segment].build(model, group)
    got = _testing._outputs(model, data, kernel, device='trn')
    assert all(np.isfinite(field).all() for field in got.values())
    return got, {key: getattr(expected, key) for key in got}


def check_fields(model, data, group, segment='tendon'):
    from tests.support import kernel_contract_checks as _testing

    _testing.assert_kernel_fields(segment, '*', *field_pairs(model, data, group, segment))


@pytest.mark.parametrize('family,name', [(family, name) for family in (chain, spool) for name in family.CASES])
def test_inline_models(family, name):
    check_fields(*family._fixture(name, 129), 1)


def test_transmission_quaternions():
    source = mujoco.MjModel.from_xml_string(INLINE)
    model = loader.put_model(source)
    states = testing.staged(source, testing.states(source, 7, 251), 'mj_fwdPosition')
    data = loader.put_data(source, states, model, np.float32)
    data.qpos[0, 7:11] = 0
    data.qpos[1:, 7:11] *= -2
    check_fields(model, data, 1, 'transmission')


def compact(context, source):
    from neuron_sim.rigid.tendons.tendon_chain import kernel as _tendon_chain

    work = _tendon_chain._Work(context)
    path = [source.rows(index, 1) for index in range(source.shape[0])]
    nodes = _tendon_chain._compact(work, path, work.const(path[0], 0), work.const(path[0], 2 * len(path) + 1))
    return work.finish(work.pack(nodes))


def test_prefix_ranks():
    lane = np.arange(128)[:, None]
    ordinal = np.arange(5)
    nodes = np.where((lane >> ordinal) & 1, 2 * ordinal + 1 + (lane >> 5) % 2, 0)
    expected = [list(row[row != 0]) + [11] * (5 - np.count_nonzero(row)) for row in nodes]
    result, = run_inline(compact, nodes.astype('f').reshape(128, 1, 5, 1))
    np.testing.assert_array_equal(result.reshape(nodes.shape), expected)


def check_boundary(source, states, data, got, expected, tangent_case):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.tendons.tendon import kernel as tendon

    for index, state in enumerate(states):
        for name in tendon.BINDING.reads:
            field = getattr(state, name)
            field[:] = getattr(data, name)[index].reshape(field.shape)
        mujoco.mj_tendon(source, state)
    if data.dtype == np.float64:
        reference = loader.put_data(source, states, loader.put_model(source), np.float64)
        testing.assert_fields(got, {name: getattr(reference, name) for name in got}, 'tendon', dtype=np.float64)
        return
    for index, state in enumerate(states):
        actual = {name: value[index:index + 1] for name, value in got.items()}
        want = {name: value[index:index + 1] for name, value in expected.items()}
        np.testing.assert_array_equal(want['ten_wrapnum'][0], state.ten_wrapnum)
        if tangent_case and actual['ten_wrapnum'].item() == 4:
            check_tangent_path(source, copy.copy(state), actual, want)
        _testing.assert_kernel_fields('tendon', '*', actual, want)
    lengths = np.stack([state.ten_length for state in states]).astype(np.float32)
    _testing.assert_kernel_fields('tendon', '*', got, {'ten_length': lengths})


def check_tangent_path(source, state, actual, want):
    from tests.support.mujoco_reference.kernel_compare import metrics, seglib

    geom = source.geom('wrap').id
    assert state.ten_wrapnum.item() == 2
    start, end = state.wrap_xpos[0].reshape(2, 3).copy()
    np.testing.assert_array_equal([start, end], [[-1, .5, 0], [1, .5, 0]])
    tangent = (start + end) / 2
    radius = tangent - state.geom_xpos[geom]
    assert np.linalg.norm(radius) == source.geom_size[geom, 0] and radius @ (end - start) == 0
    state.ten_wrapnum[:] = 4
    state.wrap_obj[:2] = [[-1, geom], [geom, -1]]
    state.wrap_xpos[:2] = np.stack([start, tangent, tangent, end]).reshape(2, 6)
    want['ten_wrapnum'] = state.ten_wrapnum[None]
    want['wrap_obj'] = state.wrap_obj[None, :2]
    want['wrap_xpos'] = state.wrap_xpos[None, :2].astype(np.float32)
    actual['wrap_obj'] = actual['wrap_obj'][:, :2]
    bounds = metrics.Tolerances.load().for_model('*')
    actual['wrap_xpos'], _ = metrics.tangent_excused(
        actual['wrap_xpos'][:, :2], want['wrap_xpos'], metrics.tangent_allow(source, state)[None, :4],
        seglib.TANGENT_Q, *bounds.lookup('tendon', 'wrap_xpos', 'kernel'))


@pytest.mark.parametrize('kind', ['sphere', 'cylinder'])
@pytest.mark.parametrize('first,second,side', [('-1 .5 0', '1 .5 0', None), ('.5 0 0', '0 1 0', None),
                                               ('1 0 0', '0 1 0', '0 0 0'), ('-.5 1 0', '.5 1 0', '0 0 0')])
def test_boundary(kind, first, second, side, monkeypatch):
    from tests.rigid.tendons.test_tendon_wrap import _model

    source = _model(kind, first, second, side, moving=True)
    model = loader.put_model(source)
    states = testing.staged(source, [mujoco.MjData(source)] * 7, *TENDON_STAGES)
    data = loader.put_data(source, states, model, np.float32)
    if first == '-.5 1 0':
        data.site_xpos[:, source.site('side').id, 1] = (0., .2, .49, .5, .8, -1., 2.)
    tangent_case = (kind, first, second, side) == ('sphere', '-1 .5 0', '1 .5 0', None)
    got, expected = field_pairs(model, data, 4, 'tendon')
    check_boundary(source, states, data, got, expected, tangent_case)


def test_tangent_neighbors():
    from tests.rigid.tendons.test_tendon_wrap import _model

    source = _model('sphere', '-1 .5 0', '1 .5 0', moving=True)
    model = loader.put_model(source)
    states = testing.staged(source, [mujoco.MjData(source)] * 2, *TENDON_STAGES)
    data = loader.put_data(source, states, model, np.float32)
    data.site_xpos[:, :, 1] = np.array([.499, .501])[:, None]
    got, expected = field_pairs(model, data, 4, 'tendon')
    check_boundary(source, states, data, got, expected, False)
    np.testing.assert_array_equal(got['ten_wrapnum'][:, 0], [4, 2])


def circle(context, source):
    from neuron_sim.rigid.tendons.tendon_wrap import kernel as _tendon_wrap

    columns = tuple(source.cols(index) for index in range(5))
    return _tendon_wrap._circle(context, columns[:2], columns[2:4], None, columns[4], False)


def tangent():
    from neuron_sim.rigid.tendons.tendon_wrap import reference

    height = np.float32(.5) + np.arange(-64, 64, dtype='f') * np.spacing(np.float32(.5))
    values = np.empty((128, 1, 1, 5), 'f')
    values[:, 0, 0] = np.column_stack((-np.ones(128), height, np.ones(128), height, np.full(128, .5)))
    arc, *points = run_inline(circle, values)
    expected, _ = reference.wrap_circle(values[:, 0, 0, :4], np.zeros((128, 2), 'f'),
                                        np.zeros(128, bool), values[:, 0, 0, 4])
    assert all(np.isfinite(field).all() for field in (arc, *points))
    wrapped = arc.ravel() >= 0
    np.testing.assert_array_equal(wrapped, expected >= 0)
    assert wrapped.any() and not wrapped.all()
    return dict(wrapped=int(wrapped.sum()), clear=int((~wrapped).sum()), mismatches=0,
                max_arc_error=float(abs(arc.ravel() - expected).max()))


def measure():
    from tests.support import segment_chip_measure as chip_measure

    baseline = empty_launch()
    kernels = {}
    for segment, name in TENDON_MODELS:
        stats = benchmark(segment, name, baseline)
        kernels[f'{segment}/{name}'] = stats
    angles = {name: trig_errors(name)[name] for name in ('atan2', 'acos')}
    boundary = tangent()
    measurements = {segment: chip_measure.measure(segment, models, 128, 0)
                    for segment, models in [('tendon', ('tendon',)), ('transmission', CASES['transmission'])]}
    return dict(target='trn2', G=1, kernels=kernels, angle_errors=angles, tangent=boundary, measurements=measurements,
                fixed_reference='median of 1000 blocking time <- time launches',
                resources='post-coloring BIR per launch, union of non-reserved SB intervals per partition')
