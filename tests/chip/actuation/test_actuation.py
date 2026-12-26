"""Resident actuation frames against independent MuJoCo C evaluations.

Shared muscle and filter drive: isolated projections and joint saturation on trn2.

Spatial tendon null motion on trn2.

Separate resident transmission, velocity and actuation launches for a slide.
"""

import json
import os
from copy import deepcopy
from inspect import getclosurevars
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.actuation.core.actuation.static import BINDING, STAGES
from tests.rigid.core.test_acceleration_behaviour_2 import XML
from neuron_sim.actuation.core.actuation import reference as actuation
from tests.chip.rigid.test_tendon import FIELDS, STAGES as ZERO_PATH_SPEED_STAGES, compare as zero_path_speed_compare
from tests.chip.actuation.test_transmission import chip_result, launch, overwrite
from tests.support.segment_chip_measure import metrics
from tests.chip.actuation.test_transmission import (FIELDS as AFFINE_BIAS_SOURCES_FIELDS,
                                                    STAGES as AFFINE_BIAS_SOURCES_STAGES,
                                                    compare as affine_bias_sources_compare)
from neuron_sim.runtime import layout, plan
from neuron_sim.rigid.integrators.integrate_rk4.static import stage_model
from neuron_sim.types import DisableBit

pytestmark = pytest.mark.chip

BASE = (.875, .5, .5, 0.)
CASES = {
    'deactivate': (.125, .5, .5, 0.),
    'equal': (.5, .5, .5, 0.),
    'clip_low': (-.5, .5, .5, 0.),
    'clip_high': (1.5, .5, .5, 0.),
    'activation': (.875, .75, .5, 0.),
    'length': (.875, .5, .25, 0.),
    'shorten': (.875, .5, .5, -1.),
    'lengthen': (.875, .5, .5, 1.),
    'passive': (.875, 0., 1.25, 0.),
}


@pytest.fixture(scope='module')
def measured():
    runs = []
    yield runs
    if path := os.getenv('MUSCLE_ACTIVATION_FORCE_REPORT'):
        report = dict(target='trn2', device='trn', core=0, timing='blocking session.execute seconds', runs=runs)
        Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


@pytest.fixture(scope='module')
def shared():
    xml = XML.replace('<muscle ', '<motor joint="slider" gear="-2"/><muscle ctrllimited="true" ctrlrange="0 1" ')
    xml = xml.replace('</actuator>', '<general joint="slider" dyntype="filter" dynprm=".125" '
                      'gainprm="2" gear=".5"/></actuator>')
    mjm = mujoco.MjModel.from_xml_string(xml)
    assert tuple(mjm.actuator_actadr) == (-1, 0, 1)
    return mjm, loader.put_model(mjm).cast(np.float32)


def frame(mjm, model, sources):
    staged = testing.staged(mjm, sources, *STAGES)
    data = loader.put_data(mjm, staged, model, np.float32)
    for name in BINDING.writes:
        getattr(data, name)[:] = -99
    for source in staged:
        for name in ('ctrl', 'act', 'actuator_length', 'actuator_velocity', 'actuator_moment', 'qfrc_gravcomp'):
            field = getattr(source, name)
            field[:] = field.astype(np.float32)
        mujoco.mj_fwdActuation(mjm, source)
    return data, {name: np.stack([getattr(source, name) for source in staged]) for name in BINDING.writes}


def compare(actual, expected):
    from tests.support import kernel_contract_checks as _testing

    testing.assert_fields(actual, expected, 'actuation', 'actuator', np.float32)
    _testing.assert_kernel_fields('actuation', 'actuator', actual,
                                  {name: value.astype(np.float32) for name, value in expected.items()})


def execute(model, data, expected, runs, label, resident=None):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    inputs = {name: getattr(data, name) for name in BINDING.reads if name not in BINDING.writes}
    if resident is not None:
        resident.write(ctrl=data.ctrl, act=data.act)
        for name in ('actuator_length', 'actuator_velocity'):
            _device.write(resident._data, name, np.arange(data.nenv), inputs[name], resident._recorder)
    state = launcher.run_segment(model, data if resident is None else resident._data, 'actuation', device='trn')
    record = launcher.last_run()
    assert record['device'] == 'trn' and record['executed'] == 'chip'
    launches = record['launches']
    assert [item['nenv'] for item in launches] == [min(128, data.nenv - start) for start in range(0, data.nenv, 128)]
    for item in launches:
        assert item['executed'] == 'chip' and item['kernel'] == 'actuation' and item['seconds'] > 0
    if resident is not None:
        assert state is resident._data and record['uploads'] == 0
    view = _testing.resident_view(model, state)
    actual = view.read(*BINDING.writes, *inputs)
    for name, value in inputs.items():
        assert actual[name].tobytes() == value.tobytes(), name
    compare(actual, expected)
    table = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments']
    ratios = {}
    for name, ref in expected.items():
        rule = testing._comparison_entry(table, 'actuation', 'actuator', name, ref)
        error = abs(actual[name] - ref) / (abs(ref) + rule['floor'])
        ratios[name] = float(error.max() / rule['float32'])
    runs.append(dict(frame=label, nenv=data.nenv, launches=launches, max_float32_ratio=ratios,
                     tail={name: actual[name][-1].tolist() for name in BINDING.writes},
                     max_abs={name: float(np.max(abs(actual[name] - ref))) for name, ref in expected.items()}))
    return view, actual


def slider(pair, nenv, last, offset):
    mjm, model = pair
    samples = list(CASES.values())
    sources = []
    for row in range(nenv):
        control, activation, length, velocity = last if row == nenv - 1 else samples[(row + offset) % len(samples)]
        source = mujoco.MjData(mjm)
        source.ctrl[:] = (.125 + row / 1024, control, .75)
        source.act[:] = (activation, .25 + row / 1024)
        source.qpos[:] = length
        source.qvel[:] = velocity
        sources.append(source)
    return frame(mjm, model, sources)


@pytest.mark.parametrize('case', CASES)
def test_switch(shared, measured, case):
    nenv = {'equal': 1, 'length': 7}.get(case, 129)
    initial = (.875, 0., .5, 0.) if case == 'passive' else BASE
    view, before = execute(shared[1], *slider(shared, nenv, initial, 0), measured, case + '/before')
    _, after = execute(shared[1], *slider(shared, nenv, CASES[case], 1), measured, case, view)
    assert before['act_dot'][-1, 0] > 0
    control, activation, _, _ = CASES[case]
    assert np.sign(after['act_dot'][-1, 0]) == np.sign(np.clip(control, 0, 1) - activation)
    for name, columns in [('act_dot', [1]), ('actuator_force', [0, 2])]:
        assert np.all(before[name][:, columns] != 0)
        np.testing.assert_array_equal(before[name][:, columns], after[name][:, columns])
    force = after['actuator_force'][-1, 1]
    previous = before['actuator_force'][-1, 1]
    assert force < 0 and after['qfrc_actuator'][-1, 0] != 0
    if case == 'passive':
        assert previous == 0
    if case in ('deactivate', 'equal', 'clip_low', 'clip_high'):
        assert force == previous
        assert after['qfrc_actuator'][-1, 0] == before['qfrc_actuator'][-1, 0]
    else:
        assert force != previous
        assert after['qfrc_actuator'][-1, 0] != before['qfrc_actuator'][-1, 0]


def test_arm26(measured):
    mjm = testing.model('actuator/arm26.xml')
    model = loader.put_model(mjm).cast(np.float32)
    sources = testing.states(mjm, 7, seed=1400)
    for source in sources:
        source.act[:] = .5
        source.ctrl[:] = [.125, .875, .5, -.25, 1.25, .75]
    _, actual = execute(model, *frame(mjm, model, sources), measured, 'arm26')
    assert np.all(actual['act_dot'][:, 0] < 0) and np.all(actual['act_dot'][:, 1] > 0)
    assert np.any(actual['actuator_force']) and np.any(actual['qfrc_actuator'])


def test_reject_faults(shared, measured):
    data, expected = slider(shared, 129, BASE, 0)
    view, actual = execute(shared[1], data, expected, measured, 'faults/clean')
    alternate, alternate_reference = slider(shared, 129, (BASE[0], BASE[0], *BASE[2:]), 0)
    _, wrong = execute(shared[1], alternate, alternate_reference, measured, 'faults/control_as_act', view)
    for name in ('actuator_force', 'qfrc_actuator'):
        with pytest.raises(AssertionError, match=f'^{name}:'):
            compare(wrong, {name: expected[name]})
    actual['act_dot'][-1, 1] = actual['act_dot'][-1, 0]
    with pytest.raises(AssertionError, match='^act_dot:'):
        compare(actual, expected)


MUSCLE_JOINT_LIMIT_XML = """<mujoco>
  <worldbody><body>
    <joint type="slide" name="slide" actuatorfrclimited="{limited}" actuatorfrcrange="-5 4"/>
    <geom size=".05"/>
  </body></worldbody>
  <actuator>
    <muscle joint="slide" gear="2" lengthrange="0 1" range=".5 1.5" force="6"
            ctrlrange="0 1" forcerange="-5 0"/>
    <general joint="slide" gear="-3" dyntype="filter" dynprm=".125" gainprm="4"
             ctrlrange="-1 1" forcerange="-3 3"/>
  </actuator>
</mujoco>"""

MUSCLE_JOINT_LIMIT_CASES = {
    'zero': (0, 0, 0, .25, 0),
    'aligned': (.25, .125, .875, .25, 0),
    'lower': (.25, .25, -.5, .25, 0),
    'upper': (.125, -1, 1.5, .25, 0),
    'cancel': (.5, -.5, .5, .25, 0),
    'release': (.5, -.375, .125, .25, 0),
    'reverse': (.375, -.625, .875, .25, 0),
    'both_branch_limits': (1, -1, .25, .25, 0),
    'shorten': (.5, -.125, .875, .25, -.5),
    'lengthen': (.5, -.125, .875, .25, .5),
    'passive': (0, -.25, .125, .375, 0),
}


@pytest.fixture(scope='module')
def reference():
    with pytest.MonkeyPatch.context():
        from tests.support.mujoco_reference import runner

        assert runner.seglib.SEGMENTS['actuation'].writes == BINDING.writes
        yield runner


@pytest.fixture(scope='module')
def models():
    result = {}
    for limited in (False, True):
        mjm = mujoco.MjModel.from_xml_string(MUSCLE_JOINT_LIMIT_XML.format(limited=str(limited).lower()))
        assert tuple(mjm.actuator_actadr) == (0, 1)
        assert bool(mjm.jnt_actfrclimited[0]) == limited and mjm.actuator_forcelimited.all()
        result[limited] = mjm, loader.put_model(mjm).cast(np.float32)
    return result


@pytest.fixture(scope='module')
def muscle_joint_limit_measured():
    runs = []
    yield runs
    if path := os.getenv('MUSCLE_JOINT_LIMIT_REPORT'):
        report = dict(target='trn2', device='trn', timing='blocking session.execute seconds', runs=runs)
        Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def muscle_joint_limit_execute(runner, pair, rows, runs, label, swap=False):
    from tests.support import kernel_contract_checks as _testing

    mjm, model = pair
    segment = runner.seglib.SEGMENTS['actuation']
    states = []
    for muscle, drive, control, position, velocity in rows:
        state = mujoco.MjData(mjm)
        state.act[:] = muscle, drive
        state.ctrl[:] = control, -.625
        state.qpos[0], state.qvel[0] = position, velocity
        mujoco.mj_fwdPosition(mjm, state)
        mujoco.mj_fwdVelocity(mjm, state)
        states.append(state)
    data = loader.put_data(mjm, states, model, np.float32)
    np.testing.assert_array_equal(data.actuator_moment[:, :, 0], np.tile([2, -3], (len(rows), 1)))
    for name in segment.writes:
        getattr(data, name).fill(-99)
    expected = []
    for state in states:
        mujoco.mj_fwdActuation(mjm, state)
        expected.append(runner.snapshot(segment, mjm, state, {}))
    case = runner.Case(segment, 'actuation', 'actuator', 'muscle_joint_limit.xml', label, len(rows), 0, 1, 1,
                       mjm, mjm, [], expected, {})
    if swap:
        data.act[-1] = data.act[-1, ::-1].copy()
    device = launcher.run_segment(model, data, 'actuation', device='trn')
    record = launcher.last_run()
    assert record['device'] == 'trn' and record['executed'] == 'chip'
    launches = record['launches']
    assert [entry['nenv'] for entry in launches] == [min(128, len(rows) - start) for start in range(0, len(rows), 128)]
    for entry in launches:
        assert entry['executed'] == 'chip' and entry['kernel'] == 'actuation' and entry['seconds'] > 0
    actual = _testing.resident_view(model, device).read(*segment.writes, *segment.reads)
    for name in segment.reads:
        np.testing.assert_array_equal(actual[name], getattr(data, name))
    bounds = runner.metrics.CaseTolerances(runner.metrics.Tolerances.load(), {})

    def compare_case(values):
        checks = runner.compare(case, values, bounds, 'float32', np.float32)
        assert [check.field for check in checks] == list(segment.writes)
        for check in checks:
            assert check.n == values[check.field].size and values[check.field].dtype == np.float32
        return checks

    checks = compare_case(actual)
    if swap:
        assert {check.field for check in checks if not check.ok} == set(segment.writes)
    else:
        for check in checks:
            assert check.ok, check.line()
    runs.append(dict(frame=label, joint_limit=bool(mjm.jnt_actfrclimited[0]), nenv=len(rows), launches=launches,
                     swapped_activation=swap, reference_input=rows[-1],
                     isolated_qfrc=actual['qfrc_actuator'][-3:-1, 0].tolist(),
                     tail={field: actual[field][-1].tolist() for field in segment.writes},
                     checks=[check.as_json() for check in checks]))
    return actual, compare_case


@pytest.mark.parametrize('label', MUSCLE_JOINT_LIMIT_CASES)
def test_shared_joint(reference, models, muscle_joint_limit_measured, label):
    muscle, drive, control, position, velocity = MUSCLE_JOINT_LIMIT_CASES[label]
    nenv = {'zero': 1, 'release': 129, 'both_branch_limits': 129}.get(label, 7)
    samples = list(MUSCLE_JOINT_LIMIT_CASES.values())
    rows = [samples[index % len(samples)] for index in range(nenv - 3)]
    if nenv > 1:
        rows.extend([(muscle, 0, control, position, velocity), (0, drive, control, .25, velocity)])
    rows.append(MUSCLE_JOINT_LIMIT_CASES[label])
    raw, _ = muscle_joint_limit_execute(reference, models[False], rows, muscle_joint_limit_measured, label)
    limited, compare_case = muscle_joint_limit_execute(reference, models[True], rows, muscle_joint_limit_measured,
                                                       label)
    for name in ('act_dot', 'actuator_force'):
        np.testing.assert_array_equal(raw[name], limited[name])
    if nenv == 1:
        assert not limited['actuator_force'].any()
        return
    isolated = raw['actuator_force'][-3:-1]
    np.testing.assert_array_equal(isolated, np.diag(raw['actuator_force'][-1]))
    first, second, total = raw['qfrc_actuator'][-3:, 0]
    lower, upper = models[True][0].jnt_actfrcrange[0]
    result = limited['qfrc_actuator'][-1, 0]
    if label == 'aligned':
        assert first < 0 and second < 0 and lower < total < 0
    elif label == 'lower':
        assert lower < first < 0 and lower < second < 0 and total < lower == result
    elif label == 'upper':
        assert first < 0 < upper < total and result == upper
    elif label == 'cancel':
        assert first < lower and second > upper and total == result == 0
    elif label == 'reverse':
        assert first < 0 < total < upper < second
    elif label in ('release', 'both_branch_limits'):
        assert first < lower < total < 0 < second
        if label == 'both_branch_limits':
            np.testing.assert_array_equal(raw['actuator_force'][-1], models[True][0].actuator_forcerange[:, 0])
        for wrong in (np.clip(first, lower, upper) + second, first + np.clip(second, lower, upper)):
            broken = limited['qfrc_actuator'].copy()
            broken[-1, 0] = wrong
            checks = compare_case(dict(limited, qfrc_actuator=broken))
            assert [check.field for check in checks if not check.ok] == ['qfrc_actuator']
    elif label == 'passive':
        assert first < 0 < second


def test_reject_mixed_activations(reference, models, muscle_joint_limit_measured):
    rows = [(.25, .125, .875, .25, -.5)]
    muscle_joint_limit_execute(reference, models[True], rows, muscle_joint_limit_measured, 'swap_control')
    muscle_joint_limit_execute(reference, models[True], rows, muscle_joint_limit_measured, 'swapped_act', swap=True)


ZERO_PATH_SPEED_XML = """<mujoco><worldbody><site name="anchor"/>
  <body pos="0 0 .5"><joint type="slide" axis="1 0 0"/>
    <joint type="slide" axis="0 1 0"/><geom size=".1"/><site name="tip"/>
  </body></worldbody><tendon><spatial name="line" damping="1.5">
    <site site="anchor"/><site site="tip"/>
  </spatial></tendon><actuator><motor tendon="line" gear="-2"/></actuator></mujoco>"""
SIZES = (1, 7, 129)


def setup_model():
    source = mujoco.MjModel.from_xml_string(ZERO_PATH_SPEED_XML)
    return source, loader.put_model(source).cast(np.float32), metrics.Tolerances.load().for_model('*')


def zero_path_speed_frame(source, model, size, sign, side):
    states = []
    for row in range(size):
        state = mujoco.MjData(source)
        slope = sign * (-1 if row % 2 else 1)
        state.qpos[:] = (1, slope)
        state.qvel[:] = (.5 + side / 32, -.5 * slope)
        state.ctrl[:] = sign * (.25 + row / 512)
        states.append(state)
    entry = testing.staged(source, states, 'mj_kinematics', 'mj_comPos')
    golden = testing.staged(source, states, 'mj_fwdPosition', 'mj_fwdVelocity', 'mj_fwdActuation')
    data = loader.put_data(source, entry, model, np.float32)
    data = data.replace(**{name: np.full_like(getattr(data, name), 17) for name in FIELDS})
    return data, loader.put_data(source, golden, model, np.float64)


def reject_zero_arm(model, view, actual, golden, rules):
    overwrite(view, 'actuator_moment', np.zeros_like(actual['actuator_moment']))
    records = launch(model, view, (actuation,))
    wrong = view.read('actuator_moment', 'actuator_force', 'qfrc_actuator')
    np.testing.assert_array_equal(wrong['actuator_force'], actual['actuator_force'])
    rejected = {}
    for segment, name in [('transmission', 'actuator_moment'), ('actuation', 'qfrc_actuator')]:
        np.testing.assert_array_equal(wrong[name], 0)
        target = getattr(golden, name)
        with pytest.raises(AssertionError, match=name):
            testing.assert_fields(wrong, {name: target}, segment, '*', np.float32)
        result = chip_result(rules, segment, name, wrong[name], target.astype(np.float32))
        assert not result.ok and np.isfinite(result.err) and result.err > result.tol
        rejected[name] = float(result.err / result.tol)
    return dict(launches=records, error_over_tolerance=rejected)


def measure(inputs, size, sign):
    from tests.support import kernel_contract_checks as _testing

    source, model, rules = inputs
    frames = []
    for side in (0, -1, 1):
        data, golden = zero_path_speed_frame(source, model, size, sign, side)
        view = _testing.resident_view(model, data)
        records = launch(model, view, ZERO_PATH_SPEED_STAGES)
        actual = view.read(*FIELDS)
        errors = zero_path_speed_compare(model, data, golden, actual, rules)
        np.testing.assert_array_equal(actual['wrap_xpos'][:, 0], data.site_xpos.reshape(size, 6))
        np.testing.assert_array_equal(actual['ten_wrapnum'], 2)
        assert np.all(actual['ten_J'] != 0) and np.all(actual['actuator_moment'] != 0)
        assert np.all(actual['qfrc_actuator'] != 0)
        np.testing.assert_array_equal(actual['qfrc_passive'], actual['qfrc_damper'])
        speed = actual['ten_velocity'][:, 0]
        np.testing.assert_array_equal(np.sign(speed), side)
        np.testing.assert_array_equal(actual['actuator_velocity'][:, 0], -2 * speed)
        if side == 0:
            center = actual
            np.testing.assert_array_equal(actual['qfrc_damper'], 0)
            power = actual['qfrc_actuator'] * data.qvel
            assert np.all(power != 0)
            np.testing.assert_array_equal(power.sum(axis=1), 0)
            fault = reject_zero_arm(model, view, actual, golden, rules)
        else:
            for name in ('ten_J', 'actuator_moment', 'actuator_force', 'qfrc_actuator'):
                np.testing.assert_array_equal(actual[name], center[name])
            assert np.all(np.sum(actual['qfrc_damper'] * data.qvel, axis=1) < 0)
        tail = {name: actual[name][-1].tolist() for name in (
            'ten_length', 'ten_J', 'actuator_moment', 'ten_velocity', 'actuator_velocity',
            'qfrc_damper', 'actuator_force', 'qfrc_actuator')}
        frames.append(dict(side=side, launches=records, errors=errors, tail=tail,
                           qvel=data.qvel[-1].tolist(), tip=data.site_xpos[-1, 1].tolist()))
    return dict(nenv=size, sign=sign, frames=frames, fault=fault)


@pytest.fixture(scope='module')
def zero_path_speed_models():
    return setup_model()


@pytest.mark.parametrize('size', SIZES)
@pytest.mark.parametrize('sign', [-1, 1])
def test_zero_path_speed(zero_path_speed_models, size, sign):
    measure(zero_path_speed_models, size, sign)


AFFINE_BIAS_SOURCES_XML = """<mujoco><worldbody><body>
  <joint type="slide" name="shift"/><geom size=".1"/>
</body></worldbody><actuator>
  <general joint="shift" gear="-2" gainprm="2" biastype="affine" biasprm=".25 -2 -.5"/>
</actuator></mujoco>"""
SOURCES = ('actuator_length', 'actuator_velocity')
LOADS = ('actuator_force', 'qfrc_actuator')


@pytest.fixture(scope='module')
def affine_bias_sources_models():
    mjm = mujoco.MjModel.from_xml_string(AFFINE_BIAS_SOURCES_XML)
    return mjm, loader.put_model(mjm).cast(np.float32), metrics.Tolerances.load().for_model('*')


def affine_bias_sources_frame(mjm, model, nenv, position_delta, speed_delta):
    states = []
    for row in range(nenv):
        state = mujoco.MjData(mjm)
        state.qpos[:] = row / 512 + position_delta
        state.qvel[:] = -row / 256 + speed_delta
        state.ctrl[:] = .375
        states.append(state)
    inputs = testing.staged(mjm, states, 'mj_kinematics', 'mj_comPos')
    golden = testing.staged(mjm, states, 'mj_fwdPosition', 'mj_fwdVelocity', 'mj_fwdActuation')
    return loader.put_data(mjm, inputs, model, np.float32), loader.put_data(mjm, golden, model, np.float64)


def check_fault(model, view, rules, targets, replacements, *, same_force=False):
    for name, values in replacements.items():
        overwrite(view, name, values)
    records = launch(model, view, (actuation,))
    wrong = view.read(*AFFINE_BIAS_SOURCES_FIELDS)
    rejected = {}
    for stage in AFFINE_BIAS_SOURCES_STAGES:
        for name in stage.BINDING.writes:
            if name not in targets:
                continue
            result = chip_result(rules, stage.BINDING.segment, name, wrong[name], targets[name])
            if name in replacements or (name in LOADS and not same_force):
                assert np.isfinite(result.err) and result.err > result.tol, result.line()
                rejected[name] = float(result.err)
            else:
                assert result.ok, result.line()
    return dict(launches=records, rejected=rejected, force=float(wrong['actuator_force'][-1, 0]))


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('change', ['length', 'velocity', 'cancel'])
def test_affine_sources(affine_bias_sources_models, nenv, change):
    from tests.support import kernel_contract_checks as _testing

    mjm, model, rules = affine_bias_sources_models
    length_term, velocity_term = mjm.actuator_biasprm[0, 1:3]
    position_delta = 0 if change == 'velocity' else .125
    speed_delta = 0 if change == 'length' else -.125 * length_term / velocity_term
    first, first_ref = affine_bias_sources_frame(mjm, model, nenv, 0, 0)
    second, second_ref = affine_bias_sources_frame(mjm, model, nenv, position_delta, speed_delta)
    np.testing.assert_array_equal(first.ctrl, second.ctrl)
    view = _testing.resident_view(model, first)
    report = dict(nenv=nenv, change=change, frames=[])
    results = []
    for data, expected in ((first, first_ref), (second, second_ref)):
        if data is second:
            overwrite(view, 'qpos', data.qpos)
            overwrite(view, 'qvel', data.qvel)
        records = launch(model, view, AFFINE_BIAS_SOURCES_STAGES)
        actual = view.read(*AFFINE_BIAS_SOURCES_FIELDS)
        errors, targets = affine_bias_sources_compare(model, data, expected, actual, rules)
        results.append(actual)
        report['frames'].append(dict(launches=records, errors=errors,
                                     last_row={name: value[-1].tolist() for name, value in actual.items()}))

    baseline, current = results
    delta_length, delta_velocity = (current[name] - baseline[name] for name in SOURCES)
    gear = mjm.actuator_gear[0, 0]
    np.testing.assert_array_equal(delta_length, gear * position_delta)
    np.testing.assert_array_equal(delta_velocity, gear * speed_delta)
    delta_force = length_term * delta_length + velocity_term * delta_velocity
    np.testing.assert_array_equal(current['actuator_force'] - baseline['actuator_force'], delta_force)
    np.testing.assert_array_equal(current['qfrc_actuator'] - baseline['qfrc_actuator'], gear * delta_force)
    if change == 'cancel':
        assert np.all(delta_length != 0) and np.all(delta_velocity != 0)
        np.testing.assert_array_equal(delta_force, 0)
    else:
        assert np.all(delta_force != 0)
    if nenv == 129:
        stale = {name: baseline[name] for name in SOURCES if np.any(current[name] != baseline[name])}
        report['stale'] = check_fault(model, view, rules, targets, stale, same_force=change == 'cancel')
        if change == 'cancel':
            swapped = dict(actuator_length=current['actuator_velocity'], actuator_velocity=current['actuator_length'])
            report['swapped'] = check_fault(model, view, rules, targets, swapped)


RK4_STAGE_OPTION_ISOLATION_SIZES = (1, 7, 129)
SWITCHES = (('outer_on', 'stage_off'), ('outer_off', 'stage_on'),
            ('stage_on', 'outer_off'), ('stage_off', 'outer_on'), ('outer_on', 'stage_off'))
OUTPUTS = ('act_dot', 'actuator_force', 'qfrc_actuator')
PROTECTED = ('act', 'ctrl', 'actuator_moment', 'actuator_length', 'actuator_velocity', 'qfrc_gravcomp',
             'qpos', 'qvel', 'sensordata')
TOLERANCES = metrics.Tolerances.load()
RK4_STAGE_OPTION_ISOLATION_XML = """
<mujoco>
  <option integrator="RK4" gravity="0 0 0"/>
  <worldbody><body>
    <joint name="axis" type="slide"/>
    <geom type="sphere" size=".1" mass="1" contype="0" conaffinity="0"/>
  </body></worldbody>
  <actuator>
    <general joint="axis" dyntype="filter" dynprm=".25" gainprm="3" gear="2"/>
    <motor joint="axis" gear="-3"/>
  </actuator>
  <sensor><jointpos joint="axis"/></sensor>
</mujoco>
"""


def _models():
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan
    from neuron_sim.actuation.core.actuation import kernel as kernel_actuation
    from neuron_sim.rigid.integrators.integrate_rk4 import kernel as integrate_rk4

    source = mujoco.MjModel.from_xml_string(RK4_STAGE_OPTION_ISOLATION_XML)
    option_models = {}
    for mode, flags in [('on', 0), ('off', DisableBit.ACTUATION)]:
        source.opt.disableflags = int(flags)
        outer = loader.put_model(source).cast(np.float32)
        options = deepcopy(vars(outer.opt))
        assert options['disableflags'] == flags
        with patch.object(plan, 'build_plan', wraps=plan.build_plan) as planning:
            integration = integrate_rk4.build(outer)
        assert isinstance(integration, _rk4_plan.Integration)
        assert planning.call_count == 1
        stage = planning.call_args.args[0]
        assert stage is stage_model(outer) and stage is not outer
        np.testing.assert_equal(vars(stage.opt), {**options, 'disableflags': flags | DisableBit.SENSOR})
        np.testing.assert_equal(vars(outer.opt), options)
        forward = getclosurevars(integration.run).nonlocals['forward']
        leaves = [leaf for leaf in forward if getattr(leaf, 'segment', None) == 'actuation']
        assert len(leaves) == 1 and leaves[0] is kernel_actuation.build(stage)
        for model in (outer, stage):
            kernel = kernel_actuation.build(model)
            assert kernel.output_names == OUTPUTS
            if flags & DisableBit.ACTUATION:
                assert kernel.input_names == ('act_dot',)
        option_models[f'outer_{mode}'] = outer
        option_models[f'stage_{mode}'] = stage
    shapes = [tuple((name, spec.kind, layout.field_shapes(spec, model))
                    for name, spec in layout.table(model).items()) for model in option_models.values()]
    assert all(shape == shapes[0] for shape in shapes)
    return option_models


def _inputs(model, nenv):
    source = mujoco.MjModel.from_xml_string(RK4_STAGE_OPTION_ISOLATION_XML)
    rows = []
    for index in range(nenv):
        offset = index / 512
        row = mujoco.MjData(source)
        row.qpos[:] = .5 + offset
        row.qvel[:] = -.5 - offset
        row.ctrl[:] = (.875 - offset, -.25 - offset)
        row.act[:] = .125 + offset
        mujoco.mj_forward(source, row)
        row.act_dot[:] = -7 - offset
        row.actuator_force[:] = (11 + offset, 12 + offset)
        row.qfrc_actuator[:] = 13 + offset
        rows.append(row)
    data = loader.put_data(source, rows, model, np.float32)
    assert all(np.all(getattr(data, name) != 0) for name in ('ctrl', 'act', 'actuator_moment', *OUTPUTS))
    return data


def _expected(data, disabled, previous_dot):
    if disabled:
        return dict(act_dot=previous_dot, actuator_force=np.zeros_like(data.actuator_force),
                    qfrc_actuator=np.zeros_like(data.qfrc_actuator))
    force = np.column_stack((3 * data.act[:, 0], data.ctrl[:, 1]))
    return dict(act_dot=4 * (data.ctrl[:, :1] - data.act), actuator_force=force,
                qfrc_actuator=2 * force[:, :1] - 3 * force[:, 1:])


def _check(actual, expected, disabled):
    errors = {}
    for name in OUTPUTS:
        floor, tol = TOLERANCES.lookup('actuation', name, 'chip')
        check = metrics.check_array(name, actual[name], expected[name], floor, tol, 'float32')
        assert check.ok, check.line()
        if disabled:
            np.testing.assert_array_equal(actual[name].view(np.uint32), expected[name].view(np.uint32))
        else:
            assert np.all(actual[name] != 0)
        errors[name] = float(check.err)
    return errors


def _run(nenv):
    from neuron_sim.runtime import device as _device

    started = perf_counter()
    assert TOLERANCES.has_chip()
    option_models = _models()
    data = _inputs(option_models['outer_on'], nenv)
    batches = [min(128, nenv - start) for start in range(0, nenv, 128)]
    calls, results, kernels = [], [], {}
    for chain, (first, second) in enumerate(SWITCHES):
        state = _device.upload(option_models[first], data)
        previous = {name: getattr(data, name) for name in OUTPUTS}
        outputs = []
        for role in (first, second, first):
            model = option_models[role]
            disabled = role.endswith('_off')
            expected = _expected(data, disabled, previous['act_dot'])
            before = perf_counter()
            result = launcher.run_segment(model, state, 'actuation', device='trn')
            elapsed = perf_counter() - before
            record = launcher.last_run()
            assert result is state and isinstance(result, _device.DeviceData)
            assert record['execution'] == 'chip' and record['device'] == 'trn'
            launches = record['launches']
            assert [item['nenv'] for item in launches] == batches
            assert all(item['kernel'] == 'actuation' and item['executed'] == 'chip'
                       and item['seconds'] > 0 for item in launches)
            for item in launches:
                info = {key: item[key] for key in ('kernel', 'executed', 'instructions', 'sbuf_peak')}
                assert kernels.setdefault(role, info) == info
            assert result.written == set(OUTPUTS)
            for name in PROTECTED:
                np.testing.assert_array_equal(_device.read_field(result, name), getattr(data, name), err_msg=name)
            actual = {name: _device.read_field(result, name) for name in OUTPUTS}
            errors = _check(actual, expected, disabled)
            delta = {name: float(np.max(np.abs(actual[name] - previous[name]))) for name in OUTPUTS}
            calls.append(dict(chain=chain, model=role, dispatch_s=elapsed,
                              chip_s=[item['seconds'] for item in launches], max_rel=errors, max_abs_change=delta))
            outputs.append(actual)
            previous = actual
        results.append(outputs)
    flags = {role: int(model.opt.disableflags) for role, model in option_models.items()}
    assert flags == dict(outer_on=0, stage_on=int(DisableBit.SENSOR), outer_off=int(DisableBit.ACTUATION),
                         stage_off=int(DisableBit.SENSOR | DisableBit.ACTUATION))
    report = dict(nenv=nenv, device=record['device'], disableflags=flags, kernels=kernels,
                  batches=batches, calls=calls, wall_s=perf_counter() - started)
    return report, results, data


@pytest.fixture(scope='module', params=RK4_STAGE_OPTION_ISOLATION_SIZES)
def run(request):
    return _run(request.param)


def test_same_input_replay(run):
    _, results, _ = run
    for original, replay in ((results[0], results[-1]), (results[0], results[2]), (results[1], results[3])):
        for left, right in zip(original, replay, strict=True):
            for name in OUTPUTS:
                np.testing.assert_array_equal(left[name], right[name])


def test_reject_swapped_options(run):
    _, results, data = run
    enabled, muted, _ = results[0]
    for disabled, wrong in [(True, enabled), (False, muted)]:
        with pytest.raises(AssertionError, match='actuator_force'):
            _check(wrong, _expected(data, disabled, enabled['act_dot']), disabled)


@pytest.mark.parametrize('field', OUTPUTS[1:])
def test_reject_stale_tail_force(run, field):
    _, results, data = run
    enabled, muted, _ = results[0]
    stale = {**muted, field: muted[field].copy()}
    stale[field][-1] = enabled[field][-1]
    with pytest.raises(AssertionError, match=field):
        _check(stale, _expected(data, True, enabled['act_dot']), True)
