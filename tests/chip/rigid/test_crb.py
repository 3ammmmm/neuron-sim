from dataclasses import replace
from functools import cache
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, layout, loader
from tests.support.chip_probe import resources
from tests.support import segment_chip_measure as chip_measure
from tests.chip.actuation.test_transmission import launch, overwrite
from tests.support.segment_chip_measure import kernel_compare, metrics, runner, segments
from neuron_sim.rigid.core.com_pos import static as com_pos
from neuron_sim.rigid.core.crb import static as crb
from neuron_sim.rigid.core.kinematics import static as kinematics

pytestmark = pytest.mark.chip


def exercise(name, size, baseline=None):
    from nki.compiler import driver

    from neuron_sim.rigid.core.crb import kernel as crb
    from tests.support import kernel_contract_checks as _testing

    with patch.dict(_testing.STAGES, crb=('mj_fwdPosition',)):
        model, data = _testing.fixture('crb', name, size, 42)
    model = model.cast(np.float32)
    expected = launcher.run_segment(model, data, 'crb', device='reference')
    kernel = crb.build(model)
    for field in kernel.writes:
        getattr(data, field).fill(np.nan)
    view = _testing.resident_view(model, data)
    batches = size // 128
    stats = dict(build_sbuf_bytes_per_partition=kernel.sbuf_peak, emitted=kernel.instructions,
                 launches_per_step=batches)
    compile_neff = driver._compile_bir_to_neff

    def observe(graph, options, tensors):
        args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        compiled = compile_neff(graph, replace(options, neuronx_cc_args=args), tensors)
        stats.update(resources(Path(options.artifacts_dir)))
        return compiled

    def step():
        state = launcher.run_segment(model, view._data, 'crb', device='trn')
        record = launcher.last_run()
        assert state is view._data and record['uploads'] == 0 and record['executed'] == 'chip'
        assert len(record['launches']) == batches
        return [event['seconds'] * 1e6 for event in record['launches']]

    with patch.object(driver, '_compile_bir_to_neff', observe):
        started = perf_counter()
        step()
        stats['first_step_s'] = perf_counter() - started
    first = view.read(*kernel.writes)
    assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
    step()
    second = view.read(*kernel.writes)
    tolerances = chip_measure.metrics.Tolerances.load()
    assert tolerances.has_chip()
    stats['worst'] = {}
    for field, value in first.items():
        reference = getattr(expected, field)
        assert value.shape == reference.shape and value.dtype == np.float32
        assert np.isfinite(value).all() and value.tobytes() == second[field].tobytes(), field
        floor, limit = tolerances.for_model(name).lookup('crb', field, 'chip')
        reference = reference.astype(np.float64)
        scaled = np.abs(value - reference) / (np.abs(reference) + floor)
        row = int(scaled.reshape(size, -1).max(axis=1).argmax())
        stats['worst'][field] = dict(env=row, max_rel=float(scaled.max()))
        assert scaled.max() <= limit, (name, field, row, scaled.max(), limit)
    if baseline is not None:
        steps = [step() for _ in range(1000 // batches)]
        times = [duration for group in steps for duration in group]
        launch_us = median(times)
        stats.update(launches=len(times), median_launch_us=launch_us, fixed_us=baseline,
                     fixed_fraction=baseline / launch_us, us_per_env_step=median(map(sum, steps)) / size)
    return stats


EQUAL_LENGTH_TENDONS_SIZES = (1, 7, 129)
ARMATURE = {'off': (0, 0), 'base': (2, .75), 'swapped': (.75, 2)}
COEF = np.array([[2, -1], [.5, 2]])
XML = '''<mujoco><option jacobian="sparse"/><worldbody><body>
  <joint name="x" type="slide" axis="1 0 0"/><joint name="y" type="slide" axis="0 1 0"/>
  <geom size=".1" mass="2"/></body></worldbody><tendon>
  <fixed name="a" armature="{}"><joint joint="x" coef="2"/><joint joint="y" coef="-1"/></fixed>
  <fixed name="b" armature="{}"><joint joint="y" coef="2"/><joint joint="x" coef=".5"/></fixed>
</tendon><actuator><motor tendon="b" gear="-1.5"/><motor tendon="a" gear="2"/></actuator></mujoco>'''


@cache
def models(armature):
    mjm = mujoco.MjModel.from_xml_string(XML.format(*armature))
    return mjm, loader.put_model(mjm).cast(np.float32)


def inputs(mjm, model, size, reverse):
    states = []
    for index in range(size):
        state = mujoco.MjData(mjm)
        scale = (index - 2) / 64
        state.qpos[:] = (2 * scale, scale)
        ctrl = (.75 + index / 256, -.5)
        state.ctrl[:] = ctrl[::-1] if reverse else ctrl
        mujoco.mj_kinematics(mjm, state)
        mujoco.mj_comPos(mjm, state)
        states.append(state)
    initial = loader.put_data(mjm, states, model, np.float32)
    for state in states:
        mujoco.mj_forward(mjm, state)
    return initial, states


def compare(mjm, model, initial, states, actual):
    from neuron_sim.actuation.core.actuation import kernel as actuation
    from neuron_sim.actuation.core.transmission import kernel as transmission
    from neuron_sim.rigid.core.crb import kernel as crb
    from neuron_sim.rigid.tendons.tendon import kernel as tendon

    STAGES = (tendon, crb, transmission, actuation)
    table = metrics.CaseTolerances(metrics.Tolerances.load(), {})
    reference = initial
    errors = {}
    for stage in STAGES:
        name = stage.BINDING.segment
        reference = launcher.run_segment(model, reference, name, device='reference')
        segment = segments.get(name)
        expected = [runner.snapshot(segment, mjm, state, None) for state in states]
        case = runner.Case(segment, name, '*', '', None, len(states), 0, 0, 1, mjm, mjm, states, expected, {})
        checks = runner.compare(case, actual, table, 'float32', np.float32)
        assert {outcome.field for outcome in checks} == set(segment.writes)
        checks += kernel_compare.kernel_vs_reference(case, actual, loader.get_data(model, reference), table, 'chip')
        for outcome in checks:
            assert outcome.ok, outcome.line()
            errors[outcome.field] = float(outcome.err / outcome.tol) if outcome.tol else 0
    return errors


def read(model, initial, view):
    from neuron_sim.actuation.core.actuation import kernel as actuation
    from neuron_sim.actuation.core.transmission import kernel as transmission
    from neuron_sim.rigid.core.crb import kernel as crb
    from neuron_sim.rigid.tendons.tendon import kernel as tendon

    STAGES = (tendon, crb, transmission, actuation)
    fields = [field for stage in STAGES for field in stage.BINDING.writes if getattr(initial, field).size]
    outputs = view.read(*fields)
    for value in outputs.values():
        assert np.isfinite(value).all()
        if value.dtype.kind == 'f':
            assert value.dtype == np.float32
    return loader.get_data(model, initial.replace(**outputs))


@cache
def run(size, mode, reverse):
    from neuron_sim.actuation.core.actuation import kernel as actuation
    from neuron_sim.actuation.core.transmission import kernel as transmission
    from neuron_sim.rigid.core.crb import kernel as crb
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from tests.support import kernel_contract_checks as _testing

    STAGES = (tendon, crb, transmission, actuation)
    armature = ARMATURE[mode]
    mjm, model = models(armature)
    initial, states = inputs(mjm, model, size, reverse)
    view = _testing.resident_view(model, initial)
    records = launch(model, view, STAGES)
    actual = read(model, initial, view)
    errors = compare(mjm, model, initial, states, actual)
    moment = COEF[::-1] * np.array([[-1.5], [2]])
    np.testing.assert_array_equal(actual['ten_length'], initial.qpos @ COEF.T)
    np.testing.assert_array_equal(actual['ten_length'][:, 0], actual['ten_length'][:, 1])
    np.testing.assert_array_equal(actual['ten_J'], np.broadcast_to(COEF, (size, 2, 2)))
    np.testing.assert_array_equal(actual['actuator_moment'], np.broadcast_to(moment, (size, 2, 2)))
    np.testing.assert_array_equal(actual['qfrc_actuator'], initial.ctrl @ moment)
    baseline = actual if mode == 'off' else run(size, 'off', False)[0]
    increment = COEF.T @ np.diag(armature) @ COEF
    np.testing.assert_array_equal(actual['M'] - baseline['M'], np.broadcast_to(increment, (size, 2, 2)))
    sample = {key: actual[key][-1].tolist() for key in ('ten_length', 'ten_J', 'M', 'actuator_moment',
                                                        'actuator_force', 'qfrc_actuator')}
    return actual, dict(armature=armature, reverse_ctrl=reverse, launches=records, error_over_limit=errors,
                        last_row=sample, delta_M=increment.tolist())


def swaps(size, mode, reverse):
    actual, record = run(size, mode, reverse)
    other_drive = run(size, mode, not reverse)[0]
    other_mass = run(size, 'base' if mode == 'swapped' else 'swapped', reverse)[0]
    for key in ('ten_length', 'ten_J', 'actuator_length', 'actuator_moment', 'crb'):
        np.testing.assert_array_equal(actual[key], other_drive[key])
        np.testing.assert_array_equal(actual[key], other_mass[key])
    np.testing.assert_array_equal(actual['M'], other_drive['M'])
    np.testing.assert_array_equal(actual['actuator_force'], other_drive['actuator_force'][:, ::-1])
    np.testing.assert_array_equal(actual['qfrc_actuator'], other_mass['qfrc_actuator'])
    assert np.all(actual['qfrc_actuator'] != other_drive['qfrc_actuator'])
    assert np.all(actual['M'] != other_mass['M'])
    return record


def reject(fault):
    from neuron_sim.actuation.core.actuation import kernel as actuation
    from neuron_sim.actuation.core.transmission import kernel as transmission
    from neuron_sim.rigid.core.crb import kernel as crb
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from tests.support import kernel_contract_checks as _testing

    STAGES = (tendon, crb, transmission, actuation)
    size = 129
    _, base = models(ARMATURE['base'])
    doubled = fault == 'double_inertia'
    mjm, model = models((4, 1.5) if doubled else ARMATURE['base'])
    initial, _ = inputs(mjm, model, size, False)
    reference = initial
    for stage in STAGES:
        reference = launcher.run_segment(base, reference, stage.BINDING.segment, device='reference')
    expected = loader.get_data(base, reference)
    view = _testing.resident_view(model, initial)
    records = launch(model, view, (tendon,))
    if not doubled:
        moment = view.read('ten_J')['ten_J']
        rows = [0, 0] if fault == 'deduplicate' else [1, 0]
        overwrite(view, 'ten_J', np.ascontiguousarray(moment[:, rows]))
    records += launch(model, view, STAGES[1:])
    wrong = read(model, initial, view)
    rules = metrics.Tolerances.load().for_model('*')
    ratios = {}
    np.testing.assert_array_equal(wrong['ten_length'], expected['ten_length'])
    for segment, field in [('crb', 'M'), ('transmission', 'actuator_moment'), ('actuation', 'qfrc_actuator')]:
        if doubled and field != 'M':
            np.testing.assert_array_equal(wrong[field], expected[field])
            continue
        floor, limit = rules.lookup(segment, field, 'chip')
        outcome = metrics.check_array(field, wrong[field], expected[field], floor, limit, np.float32)
        assert not outcome.ok and np.isfinite(outcome.err) and outcome.err > limit, outcome.line()
        ratios[field] = float(outcome.err / limit)
    return dict(launches=records, rejected_over_limit=ratios)


FAULTS = ('deduplicate', 'swap_coefficients', 'double_inertia')

CASES = list(product((1, 128, 129), ('ABA', 'BAB')))
CENTERS = {'A': '.12 .03 -.04', 'B': '.43 -.11 .09'}
META = dict(target='trn2', scope='resident segments only', seed=1873, tip_ipos=CENTERS)
WRITER = {name: module.BINDING.segment for module in (kinematics, com_pos, crb) for name in module.BINDING.writes}
SEGMENTS = tuple(dict.fromkeys(WRITER.values()))
TOLS = metrics.Tolerances.load().for_model('*')


def prepare(label, positions):
    from tests.support import kernel_contract_checks as _testing

    source = mujoco.MjModel.from_xml_string(f"""
    <mujoco><worldbody>
      <body><joint axis="0 0 1"/>
        <inertial mass="2" pos=".24 .01 0" diaginertia=".12 .14 .18"/>
        <body name="tip" pos=".6 0 0"><joint axis="0 0 1"/>
          <inertial mass="1.5" pos="{CENTERS[label]}" diaginertia=".05 .06 .08"/>
          <site pos=".3 .1 0"/>
        </body>
      </body>
      <body pos="0 2 0"><joint axis="0 1 0"/>
        <inertial mass="3" pos=".17 0 .02" diaginertia=".11 .15 .17"/>
        <body pos=".45 0 0"><joint axis="0 1 0"/>
          <geom type="sphere" size=".1" pos=".2 0 .03" mass="1"/>
        </body>
      </body>
    </worldbody></mujoco>""")
    model = loader.put_model(source).cast(np.float32)
    data = loader.make_data(model, len(positions), np.float32)
    poison = {name: np.full_like(getattr(data, name), np.nan) for name in WRITER}
    view = _testing.resident_view(model, data.replace(qpos=positions, **poison))
    reference = {name: np.empty(value.shape, np.float64) for name, value in poison.items()}
    reference['M'] = np.empty((len(positions), source.nv, source.nv))
    frame = mujoco.MjData(source)
    for index, position in enumerate(positions):
        frame.qpos[:] = position
        mujoco.mj_fwdPosition(source, frame)
        for name, array in reference.items():
            if name == 'M':
                mujoco.mj_fullM(source, frame, array[index])
            else:
                array[index] = getattr(frame, name).reshape(array.shape[1:])
    return view, reference


def mass_center_cache_launch(model, state, segment):
    assert launcher.run_segment(model, state, segment, device='trn') is state
    run_record = launcher.last_run()
    assert run_record['executed'] == 'chip' and run_record['uploads'] == run_record['bytes_in'] == 0
    events = run_record['launches']
    rows = [min(128, state.nenv - offset) for offset in range(0, state.nenv, 128)]
    assert [event['nenv'] for event in events] == rows
    assert all(event['executed'] == 'chip' and event['kernel'] == segment for event in events)
    seconds = [event['seconds'] for event in events]
    assert all(np.isfinite(value) and value > 0 for value in seconds)
    return dict(segment=segment, rows=rows, seconds=seconds)


def mass_center_cache_read(view):
    actual = view.read(*WRITER)
    actual['M'] = layout.table(view._model)['M'].get(view._model, actual['M'])
    return actual


def check(name, actual, expected, expect_reject=False):
    floor, limit = TOLS.lookup(WRITER[name], name, 'chip')
    result = metrics.check_array(name, actual, expected, floor, limit, np.float32)
    if expect_reject:
        assert not result.ok and result.kind == 'value', result.line()
        assert np.isfinite(result.err) and result.err > limit, result.line()
    else:
        assert result.ok, result.line()
    return float(result.err)


def check_branch(left, right):
    for name in ('xipos', 'subtree_com', 'cinert', 'crb'):
        np.testing.assert_array_equal(left[name][:, 3:], right[name][:, 3:])
    np.testing.assert_array_equal(left['cdof'][:, 2:], right['cdof'][:, 2:])
    np.testing.assert_array_equal(left['M'][:, 2:, :], right['M'][:, 2:, :])
    assert np.any(left['M'][:, 3, 2] != 0)


def counterexamples(target, foreign, previous):
    from neuron_sim.runtime import device as _device

    view, reference = target
    wrong = mass_center_cache_launch(foreign._model, view._data, 'kinematics')
    misplaced = view.read('xipos')['xipos']
    np.testing.assert_array_equal(misplaced, previous['xipos'])
    rejected = {'xipos': check('xipos', misplaced[:, 2], reference['xipos'][:, 2], True)}
    restore = mass_center_cache_launch(view._model, view._data, 'kinematics')
    check('xipos', view.read('xipos')['xipos'], reference['xipos'])
    _device.write(view._data, 'cinert', np.arange(view._data.nenv), previous['cinert'], view._recorder)
    mixed = mass_center_cache_launch(view._model, view._data, 'crb')
    actual = mass_center_cache_read(view)
    np.testing.assert_array_equal(actual['cinert'], previous['cinert'])
    for name in ('subtree_com', 'cdof'):
        check(name, actual[name], reference[name])
    for name in ('cinert', 'crb'):
        rejected[name] = check(name, actual[name], reference[name], True)
    rejected['M_10'] = check('M', actual['M'][:, 1, 0], reference['M'][:, 1, 0], True)
    check_branch(actual, previous)
    return dict(wrong_ipos=wrong, restore=restore, stale_cinert=mixed, rejected_errors=rejected)


def mass_center_cache_exercise(size, order):
    assert TOLS.has_chip()
    positions = np.random.default_rng(META['seed']).uniform(-.8, .8, (size, 4)).astype(np.float32)
    pair = {label: prepare(label, positions) for label in order[:2]}
    first, other = (pair[label][0] for label in order[:2])
    assert first._data is not other._data and first._data.fields == other._data.fields
    for name in ('body_mass', 'body_inertia', 'body_iquat', 'body_pos', 'body_parentid', 'body_sameframe',
                 'jnt_type', 'jnt_axis', 'dof_armature', 'M_rowadr', 'M_rownnz', 'M_colind'):
        np.testing.assert_array_equal(getattr(first._model, name), getattr(other._model, name))
    changed = np.any(first._model.body_ipos != other._model.body_ipos, axis=1)
    np.testing.assert_array_equal(np.flatnonzero(changed), [2])
    snapshots = {}
    steps = []
    for label in order:
        view, reference = pair[label]
        np.testing.assert_array_equal(view.read('qpos')['qpos'], positions)
        if label in snapshots:
            for name, value in mass_center_cache_read(view).items():
                np.testing.assert_array_equal(value, snapshots[label][name])
        launches = [mass_center_cache_launch(view._model, view._data, segment) for segment in SEGMENTS]
        actual = mass_center_cache_read(view)
        errors = {name: check(name, value, reference[name]) for name, value in actual.items()}
        if label in snapshots:
            for name, value in actual.items():
                np.testing.assert_array_equal(value, snapshots[label][name])
        snapshots[label] = actual
        steps.append(dict(label=label, launches=launches, errors=errors,
                          last_row_M_10_32=actual['M'][-1, [1, 3], [0, 2]].tolist()))
    previous = snapshots[order[1]]
    check_branch(actual, previous)
    contrast = {name: check(name, previous[name], reference[name], True)
                for name in ('xipos', 'subtree_com', 'cinert', 'cdof', 'crb')}
    contrast['M_10'] = check('M', previous['M'][:, 1, 0], reference['M'][:, 1, 0], True)
    faults = counterexamples(pair[order[0]], other, previous)
    return dict(steps=steps, contrast=contrast, faults=faults)


@pytest.mark.parametrize('size', (128, 1024))
@pytest.mark.parametrize('name', ('pendula', 'humanoid'))
def test_crb_segment(name, size):
    """crb on the chip within the chip tolerance of the reference, the same bits on a second step."""
    stats = exercise(name, size)
    assert stats['launches_per_step'] == size // 128 and set(stats['worst'])


@pytest.mark.parametrize('reverse', (False, True))
@pytest.mark.parametrize('mode', tuple(ARMATURE))
@pytest.mark.parametrize('size', EQUAL_LENGTH_TENDONS_SIZES)
def test_equal_length_tendons(size, mode, reverse):
    """Tendon armature adds exactly C^T diag(a) C to M; swapping drives or armatures moves only what they own."""
    record = swaps(size, mode, reverse)
    assert record['armature'] == ARMATURE[mode] and record['reverse_ctrl'] == reverse


@pytest.mark.parametrize('fault', FAULTS)
def test_reject(fault):
    """A wrong tendon Jacobian or a doubled armature is caught by the chip tolerances."""
    assert reject(fault)['rejected_over_limit']


@pytest.mark.parametrize('size,order', CASES)
def test_mass_center_cache(size, order):
    """Two models that differ only in one body's centre of mass keep their own cached tables on the chip."""
    result = mass_center_cache_exercise(size, order)
    assert [step['label'] for step in result['steps']] == list(order)
