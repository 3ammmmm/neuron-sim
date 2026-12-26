import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from neuron_sim.runtime.flags import bit
from neuron_sim.runtime.diagnostics.check_state import reference as check_state
from neuron_sim.rigid.integrators.integrate_euler import reference as integrate_euler
from tests.support import segment_chip_measure as chip_measure

pytestmark = pytest.mark.chip

LIMIT = np.float32(mujoco.mjMAXVAL)
BAD = 1 << bit('BAD_STATE')
TOL = chip_measure.metrics.Tolerances.load().for_model('*')
FIELDS = integrate_euler.BINDING.writes
CASES = [('position', 1, 0), ('negative_position', 129, 127), ('velocity', 129, 128),
         ('negative_velocity', 7, 3), ('nan', 129, 128), ('inf', 7, 0), ('negative_inf', 129, 127),
         ('limit', 129, 128), ('large', 7, 6)]


def scene():
    return loader.put_model(mujoco.MjModel.from_xml_string('''<mujoco>
      <option integrator="Euler" timestep="0.25" gravity="0 0 0"/>
      <worldbody><body><joint name="slide" type="slide" damping="4"/>
        <inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/>
      </body></worldbody>
      <actuator><general joint="slide" dyntype="integrator"/></actuator>
    </mujoco>'''))


@pytest.fixture(scope='module')
def model():
    return scene()


def inputs(model, case, size, row):
    data = loader.make_data(model, size, np.float32)
    index = np.arange(size, dtype=np.float32)
    data.M[:] = 1
    data.qpos[:, 0] = index / 16
    data.qvel[:, 0] = (index + 1) / 32
    data.qacc[:, 0] = (index - 3) / 8
    data.qfrc_smooth[:] = data.qacc
    data.act[:, 0] = index / 64
    data.act_dot[:, 0] = (index + 2) / 128
    data.time[:] = index / 256
    data.flags[::2] = 1 << bit('CONTACT_OVERFLOW')
    if size > 1:
        data.flags[(row + 2) % size] |= BAD
    data.overflow_count[:] = np.arange(data.overflow_count.size).reshape(data.overflow_count.shape) + 1
    sign = -1 if case.startswith('negative') else 1
    data.qfrc_smooth[row] = 0
    if case.endswith('position'):
        data.qpos[row] = sign * LIMIT * .9375
        data.qvel[row] = sign * LIMIT * .5
    elif case.endswith('velocity'):
        data.qvel[row] = sign * LIMIT * .9375
        data.qfrc_smooth[row] = sign * LIMIT
    elif case in ('limit', 'large'):
        data.qpos[row] = LIMIT if case == 'limit' else np.nextafter(LIMIT, np.float32(0))
        data.qvel[row] = 0
    else:
        data.qfrc_smooth[row] = {'nan': np.nan, 'inf': np.inf, 'negative_inf': -np.inf}[case]
    return data


def reference(model, data, case, row):
    for name in ('qpos', 'qvel', 'qacc'):
        assert np.all(np.abs(getattr(data, name)) <= LIMIT)
    before = check_state.run(model, data)
    np.testing.assert_array_equal(before.flags, data.flags)
    exit_state = integrate_euler.run(model, before)
    first = check_state.run(model, exit_state)
    for name in ('qpos', 'qvel', 'qacc'):
        bad = [env for env, value in enumerate(getattr(exit_state, name)[:, 0]) if mujoco.mju_isBad(float(value))]
        affected = ((case.endswith('position') and name == 'qpos') or
                    (case.endswith('velocity') and name == 'qvel') or
                    (case in ('inf', 'negative_inf', 'nan') and name != 'qacc'))
        assert bad == ([row] if affected else []), (case, name, bad)
    expected = data.flags.copy()
    if case not in ('limit', 'large'):
        expected[row] |= BAD
    np.testing.assert_array_equal(first.flags, expected)
    return exit_state, first


def launch(view, segment, events):
    state = launcher.run_segment(view._model, view._data, segment, device='trn')
    record = launcher.last_run()
    assert state is view._data and record['executed'] == 'chip' and record['uploads'] == 0
    batches = record['launches']
    assert [item['nenv'] for item in batches] == [min(128, state.nenv - start) for start in range(0, state.nenv, 128)]
    assert all(item['executed'] == 'chip' and item['kernel'] == segment for item in batches)
    events.extend(batches)


def diagnostics(view, expected):
    got = view.read('flags', 'overflow_count')
    for name, value in got.items():
        np.testing.assert_array_equal(value, getattr(expected, name), strict=True, err_msg=name)
    return got['flags']


def compare_exit(actual, expected):
    errors = {}
    for name in FIELDS:
        result, target = actual[name], getattr(expected, name)
        assert result.shape == target.shape and result.dtype == target.dtype == np.float32
        finite = np.isfinite(target)
        np.testing.assert_array_equal(result[~finite], target[~finite], err_msg=name)
        floor, bound = TOL.lookup('integrate_euler', name, 'chip')
        ref = target[finite].astype(float)
        scaled = np.abs(result[finite] - ref) / (np.abs(ref) + floor)
        errors[name] = float(scaled.max(initial=0))
        assert errors[name] <= bound, (name, errors[name], bound)
    np.testing.assert_array_equal(actual['qacc'], expected.qacc, strict=True)
    return errors


def exercise(model, case, size, row, fault=None):
    from tests.support import kernel_contract_checks as _testing

    data = inputs(model, case, size, row)
    expected, first = reference(model, data, case, row)
    view = _testing.resident_view(model, data)
    events = []
    launch(view, 'check_state', events)
    initial = diagnostics(view, data)
    launch(view, 'integrate_euler', events)
    diagnostics(view, data)
    actual = view.read(*FIELDS, 'qacc')
    errors = compare_exit(actual, expected)
    if fault == 'stale':
        view.write(qpos=data.qpos, qvel=data.qvel)
    elif fault == 'shift':
        view.write(**{name: np.roll(actual[name], 1, axis=0) for name in ('qpos', 'qvel')})
    launch(view, 'check_state', events)
    if fault:
        wrong = view.read('flags')['flags']
        mismatches = np.flatnonzero(wrong != first.flags).tolist()
        assert mismatches == ([row] if fault == 'stale' else [row, row + 1])
        with pytest.raises(AssertionError, match='flags'):
            diagnostics(view, first)
        return dict(fault=fault, rejected_rows=mismatches, launches=len(events))
    flags = diagnostics(view, first)
    for name, value in view.read(*actual).items():
        np.testing.assert_array_equal(value, actual[name], strict=True)
    launch(view, 'check_state', events)
    diagnostics(view, check_state.run(model, first))
    view.write([row], qpos=data.qpos[[row]], qvel=data.qvel[[row]])
    launch(view, 'check_state', events)
    recovered = first.replace(qpos=first.qpos.copy(), qvel=first.qvel.copy())
    recovered.qpos[row], recovered.qvel[row] = data.qpos[row], data.qvel[row]
    diagnostics(view, check_state.run(model, recovered))
    return dict(case=case, size=size, row=row, newly_bad=np.flatnonzero((flags ^ initial) & BAD).tolist(),
                max_scaled=errors, launches=events)


@pytest.mark.parametrize('case,size,row', CASES)
def test_euler_writeback(model, case, size, row):
    exercise(model, case, size, row)


@pytest.mark.parametrize('fault', ['stale', 'shift'])
def test_reject_wrong_input(model, fault):
    exercise(model, 'position', 129, 127, fault)
