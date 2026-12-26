"""Three separate Trainium launches per tile, with resident frame intermediates."""

from itertools import product
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.actuation.core.actuation import reference as actuation
from neuron_sim.actuation.core.transmission import reference as transmission
from neuron_sim.rigid.core.velocity import reference as velocity
from tests.support.segment_chip_measure import metrics

pytestmark = pytest.mark.chip

CASES = list(product((1, 7, 129), ('ABAB', 'BABA')))
MAPS = {'A': [(0, 1.75), (1, -2.25)], 'B': [(2, -3.5), (0, 0.625)]}
TRANSMISSION_CACHE_FIELDS = ('actuator_length', 'actuator_moment')
RULES = metrics.Tolerances.load().for_model('*')


def prepare(label, nenv):
    from tests.support import kernel_contract_checks as _testing

    motors = ''.join(f'<motor joint="j{target}" gear="{gear}"/>' for target, gear in MAPS[label])
    source = mujoco.MjModel.from_xml_string(f"""
        <mujoco><worldbody><body>
          <joint name="j0" type="slide" axis="1 0 0"/>
          <joint name="j1" type="slide" axis="0 1 0"/>
          <joint name="j2" type="hinge" axis="0 0 1"/>
          <geom size=".1"/>
        </body></worldbody><actuator>{motors}</actuator></mujoco>""")
    model = loader.put_model(source).cast(np.float32)
    assert (model.njnt, model.nq, model.nv, model.nu) == (3, 3, 3, 2)
    targets, gears = zip(*MAPS[label], strict=True)
    np.testing.assert_array_equal(model.actuator_trnid[:, 0], targets)
    np.testing.assert_array_equal(model.actuator_gear[:, 0], gears)
    data = loader.make_data(model, nenv, np.float32)
    poison = {name: np.full_like(getattr(data, name), np.nan) for name in TRANSMISSION_CACHE_FIELDS}
    return _testing.resident_view(model, data.replace(**poison))


def transmission_cache_frame(nenv, index):
    offset = np.arange(nenv, dtype=np.float32)[:, None] / 257 + index * .31
    return dict(qpos=offset + np.array([.13, 0., -.47], np.float32),
                qvel=-2 * offset + np.array([-.81, .25, .63], np.float32))


def reference(label, qpos):
    targets, gears = zip(*MAPS[label], strict=True)
    moment = np.zeros((len(qpos), len(targets), qpos.shape[1]))
    moment[:, np.arange(len(targets)), targets] = gears
    return dict(actuator_length=qpos[:, targets] * np.asarray(gears), actuator_moment=moment)


def transmission_cache_launch(view, inputs):
    from neuron_sim.runtime import device as _device

    view.write(**inputs)
    _, session = _device._runtime()
    with patch.object(type(session), 'execute', wraps=session.execute) as execute:
        state = launcher.run_segment(view._model, view._data, 'transmission', device='trn')
    info = launcher.last_run()
    assert state is view._data and info['uploads'] == info['bytes_in'] == 0
    assert (info['device'], info['execution'], info['kernel_module']) == (
        'trn', 'chip', ops.label('transmission', 'kernel'))
    events = info['launches']
    rows = [min(128, state.nenv - start) for start in range(0, state.nenv, 128)]
    assert [event['nenv'] for event in events] == rows and execute.call_count == len(rows)
    assert all(event['kernel'] == 'transmission' and event['executed'] == 'chip' for event in events)
    seconds = [event['seconds'] for event in events]
    assert all(np.isfinite(value) and value > 0 for value in seconds)
    actual = view.read(*TRANSMISSION_CACHE_FIELDS, *inputs)
    for name, value in inputs.items():
        np.testing.assert_array_equal(actual.pop(name), value)
    return actual, dict(rows=rows, execute=execute.call_count, seconds=seconds, uploads=info['uploads'],
                        instructions=info['instructions'], sbuf_peak=info['sbuf_peak'])


def check(label, inputs, actual, record, *, wrong=False):
    expected = reference(label, inputs['qpos'])
    support = actual['actuator_moment'] != 0
    if wrong:
        assert np.all(np.any(support != (expected['actuator_moment'] != 0), axis=-1))
    else:
        np.testing.assert_array_equal(support, expected['actuator_moment'] != 0)
        testing.assert_fields(actual, expected, 'transmission', '*', np.float32)
    record.update(model=label, dof_columns=np.argmax(support[0], axis=-1).tolist(), errors={})
    for name, want in expected.items():
        floor, limit = RULES.lookup('transmission', name, 'chip')
        result = metrics.check_array(name, actual[name], want, floor, limit, np.float32)
        if wrong:
            assert not result.ok and np.isfinite(result.err) and result.err > limit, result.line()
        else:
            assert result.ok, result.line()
        record['errors'][name] = dict(scaled=float(result.err), absolute=float(np.max(abs(actual[name] - want))))


def exercise(nenv, order):
    from neuron_sim.runtime import device as _device
    from neuron_sim.actuation.core.transmission import kernel as kernel_transmission

    inputs = [transmission_cache_frame(nenv, index) for index in range(len(order))]
    baselines = {}
    records = []
    for label in order[:2]:
        single = prepare(label, nenv)
        for index, current in enumerate(order):
            if current == label:
                actual, record = transmission_cache_launch(single, inputs[index])
                check(label, inputs[index], actual, record)
                baselines[index] = actual
                records.append(dict(record, phase='isolated', frame=index))

    pair = {label: prepare(label, nenv) for label in order[:2]}
    assert pair['A']._data.fields == pair['B']._data.fields
    with patch.object(_device, '_compile', wraps=_device._compile) as compile_kernel:
        for index, label in enumerate(order):
            actual, record = transmission_cache_launch(pair[label], inputs[index])
            check(label, inputs[index], actual, record)
            assert compile_kernel.call_count == min(index + 1, 2)
            differences = []
            for name in TRANSMISSION_CACHE_FIELDS:
                np.testing.assert_array_equal(actual[name], baselines[index][name])
                differences.append(float(np.max(abs(actual[name] - baselines[index][name]))))
            records.append(dict(record, phase='interleaved', frame=index, compiles=compile_kernel.call_count,
                                isolated_max_abs=max(differences)))

    donor, victim = order[:2]
    fresh = prepare(victim, nenv)
    stale = kernel_transmission.build(pair[donor]._model)
    with patch.object(kernel_transmission, 'build', return_value=stale) as build:
        wrong, record = transmission_cache_launch(fresh, inputs[1])
    build.assert_called_once_with(fresh._model, G=1)
    check(victim, inputs[1], wrong, record, wrong=True)
    testing.assert_fields(wrong, reference(donor, inputs[1]['qpos']), 'transmission', '*', np.float32)
    records.append(dict(record, phase='rejected', frame=1, table=donor))
    return records


XML = """<mujoco><worldbody><site name="base"/>
  <body><joint type="slide" axis="0 1 0"/><joint name="pivot" axis="0 0 1"/>
    <geom size=".1"/><site name="tip" pos=".8 .2 0"/></body>
</worldbody><actuator>
  <general site="tip" refsite="base" gear="0 1 0 0 0 0" gainprm="2"
           biastype="affine" biasprm="0 0 -1.5"/>
  <motor joint="pivot" gear="-1.25"/>
</actuator></mujoco>"""
STAGES = (transmission, velocity, actuation)
FIELDS = ('actuator_length', 'actuator_moment', 'actuator_velocity', 'actuator_force', 'qfrc_actuator')


@pytest.fixture(scope='module')
def models():
    mjm = mujoco.MjModel.from_xml_string(XML)
    return mjm, loader.put_model(mjm).cast(np.float32), metrics.Tolerances.load().for_model('*')


def frame(mjm, model, nenv, sign, angle):
    sources = []
    for row in range(nenv):
        state = mujoco.MjData(mjm)
        state.qpos[:] = (.03, angle + .001 * row)
        state.qvel[:] = sign * np.array([.125, .75 + row / 512])
        state.ctrl[:] = (.375, -.25)
        sources.append(state)
    inputs = testing.staged(mjm, sources, 'mj_kinematics', 'mj_comPos')
    data = loader.put_data(mjm, inputs, model, np.float32)
    outputs = testing.staged(mjm, sources, 'mj_fwdPosition', 'mj_fwdVelocity', 'mj_fwdActuation')
    expected = loader.put_data(mjm, outputs, model, np.float64)
    return data, expected


def launch(model, view, stages):
    from neuron_sim.runtime import device as _device

    state = view._data
    batches = [min(128, state.nenv - start) for start in range(0, state.nenv, 128)]
    _, session = _device._runtime()
    records = []
    with patch.object(type(session), 'execute', wraps=session.execute) as execute:
        for stage in stages:
            segment = stage.BINDING.segment
            execute.reset_mock()
            assert launcher.run_segment(model, state, segment, device='trn') is state
            info = launcher.last_run()
            assert (info['device'], info['execution'], info['segment']) == ('trn', 'chip', segment)
            assert info['kernel_module'] == ops.label(segment, 'kernel')
            assert info['uploads'] == info['bytes_in'] == 0
            events = info['launches']
            assert [event['nenv'] for event in events] == batches
            assert all(event['kernel'] == segment and event['executed'] == 'chip' for event in events)
            assert execute.call_count == len(events)
            records.append(dict(module=info['kernel_module'], execute=execute.call_count,
                                rows=batches, seconds=[event['seconds'] for event in events]))
    return records


def chip_result(rules, segment, name, value, target):
    floor, tol = rules.lookup(segment, name, 'chip')
    return metrics.check_array(name, value, target, floor, tol, 'float32')


def compare(model, data, expected, actual, rules):
    errors = {}
    targets = {}
    for stage in STAGES:
        segment = stage.BINDING.segment
        replay = stage.run(model, data)
        got = {name: actual[name] for name in stage.BINDING.writes if name in actual}
        numpy_ref = {name: getattr(replay, name) for name in got}
        golden = {name: getattr(expected, name) for name in got}
        testing.assert_fields(got, golden, segment, '*', np.float32)
        for name, value in got.items():
            result = chip_result(rules, segment, name, value, numpy_ref[name])
            assert result.ok, result.line()
            errors[name] = dict(chip_scaled=float(result.err), c_abs=float(np.max(abs(value - golden[name]))))
        targets.update(numpy_ref)
        data = data.replace(**got)
    assert errors.keys() == set(FIELDS)
    return errors, targets


def overwrite(view, name, values):
    from neuron_sim.runtime import device as _device

    _device.write(view._data, name, np.arange(len(values)), values, view._recorder)


def reject(model, view, previous, targets, fault, rules):
    if fault == 'stale_moment':
        overwrite(view, 'actuator_moment', previous['actuator_moment'])
        stages = (velocity, actuation)
    else:
        overwrite(view, 'actuator_velocity', np.zeros_like(targets['actuator_velocity']))
        stages = (actuation,)
    records = launch(model, view, stages)
    wrong = view.read(*FIELDS)
    errors = {}
    for stage in stages:
        for name in stage.BINDING.writes:
            if name in targets:
                result = chip_result(rules, stage.BINDING.segment, name, wrong[name], targets[name])
                assert not result.ok and np.isfinite(result.err) and result.err > result.tol, result.line()
                errors[name] = dict(chip_scaled=float(result.err), worst=list(map(int, result.worst)),
                                    got=float(result.got), want=float(result.want))
    np.testing.assert_array_equal(wrong['actuator_force'][:, 1], targets['actuator_force'][:, 1])
    return dict(fault=fault, launches=records, rejected=errors)


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('sign', [1, -1, 0])
def test_resident_chain(models, nenv, sign):
    from tests.support import kernel_contract_checks as _testing

    mjm, model, rules = models
    first, first_ref = frame(mjm, model, nenv, sign, 0.)
    second, second_ref = frame(mjm, model, nenv, sign, .85)
    np.testing.assert_array_equal(first.ctrl, second.ctrl)
    np.testing.assert_array_equal(first.qvel, second.qvel)
    view = _testing.resident_view(model, first)
    report = dict(nenv=nenv, sign=sign, frames=[])
    results = []
    for data, expected in ((first, first_ref), (second, second_ref)):
        if data is second:
            for name in transmission.BINDING.reads:
                if getattr(data, name).size:
                    overwrite(view, name, getattr(data, name))
        records = launch(model, view, STAGES)
        actual = view.read(*FIELDS)
        errors, targets = compare(model, data, expected, actual, rules)
        moment = actual['actuator_moment']
        force = actual['actuator_force']
        assert np.all(moment[:, :, 1] * force != 0)
        assert np.all(np.sign(actual['actuator_velocity'][:, 0]) == sign)
        np.testing.assert_array_equal(force[:, 1], data.ctrl[:, 1])
        if not sign:
            np.testing.assert_array_equal(force[:, 0], 2 * data.ctrl[:, 0])
        results.append(actual)
        report['frames'].append(dict(launches=records, max_error=errors,
                                     last_row={name: value[-1].tolist() for name, value in actual.items()}))
    previous, current = results
    assert np.all(previous['actuator_moment'][:, 0, 1] != current['actuator_moment'][:, 0, 1])
    assert np.all(previous['qfrc_actuator'][:, 1] != current['qfrc_actuator'][:, 1])
    if sign:
        for name in ('actuator_velocity', 'actuator_force'):
            assert np.all(previous[name][:, 0] != current[name][:, 0])
        if nenv == 129:
            fault = 'stale_moment' if sign > 0 else 'ignore_velocity'
            report['negative'] = reject(model, view, previous, targets, fault, rules)
