"""Independent launches against the float32 gravity-change reference.

Then scalar gravity loads and independent island traversal for gravity changes.
"""

from collections import Counter
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.solver.sleep.sleep_gravity_change import reference as numpy_ref
from neuron_sim.solver.sleep.sleep_commit.reference import SleepState
from neuron_sim.solver.sleep.sleep_commit import reference as sleep_commit
from neuron_sim.solver.sleep.sleep_gravity_change import reference as sleep_gravity_change
from tests.support.cases.gravity_randomization_reference import gravity_randomization
from tests.support import compiled

equal = np.testing.assert_array_equal


def _kernel_frame(case, nenv):
    def rows(values, dtype=np.float32):
        return np.repeat(np.array(values, dtype)[None], nenv, axis=0)

    shape = (nenv, 8)
    rng = np.random.default_rng(145 + nenv)
    speed = rng.normal(size=(*shape, 6)).astype(np.float32)
    state = SleepState(speed[..., :3].copy(), rows([[1, 0, 0, 0]] * 8), speed, speed + 3, np.ones(shape, bool))
    before = rows([0, 0, -9.81])
    masks = rows([1, 0, 0, 0, 1, 0, 1, 0], bool)
    inputs = dict(state=state, quiet_time=speed[..., 3] + 6, body_island=rows([2, 2, -1, -1, -1, -1, 6, 6], np.int32),
                  edges=rows([[2, 1], [3, 2], [3, 4], [4, 5], [5, 6], [6, 0], [-1, 99]], np.int32),
                  valid=rows([1, 1, 1, 1, 1, 1, 0], bool), mass=rows([2, 1, 4, 3, 0, 5, 7, 1]),
                  fixed=rows([0, 0, 0, 0, 0, 0, 1, 0], bool), previous_gravity=before, gravity=rows([0, 9.81, 0]),
                  previous_enabled=masks, enabled=masks.copy(), selected=np.ones(nenv, bool))
    if case == 'steady':
        inputs['gravity'] = before.copy()
    elif case == 'disabled':
        inputs.update(previous_enabled=False, enabled=False)
    elif case == 'switch':
        inputs.update(previous_enabled=True, enabled=np.arange(nenv)[:, None] % 2 == 0, gravity=before,
                      mass=inputs['mass'][0])
    elif case == 'merge':
        inputs.update(gravity=before)
        state.sleeping[:, 3] = False
        inputs['valid'][::2, 1] = False
    elif case == 'labels':
        inputs.update(edges=np.empty((nenv, 0, 2), np.int32), valid=np.empty((nenv, 0), bool),
                      body_island=rows([2**30, 2**30 + 1, 2**30, -1, 0, -1, 0, -1], np.int32))
    elif case == 'tail':
        inputs['selected'][:] = False
        inputs['selected'][[1, 128]] = True
        inputs['mass'][:, 0] = np.arange(nenv, dtype=np.float32) + 0.25
        state.sleeping[::2, 1] = False
    elif case == 'random':
        inputs.update(mass=rng.uniform(0.1, 20, shape).astype(np.float32), fixed=rng.random(shape) < .2,
                      body_island=rng.integers(-1, 5, shape, dtype=np.int32), edges=rng.integers(0, 8, (nenv, 7, 2)),
                      valid=rng.random((nenv, 7)) < .6, enabled=rng.random(shape) < .3,
                      gravity=rng.normal(size=(nenv, 3)).astype(np.float32), selected=rng.random(nenv) < .75)
        state.sleeping[:] = rng.random(shape) < .6
    return inputs


def _compiler():
    return compiled.fresh()


def _launch(level, spec, data, folder):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.sleep.sleep_gravity_change import kernel as device

    kernel = spec.cache((_conv.__name__, device.BINDING.segment, 1), lambda: device.build(spec))
    assert (kernel.segment, kernel.reads, kernel.writes) == ('sleep_gravity_change', device.BINDING.reads,
                                                           device.BINDING.writes)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    batches = (data.nenv + 127) // 128
    if level == 'nki':
        with _testing.simulator_only(), patch.object(_conv.Kernel, 'simulate_batch', autospec=True,
                                                     side_effect=_conv.Kernel.simulate_batch) as launched:
            actual, info = _conv.run_segment(spec, data, kernel.segment)
        assert launched.call_count == batches and all(call.args[0] is kernel for call in launched.call_args_list)
        assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('sleep_gravity_change', 'kernel')
        assert info['instructions'] == {name: count * batches for name, count in kernel.instructions.items()}
        return actual

    compiler = _compiler()
    chunks = []
    for index, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        counts = Counter()
        for line in (artifacts / 'sg00/instruction_stats.txt').read_text().splitlines():
            cells = line.split('│')
            if len(cells) >= 3 and cells[2].strip().isdigit():
                counts[cells[1].strip()] += int(cells[2])
        assert counts['TENSOR_TENSOR'] and counts['TENSOR_REDUCE'] and counts['UNKNOWN(0xd4)']
        chunks.append(outputs)
    assert len(chunks) == batches
    fields = {}
    for name, parts in zip(kernel.writes, zip(*chunks, strict=True), strict=True):
        host = getattr(data, name)
        raw = np.concatenate(parts).reshape(-1, *host.shape[1:])
        assert len(raw) == batches * 128
        if host.dtype == np.bool_:
            assert raw.dtype == np.int32 and np.isin(raw, [0, 1]).all()
        fields[name] = raw[:data.nenv].astype(host.dtype, copy=False)
    return data.replace(**fields)


def _kernel_check(actual, expected):
    from neuron_sim.solver.sleep.sleep_gravity_change import kernel as device

    worst = 0.
    for name in device.BINDING.writes:
        got = getattr(actual, name)
        want = getattr(expected.state if name in SleepState._fields else expected, name)
        assert got.shape == want.shape and got.dtype == want.dtype
        if want.dtype == np.bool_:
            np.testing.assert_array_equal(got, want, err_msg=name)
        else:
            scale = np.abs(want.astype(np.float64)) + 1
            if name == 'delta_load':
                scale = np.abs(expected.previous_load.astype(np.float64)) + np.abs(expected.load.astype(np.float64)) + 1
            ratio = np.abs(got.astype(np.float64) - want) / scale
            assert ratio.max() <= 16 * np.finfo(np.float32).eps, (name, ratio.max())
            worst = max(worst, ratio.max())


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv', [('direction', 1), ('steady', 7), ('disabled', 1), ('switch', 7),
                                       ('merge', 7), ('labels', 1), ('tail', 129), ('random', 129), ('history', 7)])
def test_gravity_change(level, case, nenv, tmp_path):
    from neuron_sim.solver.sleep.sleep_gravity_change import kernel as device

    inputs = _kernel_frame(case, nenv)
    spec, data = device.bind(**inputs)
    expected = numpy_ref.run(**inputs)
    actual = _launch(level, spec, data, tmp_path / 'start')
    _kernel_check(actual, expected)
    if case == 'direction':
        np.testing.assert_array_equal(actual.wake[0], [1, 1, 1, 1, 0, 0, 0, 0])
    if case == 'history':
        for step in range(2):
            mass = inputs['mass'].copy()
            mass[:, 0] += 1
            enabled = inputs['enabled'].copy()
            enabled[:, 0] = not step
            inputs.update(state=expected.state, quiet_time=expected.quiet_time, mass=mass,
                          previous_gravity=inputs['gravity'], previous_enabled=inputs['enabled'], enabled=enabled)
            expected = numpy_ref.run(**inputs)
            data = actual.replace(previous_gravity=actual.gravity, previous_enabled=actual.enabled, enabled=enabled,
                                  mass=mass)
            actual = _launch(level, spec, data, tmp_path / str(step))
            _kernel_check(actual, expected)
            assert not actual.first_awake.any() and actual.wake.any() == bool(step)


def _frame(dtype, count=1):
    def rows(values, kind=dtype):
        return np.repeat(np.array(values, kind)[None], count, axis=0)

    shape = (count, 8)
    speed = np.arange(count * 48, dtype=dtype).reshape(*shape, 6) + 1
    state = sleep_commit.SleepState(speed[..., :3].copy(), rows([[1, 0, 0, 0]] * 8), speed, -speed,
                                    np.ones(shape, bool))
    return dict(state=state, quiet_time=speed[..., 0].copy(), mass=rows([2, 1, 4, 3, 0, 5, 7, 1]),
                body_island=rows([9, 9, -1, -1, -1, -1, 4, 4], np.int32),
                edges=rows([[2, 1], [3, 2], [3, 4], [4, 5], [5, 6], [6, 0], [-1, 100]], np.int32),
                valid=rows([1, 1, 1, 1, 1, 1, 0], bool), fixed=rows([0, 0, 0, 0, 0, 0, 1, 0], bool),
                previous_gravity=rows([0, 0, -8]), gravity=rows([0, 8, 0]),
                previous_enabled=rows([1, 0, 0, 0, 1, 0, 1, 0], bool),
                enabled=rows([1, 0, 0, 0, 1, 0, 1, 0], bool), selected=np.ones(count, bool))


def _reference(data):
    state = data['state']
    shape = state.sleeping.shape
    before = np.zeros((*shape, 3))
    after = np.zeros_like(before)
    wake = np.zeros(shape, bool)
    for env, selected in enumerate(data['selected']):
        graph = {}
        labels = data['body_island'][env]
        for body, mass in enumerate(data['mass'][env]):
            if data['fixed'][env, body] or mass == 0:
                continue
            graph[body] = set()
            for axis in range(3):
                if data['previous_enabled'][env, body]:
                    before[env, body, axis] = float(mass) * float(data['previous_gravity'][env, axis])
                if not selected:
                    after[env, body, axis] = before[env, body, axis]
                elif data['enabled'][env, body]:
                    after[env, body, axis] = float(mass) * float(data['gravity'][env, axis])
        if not selected:
            continue
        for body in graph:
            if labels[body] >= 0:
                graph[body].update(peer for peer in graph if labels[peer] == labels[body])
        for left, right in data['edges'][env, data['valid'][env]]:
            if left in graph and right in graph:
                graph[left].add(right)
                graph[right].add(left)
        unseen = set(graph)
        while unseen:
            stack = [unseen.pop()]
            island = []
            while stack:
                body = stack.pop()
                island.append(body)
                peers = graph[body] & unseen
                unseen -= peers
                stack.extend(peers)
            mixed = len({state.sleeping[env, body] for body in island}) > 1
            if mixed or any(not np.array_equal(before[env, body], after[env, body]) for body in island):
                wake[env, island] = True
    return before, after, wake


def _check(data):
    saved = deepcopy(data)
    before, after, wake = _reference(data)
    result = sleep_gravity_change.run(**data)
    for name in data:
        if name != 'state':
            equal(data[name], saved[name], strict=True)
    for actual, original in zip(data['state'], saved['state'], strict=True):
        equal(actual, original, strict=True)
    dtype = data['mass'].dtype
    for actual, expected, scale in ((result.previous_load, before, abs(before)), (result.load, after, abs(after)),
                                    (result.delta_load, after - before, abs(after) + abs(before))):
        assert actual.dtype == dtype and actual.shape == expected.shape
        if dtype == np.float32:
            ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(np.float32).eps * (scale + 1))
            assert np.max(ratio, initial=0) <= 1
        else:
            equal(actual, expected, strict=True)
        equal(actual[expected == 0], 0)
    equal(result.source, (before != after).any(axis=2), strict=True)
    equal(result.wake, wake, strict=True)
    expected_state = saved['state']
    first = wake & expected_state.sleeping
    equal(result.first_awake, first, strict=True)
    expected_state.qvel[first] = 0
    expected_state.qacc_warmstart[wake] = 0
    expected_state.sleeping[wake] = False
    saved['quiet_time'][wake] = 0
    equal(result.quiet_time, saved['quiet_time'], strict=True)
    for actual, expected in zip(result.state, expected_state, strict=True):
        equal(actual, expected, strict=True)
    return result


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_equal_strength_transitive_wake(dtype):
    result = _check(_frame(dtype))
    equal(result.delta_load[0, 0], [0, 16, 16])
    equal(np.flatnonzero(result.source), [0])
    equal(np.flatnonzero(result.first_awake), [0, 1, 2, 3])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_cancelling_load_changes_without_edges(dtype):
    data = _frame(dtype)
    data['edges'] = data['edges'][:, :0]
    data['valid'] = data['valid'][:, :0]
    data['gravity'] = data['previous_gravity']
    data['mass'][0, 1] = 2
    data['enabled'][0, :2] = [False, True]
    result = _check(data)
    equal(result.delta_load.sum(axis=1), 0)
    equal(np.flatnonzero(result.wake), [0, 1])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('old,new,on_before,on_now,changed', [
    (-8, -8, True, True, False), (-8, -3, True, True, True), (-8, 8, True, True, True),
    (-8, 0, True, True, True), (0, -8, True, True, True), (-8, -8, True, False, True),
    (-8, -8, False, True, True), (-8, 8, False, False, False), (0, 0, False, True, False),
])
def test_field_switch(dtype, old, new, on_before, on_now, changed):
    data = _frame(dtype)
    data['previous_gravity'][0] = [0, 0, old]
    data['gravity'][0] = [0, 0, new]
    data['previous_enabled'][0, 0] = on_before
    data['enabled'][0, 0] = on_now
    assert _check(data).wake.any() == changed


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_split_and_mixed_merge(dtype):
    data = _frame(dtype)
    data['valid'][0, 0] = False
    split = _check(data)
    equal(np.flatnonzero(split.wake), [0, 1])
    data.update(previous_gravity=data['gravity'], state=split.state, quiet_time=split.quiet_time)
    data['valid'][0, 0] = True
    merged = _check(data)
    assert not merged.source.any()
    equal(np.flatnonzero(merged.first_awake), [2, 3])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_first_commit_and_second_change(dtype):
    data = _frame(dtype)
    result = _check(data)
    zeros = np.zeros_like(result.state.qvel)
    wrench = zeros.copy()
    wrench[..., :3] = result.load
    inv_mass = np.divide(1, data['mass'], where=data['mass'] > 0, out=np.zeros_like(data['mass']))
    state = sleep_commit.run(result.state, zeros, wrench, inv_mass, np.zeros((1, 8, 3, 3), dtype), 0.25,
                             wake=result.wake, active=~result.state.sleeping, fixed=data['fixed'] | (inv_mass == 0),
                             flags=np.zeros(1, np.int32))
    equal(state.qvel[0, 0], [0, 2, 0, 0, 0, 0])
    equal(state.xpos[0, 0], data['state'].xpos[0, 0] + [0, 0.5, 0])
    equal(state.qvel[0, 1:4], 0)
    data.update(state=state, quiet_time=result.quiet_time, previous_gravity=data['gravity'])
    assert not _check(data).wake.any()
    data['enabled'][0, 0] = False
    repeated = _check(data)
    assert repeated.wake[0, 0] and not repeated.first_awake.any()
    equal(repeated.state.qvel, state.qvel)
    equal(repeated.state.qacc_warmstart[0, 0], 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_indexed_restore_sequence(dtype):
    data = _frame(dtype, 129)
    baseline = data['previous_gravity']
    current = data['gravity']
    data['state'].sleeping[1, 1] = False
    for ids, changed in [([128, 0, 128], [0, 128]), ([0, 128], []), ([], []), ([64, 128], [64])]:
        gravity, selected = gravity_randomization(baseline, current=current, env_ids=ids, restore=True)
        data.update(previous_gravity=current, gravity=gravity, selected=selected)
        result = _check(data)
        equal(np.flatnonzero(result.wake.any(axis=1)), changed)
        data.update(state=result.state, quiet_time=result.quiet_time)
        current = gravity


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_random_islands(dtype, count):
    rng = np.random.default_rng(4500 + count)
    data = _frame(dtype, count)
    shape = (count, 8)
    data['mass'] = rng.uniform(0.2, 30, shape).astype(dtype)
    data['mass'][rng.random(shape) < 0.15] = 0
    data['fixed'] = rng.random(shape) < 0.15
    for _ in range(5):
        data['body_island'] = rng.integers(-1, 6, shape)
        data['edges'] = rng.integers(0, 8, (count, 7, 2))
        data['valid'] = rng.random((count, 7)) < 0.55
        data['enabled'] = rng.random(shape) < 0.4
        data['selected'] = rng.random(count) < 0.85
        data['gravity'] = rng.normal(0, 10, (count, 3)).astype(dtype)
        result = _check(data)
        rows = data['selected']
        data['previous_gravity'][rows] = data['gravity'][rows]
        data['previous_enabled'][rows] = data['enabled'][rows]
        data.update(state=result.state, quiet_time=result.quiet_time)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_shared_mass_and_environment_switch(dtype):
    data = _frame(dtype, 2)
    data.update(mass=data['mass'][0], previous_enabled=True, enabled=np.array([[False], [True]]),
                gravity=data['previous_gravity'])
    data.pop('selected')
    result = sleep_gravity_change.run(**data)
    equal(result.load[0], 0)
    equal(result.load[1, :, 2], [-16, -8, -32, -24, 0, -40, 0, -8])
    equal(result.wake[0], [True, True, True, True, False, True, False, True])
    assert not result.wake[1].any()


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('field,value', [('mass', -1), ('gravity', np.nan), ('valid', True)])
def test_invalid_inputs(dtype, field, value):
    data = _frame(dtype)
    data[field][0, -1] = value
    with pytest.raises(ValueError):
        sleep_gravity_change.run(**data)
