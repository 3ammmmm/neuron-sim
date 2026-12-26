"""Endpoint temperature network and closed-form checks for rigid heat links.

Check every physical output against the float32 heat network.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.coupling.pbd_rigid.pbd_rigid_heat.reference import RigidHeat, pbd_rigid_heat
from tests.support.chip_probe import resources


def _reference_scene(dtype, count=1, rows=3):
    def batch(values):
        return np.repeat(np.array(values, dtype)[None], count, axis=0)

    return dict(timestep=dtype(.5), temperature=batch([8, 4, 2, -1, -0.]), capacity=batch([2, 3, 1, 4, 5]),
                fixed=np.zeros((count, 5), bool), valid=np.ones((count, 5), bool),
                body_temperature=batch([1, 6, -0.]), body_capacity=batch([2, 5, 4]),
                body_fixed=np.zeros((count, 3), bool), body_valid=np.ones((count, 3), bool),
                bindings=np.array([[0, 1, 2], [3, 2, 1], [2, 0, 3]])[:rows], body_id=np.array([0, 0, 1])[:rows],
                weights=batch([[.5, .25, .25], [.75, .25, 0], [.125, .375, .5]][:rows]).reshape(count, rows, 3),
                resistance=batch([1, .25, 2][:rows]), constraint_valid=np.ones((count, rows), bool))


def _network(data, env):
    def join(name):
        return np.concatenate((data[name][env], data['body_' + name][env]))

    initial = join('temperature').astype(float)
    capacity = join('capacity').astype(float)
    fixed = join('fixed')
    valid = join('valid')
    size = len(initial)
    offset = data['temperature'].shape[1]
    material = np.zeros(len(data['bindings']))
    heat = np.zeros_like(material)
    conductance = np.zeros((size, size))
    sources = np.zeros(size)
    edges = {}
    for row, nodes in enumerate(data['bindings']):
        body = offset + data['body_id'][row]
        if not (data['constraint_valid'][env, row] and valid[body] and valid[nodes].all()):
            continue
        ports = {node: float(weight) for node, weight in zip(nodes, data['weights'][env, row], strict=True) if weight}
        material[row] = sum(initial[node] * weight for node, weight in ports.items())
        ports[body] = -1.
        rate = float(data['timestep']) / float(data['resistance'][env, row])
        edges[row] = ports, rate
        for target, factor in ports.items():
            sources[target] += factor * rate * (initial[body] - material[row])
            for other, weight in ports.items():
                conductance[target, other] += factor * rate * weight

    free = ~fixed & (conductance.diagonal() > 0)
    system = np.diag(capacity[free]) + conductance[np.ix_(free, free)]
    final = initial.copy()
    final[free] += np.linalg.solve(system, sources[free])
    gains = np.zeros(size)
    active = np.zeros(len(material), bool)
    for row, (ports, rate) in edges.items():
        active[row] = True
        heat[row] = rate * sum(final[node] * weight for node, weight in ports.items())
        for node, weight in ports.items():
            gains[node] -= heat[row] * weight
    return final, material, heat, np.where(fixed, 0, gains), np.where(fixed, gains, 0), active, free


def _reference_check(actual, expected, scale=None):
    expected = np.asarray(expected, float)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (np.abs(expected) if scale is None else scale))
    ratio = np.abs(actual.astype(float) - expected) / bound
    assert np.all(ratio <= 1), (actual, expected, ratio)


def _step(data):
    before = {key: value.tobytes() for key, value in data.items()}
    references = [_network(data, env) for env in range(len(data['temperature']))]
    result = pbd_rigid_heat(**data)
    assert before == {key: value.tobytes() for key, value in data.items()}
    for field in result[:-1]:
        assert field.dtype == data['temperature'].dtype
    assert result.active.dtype == np.bool_
    for env, (final, material, heat, stored, fixed, active, free) in enumerate(references):
        updated = np.r_[result.temperature[env], result.body_temperature[env]]
        initial = np.r_[data['temperature'][env], data['body_temperature'][env]]
        capacity = np.r_[data['capacity'][env], data['body_capacity'][env]].astype(float)
        gains = np.r_[result.node_heat[env], result.body_heat[env]]
        reservoirs = np.r_[result.fixed_heat[env], result.body_fixed_heat[env]]
        np.testing.assert_array_equal(result.active[env], active)
        assert updated[~free].tobytes() == initial[~free].tobytes()
        assert not result.heat[env, ~active].any() and not result.material_temperature[env, ~active].any()
        assert not gains[~free].any() and not reservoirs[fixed == 0].any()
        _reference_check(updated[free], final[free])
        _reference_check(result.material_temperature[env], material)
        _reference_check(result.heat[env], heat)
        _reference_check(gains, stored)
        _reference_check(reservoirs, fixed)
        _reference_check(np.array([gains.sum() + reservoirs.sum()]), 0, np.abs(stored).sum() + np.abs(fixed).sum())
        energy = capacity[free] * (updated[free].astype(float) - initial[free])
        scale = capacity[free] @ (np.abs(final[free]) + np.abs(initial[free])) + np.abs(fixed).sum()
        _reference_check(np.array([energy.sum() + reservoirs.sum(dtype=float)], updated.dtype), 0, scale)
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('body', [-3, 5.5, 12])
def test_single_link(dtype, body):
    data = _reference_scene(dtype, rows=1)
    data['body_temperature'][0, 0] = body
    result = _step(data)
    expected = (5.5 - body) / (2 + .25 / 2 + .0625 / 3 + .0625 + .5)
    _reference_check(result.heat, expected)
    if body == 5.5:
        assert not result.heat.any()
        assert result.temperature.tobytes() == data['temperature'].tobytes()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('shared', ['body', 'node', 'both'])
def test_star(dtype, shared):
    data = _reference_scene(dtype)
    if shared == 'body':
        data['body_id'][:] = 0
        data['weights'][:] = [1, 0, 0]
    elif shared == 'node':
        data['body_id'][:] = [2, 1, 0]
        data['weights'][:] = [[0, 0, 1], [0, 1, 0], [1, 0, 0]]
    data['timestep'] = dtype(2)
    result = _step(data)
    assert np.any(result.heat > 0) and np.any(result.heat < 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nodes,body', [([1], False), ([], True), ([0, 1, 2], True)])
def test_reservoirs(dtype, nodes, body):
    data = _reference_scene(dtype, rows=1)
    data['fixed'][:, nodes] = True
    data['capacity'][:, nodes] = 0
    data['body_fixed'][:, 0] = body
    if body:
        data['body_capacity'][:, 0] = 0
    result = _step(data)
    assert bool(result.fixed_heat.any()) == bool(nodes)
    assert bool(result.body_fixed_heat.any()) == body


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_remove_and_reconnect(dtype):
    data = _reference_scene(dtype, rows=1)
    for enabled in (True, True, False, False, True, True):
        data['constraint_valid'][:] = enabled
        data['resistance'][:] = 1 if enabled else np.nan
        result = _step(data)
        assert bool(result.heat.any()) == enabled
        data.update(temperature=result.temperature, body_temperature=result.body_temperature)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_partial_removal_and_reversal(dtype):
    data = _reference_scene(dtype)
    first = _step(data)
    data.update(temperature=first.temperature, body_temperature=first.body_temperature)
    data['constraint_valid'][0, 1] = False
    data['body_temperature'][0, 0] = 10
    second = _step(data)
    assert first.heat[0, 0] > 0 > second.heat[0, 0]
    assert first.heat[0, 1] != 0 and second.heat[0, 1] == 0
    assert second.heat[0, 2] != 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_weight(dtype):
    data = _reference_scene(dtype, rows=1)
    data['weights'][:] = [.25, 0, .75]
    data['temperature'][0, 1] = np.nan
    data['capacity'][0, 1] = 0
    _step(data)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_empty(dtype):
    _step(_reference_scene(dtype, rows=0))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_batch(dtype):
    data = _reference_scene(dtype, 129)
    rng = np.random.default_rng(51)
    for name in ('temperature', 'body_temperature'):
        data[name][:] = rng.uniform(-4, 4, data[name].shape)
    for name in ('capacity', 'body_capacity', 'resistance'):
        data[name][:] = rng.uniform(.5, 3, data[name].shape)
    data['weights'][:] = rng.dirichlet([1, 2, 3], (129, 3))
    data['constraint_valid'][::3, 1] = False
    data['weights'][::3, 1] = np.nan
    data['valid'][1::5, 0] = False
    data['temperature'][1::5, 0] = np.nan
    data['body_valid'][2::7, 0] = False
    data['body_temperature'][2::7, 0] = np.nan
    data['fixed'][::4, 2] = True
    data['body_fixed'][::6, 1] = True
    _step(data)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('bad', [[-.25, .5, .75], [.25, .5, 0], [0, 0, 0], [np.nan, .5, .5]])
def test_bad_weights(dtype, bad):
    data = _reference_scene(dtype, 7)
    data['weights'][-1, 2] = bad
    with pytest.raises(ValueError, match='weights'):
        pbd_rigid_heat(**data)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('field', ['capacity', 'body_capacity', 'resistance'])
def test_invalid_parameters(dtype, field):
    data = _reference_scene(dtype)
    data[field][0, 0] = 0
    with pytest.raises(ValueError, match='capacities|resistance'):
        pbd_rigid_heat(**data)


CASES = ('shared_body', 'shared_node', 'reservoirs', 'disconnect', 'rebind', 'zero_weight', 'mixed129')


def _kernel_scene(case, count=None):
    if count is None:
        count = {'shared_body': 1, 'mixed129': 129}.get(case, 7)
    rng = np.random.default_rng(151)

    def samples(size, low, high):
        return rng.uniform(low, high, (count, size)).astype(np.float32)

    data = dict(timestep=np.float32(.375), temperature=samples(5, -4, 5), capacity=samples(5, .5, 4),
                fixed=np.zeros((count, 5), bool), valid=np.ones((count, 5), bool),
                body_temperature=samples(3, -3, 4), body_capacity=samples(3, .5, 4),
                body_fixed=np.zeros((count, 3), bool), body_valid=np.ones((count, 3), bool),
                bindings=np.array([[0, 1, 2], [3, 2, 0], [1, 3, 2]]), body_id=np.array([0, 0, 1]),
                weights=rng.dirichlet([2, 3, 1], (count, 3)).astype(np.float32),
                resistance=samples(3, .25, 2), constraint_valid=np.ones((count, 3), bool))
    data['temperature'][:, 4] = -0.
    if case == 'shared_body':
        data['body_id'][:] = 1
        data['weights'][:] = [[1, 0, 0], [1, 0, 0], [1, 0, 0]]
        data['body_temperature'][:, 1] = -6
    elif case == 'shared_node':
        data['body_id'][:] = [0, 1, 2]
        data['bindings'][:, 0] = 4
        data['weights'][:] = [.75, .125, .125]
    elif case == 'reservoirs':
        data['fixed'][:, 2] = data['body_fixed'][:, 0] = True
        data['fixed'][0] = data['body_fixed'][0] = True
        data['capacity'][data['fixed']] = np.nan
        data['body_capacity'][data['body_fixed']] = np.inf
    elif case == 'disconnect':
        data['constraint_valid'][0] = False
        data['constraint_valid'][1::2, 2] = False
        data['weights'][~data['constraint_valid']] = np.nan
        data['resistance'][~data['constraint_valid']] = np.nan
        data['valid'][2::3, 0] = False
        data['temperature'][2::3, 0] = np.nan
        data['body_valid'][3::3, 0] = False
        data['body_temperature'][3::3, 0] = np.inf
    elif case == 'zero_weight':
        data['weights'][:] = [[.5, .5, 0], [.25, 0, .75], [.125, .875, 0]]
        data['temperature'][:, 2] = data['capacity'][:, 2] = np.nan
        data['valid'][::2, 2] = False
    elif case == 'mixed129':
        data['constraint_valid'][::3, 1] = False
        data['body_valid'][1::5, 1] = False
        data['valid'][2::7, 3] = False
        data['fixed'][::4, 0] = True
        data['body_fixed'][::6, 0] = True
        data['temperature'][-1, 1] = 9
    return data


def _kernel_check(actual, expected, data):
    np.testing.assert_array_equal(actual.active, expected.active, strict=True)
    for name in ('heat', 'material_temperature'):
        assert not getattr(actual, name)[~expected.active].any()
    for prefix, stored in (('', 'node_heat'), ('body_', 'body_heat')):
        fixed = data[prefix + 'fixed']
        assert not getattr(actual, stored)[fixed].any()
        assert not getattr(actual, prefix + 'fixed_heat')[~fixed].any()
        unchanged = fixed | (getattr(expected, stored) == 0)
        assert getattr(actual, prefix + 'temperature')[unchanged].tobytes() == (
            data[prefix + 'temperature'][unchanged].tobytes())
    for name in RigidHeat._fields[:-1]:
        result, reference = getattr(actual, name), getattr(expected, name)
        assert result.dtype == reference.dtype == np.float32 and result.shape == reference.shape
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(result[~finite], reference[~finite])
        target = reference[finite].astype(np.float64)
        error = np.abs(result[finite] - target)
        ratio = error / (16 * np.finfo(np.float32).eps * (np.abs(target) + 1))
        worst = np.nonzero(finite)[0][ratio.argmax()]
        assert np.all(ratio <= 1), (name, worst, ratio.max())


@pytest.fixture(scope='module')
def kernel():
    from neuron_sim.coupling.pbd_rigid.pbd_rigid_heat import kernel as device

    result = device.build((5, 3, 3, 3))
    assert result.writes == RigidHeat._fields and result.G == 1
    assert 0 < result.sbuf_peak <= device._conv.CAPACITY
    return result


def _run(kernel, case, launch):
    from neuron_sim.coupling.pbd_rigid.pbd_rigid_heat import kernel as device

    data = _kernel_scene(case)
    for step in range(2 if case == 'rebind' else 1):
        if step:
            data['bindings'][:] = [[4, 2, 3], [2, 3, 1], [1, 0, 4]]
            data['body_id'][:] = [2, 1, 2]
            data['resistance'] *= 1.75
            data['weights'][:] = [.25, .625, .125]
            data['timestep'] = np.float32(.625)
            data['body_capacity'] *= .75
        expected = pbd_rigid_heat(**data)
        before = {name: field.tobytes() for name, field in data.items()}
        model, frame = device.frame(**data)
        assert model == (5, 3, 3, 3)
        batches = [launch(kernel, args) for args in kernel.batches(frame)]
        assert len(batches) == (frame.nenv + 127) // 128
        assert before == {name: field.tobytes() for name, field in data.items()}
        outputs = []
        for name, parts in zip(RigidHeat._fields, zip(*batches, strict=True), strict=True):
            size = getattr(expected, name).shape[1]
            tail = (size, 1) if name in ('active', 'heat', 'material_temperature') else (1, size)
            for part in parts:
                assert part.shape == (128, 1, *tail)
                assert part.dtype == (np.int32 if name == 'active' else np.float32)
            values = np.concatenate(parts).reshape(-1, size)[:frame.nenv]
            if name == 'active':
                np.testing.assert_array_equal(values, expected.active.astype(np.int32), strict=True)
                values = values.astype(bool)
            outputs.append(values)
        _kernel_check(RigidHeat(*outputs), expected, data)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(kernel, case):
    _run(kernel, case, lambda leaf, args: leaf.simulate_batch(*args))


@pytest.mark.simulator
def test_nki_wrong_target(monkeypatch):
    from neuron_sim.coupling.pbd_rigid.pbd_rigid_heat import kernel as device

    commit = device._commit

    def misdirect(cx, prefix, incidence, inverse, heat):
        if prefix:
            original = cx.binary('copy', incidence)
            cx.issue('copy', incidence.cols(0), original.cols(1))
            cx.issue('copy', incidence.cols(1), original.cols(0))
            cx.release(original)
        commit(cx, prefix, incidence, inverse, heat)

    data = _kernel_scene('shared_body')
    expected = pbd_rigid_heat(**data)
    monkeypatch.setattr(device, '_commit', misdirect)
    actual = device.pbd_rigid_heat(**data)
    assert actual.body_heat[0, 0] != 0 and expected.body_heat[0, 0] == 0
    with pytest.raises(AssertionError, match='body_temperature'):
        _kernel_check(actual, expected, data)


@pytest.mark.simulator
@pytest.mark.parametrize('links', [0, 1])
def test_nki_batch_entry(links):
    from neuron_sim.coupling.pbd_rigid.pbd_rigid_heat import kernel as device

    data = _kernel_scene('shared_node')
    for name in ('bindings', 'body_id'):
        data[name] = data[name][:links]
    for name in ('weights', 'constraint_valid', 'resistance'):
        data[name] = data[name][:, :links]
    actual = device.pbd_rigid_heat(**data)
    expected = pbd_rigid_heat(**data)
    if links:
        _kernel_check(actual, expected, data)
    else:
        for result, reference in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(result, reference, strict=True)


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(kernel, case, monkeypatch, tmp_path):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    from tests.support import compiled

    compile_neff = compiled._compile_bir_to_neff

    def with_allocation_dump(graph, options, inputs):
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)

    monkeypatch.setattr(compiled, '_compile_bir_to_neff', with_allocation_dump)

    def launch(leaf, args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        neff, outputs = compiled.compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        stats = resources(folder)
        assert 0 < stats['sbuf_bytes_per_partition'] <= leaf.sbuf_peak
        return outputs

    _run(kernel, case, launch)
