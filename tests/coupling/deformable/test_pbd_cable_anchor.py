"""Closed form and independent constraint-space sweeps for material anchors.

All material anchor ports on the NKI simulator and the lowered trn2 program.
"""

import inspect
from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.coupling.deformable.pbd_cable_anchor import static
from neuron_sim.coupling.deformable.pbd_cable_anchor import reference as anchor
from neuron_sim.coupling.deformable.pbd_cable_anchor import reference as numpy_ref
from tests.chip.contact.test_broadphase import segment_resources
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _nodes(dtype, count, inverse):
    mass = np.tile(np.array(inverse, dtype), (count, 1))
    vectors = np.zeros((*mass.shape, 3), dtype)
    return anchor.Nodes(vectors, vectors.copy(), mass, vectors.copy(), np.ones_like(mass, bool))


def _case(dtype, count=1):
    return dict(pbd=_nodes(dtype, count, [2, 0]), cable=_nodes(dtype, count, [1, 3, 0, .5]),
                material=np.tile(np.array([2, 4, 8, 9], dtype), (count, 1)), particle=np.array([0]),
                arc_length=np.full((count, 1), 2.5, dtype), compliance=np.full((count, 1), .125, dtype),
                constraint_valid=np.ones((count, 1), bool), dt=dtype(.5), iterations=1)


def _reference_check(actual, expected):
    assert actual.shape == expected.shape
    ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(actual.dtype).eps * (1 + abs(expected)))
    assert ratio.max(initial=0) <= 1, ratio.max()
    return ratio.max(initial=0)


def test_contract():
    assert anchor.BINDING is static.BINDING
    assert static.STAGES == ()
    assert static.BINDING.segment == 'pbd_cable_anchor'
    assert static.BINDING.reads == tuple(inspect.signature(anchor.run).parameters)
    assert static.BINDING.writes == anchor.AnchorStep._fields


@pytest.mark.parametrize('rounds', [1, 4])
@pytest.mark.parametrize('fixed', ['particle', 'start', 'end', 'none'])
def test_single_closed_form(dtype, rounds, fixed):
    case = _case(dtype)
    point, line = case['pbd'], case['cable']
    if fixed == 'particle':
        point.inv_mass[0, 0] = 0
    elif fixed != 'none':
        line.inv_mass[0, int(fixed == 'end')] = 0
    point.position[0, 0] = [1, -.5, .75]
    line.position[0, 1] = [-1, 2, .5]
    point.force[0, 0] = [.25, 0, -.5]
    line.force[0, :2] = [0, -.5, .25]
    case['iterations'] = rounds
    result = anchor.run(**case)
    mass = np.array([point.inv_mass[0, 0], *line.inv_mass[0, :2]], float)
    effective = (9 * mass[1] + mass[2]) / 16
    original = np.vstack((point.position[0, 0], line.position[0, :2])).astype(float)
    force = np.vstack((point.force[0, 0], line.force[0, :2])).astype(float)
    free = original + mass[:, None] * force / 4
    impulse = (.75 * free[1] + .25 * free[2] - free[0]) / (mass[0] + effective + .5)
    load = np.outer([1, -.75, -.25], impulse)
    final = free + mass[:, None] * load
    reaction = np.where(mass[:, None] == 0, -force - 4 * load, 0)
    np.testing.assert_array_equal(result.weights, [[[.75, .25]]])
    np.testing.assert_array_equal(result.effective_inv_mass, [[effective]])
    ratios = [_reference_check(result.history.multiplier[0, 0], impulse)]
    for field, expected in enumerate((free, final, 2 * (final - original), reaction)):
        actual = np.vstack((result.pbd[field][0, 0], result.cable[field][0, :2]))
        ratios.append(_reference_check(actual, expected))
        if field != 3:
            np.testing.assert_array_equal(actual[mass == 0], expected[mass == 0])
        else:
            np.testing.assert_array_equal(actual[mass > 0], 0)


def test_material_address(dtype):
    case = _case(dtype, 9)
    case['material'][4] = [9, 8, 4, 2]
    case['material'][5] = [2, 4, 4, 8]
    case['material'][6] = [2, 4, 8, 8]
    case['material'][7] = 2
    case['arc_length'][:, 0] = [2, 4, 9, 1, 7, 4, 8, 2, 10]
    case['pbd'].position[:, 0] = 1
    result = anchor.run(**case)
    np.testing.assert_array_equal(result.segment[:, 0], [0, 1, 2, -1, 1, 2, 1, -1, -1])
    np.testing.assert_array_equal(result.weights[:, 0], [[1, 0], [1, 0], [0, 1], [0, 0], [.75, .25],
                                                        [1, 0], [0, 1], [0, 0], [0, 0]])
    np.testing.assert_array_equal(result.effective_inv_mass[:, 0], [1, 3, .5, 0, 1.6875, 0, 0, 0, 0])
    np.testing.assert_array_equal(result.cable.position[1, 0], 0)
    np.testing.assert_array_equal(result.cable.position[2, :3], 0)
    np.testing.assert_array_equal(result.pbd.position[[3, 7, 8], 0], 1)


def test_inactive_and_fixed(dtype):
    case = _case(dtype, 5)
    point, line = case['pbd'], case['cable']
    point.position[:, 0] = 1
    point.inv_mass[0] = line.inv_mass[0] = 0
    point.force[0] = line.force[0] = 2
    point.velocity[0] = line.velocity[0] = 4
    point.valid[1, 0] = line.valid[2, 1] = False
    line.position[2, 1] = line.inv_mass[2, 1] = np.nan
    case['constraint_valid'][3] = False
    case['compliance'][3] = case['arc_length'][3] = np.nan
    case['arc_length'][4] = 8
    point.inv_mass[4] = 0
    result = anchor.run(**case)
    np.testing.assert_array_equal(result.segment[:, 0], [0, -1, -1, -1, 2])
    np.testing.assert_array_equal(result.history.valid, False)
    np.testing.assert_array_equal(result.history.multiplier, 0)
    for side, nodes in ((result.pbd, point), (result.cable, line)):
        np.testing.assert_array_equal(side.position, np.where(nodes.valid[..., None], nodes.position, 0))
        np.testing.assert_array_equal(side.velocity, 0)
        np.testing.assert_array_equal(side.reaction, -nodes.force)


def _reference(case, warm):
    """Eliminate all nodal unknowns, then solve one absolute multiplier at a time."""
    point, line = case['pbd'], case['cable']
    original, velocity, inverse, force, valid = [np.concatenate(fields, axis=1).astype(float)
                                                 for fields in zip(point, line, strict=True)]
    dt = float(case['dt'])
    moving = (inverse > 0) & (valid != 0)
    free = original + np.where(moving[..., None], dt * velocity + dt**2 * inverse[..., None] * force, 0)
    position = free.copy()
    reaction = np.zeros_like(free)
    split = point.position.shape[1]
    segment = np.full(case['arc_length'].shape, -1)
    weights = np.zeros((*segment.shape, 2))
    effective = np.zeros(segment.shape)
    multiplier = np.zeros((*segment.shape, 3))
    initial = multiplier.copy()
    active = np.zeros(segment.shape, bool)
    for env, grid in enumerate(case['material'].astype(float)):
        jac = np.zeros((len(case['particle']), inverse.shape[1]))
        for row, particle in enumerate(case['particle']):
            if not case['constraint_valid'][env, row]:
                continue
            arc = float(case['arc_length'][env, row])
            for edge, (left, right) in enumerate(zip(grid[:-1], grid[1:], strict=True)):
                if left <= arc < right or arc == right == grid[-1]:
                    segment[env, row] = edge
                    pair = slice(split + edge, split + edge + 2)
                    weights[env, row] = np.array([right - arc, arc - left]) / (right - left)
                    jac[row, particle] = 1
                    jac[row, pair] = -weights[env, row]
                    effective[env, row] = jac[row, pair] ** 2 @ inverse[env, pair]
                    break
        system = jac @ np.diag(inverse[env]) @ jac.T
        active[env] = (system.diagonal() > 0) & (case['iterations'] > 0)
        system += np.diag(case['compliance'][env].astype(float) / dt**2)
        rhs = -jac @ free[env]
        if warm is not None:
            old_segment, old_multiplier, old_dt = warm
            keep = active[env] & (old_segment[env] == segment[env])
            initial[env, keep] = old_multiplier[env, keep] * (dt / old_dt)**2
        solution = multiplier[env]
        solution[:] = initial[env]
        for _ in range(case['iterations']):
            for row in np.flatnonzero(active[env]):
                solution[row] = 0
                solution[row] = (rhs[row] - system[row] @ solution) / system[row, row]
        load = jac.T @ solution
        position[env] += inverse[env, :, None] * load
        fixed = ~moving[env]
        reaction[env, fixed] = -force[env, fixed] - load[fixed] / dt**2
    fields = free, position, (position - original) / dt, reaction
    return fields, segment, weights, effective, initial, active, multiplier


@pytest.mark.parametrize('count', [1, 7, 129])
def test_reference_shared_sweeps(dtype, count):
    case = _case(dtype, count)
    rng = np.random.default_rng(7705)
    for nodes in (case['pbd'], case['cable']):
        for field in (nodes.position, nodes.velocity, nodes.force):
            field[:] = rng.uniform(-.125, .125, field.shape)
    case.update(particle=np.array([0, 1, 0, 1]), constraint_valid=np.ones((count, 4), bool),
                compliance=np.tile(np.array([.125, .25, 0, .5], dtype), (count, 1)),
                arc_length=np.tile(np.array([3, 3.5, 5, 8.5], dtype), (count, 1)))
    case['arc_length'][:, 1] = rng.uniform(2.1, 3.9, count)
    case['arc_length'][:, 3] = rng.uniform(8.1, 8.9, count)
    reference = case.copy()
    warm = None
    ratios = []
    for frame, dt in enumerate([.5, .25, .5]):
        case['dt'] = reference['dt'] = dtype(dt)
        case['constraint_valid'][::3, 1] = frame != 1
        case['arc_length'][::2, 0] = [3, 5, 5.5][frame]
        case['arc_length'][1::2, 2] = [5, 6, 4][frame]
        for rounds in range(4):
            case['iterations'] = reference['iterations'] = rounds
            fields, segment, weights, effective, initial, active, multiplier = _reference(reference, warm)
            result = anchor.run(**case)
            np.testing.assert_array_equal(result.segment, segment)
            np.testing.assert_array_equal(result.history.valid, active)
            np.testing.assert_array_equal(result.history.multiplier[~active], 0)
            for actual, expected in ((result.weights, weights), (result.effective_inv_mass, effective),
                                     (result.initial_multiplier, initial), (result.history.multiplier, multiplier)):
                assert actual.dtype == dtype
                ratios.append(_reference_check(actual, expected))
            for index, expected in enumerate(fields):
                actual = np.concatenate((result.pbd[index], result.cable[index]), axis=1)
                assert actual.dtype == dtype
                ratios.append(_reference_check(actual, expected))
            for side, nodes in ((result.pbd, case['pbd']), (result.cable, case['cable'])):
                fixed = nodes.inv_mass == 0
                np.testing.assert_array_equal(side.position[fixed], nodes.position[fixed])
                np.testing.assert_array_equal(side.velocity[fixed], 0)
                np.testing.assert_array_equal(side.reaction[~fixed], 0)
                if not rounds:
                    np.testing.assert_array_equal(side.position, side.predicted_position)
        warm = segment, multiplier, dt
        case['history'] = result.history
        for name, section in [('pbd', slice(2)), ('cable', slice(2, None))]:
            side = getattr(result, name)
            case[name] = case[name]._replace(position=side.position, velocity=side.velocity)
            reference[name] = reference[name]._replace(position=fields[1][:, section], velocity=fields[2][:, section])


def test_reference_history_expiry(dtype):
    case = _case(dtype, 6)
    case['pbd'].position[:] = 1
    previous = anchor.run(**case).history
    case['material'][0, 1] = 5
    case['compliance'][1] = 0
    case['cable'].valid[2, 0] = False
    case['arc_length'][3] = 10
    case['pbd'].inv_mass[4] = case['cable'].inv_mass[4] = 0
    result = anchor.run(**case, history=previous)
    np.testing.assert_array_equal(result.initial_multiplier[:5], 0)
    np.testing.assert_array_equal(result.initial_multiplier[5], previous.multiplier[5])
    assert np.all(previous.multiplier != 0)
    fresh = _case(dtype, 6)
    restored = anchor.run(**fresh, history=result.history)
    np.testing.assert_array_equal(restored.initial_multiplier[:5], 0)
    fresh['particle'][0] = 1
    np.testing.assert_array_equal(anchor.run(**fresh, history=previous).initial_multiplier, 0)


def test_reference_empty(dtype):
    case = _case(dtype)
    case['particle'] = np.empty(0, int)
    for name in ('arc_length', 'compliance', 'constraint_valid'):
        case[name] = case[name][:, :0]
    case['cable'].velocity[:] = 1
    result = anchor.run(**case)
    assert result.history.multiplier.shape == (1, 0, 3)
    np.testing.assert_array_equal(result.cable.position[0, :, 0], [.5, .5, 0, .5])


def test_invalid_history(dtype):
    case = _case(dtype)
    history = anchor.run(**case).history
    for invalid in (history._replace(dt=0), history._replace(segment=np.zeros((2, 1), int)),
                    history._replace(multiplier=np.full((1, 1, 3), np.nan, dtype))):
        with pytest.raises(ValueError, match='history'):
            anchor.run(**case, history=invalid)


@pytest.mark.parametrize(('name', 'value'), [('dt', 0), ('dt', np.inf), ('iterations', -1), ('iterations', True),
                                             ('particle', np.array([-1])), ('material', [[2, 4, 3, 8]]),
                                             ('compliance', [[-.25]])])
def test_invalid(dtype, name, value):
    case = _case(dtype)
    case[name] = np.array(value, dtype) if isinstance(value, list) else value
    with pytest.raises(ValueError):
        anchor.run(**case)


def _kernel_check(actual, expected, case):
    from neuron_sim.coupling.deformable.pbd_cable_anchor import kernel as device

    ratios = []

    def compare(name, got, want, exact=False):
        assert got.shape == want.shape and got.dtype == want.dtype, name
        if want.dtype != np.float32 or exact is True:
            np.testing.assert_array_equal(got, want, strict=True, err_msg=name)
            return
        if exact is not False:
            assert got[exact].tobytes() == want[exact].tobytes(), name
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
        np.testing.assert_array_equal(np.isposinf(got), np.isposinf(want))
        np.testing.assert_array_equal(np.isneginf(got), np.isneginf(want))
        target = want.astype(np.float64)
        bound = 16 * np.finfo(np.float32).eps * (1 + abs(target))
        ratio = np.where(np.isfinite(target), abs(got.astype(float) - target) / bound, 0.)
        if ratio.size:
            index = np.unravel_index(ratio.argmax(), ratio.shape)
            assert ratio[index] <= 1, (name, index, got[index], want[index], ratio[index])
            ratios.append((float(ratio[index]), name, int(index[0])))

    assert actual._fields == expected._fields == device.BINDING.writes
    inactive = ~expected.history.valid
    for name in ('pbd', 'cable'):
        nodes = case[name]
        fixed = nodes.valid & (nodes.inv_mass == 0)
        silent = inactive.all(axis=1)[:, None]
        for field in getattr(expected, name)._fields:
            if field in ('predicted_position', 'position'):
                value = getattr(getattr(actual, name), field)
                assert value[fixed].tobytes() == nodes.position[fixed].tobytes()
            exact = ~nodes.valid | silent
            if field in ('velocity', 'reaction'):
                exact |= fixed if field == 'velocity' else ~fixed
            compare(name + '.' + field, getattr(getattr(actual, name), field), getattr(getattr(expected, name), field),
                    exact)
    for name in expected._fields[2:-1]:
        compare(name, getattr(actual, name), getattr(expected, name), inactive)
    for name in expected.history._fields:
        compare('history.' + name, getattr(actual.history, name), getattr(expected.history, name),
                inactive if name == 'multiplier' else True)
    assert actual.initial_multiplier[expected.initial_multiplier == 0].tobytes() == (
        expected.initial_multiplier[expected.initial_multiplier == 0].tobytes())


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def check(request, tmp_path):
    from nki import _config

    from neuron_sim.coupling.deformable.pbd_cable_anchor import kernel as device
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    kernels = {}
    launches = count()
    if request.param == 'trn2':
        compile_trn2 = compiled.namespace()['compile_trn2']

    def run(case, reference=None):
        expected = numpy_ref.run(**case)
        model, data = device.prepare(**case)
        if model not in kernels:
            kernels[model] = device.build(model)
        kernel = kernels[model]
        assert device.BINDING is numpy_ref.BINDING and kernel.reads == numpy_ref.BINDING.reads
        assert kernel.writes == numpy_ref.BINDING.writes and kernel.sbuf_peak <= _conv.CAPACITY
        calls = []

        def launch(*args):
            calls.append(kernel)
            if request.param == 'nki':
                outputs = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / str(next(launches))
                folder.mkdir()
                with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                    neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                report = segment_resources(folder)
                assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            for name, value in zip(kernel.output_names, outputs, strict=True):
                assert value.shape[:2] == (128, 1)
                assert value.dtype == (np.int32 if name in ('segment', 'active', 'particle') else np.float32)
                if name == 'active':
                    assert np.isin(value, (0, 1)).all()
            return outputs

        if request.param == 'nki':
            with _testing.simulator_only():
                result = device.execute(kernel, model, data, launch)
        else:
            result = device.execute(kernel, model, data, launch)
        assert len(calls) == (data.nenv + 127) // 128
        _kernel_check(result, expected, case)
        if reference is not None:
            expected = numpy_ref.run(**reference)
            _kernel_check(result, expected, case)
        return result, expected

    return run


@pytest.mark.simulator
@pytest.mark.parametrize('rounds', [0, 1, 2, 3])
def test_kernel_shared_sweeps(check, rounds):
    case = _shared(7, rounds)
    result, _ = check(case)
    assert result.history.valid.any() == bool(rounds)


def _shared(size, rounds):
    case = _case(np.float32, size)
    rng = np.random.default_rng(177)
    for nodes in (case['pbd'], case['cable']):
        for field in (nodes.position, nodes.velocity, nodes.force):
            field[:] = rng.uniform(-.125, .125, field.shape)
    case.update(particle=np.array([0, 1, 0, 1]), iterations=rounds, constraint_valid=np.ones((size, 4), bool),
                compliance=np.tile(np.array([.125, .25, 0, .5], np.float32), (size, 1)),
                arc_length=np.tile(np.array([3, 3.5, 5, 8.5], np.float32), (size, 1)))
    case['arc_length'][:, 1] = rng.uniform(2.1, 3.9, size)
    case['arc_length'][:, 3] = rng.uniform(8.1, 8.9, size)
    return case


@pytest.mark.simulator
def test_dynamic_tail(check):
    for size in (1, 7):
        check(_shared(size, 3))
    case = _shared(129, 3)
    reference = case.copy()
    for frame, step in enumerate((.5, .25, .5)):
        case['dt'] = reference['dt'] = np.float32(step)
        case['arc_length'][::2, 0] = (3, 5, 5.5)[frame]
        case['arc_length'][1::2, 2] = (5, 6, 4)[frame]
        case['constraint_valid'][::3, 1] = frame != 1
        case['cable'].inv_mass[::4, 1] = (3, 0, 1.25)[frame]
        case['pbd'].inv_mass[1::5, 1] = (0, .75, 0)[frame]
        case['cable'].valid[2::7, 3] = frame != 1
        result, expected = check(case, reference)
        assert result.segment[-1, 0] == (0, 1, 1)[frame]
        if frame == 1:
            np.testing.assert_array_equal(result.initial_multiplier[::2, 0], 0)
            assert np.any(result.initial_multiplier[1::2, 0])
        for data, output in ((case, result), (reference, expected)):
            data['history'] = output.history
            for name in ('pbd', 'cable'):
                side = getattr(output, name)
                data[name] = data[name]._replace(position=side.position, velocity=side.velocity)


@pytest.mark.simulator
@pytest.mark.parametrize('fixed', ['particle', 'left', 'right', 'all'])
def test_fixed(check, fixed):
    case = _case(np.float32)
    point, line = case['pbd'], case['cable']
    point.position[0, 0] = [1, -1, .5]
    point.force[:] = line.force[:] = .25
    point.velocity[:] = line.velocity[:] = 2
    if fixed in ('particle', 'all'):
        point.inv_mass[:] = 0
    if fixed in ('left', 'all'):
        line.inv_mass[:, 0] = 0
    if fixed in ('right', 'all'):
        line.inv_mass[:, 1] = 0
    result, _ = check(case)
    assert result.history.valid.item() == (fixed != 'all')


@pytest.mark.simulator
def test_address(check):
    case = _case(np.float32, 13)
    case['material'][4:8] = [[9, 8, 4, 2], [2, 4, 4, 8], [2, 4, 8, 8], [2, 2, 2, 2]]
    case['arc_length'][:, 0] = [2, 4, 9, 1, 7, 4, 8, 2, 10, 4, 6, 8, 1]
    case['cable'].valid[9:12, 2] = False
    case['material'][9:12, 2] = np.nan
    case['material'][12] = [4, 1, 0, -2]
    case['pbd'].inv_mass[12] = case['cable'].inv_mass[12] = 0
    case['pbd'].position[:, 0] = 1
    result, _ = check(case)
    np.testing.assert_array_equal(result.segment[:, 0], [0, 1, 2, -1, 1, 2, 1, -1, -1, -1, -1, -1, 1])


@pytest.mark.simulator
def test_kernel_history_expiry(check):
    case = _case(np.float32, 8)
    case['pbd'].position[:] = 1
    previous, _ = check(case)
    case['history'] = previous.history
    case['material'][0, 1] = 5
    case['compliance'][1] = 0
    case['cable'].valid[2, 0] = False
    case['arc_length'][3] = 5
    case['pbd'].inv_mass[4] = case['cable'].inv_mass[4] = 0
    case['constraint_valid'][5] = False
    case['history'].valid[6] = False
    case['history'].multiplier[6] = np.nan
    case['dt'] = np.float32(.25)
    result, _ = check(case)
    np.testing.assert_array_equal(result.initial_multiplier[:7], 0)
    np.testing.assert_array_equal(result.initial_multiplier[7], previous.history.multiplier[7] * .25)
    restored = _case(np.float32, 8)
    restored['history'] = result.history
    resumed, _ = check(restored)
    np.testing.assert_array_equal(resumed.initial_multiplier[:6], 0)
    assert np.any(resumed.initial_multiplier[6:])
    case['particle'][0] = 1
    result, _ = check(case)
    np.testing.assert_array_equal(result.initial_multiplier, 0)


@pytest.mark.simulator
def test_invalid_padding(check):
    case = _case(np.float32, 7)
    case['pbd'].valid[0, 0] = case['cable'].valid[1, 1] = False
    for nodes in (case['pbd'], case['cable']):
        for field in nodes[:-1]:
            field[~nodes.valid] = np.nan
    case['constraint_valid'][2] = False
    case['compliance'][2] = case['arc_length'][2] = np.nan
    case['pbd'].position[3:] = 1
    result, _ = check(case)
    np.testing.assert_array_equal(result.segment[:3], -1)


@pytest.mark.simulator
def test_kernel_empty(check):
    case = _case(np.float32)
    for name in ('particle', 'arc_length', 'compliance', 'constraint_valid'):
        case[name] = case[name][..., :0]
    case['cable'].velocity[:] = 1
    result, _ = check(case)
    assert result.history.multiplier.shape == (1, 0, 3)
