"""Analytic span equilibria and independent material-arc assembly.

Replay the same dynamic eyelet frames on both simulation levels.
"""

import math
from itertools import count
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.coupling.deformable.cloth_cable_eyelet.reference import cloth_cable_eyelet
from neuron_sim.coupling.deformable.cloth_cable_eyelet.reference import cloth_cable_eyelet as reference
from tests.chip.contact.test_broadphase import segment_resources
from tests.support import compiled as compile_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.fixture
def reference_single(dtype):
    return dict(cloth_position=np.array([[[2, 2, 0], [6, 2, 0], [2, 6, 0]]], dtype),
                cable_position=np.array([[[0, 0, 0], [1, 2, 0], [2, 3, 1], [4, 5, -1], [6, 0, 0]]], dtype),
                faces=[[0, 1, 2]], weights=[.25, .25, .5], rest_length=[.5, 1, 3, 1.5],
                coordinate=.25, stiffness=2)


def reference_check(actual, reference, scale=None):
    reference = np.asarray(reference, np.float64)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(reference) if scale is None else scale))
    ratio = np.max(abs(actual.astype(np.float64) - reference) / bound)
    assert ratio <= 1, (ratio, actual, reference)
    return ratio


@pytest.mark.parametrize('start, limit, final, tension', [
    (.25, np.inf, 3, [4, 4]), (5.75, np.inf, 3, [4, 4]),
    (.25, 0, .25, [9.5, 0]), (.25, 1.25, 1.5, [7, 1]), (5.75, .5, 5.25, [0, 8.5]),
])
def test_transfer(reference_single, start, limit, final, tension):
    result = cloth_cable_eyelet(**(reference_single | dict(coordinate=start, max_slip=limit)))
    np.testing.assert_array_equal(result.coordinate, final)
    np.testing.assert_array_equal(result.slip, final - start)
    np.testing.assert_array_equal(result.available, [[[final, 6 - final]]])
    np.testing.assert_array_equal(result.side_length, 5)
    np.testing.assert_array_equal(result.tension, [[tension]])
    left, right = tension
    load = np.array([.6 * (right - left), -.8 * (left + right), 0])
    reference_check(result.cloth.point_force, load)
    reference_check(result.cable.point_force, -load)
    reference_check(result.cloth.node_force, np.outer(reference_single['weights'], load))
    if final == 1.5:
        np.testing.assert_array_equal(result.segment, 2)
        np.testing.assert_array_equal(result.fraction, 0)


def test_crossing_replaces_stale_stencil(reference_single):
    result = cloth_cable_eyelet(**reference_single)
    np.testing.assert_array_equal(result.segment, 2)
    np.testing.assert_array_equal(result.fraction, .5)
    np.testing.assert_array_equal(result.cable.point_position, [[[3, 4, 0]]])
    expected = np.zeros_like(reference_single['cable_position'])
    expected[:, 2:4, 1] = 3.2
    reference_check(result.cable.node_force, expected)
    stale = np.roll(expected, -2, axis=1)
    np.testing.assert_array_equal(stale.sum(axis=1), expected.sum(axis=1))
    assert not np.array_equal(result.cable.node_force, stale)


def test_reverse_crossing_uses_committed_history(reference_single):
    first = cloth_cable_eyelet(**reference_single)
    reference_single['cloth_position'] -= [4, 4, 0]
    reference_single.update(coordinate=first.coordinate, max_slip=2.25)
    second = cloth_cable_eyelet(**reference_single)
    np.testing.assert_array_equal(first.coordinate, 3)
    np.testing.assert_array_equal(second.coordinate, .75)
    np.testing.assert_array_equal(second.slip, -2.25)
    np.testing.assert_array_equal(second.segment, 1)
    np.testing.assert_array_equal(second.fraction, .25)
    np.testing.assert_array_equal(second.tension, [[[.5, 3.5]]])
    np.testing.assert_array_equal(second.cable.node_force[0, :, 0], [0, -3, -1, 0, 0])
    np.testing.assert_array_equal(second.cable.node_force[0, :, 1:], 0)


@pytest.mark.parametrize('end', [0, 6])
def test_end_stop_and_support(reference_single, end):
    reference_single['cable_position'][0, -1, 0] = 8
    reference_single['cloth_position'] += [9 if end else -5, -4, 0]
    reference_single.update(coordinate=3, cable_fixed=[True, False, False, False, True],
                            cloth_fixed=[False, True, False])
    result = cloth_cable_eyelet(**reference_single)
    np.testing.assert_array_equal(result.coordinate, end)
    np.testing.assert_array_equal(result.slip, end - 3)
    np.testing.assert_array_equal(result.segment, 3 if end else 0)
    np.testing.assert_array_equal(result.fraction, int(bool(end)))
    np.testing.assert_array_equal(result.tension, [[[12, 8] if end else [4, 8]]])
    force = -20 if end else 12
    np.testing.assert_array_equal(result.cloth.point_force, [[[force, 0, 0]]])
    support = np.zeros_like(reference_single['cable_position'])
    support[0, -1 if end else 0, 0] = force
    np.testing.assert_array_equal(result.cable.node_force, -support)
    np.testing.assert_array_equal(result.cable.reaction, support)
    np.testing.assert_array_equal(result.cloth.reaction, [[[0, 0, 0], [-force / 4, 0, 0], [0, 0, 0]]])


@pytest.mark.parametrize('start, final', [(6.5, 6.5), (1, 5), (10, 7)])
def test_slack_plateau(reference_single, start, final):
    reference_single.update(rest_length=[1, 2, 6, 3], coordinate=start)
    result = cloth_cable_eyelet(**reference_single)
    np.testing.assert_array_equal(result.coordinate, final)
    np.testing.assert_array_equal(result.slip, final - start)
    for field in (result.tension, result.cloth.node_force, result.cable.node_force):
        np.testing.assert_array_equal(field, 0)


def test_collapsed_span_and_zero_stiffness(reference_single):
    reference_single['cloth_position'] -= [3, 4, 0]
    result = cloth_cable_eyelet(**reference_single, max_slip=0)
    np.testing.assert_array_equal(result.tension, [[[0, .5]]])
    np.testing.assert_array_equal(result.cloth.point_force, [[[.5, 0, 0]]])
    reference_single.update(stiffness=0)
    result = cloth_cable_eyelet(**reference_single)
    np.testing.assert_array_equal(result.slip, 0)
    np.testing.assert_array_equal(result.tension, 0)


def locate(rest, distance):
    for edge, size in enumerate(rest):
        if distance < size:
            return edge, distance / size
        distance -= size
    return len(rest) - 1, 1.


def reference_reference(cloth, cable, weights, faces, rest, previous, stiffness, limited):
    matrix = np.zeros((2, len(cloth)))
    for ring, face in enumerate(faces):
        matrix[ring, face] = weights[ring]
    points = matrix @ cloth
    path = [cable[0], *points, cable[-1]]
    spans = np.array([math.dist(path[index], path[index + 1]) for index in range(3)])
    total = math.fsum(rest)
    extension = (sum(spans) - total) / 3
    first, second = spans[0] - extension, total - spans[2] + extension
    if limited:
        assert first > previous[0] + .125
        first = previous[0] + .125
        second = total - (total - first - spans[1] + spans[2]) / 2
    arc = np.array([first, second - first, total - second])
    assert np.all(arc > 0) and np.all(spans > arc)
    tension = stiffness * (spans - arc)
    loads = []
    interp = np.zeros((2, len(cable)))
    indices, fractions = [], []
    for ring, distance in enumerate([first, second]):
        left = (path[ring] - points[ring]) * (tension[ring] / spans[ring])
        right = (path[ring + 2] - points[ring]) * (tension[ring + 1] / spans[ring + 1])
        loads.append(left + right)
        edge, fraction = locate(rest, distance)
        indices.append(edge)
        fractions.append(fraction)
        interp[ring, edge:edge + 2] = [1 - fraction, fraction]
    return dict(coordinate=[first, second], slip=[first, second] - previous, segment=indices, fraction=fractions,
                side_length=[spans[:2], spans[1:]], available=[arc[:2], arc[1:]], tension=[tension[:2], tension[1:]],
                cloth=(points, np.array(loads), matrix.T @ loads),
                cable=(interp @ cable, -np.array(loads), -interp.T @ loads))


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_moving_frames(dtype, count):
    rng = np.random.default_rng(2501)
    cloth = np.array([[0, 2, 0], [3, 2, 0], [3, 3, 1], [6, 3, 0]])
    cable = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 1], [4, 3, 0], [6, 0, 0]])
    cloth = (cloth + rng.uniform(-.15, .15, (count, 4, 3))).astype(dtype)
    cable = (cable + rng.uniform(-.1, .1, (count, 5, 3))).astype(dtype)
    faces = [[0, 1, 2], [1, 2, 3]]
    weights = np.array([[.5, .25, .25], [.25, .25, .5]], dtype)
    rest = np.array([.625, .625, 3, .75], dtype)
    previous = np.tile(np.array([.25, 4.75], dtype), (count, 1))
    spring = rng.uniform(.6, 1.4, (count, 1)).astype(dtype)
    fixed = np.arange(count)[:, None] % 3 == np.arange(5) % 3
    ratios = []
    for frame in range(2):
        limited = (np.arange(count) % 2 == 0) & (frame == 0)
        limit = np.full((count, 2), np.inf, dtype)
        limit[limited, 0] = .125
        expected = [reference_reference(cloth[env].astype(float), cable[env].astype(float), weights, faces,
                                        rest.astype(float), previous[env].astype(float), float(spring[env, 0]),
                                        limited[env]) for env in range(count)]
        result = cloth_cable_eyelet(cloth, cable, faces, weights, rest, previous, spring, max_slip=limit,
                                    cloth_fixed=fixed[:, :4], cable_fixed=fixed)
        for field, actual in result._asdict().items():
            values = [row[field] for row in expected]
            if field == 'segment':
                assert actual.dtype.kind in 'iu'
                np.testing.assert_array_equal(actual, values)
            elif field in ('cloth', 'cable'):
                for data, target in zip(actual[:3], zip(*values, strict=True), strict=True):
                    assert data.dtype == dtype
                    ratios.append(reference_check(data, target))
                mask = fixed[:, :actual.node_force.shape[1], None]
                np.testing.assert_array_equal(actual.reaction, np.where(mask, -actual.node_force, 0))
                ratios.append(reference_check(actual.reaction,
                                              np.where(mask, -np.array([row[2] for row in values]), 0)))
            else:
                assert actual.dtype == dtype
                ratios.append(reference_check(actual, values))
        np.testing.assert_array_equal(result.available[:, 0, 1], result.available[:, 1, 0])
        np.testing.assert_array_equal(result.tension[:, 0, 1], result.tension[:, 1, 0])
        ratios.append(reference_check(result.available[:, 0].sum(axis=1) + result.available[:, 1, 1], 5))
        balance = result.cloth.node_force.sum(axis=1) + result.cable.node_force.sum(axis=1)
        scale = np.array([abs(row['cloth'][2]).sum(0) + abs(row['cable'][2]).sum(0) for row in expected])
        ratios.append(reference_check(balance, 0, scale))
        previous = result.coordinate.copy()
        cloth[:, 0] += [.25, -.5, .125]
        cloth[:, 3] += [-.25, .375, -.125]
        cable[:, -1, 2] += .5


def test_empty(reference_single):
    reference_single.update(faces=np.empty((0, 3), int))
    result = cloth_cable_eyelet(**reference_single)
    assert result.coordinate.shape == (1, 0)
    assert result.tension.shape == (1, 0, 2)
    np.testing.assert_array_equal(result.cloth.node_force, 0)
    np.testing.assert_array_equal(result.cable.node_force, 0)


@pytest.mark.parametrize('invalid', [dict(coordinate=7), dict(rest_length=[1, 0, 2, 3]), dict(max_slip=-1),
                                     dict(faces=[[0, 1, 2]] * 2, coordinate=[2, 1]), dict(weights=[0, 0, .5]),
                                     dict(faces=[[0, 2, 2]]), dict(stiffness=np.nan), dict(iterations=0)])
def test_invalid_input(reference_single, invalid):
    with pytest.raises(ValueError):
        cloth_cable_eyelet(**(reference_single | invalid))


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path):
    from nki import _config

    from neuron_sim.coupling.deformable.cloth_cable_eyelet import kernel as eye
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    launches = count()

    def run(kernel, data):
        assert kernel.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            with _testing.simulator_only():
                return eye.result(kernel.simulate(data))
        compile_trn2 = compile_support.namespace()['compile_trn2']

        def compiled(*batch):
            folder = tmp_path / str(next(launches))
            folder.mkdir()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compile_trn2(kernel.function, *batch, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            report = segment_resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert report['instructions']['DMA'] == kernel.instructions['DMA']
            for name, tile in zip(kernel.output_names, outputs, strict=True):
                assert tile.dtype == getattr(data, name).dtype
            return outputs

        with patch.object(kernel, 'simulate_batch', compiled):
            return eye.result(kernel.simulate(data))

    return run


def kernel_single(count):
    cloth = np.array([[2, 2, 0], [6, 2, 0], [2, 6, 0]], np.float32)
    cable = np.array([[0, 0, 0], [1, 2, 0], [2, 3, 1], [4, 5, -1], [6, 0, 0]], np.float32)
    return dict(cloth_position=np.tile(cloth, (count, 1, 1)), cable_position=np.tile(cable, (count, 1, 1)),
                faces=[[0, 1, 2]], weights=[.25, .25, .5], rest_length=[.5, 1, 3, 1.5], coordinate=.25, stiffness=2)


def multiple(count):
    rng = np.random.default_rng(2501)
    cloth = np.array([[0, 2, 0], [3, 2, 0], [3, 3, 1], [6, 3, 0]])
    cable = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 1], [4, 3, 0], [6, 0, 0]])
    fixed = np.arange(count)[:, None] % 3 == np.arange(5) % 3
    return dict(cloth_position=(cloth + rng.uniform(-.15, .15, (count, 4, 3))).astype(np.float32),
                cable_position=(cable + rng.uniform(-.1, .1, (count, 5, 3))).astype(np.float32),
                faces=[[0, 1, 2], [1, 2, 3]], weights=[[.5, .25, .25], [.25, .25, .5]],
                rest_length=[.625, .625, 3, .75], coordinate=[.25, 4.75],
                stiffness=rng.uniform(.6, 1.4, (count, 1)).astype(np.float32),
                cloth_fixed=fixed[:, :4], cable_fixed=fixed)


def kernel_check(actual, data, faces, iterations=32):
    from neuron_sim.coupling.deformable.cloth_cable_eyelet import kernel as eye

    ratios = []

    def compare(name, got, want, scale=None):
        assert got.dtype == np.float32 and got.shape == want.shape
        if not got.size:
            return
        target = want.astype(np.float64)
        bound = 16 * np.finfo(np.float32).eps * (1 + (abs(target) if scale is None else scale))
        ratio = abs(got.astype(np.float64) - target) / bound
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[worst] <= 1, (name, worst, ratio[worst], got[worst], want[worst])
        ratios.append((ratio[worst], name, int(rows[worst[0]])))

    for enabled in np.unique(data.active, axis=0):
        rows = np.flatnonzero((data.active == enabled).all(axis=1))
        initial = data.coordinate[rows][:, enabled]
        spring = data.stiffness[rows]
        expected = reference(data.cloth_position[rows], data.cable_position[rows], np.asarray(faces)[enabled],
                             data.weights[rows][:, enabled], data.rest_length[0], initial, spring,
                             max_slip=data.max_slip[rows][:, enabled], cloth_fixed=data.cloth_fixed[rows],
                             cable_fixed=data.cable_fixed[rows], iterations=iterations)
        scales = {'slip': abs(initial) + abs(expected.coordinate),
                  'tension': spring[..., None] * (expected.side_length + expected.available)}
        for name in eye.BINDING.writes[:7]:
            value = getattr(actual, name)[rows]
            np.testing.assert_array_equal(value[:, ~enabled], 0)
            if name == 'segment':
                assert value.dtype == np.int32
                np.testing.assert_array_equal(value[:, enabled], expected.segment)
            else:
                compare(name, value[:, enabled], getattr(expected, name), scales.get(name))
        for side in ('cloth', 'cable'):
            output = getattr(actual, side)
            target = getattr(expected, side)
            for name in output._fields:
                value = getattr(output, name)[rows]
                if name.startswith('point'):
                    np.testing.assert_array_equal(value[:, ~enabled], 0)
                    value = value[:, enabled]
                compare(side + '.' + name, value, getattr(target, name))
            fixed = getattr(data, side + '_fixed')[rows, :, None]
            np.testing.assert_array_equal(output.reaction[rows], np.where(fixed, -output.node_force[rows], 0))
        if not enabled.any():
            for side in actual.cloth, actual.cable:
                np.testing.assert_array_equal(side.node_force[rows], 0)
    np.testing.assert_array_equal(actual.cable.point_force, -actual.cloth.point_force)


@pytest.mark.simulator
@pytest.mark.parametrize('start,count', [(.25, 1), (5.75, 7)])
def test_crossing_rejects_old_segment(launch, start, count):
    from neuron_sim.coupling.deformable.cloth_cable_eyelet import kernel as eye

    args = kernel_single(count) | dict(coordinate=start)
    data = eye.prepare(**args)
    actual = launch(eye.build(3, 5, args['faces']), data)
    kernel_check(actual, data, args['faces'])
    np.testing.assert_array_equal(actual.segment, 2)
    np.testing.assert_array_equal(actual.cable.node_force[:, [0, 1, 4]], 0)
    assert (actual.cable.node_force[:, 2:4, 1] > 0).all()
    stale = np.searchsorted(np.cumsum(args['rest_length'])[:-1], data.coordinate, side='right').astype(np.int32)
    with pytest.raises(AssertionError):
        kernel_check(actual._replace(segment=stale), data, args['faces'])
    misplaced = np.roll(actual.cable.node_force, int(stale[0, 0]) - 2, axis=1)
    np.testing.assert_array_equal(misplaced.sum(axis=1), actual.cable.node_force.sum(axis=1))
    with pytest.raises(AssertionError, match='cable.node_force'):
        kernel_check(actual._replace(cable=actual.cable._replace(node_force=misplaced)), data, args['faces'])


@pytest.mark.simulator
def test_stops_knots_and_endpoints(launch):
    from neuron_sim.coupling.deformable.cloth_cable_eyelet import kernel as eye

    args = kernel_single(129)
    start = np.resize([.25, 5.75, .5, 0., 6., 4.5], (129, 1))
    limit = np.resize([1.25, .5, 0., 0., 0., 0.], (129, 1))
    start[-1], limit[-1] = 5.75, 1.25
    data = eye.prepare(**args | dict(coordinate=start, max_slip=limit, cable_fixed=True))
    actual = launch(eye.build(3, 5, args['faces']), data)
    kernel_check(actual, data, args['faces'])
    np.testing.assert_array_equal(actual.coordinate[limit == 0], start[limit == 0])
    np.testing.assert_array_equal(actual.segment[:6, 0], [2, 3, 1, 0, 3, 3])
    np.testing.assert_array_equal(actual.fraction[:6, 0][[0, 2, 3, 4, 5]], [0, 0, 0, 1, 0])
    assert actual.coordinate[-1, 0] == 4.5


@pytest.mark.simulator
def test_reverse_across_three_edges(launch):
    from neuron_sim.coupling.deformable.cloth_cable_eyelet import kernel as eye

    args = kernel_single(1)
    kernel = eye.build(3, 5, args['faces'])
    args['cloth_position'][:] = [[7, 0, 0], [7, 1, 0], [-1, 0, 0]]
    args.update(weights=[1, 0, 0], max_slip=5.5)
    first = eye.prepare(**args)
    previous = launch(kernel, first)
    kernel_check(previous, first, args['faces'])
    assert previous.segment.item() == 3 and previous.coordinate.item() == 5.75
    args.update(weights=[0, 0, 1], coordinate=previous.coordinate, rest_length=[.75, .75, 3, 1.5])
    args['cable_position'][0, 1] = [2, 0, -2]
    second = eye.prepare(**args)
    actual = launch(kernel, second)
    kernel_check(actual, second, args['faces'])
    assert actual.segment.item() == 0 and actual.slip.item() == -5.5
    np.testing.assert_array_equal(actual.cable.node_force[:, 2:], 0)
    assert (actual.cable.node_force[0, :2, 0] < 0).all()


@pytest.mark.simulator
def test_slack_collapsed_and_disabled_spring(launch):
    from neuron_sim.coupling.deformable.cloth_cable_eyelet import kernel as eye

    args = kernel_single(7)
    args['cloth_position'][:4] -= [3, 4, 0]
    args['cable_position'][:3, -1] = [2, 0, 0]
    args.update(coordinate=np.array([.25, 3, 5.75, .25, .25, 2, 5.75])[:, None],
                max_slip=np.array([np.inf, np.inf, np.inf, 0, 1, np.inf, .5])[:, None],
                stiffness=np.array([2, 2, 2, 2, 0, 0, 0])[:, None])
    data = eye.prepare(**args)
    actual = launch(eye.build(3, 5, args['faces']), data)
    kernel_check(actual, data, args['faces'])
    np.testing.assert_array_equal(actual.coordinate[:3, 0], [.25, 3, 4])
    np.testing.assert_array_equal(actual.tension[[0, 1, 2, 4, 5, 6]], 0)
    np.testing.assert_array_equal(actual.slip[4:], 0)
    np.testing.assert_array_equal(actual.cloth.point_force[3, 0], [.5, 0, 0])


@pytest.mark.simulator
def test_shared_nodes_moving_history(launch):
    from neuron_sim.coupling.deformable.cloth_cable_eyelet import kernel as eye

    args = multiple(129)
    kernel = eye.build(4, 5, args['faces'])
    limit = np.full((129, 2), np.inf, np.float32)
    limit[::2, 0] = .125
    first = eye.prepare(**args, max_slip=limit)
    previous = launch(kernel, first)
    kernel_check(previous, first, args['faces'])
    args['cloth_position'][:, 0] += [.25, -.5, .125]
    args['cloth_position'][:, 3] += [-.25, .375, -.125]
    args['cable_position'][:, -1, 2] += .5
    args['cable_position'][-1, 2] += [.5, -.25, .125]
    limit[::2, 0] = np.inf
    limit[1::2, 1] = 0
    args.update(coordinate=previous.coordinate, max_slip=limit)
    second = eye.prepare(**args)
    actual = launch(kernel, second)
    kernel_check(actual, second, args['faces'])
    np.testing.assert_array_equal(actual.coordinate[1::2, 1], previous.coordinate[1::2, 1])
    np.testing.assert_array_equal(actual.tension[:, 0, 1], actual.tension[:, 1, 0])
    assert (actual.segment[::2, 0] > previous.segment[::2, 0]).all()


@pytest.mark.simulator
@pytest.mark.parametrize('travel', [0., np.inf])
def test_two_rings_one_edge(launch, travel):
    from neuron_sim.coupling.deformable.cloth_cable_eyelet import kernel as eye

    args = multiple(7)
    args.update(cable_position=args['cable_position'][:, [0, -1]], cable_fixed=args['cable_fixed'][:, [0, -1]],
                rest_length=[5.], max_slip=travel)
    data = eye.prepare(**args)
    actual = launch(eye.build(4, 2, args['faces'], G=2), data)
    kernel_check(actual, data, args['faces'])
    np.testing.assert_array_equal(actual.segment, 0)
    assert actual.cable.node_force[:, 0].any() and actual.cable.node_force[:, 1].any()
    if travel == 0:
        np.testing.assert_array_equal(actual.coordinate, data.coordinate)
    else:
        assert (actual.slip[:, 0] > 0).all() and (actual.slip[:, 1] < 0).all()


@pytest.mark.simulator
def test_deactivated_slots_clear_and_bridge(launch):
    from neuron_sim.coupling.deformable.cloth_cable_eyelet import kernel as eye

    args = multiple(7)
    args.update(faces=[[0, 1, 2], [0, 2, 3], [1, 2, 3]], coordinate=[.25, 2, 4.75],
                weights=[[.5, .25, .25], [.125, .625, .25], [.25, .25, .5]])
    kernel = eye.build(4, 5, args['faces'], iterations=3)
    data = eye.prepare(**args)
    previous = launch(kernel, data)
    kernel_check(previous, data, args['faces'], 3)
    active = np.arange(7)[:, None] & (1 << np.arange(3)) != 0
    args.update(active=active, coordinate=previous.coordinate)
    data = eye.prepare(**args)
    actual = launch(kernel, data)
    kernel_check(actual, data, args['faces'], 3)
    assert previous.tension[0].any() and not actual.tension[0].any()
    np.testing.assert_array_equal(actual.available[5, 0, 1], actual.available[5, 2, 0])


@pytest.mark.simulator
def test_empty_path(launch):
    from neuron_sim.coupling.deformable.cloth_cable_eyelet import kernel as eye

    args = kernel_single(1) | dict(faces=np.empty((0, 3), np.int32))
    data = eye.prepare(**args)
    actual = launch(eye.build(3, 5, args['faces']), data)
    kernel_check(actual, data, args['faces'])
    assert actual.tension.shape == (1, 0, 2)
