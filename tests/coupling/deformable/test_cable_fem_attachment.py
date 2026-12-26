"""Closed-form checks for material attachments and support budgets.

Replay material addressing, triangle deformation and shared loads at both levels.
"""

import inspect
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal as exact

from neuron_sim.coupling.deformable.cable_fem_attachment import static as ports
from neuron_sim.coupling.deformable.cable_fem_attachment import reference as attachment
from neuron_sim.coupling.deformable.cable_fem_attachment import reference as numpy_ref
from tests.chip.contact.test_broadphase import segment_resources
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def single(dtype):
    return dict(
        cable_position=np.array([[[0, 0, 0], [4, 0, 0]]], dtype),
        cable_velocity=np.array([[[1, 0, 0], [1, 4, 0]]], dtype),
        cable_inv_mass=[2, 1], cable_fixed=[False, True],
        fem_position=np.array([[[0, 0, 2], [4, 0, 2], [0, 4, 2]]], dtype),
        fem_velocity=np.array([[[0, 0, 0], [0, 4, 0], [0, 0, 4]]], dtype),
        fem_inv_mass=[0, 1, 2], fem_fixed=False,
        rest_length=[8], arc_length=2, faces=[[0, 1, 2]], weights=[.25, .25, .5],
        stiffness=3, damping=2, dt=.25,
    )


def test_binding():
    assert attachment.BINDING is ports.BINDING
    assert ports.BINDING.segment == 'cable_fem_attachment'
    assert ports.STAGES == ()
    assert ports.BINDING.reads == tuple(inspect.signature(attachment.run).parameters)
    assert ports.BINDING.writes == attachment.CableFemAttachment._fields


def test_single(dtype):
    result = attachment.run(**single(dtype))
    assert result.valid.dtype == np.bool_ and result.segment.dtype == np.int32
    for field in result[2:]:
        assert field.dtype == dtype
    exact(result.valid, [[True]])
    exact(result.segment, [[0]])
    exact(result.cable_weights, [[[.75, .25]]])
    exact(result.cable_anchor, [[[1, 0, 0]]])
    exact(result.fem_anchor, [[[1, 2, 2]]])
    exact(result.cable_anchor_velocity, [[[1, 1, 0]]])
    exact(result.fem_anchor_velocity, [[[0, 1, 2]]])
    exact(result.relative_position, [[[0, 2, 2]]])
    exact(result.relative_velocity, [[[-1, 0, 2]]])
    exact(result.link_force, [[[-2, 6, 10]]])
    exact(result.cable_moment, [[[0, -10, 6]]])
    exact(result.fem_moment, [[[-8, 14, -10]]])
    exact(result.cable_force, [[[-1.5, 4.5, 7.5], [-.5, 1.5, 2.5]]])
    exact(result.fem_force, [[[.5, -1.5, -2.5], [.5, -1.5, -2.5], [1, -3, -5]]])
    exact(result.cable_reaction, [[[0, 0, 0], [.5, -1.5, -2.5]]])
    exact(result.fem_reaction, [[[-.5, 1.5, 2.5], [0, 0, 0], [0, 0, 0]]])
    exact(result.cable_velocity, [[[.25, 2.25, 3.75], [1, 4, 0]]])
    exact(result.fem_velocity, [[[0, 0, 0], [.125, 3.625, -.625], [.5, -1.5, 1.5]]])


def test_translation(dtype):
    data = single(dtype)
    shift = np.array([4, -2, 3], dtype)
    drift = np.array([-1, 2, 0], dtype)
    for side in ('cable', 'fem'):
        data[side + '_position'] += shift
        data[side + '_velocity'] += drift
    result = attachment.run(**data)
    force = np.array([-2, 6, 10], dtype)
    exact(result.link_force[0, 0], force)
    exact(result.cable_moment[0, 0], np.cross([5, -2, 3], force))
    exact(result.fem_moment[0, 0], np.cross([5, 0, 5], -force))
    exact(result.cable_velocity[0, 0], drift + [.25, 2.25, 3.75])
    exact(result.fem_velocity[0, 2], drift + [.5, -1.5, 1.5])


def test_knots_and_collapsed_geometry(dtype):
    data = single(dtype)
    position = np.zeros((1, 6, 3), dtype)
    position[0, :, 0] = [99, 3, 11, 5, 5, -99]
    velocity = np.zeros_like(position)
    velocity[0, :, 1] = [99, 0, 8, 12, 16, -99]
    data.update(cable_position=position, cable_velocity=velocity, cable_fixed=False, cable_inv_mass=1,
                rest_length=[0, 2, 0, 4, 0], arc_length=[-1, 0, 1, 2, 5, 6, 7], faces=[[0, 1, 2]] * 7)
    result = attachment.run(**data)
    exact(result.segment, [[-1, 1, 1, 3, 3, 3, -1]])
    exact(result.valid, [[False, True, True, True, True, True, False]])
    exact(result.cable_weights[0], [[0, 0], [1, 0], [.5, .5], [1, 0], [.25, .75], [0, 1], [0, 0]])
    exact(result.cable_anchor[0, :, 0], [0, 3, 7, 5, 5, 5, 0])
    exact(result.cable_anchor_velocity[0, :, 1], [0, 0, 4, 12, 15, 16, 0])


@pytest.mark.parametrize('change', [dict(rest_length=[0]), dict(active=False), dict(arc_length=np.nan),
                                    dict(faces=[[-1, 1, 2]]), dict(faces=[[0, 1, 3]]), dict(faces=[[1, 1, 2]]),
                                    dict(weights=[-.25, .25, 1]), dict(weights=[0, 0, .5]),
                                    dict(stiffness=-1), dict(damping=np.nan)])
def test_invalid_link(dtype, change):
    data = single(dtype) | change
    result = attachment.run(**data)
    exact(result.valid, False)
    exact(result.segment, -1)
    for field in result[2:-2]:
        exact(field, 0)
    exact(result.cable_velocity, data['cable_velocity'])
    exact(result.fem_velocity, data['fem_velocity'])


def test_reference_empty(dtype):
    data = single(dtype) | dict(faces=np.empty((0, 3), np.int32))
    result = attachment.run(**data)
    assert result.link_force.shape == (1, 0, 3)
    exact(result.cable_force, 0)
    exact(result.fem_force, 0)
    exact(result.cable_velocity, data['cable_velocity'])
    exact(result.fem_velocity, data['fem_velocity'])


def test_zero_step_and_degenerate_neighbor(dtype):
    data = single(dtype)
    data['fem_position'] = np.concatenate((data['fem_position'], np.array([[[8, 0, 2]]], dtype)), axis=1)
    data['fem_velocity'] = np.concatenate((data['fem_velocity'], np.zeros((1, 1, 3), dtype)), axis=1)
    data.update(dt=0, fem_inv_mass=1, faces=[[0, 1, 3], [0, 1, 2], [-1, 9, 0]],
                active=[True, True, False], stiffness=[1, 3, np.nan])
    result = attachment.run(**data)
    exact(result.valid, [[False, True, False]])
    exact(result.link_force, [[[0, 0, 0], [-2, 6, 10], [0, 0, 0]]])
    exact(result.fem_force.sum(1), [[2, -6, -10]])
    exact(result.cable_velocity, data['cable_velocity'])
    exact(result.fem_velocity, data['fem_velocity'])


def test_rest_and_free_translation(dtype):
    data = single(dtype)
    data['cable_position'] += np.array([0, 2, 2], dtype)
    data['cable_velocity'][:] = data['fem_velocity'][:] = [2, -3, 1]
    result = attachment.run(**data)
    exact(result.valid, True)
    for field in result[7:-2]:
        exact(field, 0)
    exact(result.cable_velocity, data['cable_velocity'])
    exact(result.fem_velocity, data['fem_velocity'])


def test_cross_span_and_reopen(dtype):
    data = single(dtype)
    cable = np.array([[0, 0, 0], [4, 0, 0], [4, 8, 0]], dtype)
    data.update(cable_position=np.stack([cable, cable]), cable_velocity=np.zeros((2, 3, 3), dtype),
                rest_length=[8, 2], cable_inv_mass=1, cable_fixed=False, damping=0,
                fem_position=data['fem_position'].repeat(2, axis=0), fem_velocity=np.zeros((2, 3, 3), dtype))
    data['fem_position'][1, 2] = [8, 0, 2]
    first = attachment.run(**data)
    exact(first.segment, [[0], [-1]])
    exact(first.link_force[:, 0], [[0, 6, 6], [0, 0, 0]])
    exact(first.cable_force[1], 0)
    exact(first.fem_force[1], 0)
    data.update(arc_length=[[9], [8]], cable_velocity=first.cable_velocity, fem_velocity=first.fem_velocity)
    data['fem_position'][1, 2] = [2, 2, 4]
    second = attachment.run(**data)
    exact(second.segment, [[1], [1]])
    exact(second.cable_anchor[:, 0], [[4, 4, 0], [4, 0, 0]])
    exact(second.fem_anchor[:, 0], [[1, 2, 2], [2, 1, 3]])
    exact(second.link_force[:, 0], [[-9, -6, 6], [-6, 3, 9]])
    exact(second.cable_moment + second.fem_moment, 0)
    exact(second.cable_force[:, 0], 0)


@pytest.mark.parametrize('change', [dict(rest_length=[-1]), dict(dt=np.inf), dict(fem_inv_mass=-1)])
def test_model_errors(dtype, change):
    with pytest.raises(ValueError, match='nonnegative'):
        attachment.run(**(single(dtype) | change))


@pytest.mark.parametrize('count', [1, 7, 129])
def test_two_steps(dtype, count):
    rng = np.random.default_rng(6601)
    odd = np.arange(count) % 2 == 1
    length = np.where(odd[:, None], [2, 1, 3], [1, 2, 3])
    data = dict(rest_length=length, arc_length=[.5, 1.5, 2.5, 4],
                faces=[[0, 1, 2], [1, 3, 2], [2, 0, 3], [0, 1, 2]],
                weights=np.array([[.2, .3, .5], [.6, .1, .3], [.25, .5, .25], [.5, 0, .5]], dtype),
                stiffness=rng.uniform(.1, 2, (count, 4)).astype(dtype),
                damping=rng.uniform(0, 1, (count, 4)).astype(dtype),
                dt=rng.uniform(.01, .1, (count, 1)).astype(dtype))
    cable = np.empty((count, 4, 4))
    cable[odd] = [[.75, .25, 0, 0], [.25, .75, 0, 0], [0, .5, .5, 0], [0, 0, 2/3, 1/3]]
    cable[~odd] = [[.5, .5, 0, 0], [0, .75, .25, 0], [0, .25, .75, 0], [0, 0, 2/3, 1/3]]
    fem = np.zeros((4, 4))
    for row, face in enumerate(data['faces']):
        fem[row, face] = data['weights'][row]
    segment = np.where(odd[:, None], [0, 0, 1, 2], [0, 1, 1, 2])
    sides = {'cable': cable, 'fem': fem}
    for side in sides:
        for field in ('position', 'velocity'):
            data[side + '_' + field] = rng.uniform(-1, 1, (count, 4, 3)).astype(dtype)
        data[side + '_inv_mass'] = rng.uniform(.5, 1.5, (count, 4)).astype(dtype)
        data[side + '_inv_mass'][odd, 2] = 0
        data[side + '_fixed'] = rng.random((count, 4)) < .25

    maximum = {}

    def check(name, actual, expected, scale=None):
        if scale is None or dtype == np.float64:
            scale = abs(expected)
        bound = 16 * np.finfo(dtype).eps * (1 + scale)
        ratio = np.max(abs(actual.astype(np.float64) - expected) / bound)
        assert ratio <= 1, (name, ratio)
        maximum[name] = max(maximum.get(name, 0), float(ratio))

    for _ in range(2):
        inputs = {key: np.asarray(value, np.float64) for key, value in data.items()}
        result = attachment.run(**data)
        exact(result.valid, True)
        exact(result.segment, segment)
        indices = segment[..., None] + np.arange(2)
        check('basis', result.cable_weights, np.take_along_axis(cable, indices, axis=2))
        points = {}
        for field, suffix in [('position', '_anchor'), ('velocity', '_anchor_velocity')]:
            for side, matrix in sides.items():
                points[side + suffix] = matrix @ inputs[side + '_' + field]
                check(side + suffix, getattr(result, side + suffix), points[side + suffix])
            name = 'relative_' + field
            first, second = points['cable' + suffix], points['fem' + suffix]
            inputs[name] = second - first
            check(name, getattr(result, name), inputs[name], abs(first) + abs(second))
        elastic = inputs['stiffness'][..., None] * inputs['relative_position']
        viscous = inputs['damping'][..., None] * inputs['relative_velocity']
        load = elastic + viscous
        check('link_force', result.link_force, load, abs(elastic) + abs(viscous))
        couple = -np.cross(inputs['relative_position'], viscous)
        check('couple', result.cable_moment.astype(float) + result.fem_moment, couple,
              abs(np.cross(points['cable_anchor'], load)) + abs(np.cross(points['fem_anchor'], load)))
        for side, matrix in sides.items():
            position = inputs[side + '_position']
            velocity = inputs[side + '_velocity']
            inverse = inputs[side + '_inv_mass']
            held = data[side + '_fixed'] | (inverse == 0)
            applied = load if side == 'cable' else -load
            moment = np.cross(points[side + '_anchor'], applied)
            check(side + '_moment', getattr(result, side + '_moment'), moment)
            total = matrix.swapaxes(-1, -2) @ applied
            scale = matrix.swapaxes(-1, -2) @ abs(applied)
            reaction = np.where(held[..., None], -total, 0)
            force = getattr(result, side + '_force')
            support = getattr(result, side + '_reaction')
            check(side + '_force', force, total, scale)
            check(side + '_reaction', support, reaction, scale)
            exact(support[~held], 0)
            exact(support[held], -force[held])
            check('resultant', force.astype(float).sum(1), applied.sum(1), abs(applied).sum(1))
            check('nodal_moment', np.cross(position, force.astype(float)).sum(1), moment.sum(1), abs(moment).sum(1))
            expected = velocity + inputs['dt'][..., None] * inverse[..., None] * (total + reaction)
            updated = getattr(result, side + '_velocity')
            check(side + '_velocity', updated, expected)
            exact(updated[held], velocity[held])
            exact(data[side + '_velocity'], velocity)
            exact(data[side + '_position'], position)
            data[side + '_velocity'] = updated
            data[side + '_position'] += data['dt'][..., None] * np.where(held[..., None], 0, updated)


CASES = ('start', 'right_knot', 'end', 'backward', 'forward', 'leading_zero', 'trailing_zero',
         'all_zero', 'outside', 'collapsed_cable', 'collinear', 'reopened', 'shared', 'fixed',
         'zero_mass', 'disabled', 'bad_face', 'bad_weights', 'bad_coefficients', 'zero_dt',
         'damping_only', 'spring_only', 'all_disabled', 'nonfinite', 'tail')


def frames(count):
    from neuron_sim.coupling.deformable.cable_fem_attachment import kernel as attachment

    rng = np.random.default_rng(166 + count)

    def rows(values, dtype=np.float32):
        return np.broadcast_to(np.asarray(values, dtype), (count, *np.shape(values))).copy()

    cable = rows([[0, 0, 0], [1, 0, 0], [2, 1, 0], [3, 1, 0], [4, 0, 0]])
    fem = rows([[0, 0, 1], [2, 0, 1], [0, 2, 1], [2, 2, 1]])
    fem[:, 3, 2] += rng.uniform(-.4, .4, count)
    speed = rng.uniform(-1, 1, cable.shape).astype(np.float32)
    motion = rng.uniform(-1, 1, fem.shape).astype(np.float32)
    arc = rng.uniform(0, 4, (count, 3)).astype(np.float32)
    length = rows([1, 0, 1.75, 1.25])
    faces = rows([[0, 1, 2], [1, 3, 2], [2, 0, 1]], np.int32)
    faces[1::2] = faces[1::2, :, ::-1].copy()
    weights = rows([[.2, .3, .5], [.25, .25, .5], [.1, .6, .3]])
    active = rows([True] * 3, bool)
    spring, drag, dt = rows([1.5, 2, .75]), rows([.5, .25, .375]), rows([.125])
    cable_mass, fem_mass = rows([1, .5, 1, 2, 1]), rows([.25, 1, 1, 2])
    cable_fixed, fem_fixed = rows([False] * 5, bool), rows([False] * 4, bool)
    for index in range(count):
        case = 'tail' if index == 128 else CASES[index % len(CASES)]
        if case == 'start':
            arc[index] = [0, .25, .75]
        elif case == 'right_knot':
            arc[index] = [1, 2.75, 1]
        elif case == 'end':
            arc[index] = 4
        elif case in ('backward', 'forward'):
            direction = 1 if case == 'forward' else -1
            arc[index] = [2 + direction * offset for offset in (-1.5, 0, 1.5)]
            motion[index, :, 0] = 2 * direction
        elif case == 'leading_zero':
            length[index] = [0, 0, 2, 2]
            arc[index, 0] = 0
        elif case == 'trailing_zero':
            length[index] = [1, 3, 0, 0]
            arc[index, 0] = 4
        elif case == 'all_zero':
            length[index] = arc[index] = 0
        elif case == 'outside':
            arc[index] = [-.1, 4.01, 2]
        elif case == 'collapsed_cable':
            cable[index] = cable[index, 0]
        elif case == 'collinear':
            fem[index, 2] = [1, 0, 1]
        elif case == 'reopened':
            fem[index, 2] = [1, 0, 1.25]
        elif case == 'shared':
            arc[index] = [.25, .5, .75]
            faces[index] = [1, 3, 2]
        elif case == 'fixed':
            cable_fixed[index] = fem_fixed[index] = True
            speed[index, 0, 0] = -0.
        elif case == 'zero_mass':
            cable_mass[index, 2:] = fem_mass[index, 1:] = 0
        elif case == 'disabled':
            active[index, 1] = False
        elif case == 'bad_face':
            faces[index, :, 0] = [-1, 4, 0]
        elif case == 'bad_weights':
            weights[index] = [[-.1, .1, 1], [0, 0, .8], [1, 0, 0]]
        elif case == 'bad_coefficients':
            spring[index, 0] = drag[index, 1] = -1
        elif case == 'zero_dt':
            dt[index] = 0
            motion[index, 2, 1] = -0.
        elif case == 'damping_only':
            spring[index] = 0
        elif case == 'spring_only':
            drag[index] = 0
        elif case == 'all_disabled':
            active[index] = False
        elif case == 'nonfinite':
            weights[index, 0, 1], spring[index, 1], arc[index, 2] = np.nan, np.inf, np.nan
        elif case == 'tail':
            arc[index] = [4, 1, .125]
            cable_fixed[index, 4] = fem_fixed[index, 1] = True
    values = (cable, speed, cable_mass, cable_fixed, fem, motion, fem_mass, fem_fixed,
              length, arc, faces, weights, spring, drag, dt, active)
    return dict(zip(attachment.BINDING.reads, values, strict=True))


def check(actual, expected, inputs, rows):
    from neuron_sim.coupling.deformable.cable_fem_attachment import kernel as attachment

    worst = 0.
    for name in attachment.BINDING.writes:
        got, want = getattr(actual, name)[rows], getattr(expected, name)[rows]
        assert got.dtype == want.dtype and got.shape == want.shape
        if name in ('valid', 'segment') or not want.size:
            np.testing.assert_array_equal(got, want, err_msg=name)
            continue
        target = want.astype(np.float64)
        ratio = abs(got.astype(np.float64) - target) / (16 * np.finfo(np.float32).eps * (1 + abs(target)))
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        worst = max(worst, ratio.max())
        if name in ('cable_velocity', 'fem_velocity'):
            unchanged = want == inputs[name][rows]
            np.testing.assert_array_equal(got[unchanged].view(np.uint32), want[unchanged].view(np.uint32))
        elif name in attachment.BINDING.writes[2:12]:
            np.testing.assert_array_equal(got[~expected.valid[rows]], 0.)


@pytest.fixture(scope='module', params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.coupling.deformable.cable_fem_attachment import kernel as attachment
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    def execute(inputs):
        saved = {name: np.copy(array) for name, array in inputs.items()}
        kernel, data = attachment.prepare(**inputs)
        assert kernel.sbuf_peak <= _conv.CAPACITY
        simulate = kernel.simulate_batch

        def batch(*args):
            if request.param == 'nki':
                with _testing.simulator_only():
                    outputs = simulate(*args)
            else:
                compile_trn2 = compiled.namespace()['compile_trn2']
                folder = tmp_path_factory.mktemp('attachment')
                with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                    neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                report = segment_resources(folder)
                assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
                assert report['instructions']['DMA'] == kernel.instructions['DMA']
            for name, tile in zip(kernel.output_names, outputs, strict=True):
                assert tile.dtype == (np.int32 if name in ('valid', 'segment') else np.float32)
                if name == 'valid':
                    np.testing.assert_array_equal(tile, tile.astype(bool))
            return outputs

        with patch.object(kernel, 'simulate_batch', batch), patch.object(numpy_ref, 'run', side_effect=AssertionError):
            actual = kernel.simulate(data)
        for name, value in inputs.items():
            np.testing.assert_array_equal(value, saved[name])
        return actual, numpy_ref.run(**inputs), inputs
    return execute


@pytest.fixture(scope='module')
def mixed(launch):
    return launch(frames(129))


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_frame(mixed, case):
    rows = np.arange(CASES.index(case), 128, len(CASES))
    if case == 'tail':
        rows = np.append(rows, 128)
    check(*mixed, rows)


@pytest.mark.simulator
def test_closed_form(launch):
    actual, expected, inputs = launch(single(np.float32))
    check(actual, expected, inputs, slice(None))
    np.testing.assert_array_equal(expected.link_force, [[[-2, 6, 10]]])
    np.testing.assert_array_equal(expected.fem_reaction[0, 0], [-.5, 1.5, 2.5])


@pytest.mark.simulator
def test_kernel_empty(launch):
    check(*launch(single(np.float32) | dict(faces=np.empty((0, 3), np.int32))), slice(None))


@pytest.mark.simulator
def test_short_batch(launch):
    check(*launch(frames(7)), slice(None))


@pytest.mark.simulator
@pytest.mark.parametrize('field', ['segment', 'fem_reaction', 'cable_velocity'])
def test_reject_fault(mixed, field):
    actual, expected, inputs = mixed
    broken = getattr(actual, field).copy()
    if field == 'segment':
        broken[1, 0] = 0
    elif field == 'fem_reaction':
        broken[CASES.index('fixed')] = 0
    else:
        broken[CASES.index('fixed'), 0, 0] = 1
    with pytest.raises(AssertionError):
        check(actual.replace(**{field: broken}), expected, inputs, slice(None))
