"""Closed-form and dense assembly checks for the cloth/cable link step.

Check each physical launch, including feedback of the actual committed state.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.coupling.deformable.cloth_cable_coupling.reference import cloth_cable_coupling
from neuron_sim.coupling.deformable.cloth_cable_coupling import reference as numpy_ref
from tests.support import compiled as compile_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.fixture
def single(dtype):
    return dict(
        cloth_position=np.array([[[0, 0, 0], [4, 0, 0], [0, 4, 0]]], dtype),
        cloth_velocity=np.zeros((1, 3, 3), dtype),
        cable_position=np.array([[[0, 2, 2], [4, 2, 2]]], dtype),
        cable_velocity=np.array([[[0, 0, 0], [4, 0, 0]]], dtype),
        bindings=[[0, 1, 2, 0, 1]], weights=[0.25, 0.25, 0.5], coordinate=0.25,
        stiffness=2, damping=2, cloth_mass=2, cable_mass=1, dt=0.5,
    )


@pytest.mark.parametrize('spring, drag', [(2, 0), (0, 2), (2, 2)])
def test_resultant_and_moment(single, spring, drag):
    single.update(stiffness=spring, damping=drag)
    cloth, cable = cloth_cable_coupling(**single)
    np.testing.assert_array_equal(cloth.point_position, [[[1, 2, 0]]])
    np.testing.assert_array_equal(cable.point_position, [[[1, 2, 2]]])
    np.testing.assert_array_equal(cloth.point_velocity, 0)
    np.testing.assert_array_equal(cable.point_velocity, [[[1, 0, 0]]])
    force = np.array([drag, 0, 2 * spring])
    np.testing.assert_array_equal(cloth.point_force, force[None, None])
    np.testing.assert_array_equal(cable.point_force, -force[None, None])
    np.testing.assert_array_equal(cloth.node_force, np.array([[0.25, 0.25, 0.5]])[..., None] * force)
    np.testing.assert_array_equal(cable.node_force, np.array([[-0.75, -0.25]])[..., None] * force)
    resultant = cloth.node_force.sum(axis=1) + cable.node_force.sum(axis=1)
    np.testing.assert_array_equal(resultant, 0)
    moment = np.cross(single['cloth_position'], cloth.node_force).sum(axis=1)
    moment += np.cross(single['cable_position'], cable.node_force).sum(axis=1)
    np.testing.assert_array_equal(moment, [[0, -2 * drag, 0]])


def test_shared_point_cancellation(single):
    single.update(bindings=single['bindings'] * 2, coordinate=[0, 1], damping=0, cloth_fixed=True)
    single['cable_position'][:] = [[0, 2, 0], [2, 2, 0]]
    cloth, cable = cloth_cable_coupling(**single)
    np.testing.assert_array_equal(cloth.point_force, [[[-2, 0, 0], [2, 0, 0]]])
    np.testing.assert_array_equal(cloth.node_force, 0)
    np.testing.assert_array_equal(cloth.reaction, 0)
    np.testing.assert_array_equal(cable.node_force, [[[2, 0, 0], [-2, 0, 0]]])


def test_rest(single):
    single['cable_position'][..., 2] = 0
    single['cable_velocity'].fill(0)
    for name, side in zip(('cloth', 'cable'), cloth_cable_coupling(**single), strict=True):
        for field in (side.point_force, side.node_force, side.reaction, side.velocity):
            np.testing.assert_array_equal(field, 0)
        np.testing.assert_array_equal(side.position, single[name + '_position'])


@pytest.mark.parametrize('fixed', ['cloth', 'cable'])
def test_one_side_fixed(single, fixed):
    single[fixed + '_fixed'] = True
    single[fixed + '_mass'] = 0
    for name, side in zip(('cloth', 'cable'), cloth_cable_coupling(**single), strict=True):
        position, velocity = single[name + '_position'], single[name + '_velocity']
        assert np.any(side.node_force)
        if name == fixed:
            np.testing.assert_array_equal(side.reaction, -side.node_force)
            assert side.position.tobytes() == position.tobytes()
            assert side.velocity.tobytes() == velocity.tobytes()
        else:
            speed = velocity + 0.5 * side.node_force / single[name + '_mass']
            np.testing.assert_array_equal(side.reaction, 0)
            np.testing.assert_array_equal(side.velocity, speed)
            np.testing.assert_array_equal(side.position, position + 0.5 * speed)


@pytest.mark.parametrize('count', [0, 2])
def test_disabled_padding(single, count):
    single.update(bindings=np.full((count, 5), -1), active=False, weights=np.nan,
                  coordinate=np.nan, stiffness=np.nan, damping=np.nan)
    for name, side in zip(('cloth', 'cable'), cloth_cable_coupling(**single), strict=True):
        assert side.point_position.shape == (1, count, 3)
        for field in side[:5]:
            np.testing.assert_array_equal(field, 0)
        speed = single[name + '_velocity']
        np.testing.assert_array_equal(side.velocity, speed)
        np.testing.assert_array_equal(side.position, single[name + '_position'] + 0.5 * speed)


@pytest.mark.parametrize('key, value, error', [
    ('bindings', [[0, 1, -1, 0, 1]], IndexError), ('bindings', [[0, 1, 2, 0, 2]], IndexError),
    ('bindings', [[0, 1, 0, 0, 1]], ValueError), ('bindings', [[0, 1, 2, 1, 1]], ValueError),
    ('weights', [0.25, 0.25, 0.25], ValueError), ('weights', [-0.5, 0.75, 0.75], ValueError),
    ('coordinate', 1.01, ValueError), ('coordinate', np.nan, ValueError),
    ('stiffness', -1, ValueError), ('damping', np.inf, ValueError),
    ('cloth_mass', 0, ValueError), ('cable_mass', -1, ValueError), ('active', 1, TypeError),
])
def test_invalid(single, key, value, error):
    single[key] = value
    with pytest.raises(error):
        cloth_cable_coupling(**single)


def dense_step(states, bases, masses, fixed, spring, drag, step):
    points = [(basis @ position, basis @ velocity)
              for basis, (position, velocity) in zip(bases, states, strict=True)]
    elastic = spring * (points[1][0] - points[0][0])
    viscous = drag * (points[1][1] - points[0][1])
    force = elastic + viscous
    outputs = []
    for index, (position, velocity) in enumerate(states):
        transfer = bases[index].swapaxes(1, 2)
        load = force if index == 0 else -force
        total = transfer @ load
        mask = fixed[index][..., None]
        reaction = np.where(mask, -total, 0)
        speed = velocity + step * total / np.where(mask, 1, masses[index][..., None])
        result = (*points[index], load, total, reaction, np.where(mask, position, position + step * speed),
                  np.where(mask, velocity, speed))
        contributions = transfer @ abs(load)
        scales = (abs(elastic) + abs(viscous), contributions, np.where(mask, contributions, 0))
        outputs.append((result, scales))
    return outputs


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_two_steps(dtype, nenv):
    rng = np.random.default_rng(7007)
    bindings = np.array([[0, 1, 2, 0, 1], [2, 1, 3, 1, 2], [0, 1, 2, 1, 0], [3, 0, 2, 2, 1]])
    weights = np.array([[0.23, 0.41, 0.36], [0.65, 0, 0.35], [1, 0, 0], [0.2, 0.3, 0.5]], dtype)
    fraction = rng.uniform(size=(nenv, 4)).astype(dtype)
    fraction[:, 1:3] = [0, 1]
    states = [(rng.uniform(-1, 1, (nenv, size, 3)).astype(dtype),
               rng.uniform(-1, 1, (nenv, size, 3)).astype(dtype)) for size in (4, 3)]
    fixed = [rng.random(position.shape[:2]) < 0.2 for position, _ in states]
    masses = [np.where(mask, 0, rng.uniform(0.6, 2, mask.shape)).astype(dtype) for mask in fixed]
    spring, drag = rng.uniform(0.1, 2, (2, nenv, 4)).astype(dtype)
    interval = rng.uniform(0.01, 0.1, (nenv, 1)).astype(dtype)
    if nenv > 1:
        interval[1] = 0
    reference = [(position.astype(float), velocity.astype(float)) for position, velocity in states]
    worst = 0.0
    for frame in (1, 2):
        active = np.ones((nenv, 4), bool)
        active[::2, frame] = False
        active[-1] = True
        bases = [np.zeros((nenv, 4, size)) for size in (4, 3)]
        for row, indices in enumerate(bindings):
            bases[0][:, row, indices[:3]] = weights[row]
            bases[1][:, row, indices[3]] = 1 - fraction[:, row].astype(float)
            bases[1][:, row, indices[4]] = fraction[:, row]
        for basis in bases:
            basis[~active] = 0
        expected = dense_step(reference, bases, masses, fixed, spring[..., None], drag[..., None], interval[..., None])
        for position, velocity in states:
            position.flags.writeable = velocity.flags.writeable = False
        actual = cloth_cable_coupling(*states[0], *states[1], bindings, weights, fraction, spring, drag,
                                      *masses, interval, cloth_fixed=fixed[0], cable_fixed=fixed[1], active=active)
        for index, side in enumerate(actual):
            fields, scales = expected[index]
            for slot, (got, want) in enumerate(zip(side, fields, strict=True)):
                assert got.shape == want.shape and got.dtype == dtype
                scale = frame * (1 + scales[slot - 2]) if 2 <= slot <= 4 else 1 + abs(want)
                ratio = abs(got.astype(float) - want) / (16 * np.finfo(dtype).eps * scale)
                assert ratio.max() <= 1, (frame, index, side._fields[slot], ratio.max())
                worst = max(worst, ratio.max())
            for field in side[:3]:
                np.testing.assert_array_equal(field[~active], 0)
            np.testing.assert_array_equal(side.reaction[~fixed[index]], 0)
            unchanged = fixed[index] | (interval == 0)
            for got, before in zip(side[-2:], states[index], strict=True):
                assert got[unchanged].tobytes() == before[unchanged].tobytes()
        states = [side[-2:] for side in actual]
        reference = [fields[-2:] for fields, _ in expected]


CASES = [('shared', 7), ('fixed', 1), ('disabled', 7), ('empty', 1), ('toggle', 7), ('tail', 129), ('cancel', 1)]


def sample(case, nenv):
    rng = np.random.default_rng(107 + nenv)

    def random(*shape):
        return rng.uniform(-1, 1, (nenv, *shape)).astype(np.float32)

    inputs = dict(cloth_position=random(4, 3), cloth_velocity=random(4, 3),
                  cable_position=random(3, 3), cable_velocity=random(3, 3),
                  bindings=np.array([[0, 1, 2, 0, 1], [2, 1, 3, 1, 2], [3, 0, 1, 2, 0]]),
                  weights=np.array([[0.2, 0.3, 0.5], [0.75, 0, 0.25], [0, 1, 0]], np.float32),
                  coordinate=abs(random(3)), stiffness=2 + random(3), damping=1 + random(3),
                  dt=abs(random(1)) * 0.1, active=np.ones((nenv, 3), bool))
    inputs['coordinate'][:, 1:] = [0, 1]
    for side, count in (('cloth', 4), ('cable', 3)):
        fixed = random(count) > 0.55
        if case == 'fixed':
            fixed[:] = side == 'cloth'
        elif case == 'shared':
            fixed[:] = False
        inputs[side + '_fixed'] = fixed
        inputs[side + '_mass'] = np.where(fixed, 0, 1.6 + random(count))
    if nenv > 1:
        inputs['dt'][1] = -0.
    if case == 'disabled':
        inputs['active'][:, 1:] = False
        inputs['bindings'][2] = [-1, 900, -2, -1, 700]
        inputs['weights'][1:] = np.nan
        for name in ('coordinate', 'stiffness', 'damping'):
            inputs[name][:, 1:] = np.nan
    if case == 'empty':
        inputs.update(bindings=np.empty((0, 5), int), weights=np.nan, coordinate=np.nan,
                      stiffness=np.nan, damping=np.nan, active=np.empty((nenv, 0), bool))
    if case == 'cancel':
        for side in ('cloth', 'cable'):
            inputs[side + '_position'].fill(0)
            inputs[side + '_velocity'].fill(0)
            inputs[side + '_mass'].fill(1)
            inputs[side + '_fixed'].fill(False)
        inputs['cable_position'][0, :, 0] = [2, 0, -2]
        inputs['cable_fixed'][0, 0] = True
        inputs.update(bindings=np.array([[0, 1, 2, 0, 1], [0, 1, 2, 1, 2]]), weights=[0.25, 0.25, 0.5],
                      coordinate=0.5, stiffness=4, damping=0, dt=np.array([[0.5]], np.float32),
                      active=np.ones((1, 2), bool))
    if case in ('toggle', 'tail'):
        inputs['active'][::2, 0] = False
        inputs['active'][1::2, 2] = False
        inputs['cloth_fixed'][-1, 2] = True
        inputs['cable_fixed'][-1, 1] = True
    return inputs


def compiled(inputs, folder):
    from neuron_sim.coupling.deformable.cloth_cable_coupling import kernel as coupling

    compiler = compile_support.fresh()
    kernel, data, links = coupling.prepare(**inputs)
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        neff, values = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                            simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(values)
    outputs = []
    for name, chunks in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        array = np.concatenate(chunks).reshape(-1, *getattr(data, name).shape[1:])[:data.nenv]
        outputs.append(array[:, :links] if '_point_' in name else array)
    return coupling.ClothCableCoupling(coupling.CoupledSide(*outputs[:7]), coupling.CoupledSide(*outputs[7:]))


def check(actual, expected, inputs, frame):
    active = inputs['active']
    env, link = np.nonzero(active)
    scale = np.zeros_like(expected.cloth.point_force, dtype=float)
    for name, coefficient in (('point_position', 'stiffness'), ('point_velocity', 'damping')):
        delta = getattr(expected.cable, name).astype(float) - getattr(expected.cloth, name)
        scale[active] += abs(delta[active] * np.broadcast_to(inputs[coefficient], active.shape)[active, None])
    worst = 0.
    for side, got, want in zip(('cloth', 'cable'), actual, expected, strict=True):
        fixed = inputs[side + '_fixed']
        unchanged = fixed | (inputs['dt'] == 0)
        nodal = np.zeros_like(want.node_force, dtype=float)
        if side == 'cloth':
            indices = inputs['bindings'][link, :3]
            basis = np.broadcast_to(inputs['weights'], (*active.shape, 3))[active]
        else:
            indices = inputs['bindings'][link, 3:]
            fraction = np.broadcast_to(inputs['coordinate'], active.shape)[active]
            basis = np.stack([1 - fraction, fraction], axis=1)
        np.add.at(nodal, (env[:, None], indices), abs(want.point_force[active, None].astype(float) * basis[..., None]))
        for name, value, reference in zip(want._fields, got, want, strict=True):
            assert value.shape == reference.shape and value.dtype == reference.dtype == np.float32
            bound = 1 + abs(reference.astype(float))
            if name == 'point_force':
                bound = frame * (1 + scale)
            if name in ('node_force', 'reaction'):
                bound = frame * (1 + nodal)
            ratio = abs(value.astype(float) - reference) / (16 * np.finfo(np.float32).eps * bound)
            peak = ratio.max(initial=0.)
            assert peak <= 1, (side, name, frame, peak)
            worst = max(worst, peak)
            if name.startswith('point_'):
                assert value[~active].tobytes() == reference[~active].tobytes()
            if name in ('position', 'velocity'):
                assert value[unchanged].tobytes() == inputs[side + '_' + name][unchanged].tobytes()
        np.testing.assert_array_equal(got.reaction[~fixed], 0)
        np.testing.assert_array_equal(got.reaction[fixed], -got.node_force[fixed])
    np.testing.assert_array_equal(actual.cloth.point_force, -actual.cable.point_force)


def exercise(case, nenv, folder=None):
    import nki

    from neuron_sim.coupling.deformable.cloth_cable_coupling import kernel as coupling

    device = sample(case, nenv)
    reference = device.copy()
    for frame in range(1, 3 if case in ('tail', 'toggle') else 2):
        if frame == 2:
            active = device['active'].copy()
            active[:, :2] = ~active[:, :2]
            device['active'] = reference['active'] = active
        expected = numpy_ref.cloth_cable_coupling(**reference)
        with patch.object(numpy_ref, 'cloth_cable_coupling', side_effect=AssertionError):
            if folder is None:
                with patch.object(nki, 'simulate', wraps=nki.simulate) as simulate:
                    actual = coupling.run(**device)
                assert simulate.call_count == (nenv + 127) // 128
            else:
                actual = compiled(device, folder / str(frame))
        check(actual, expected, device, frame)
        if case == 'cancel':
            np.testing.assert_array_equal(actual.cloth.point_force[0, :, 0], [4, -4])
            np.testing.assert_array_equal(actual.cloth.node_force, 0)
            np.testing.assert_array_equal(actual.cable.node_force[0, :, 0], [-2, 0, 2])
            np.testing.assert_array_equal(actual.cable.reaction[0, :, 0], [2, 0, 0])
            np.testing.assert_array_equal(actual.cable.velocity[0, :2, 0], [0, 0])
            np.testing.assert_array_equal(actual.cable.position[0, :2, 0], [2, 0])
            for value, target in ((actual.cable.velocity, 1.), (actual.cable.position, -1.5)):
                assert abs(float(value[0, 2, 0]) - target) <= 16 * np.finfo(np.float32).eps * (1 + abs(target))
        for state, result in ((device, actual), (reference, expected)):
            for name, side in zip(('cloth', 'cable'), result, strict=True):
                state[name + '_position'] = side.position
                state[name + '_velocity'] = side.velocity


@pytest.mark.simulator
@pytest.mark.parametrize(('case', 'nenv'), CASES)
def test_level1(case, nenv):
    exercise(case, nenv)


@pytest.mark.compiled
@pytest.mark.parametrize(('case', 'nenv'), CASES)
def test_level2(case, nenv, tmp_path):
    exercise(case, nenv, tmp_path)


@pytest.mark.simulator
def test_level1_reject_enabled_padding():
    from neuron_sim.coupling.deformable.cloth_cable_coupling import kernel as coupling

    inputs = sample('disabled', 7)
    inputs['active'][-1, 2] = True
    inputs.update(weights=[1, 0, 0], coordinate=0.5, stiffness=1, damping=0)
    with pytest.raises(IndexError, match='binding index'):
        coupling.run(**inputs)
