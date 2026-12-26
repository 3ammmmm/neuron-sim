"""Closed-form quadratic masses, Coulomb impulses and rigid momentum budgets.

The kernel cases exercise the same live-grid exchange in NKI and compiled trn2 simulation.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import layout, loader
from neuron_sim.mpm.core.mpm_batch_state import static as mpm_batch_state
from neuron_sim.coupling.mpm_rigid.mpm_rigid_exchange import static as mpm_rigid_exchange
from neuron_sim.coupling.mpm_rigid.mpm_rigid_exchange import reference as exchange
from neuron_sim.coupling.mpm_rigid.mpm_rigid_exchange.static import BINDING
from neuron_sim.coupling.mpm_rigid.mpm_rigid_exchange import reference as numpy_ref

SHAPE = (5, 4, 4)
NODES = [38, 54, 37, 79]


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _model(slots=4):
    xml = f'''<mujoco><custom>
        <numeric name="mpm_nparticle" data="3"/><numeric name="mpm_grid_shape" data="5 4 4"/>
        <numeric name="mpm_nneighbor" data="27"/><numeric name="mpm_nplane" data="{slots}"/>
        </custom><worldbody><body name="moving"/></worldbody></mujoco>'''
    return loader.put_model(mujoco.MjModel.from_xml_string(xml))


def _scene(dtype, count=1):
    model = _model()
    data = exchange.create(model, count, dtype)
    rows = np.arange(count)
    data.dt[:] = 0.0625 + rows % 3 / 32
    data.particle_version[:] = rows % 7
    data.grid_version[:] = data.response_version[:] = data.particle_version
    data.contact_version[:] = data.particle_version + 1
    data.grid_origin[:] = -1
    data.grid_spacing[:] = [1, 2, 1]
    data.particle_mass[:] = [1, 3, 0]
    data.particle_valid[:] = True
    data.particle_position[:] = [1, 1, 1]
    data.particle_velocity[:] = [[5, -2, 0], [1, -2, 0], [7, 8, 9]]
    data.particle_velocity[:, :2, 1] = (-1.4 - rows % 11 / 10)[:, None]
    data.rigid_id[:] = [71, 9]
    data.rigid_xpos[:] = [[0, 0, 1], [1, 0, 1]]
    data.body_mass[:] = [8, 2]
    data.inertia[:] = 4 * np.eye(3)
    data.omega[:, 0, 2] = 0.25
    data.body_velocity[:, 0, 1] = 0.125
    data.fixed[:, 1] = True
    data.fixed[3::5, 0] = True
    data.boundary_id[:] = [41, 6, 25, 30]
    data.boundary_body_id[:] = [71, 71, 9, 9]
    data.boundary_node[:] = NODES
    data.point[:] = [[1, 1, 1], [2, 1, 1], [1, 1, 0], [3, 5, 2]]
    data.normal[:] = [0, 2, 0]
    data.distance[:] = 0.125
    data.friction[:] = [0.25, 0.5, 0, 1]
    data.enabled[:] = True
    data.enabled[1::4, 1] = False
    data.enabled[2::7] = False
    return model, data


def _check(actual, expected, dtype):
    assert actual.dtype == dtype
    expected = np.asarray(expected, dtype=np.float64)
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
    assert np.all(ratio <= 1), ratio.max()
    return ratio.max()


def _budget(residual, reference_terms, dtype):
    scale = sum(np.abs(term).sum(axis=1) for term in reference_terms)
    ratio = np.abs(residual) / (16 * np.finfo(dtype).eps * (1 + scale))
    assert np.all(ratio <= 1), ratio.max()
    return ratio.max()


def _reference(data):
    coords = np.indices(SHAPE).reshape(3, -1).T
    offset = np.abs(coords - [2, 1, 2])
    weights = np.choose(np.minimum(offset, 2), [0.75, 0.125, 0.0]).prod(axis=1)
    incoming = np.zeros((data.nenv, 3))
    incoming[:, 0] = 2
    incoming[:, 1] = data.particle_velocity[:, 0, 1]
    free = incoming[:, None] * (weights > 0)[None, :, None]
    corrected = free.copy()
    wall = np.zeros((data.nenv, 4, 3))
    reaction = np.zeros_like(wall)
    for slot, (node, speed, friction) in enumerate(zip(NODES, [0.375, 0.625, 0, 0], [0.25, 0.5, 0, 1], strict=True)):
        mask = data.enabled[:, slot]
        wall[mask, slot] = [-0.25 if slot < 2 else 0, speed, 0]
        if weights[node] == 0:
            continue
        jump = speed - incoming[mask, 1]
        corrected[mask, node, 0] = 2 - friction * jump
        corrected[mask, node, 1] = speed
        reaction[mask, slot, 0] = 4 * weights[node] * friction * jump
        reaction[mask, slot, 1] = -4 * weights[node] * jump
    linear = np.stack((reaction[:, 0] + reaction[:, 1], reaction[:, 2]), axis=1)
    angular = np.zeros_like(linear)
    angular[:, 0, 2] = reaction[:, 0, 1] + 2 * reaction[:, 1, 1] - linear[:, 0, 0]
    angular[:, 1, 0] = reaction[:, 2, 1]
    return weights, free, wall, corrected, reaction, linear, angular


@pytest.mark.parametrize('count', [1, 7, 129])
def test_budget(dtype, count):
    model, data = _scene(dtype, count)
    weights, free, wall, corrected, reaction, linear, angular = _reference(data)
    grid = exchange.rebuild(model, data)
    response = exchange.run(model, grid)
    out = exchange.gather(model, response)
    mass = np.broadcast_to(weights * 4, (count, len(weights)))
    recovered = np.einsum('n,enc->ec', weights, corrected)
    velocity = data.body_velocity.astype(float) + np.where(data.fixed[..., None], 0, linear / 8)
    spin = data.omega.astype(float) + np.where(data.fixed[..., None], 0, angular / 4)
    dt = data.dt.astype(float)[:, None, None]
    position = data.rigid_xpos + np.where(data.fixed[..., None], 0, velocity * dt)
    angle = np.where(data.fixed, 0, spin[..., 2] * dt[..., 0]) / 2
    quat = np.stack((np.cos(angle), np.zeros_like(angle), np.zeros_like(angle), np.sin(angle)), axis=-1)
    expected = dict(grid_mass=mass, grid_momentum=mass[..., None] * free, free_velocity=free, wall_velocity=wall,
                    grid_velocity=corrected, impulse=mass[..., None] * (corrected - free), reaction=reaction,
                    body_impulse=linear, angular_impulse=angular, body_velocity=velocity, omega=spin,
                    rigid_xpos=position, rigid_xquat=quat)
    ratios = [_check(getattr(out, name), value, dtype) for name, value in expected.items()]
    for name in ('particle_velocity_new', 'particle_velocity'):
        ratios.append(_check(getattr(out, name)[:, :2], recovered[:, None], dtype))
    ratios.append(_check(out.particle_position[:, :2], 1 + dt * recovered[:, None], dtype))
    for name in ('rigid_xpos', 'rigid_xquat', 'body_velocity', 'omega'):
        assert_array_equal(getattr(out, name)[data.fixed], getattr(data, name)[data.fixed], strict=True)
    assert_array_equal(out.particle_velocity[:, 2], data.particle_velocity[:, 2], strict=True)
    assert_array_equal(out.particle_velocity_new[:, 2], 0)
    assert_array_equal(out.grid_velocity[:, mass[0] == 0], 0)
    assert_array_equal(out.reaction[~data.enabled], 0)
    assert_array_equal(out.particle_version, data.contact_version, strict=True)
    particle_delta = (out.particle_velocity.astype(float) - data.particle_velocity) * data.particle_mass[..., None]
    body_delta = (out.body_velocity.astype(float) - data.body_velocity) * data.body_mass[..., None]
    receipts = np.where(data.fixed[..., None], out.body_impulse, body_delta)
    balance = particle_delta.sum(axis=1) + receipts.sum(axis=1)
    old = data.particle_velocity.astype(float) * data.particle_mass[..., None]
    ratios.append(_budget(balance, [old, 4 * recovered[:, None], linear], dtype))
    grid_delta = out.grid_velocity.astype(float) * mass[..., None] - out.grid_momentum
    moment = np.cross(grid.grid_position, grid_delta).sum(axis=1)
    moment += (np.cross(data.rigid_xpos, receipts) + out.angular_impulse).sum(axis=1)
    ratios.append(_budget(moment, [np.cross(data.point, reaction), np.cross(data.rigid_xpos, linear), angular], dtype))


def test_bindings_and_host_extension(monkeypatch, dtype):
    assert exchange.BINDING is mpm_rigid_exchange.BINDING
    original = layout.extensions()
    monkeypatch.setattr(layout, 'extensions', lambda: (*original, mpm_batch_state, mpm_rigid_exchange))
    model, initial = _scene(dtype)
    host = loader.make_data(model, 1, dtype)
    data = host.replace(**{spec.name: getattr(initial, spec.name)
                           for spec in (*mpm_batch_state.FIELDS, *mpm_rigid_exchange.FIELDS)})
    for binding, stage in [(exchange.REBUILD, exchange.rebuild), (exchange.BINDING, exchange.run),
                           (exchange.GATHER, exchange.gather)]:
        before = {name: getattr(data, name).copy() for name in binding.reads}
        output = stage(model, data)
        for name, value in before.items():
            assert_array_equal(getattr(data, name), value, strict=True)
        changed = {name for name in layout.table(model) if getattr(output, name) is not getattr(data, name)}
        assert changed == set(binding.writes)
        assert output.time is host.time
        data = output
    assert data.grid_mass.shape == (1, 80)
    assert data.reaction.shape == (1, 4, 3)
    assert data.body_impulse.shape == (1, 2, 3)


def test_release_and_rebuild(dtype):
    model, data = _scene(dtype)
    data.dt[:] = 0.5
    first = exchange.gather(model, exchange.run(model, exchange.rebuild(model, data)))
    assert np.any(first.body_impulse)
    first.enabled[:] = False
    first.boundary_node[:] = -1
    first.boundary_body_id[:] = -1
    first.normal[:] = np.nan
    first.grid_mass[:] = first.grid_momentum[:] = np.nan
    fresh = exchange.rebuild(model, first)
    assert np.isfinite(fresh.grid_mass).all()
    assert fresh.grid_mass[0, 38] < 4 * 0.75**3
    assert not np.array_equal(fresh.node_index, first.node_index)
    with pytest.raises(ValueError, match='contact version'):
        exchange.run(model, fresh)
    second = exchange.run(model, fresh.replace(contact_version=np.array([2], np.int32)))
    for name in ('reaction', 'wall_velocity', 'impulse', 'body_impulse', 'angular_impulse'):
        assert_array_equal(getattr(second, name), 0)
    assert_array_equal(second.grid_velocity, second.free_velocity, strict=True)
    assert_array_equal(second.body_velocity, first.body_velocity, strict=True)
    end = exchange.gather(model, second)
    _check(end.particle_velocity[:, :2], first.particle_velocity[:, :2].astype(float), dtype)
    assert_array_equal(end.particle_version, 2)


def test_current_grid_and_contact_point(dtype):
    model, data = _scene(dtype)
    grid = exchange.rebuild(model, data)
    grid.enabled[:] = [True, False, False, False]
    grid.point[0, 0] = [1, 1, 2]
    grid.friction[:] = 0
    grid.grid_mass[0, 38] = 2
    grid.grid_momentum[0, 38] = [0, -4, 0]
    grid.particle_velocity[:] = np.nan
    response = exchange.run(model, grid)
    assert_array_equal(response.free_velocity[0, 38], [0, -2, 0])
    assert_array_equal(response.grid_velocity[0, 38], [0, 0.375, 0])
    assert_array_equal(response.reaction[0, 0], [0, -4.75, 0])
    assert_array_equal(response.angular_impulse[0, 0], [4.75, 0, -4.75])
    response.free_velocity.fill(np.nan)
    response.impulse.fill(np.nan)
    end = exchange.gather(model, response)
    center = 0.75**3
    vertical = float(dtype(-1.4)) * (1 - center) + 0.375 * center
    _check(end.particle_velocity[0, 0], [2 * (1 - center), vertical, 0], dtype)


def test_owner_by_id_and_geometry_per_env(dtype):
    model, data = _scene(dtype, 3)
    for name in ('rigid_id', 'fixed', 'body_mass', 'rigid_xpos', 'rigid_xquat', 'body_velocity', 'omega', 'inertia'):
        field = getattr(data, name)
        field[0] = field[0, ::-1].copy()
    data.grid_spacing[1] = [2, 1, 0.5]
    data.grid_origin[1] = [-3, 0, 0]
    grid = exchange.rebuild(model, data)
    assert_array_equal(grid.grid_position[1, 38], [1, 1, 1])
    assert_array_equal(grid.grid_position[1, 54], [3, 1, 1])
    assert_array_equal(grid.weight_gradient[1], grid.weight_gradient[0] * [0.5, 2, 2])
    out = exchange.run(model, grid)
    assert_array_equal(out.body_impulse[0, 0], out.reaction[0, 2], strict=True)
    assert_array_equal(out.body_impulse[0, 1], out.reaction[0, 0] + out.reaction[0, 1], strict=True)
    assert_array_equal(out.body_velocity[0, 0], 0)
    assert np.any(out.body_velocity[0, 1] != data.body_velocity[0, 1])


def test_separating_or_outside_distance(dtype):
    model, data = _scene(dtype)
    grid = exchange.rebuild(model, data)
    grid.grid_momentum[0, 38, 1] = 8
    grid.point[0, 1:, 1] = 0
    out = exchange.run(model, grid)
    assert_array_equal(out.grid_velocity, out.free_velocity, strict=True)
    for name in ('impulse', 'reaction', 'body_impulse', 'angular_impulse'):
        assert_array_equal(getattr(out, name), 0)


@pytest.mark.parametrize('fault', ['old_grid', 'before_response', 'old_response', 'duplicate_run',
                                   'duplicate_gather', 'rebuild_pending'])
def test_version_guard(dtype, fault):
    model, data = _scene(dtype, 7)
    grid = exchange.rebuild(model, data)
    response = exchange.run(model, grid)
    if fault == 'old_grid':
        grid.grid_version[-1] -= 1
    if fault == 'old_response':
        response.response_version[2] -= 1
    stage, source = {'old_grid': (exchange.run, grid), 'before_response': (exchange.gather, grid),
                     'old_response': (exchange.gather, response), 'duplicate_run': (exchange.run, response),
                     'duplicate_gather': (exchange.gather, None),
                     'rebuild_pending': (exchange.rebuild, response)}[fault]
    if source is None:
        source = exchange.gather(model, response)
    with pytest.raises(ValueError, match='version'):
        stage(model, source)


@pytest.mark.parametrize('name', ['rigid_id', 'boundary_id', 'boundary_node', 'boundary_body_id'])
def test_ambiguous_contact(dtype, name):
    model, data = _scene(dtype)
    field = getattr(data, name)
    field[0, 1] = field[0, 0] if name != 'boundary_body_id' else 72
    with pytest.raises(ValueError, match=name):
        exchange.run(model, exchange.rebuild(model, data))


def test_no_slots(dtype):
    model = _model(0)
    data = exchange.create(model, 1, dtype)
    data.contact_version[:] = data.grid_spacing[:] = data.dt[:] = 1
    data.particle_valid[:] = True
    data.particle_velocity[:] = 3
    out = exchange.gather(model, exchange.run(model, exchange.rebuild(model, data)))
    assert out.reaction.shape == (1, 0, 3)
    assert_array_equal(out.grid_velocity, 0)
    assert_array_equal(out.particle_velocity, 3)
    assert_array_equal(out.body_impulse, 0)


CASES = ('shared', 'tail', 'reassign', 'mass', 'vacant', 'disabled', 'separate', 'outgoing', 'stick',
         'frictionless', 'fixed', 'spin', 'large_ids', 'poison', 'current', 'no_slots')
EPS = 16 * np.finfo(np.float32).eps


@pytest.fixture(scope='module')
def model():
    return _model()


def _grid(model, case):
    if case == 'no_slots':
        data = numpy_ref.create(model, 1, np.float32)
        data.dt[:] = 0.125
        data.grid_spacing[:] = data.contact_version[:] = 1
        grid = numpy_ref.rebuild(model, data)
        grid.grid_mass[:, 0] = 2
        grid.grid_momentum[:, 0] = [2, -4, 1]
        return grid
    count = 129 if case == 'tail' else 1 if case in ('current', 'shared') else 7
    _, data = _scene(np.float32, count)
    grid = numpy_ref.rebuild(model, data)
    if case == 'tail':
        grid.enabled[-1] = True
        grid.boundary_body_id[-1] = [9, 71, 71, 9]
        grid.grid_momentum[-1, NODES[0]] = [1, -3, 0]
    elif case == 'reassign':
        grid.rigid_id[::2] = [9, 71]
        grid.boundary_id[:] += 100
        grid.boundary_body_id[1::2] = [9, 9, 71, 71]
        grid.boundary_node[:, :2] = NODES[1::-1]
    elif case == 'mass':
        grid.grid_mass[:, NODES[0]] *= np.arange(1, count + 1)
        grid.body_mass[:, 0] = np.arange(count)
    elif case == 'vacant':
        grid.grid_mass[:] = 0
    elif case == 'disabled':
        grid.enabled[:] = False
    elif case == 'separate':
        grid.point[:, :, 1] -= 10
    elif case == 'outgoing':
        grid.grid_momentum[:, :, 1] *= -1
    elif case == 'stick':
        grid.friction[:] = 8
    elif case == 'frictionless':
        grid.friction[:] = 0
    elif case == 'fixed':
        grid.fixed[:] = True
    elif case == 'spin':
        grid.omega[:, 0] = [.125, -.25, .5]
        grid.inertia[:, 0] = np.diag([2, 3, 4])
        grid.rigid_xquat[:, 0] = [.5, .5, -.5, .5]
    elif case == 'large_ids':
        grid.rigid_id[:] = [2**28, 2**28 + 1]
        grid.boundary_body_id[:] = grid.rigid_id[:, [0, 0, 1, 1]]
        grid.particle_version[:] = grid.response_version[:] = 2**31 - 2
        grid.grid_version[:] = grid.contact_version[:] = 2**31 - 1
    elif case == 'poison':
        grid.enabled[:, 1] = False
        grid.boundary_node[:, 1] = grid.boundary_body_id[:, 1] = -99
        grid.normal[:, 1] = grid.point[:, 1] = np.nan
    elif case == 'current':
        grid.enabled[:] = [True, False, False, False]
        grid.grid_mass[:, NODES[0]] = 2
        grid.grid_momentum[:, NODES[0]] = [0, -4, 0]
        grid.friction[:] = 0
        grid.point[:, 0] = [1, 1, 2]
        grid.particle_velocity[:] = grid.grid_velocity[:] = np.nan
    return grid


def _compare(grid, actual, expected):
    worst = (0., '')
    for name in BINDING.writes:
        value, target = getattr(actual, name), getattr(expected, name)
        assert value.shape == target.shape and value.dtype == target.dtype
        if name == 'response_version':
            assert_array_equal(value, grid.grid_version, strict=True)
            continue
        assert np.isfinite(value).all(), name
        reference = target.astype(float)
        ratio = np.abs(value - reference) / (EPS * (1 + np.abs(reference)))
        peak = ratio.max(initial=0.)
        assert peak <= 1, (name, peak)
        worst = max(worst, (float(peak), name))
        if name in ('rigid_xpos', 'rigid_xquat', 'body_velocity', 'omega'):
            fixed = grid.fixed | (grid.body_mass == 0)
            assert_array_equal(value[fixed].view(np.uint32), target[fixed].view(np.uint32))
        if name in ('wall_velocity', 'reaction'):
            assert_array_equal(value[~grid.enabled].view(np.uint32), target[~grid.enabled].view(np.uint32))
    empty = grid.grid_mass == 0
    for name in ('free_velocity', 'grid_velocity', 'impulse'):
        assert_array_equal(getattr(actual, name)[empty], 0)
    assert_array_equal(actual.impulse, grid.grid_mass[..., None] * (actual.grid_velocity - actual.free_velocity))
    env, slot = np.nonzero(grid.enabled)
    assert_array_equal(actual.reaction[env, slot], -actual.impulse[env, grid.boundary_node[env, slot]])
    for body in range(grid.rigid_id.shape[1]):
        owned = grid.enabled & (grid.boundary_body_id == grid.rigid_id[:, body, None])
        reaction = np.where(owned[..., None], actual.reaction, 0.)
        arm = np.where(owned[..., None], grid.point - grid.rigid_xpos[:, body, None], 0.)
        for terms, total in ((reaction, actual.body_impulse), (np.cross(arm, reaction), actual.angular_impulse)):
            error = abs(terms.sum(axis=1, dtype=float) - total[:, body])
            assert np.all(error <= EPS * (1 + abs(terms).sum(axis=1)))


def _run(plan, grid, launch):
    chunks = {name: [] for name in plan.output_names}
    for batch, args in enumerate(plan.batches(grid)):
        outputs = launch(*args)
        if batch == 1:
            changed = list(args)
            index = plan.input_names.index('grid_momentum')
            changed[index] = args[index].copy()
            changed[index][1:] *= -2
            other = launch(*changed)
            assert not np.array_equal(outputs[0][1:], other[0][1:])
            for left, right in zip(outputs, other, strict=True):
                assert left[0].tobytes() == right[0].tobytes()
        for name, output in zip(plan.output_names, outputs, strict=True):
            shape = getattr(grid, name).shape[1:]
            chunks[name].append(output.reshape(128 * plan.G, *shape))
    return grid.replace(**{name: np.concatenate(parts)[:grid.nenv] for name, parts in chunks.items()})


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', CASES)
def test_exchange(model, case, level, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.coupling.mpm_rigid.mpm_rigid_exchange import kernel as device

    if case == 'no_slots':
        model = _model(0)
    grid = _grid(model, case)
    expected = numpy_ref.run(model, grid)
    plan = device.build(model)
    assert device.BINDING is BINDING and plan is device.build(model)
    assert plan.sbuf_peak <= _conv.CAPACITY
    if level == 'nki':
        launch = plan.simulate_batch
    else:
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from tests.support.compiled import compile_trn2

        def launch(*args):
            folder = tmp_path / str(len(list(tmp_path.iterdir())))
            folder.mkdir()
            path, result = compile_trn2(plan.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            size = Path(path).stat().st_size
            assert size > 0
            return result

    actual = _run(plan, grid, launch)
    _compare(grid, actual, expected)
    if case in ('disabled', 'vacant', 'outgoing', 'separate', 'no_slots'):
        assert_array_equal(actual.grid_velocity, actual.free_velocity)
        assert_array_equal(actual.impulse, 0)
    if case == 'current':
        assert_array_equal(actual.grid_velocity[0, NODES[0]], [0, .375, 0])
        assert_array_equal(actual.body_impulse[0, 0], [0, -4.75, 0])
        assert_array_equal(actual.angular_impulse[0, 0], [4.75, 0, -4.75])


@pytest.mark.simulator
@pytest.mark.parametrize('field', ['grid_version', 'contact_version', 'response_version', 'rigid_id',
                                   'boundary_node', 'boundary_id', 'boundary_body_id'])
def test_nki_invalid_tail(model, field):
    from neuron_sim.coupling.mpm_rigid.mpm_rigid_exchange import kernel as device

    grid = _grid(model, 'tail')
    value = getattr(grid, field)
    if field.endswith('version'):
        value[-1] -= 1
    elif field == 'boundary_body_id':
        value[-1, 1] = -1
    else:
        value[-1, 1] = value[-1, 0]
    with pytest.raises(ValueError, match='version' if field.endswith('version') else field):
        next(device.build(model).batches(grid))


@pytest.mark.simulator
def test_nki_next_frame(model, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.coupling.mpm_rigid.mpm_rigid_exchange import kernel as device

    grid = _grid(model, 'shared')
    plan = device.build(model)
    first = plan.simulate(grid)
    with pytest.raises(ValueError, match='version'):
        plan.simulate(first)
    committed = numpy_ref.gather(model, first)
    current = numpy_ref.rebuild(model, committed.replace(contact_version=committed.particle_version + 1))
    current.boundary_body_id[:] = [9, 71, 71, 9]
    current.grid_mass[:, NODES[0]] *= 2
    expected = numpy_ref.run(model, current)
    stale = current.replace(grid_mass=grid.grid_mass, grid_momentum=grid.grid_momentum)
    monkeypatch.setattr(numpy_ref, 'run', lambda *_: pytest.fail('NumPy reference fallback'))
    actual, info = _conv.run_segment(model, current, BINDING.segment)
    assert info['executed'] == 'simulator'
    _compare(current, actual, expected)
    with pytest.raises(AssertionError, match='free_velocity'):
        _compare(current, plan.simulate(stale), expected)
