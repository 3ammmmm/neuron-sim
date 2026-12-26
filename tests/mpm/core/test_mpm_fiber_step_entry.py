"""Formal fiber advance versus separately assembled PIC and material stages.

The kernel cases exercise the fixed advance ports against the float32 reference entry.
"""

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import launcher, loader
from neuron_sim.runtime.step_extension import declarations, with_extensions
from neuron_sim.mpm.core.mpm_batch_state import static as batch
from neuron_sim.mpm.core.mpm_fiber_batch import static as fiber
from neuron_sim.mpm.core.mpm_fiber_step_entry import static as ports
from neuron_sim.mpm.core import mpm_step_state as state
from neuron_sim.mpm.core.mpm_fiber_batch import reference as mpm_fiber_batch
from neuron_sim.mpm.core.mpm_fiber_step_entry import reference as entry
from neuron_sim.mpm.core.mpm_fiber_step_entry import reference as numpy_ref
from neuron_sim.mpm.core.mpm_deformation_update.reference import mpm_deformation_update
from neuron_sim.mpm.material.mpm_elastic_step.reference import _stencil
from neuron_sim.mpm.material.mpm_fiber_stress.reference import mpm_fiber_stress
from neuron_sim.mpm.domain.mpm_grid_boundary.reference import mpm_grid_boundary
from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update.reference import mpm_grid_update
from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection

PRECISIONS = (np.float64, np.float32)
SPACING = (.5, 1., .25)
MATERIALS = ((1, 0, 0, .25, 1, 3), (0, 1, 0, .5, .875, 5))


def _model(groups=2, particles=3, planes=1, neighbors=8, shape='3 2 2'):
    sizes = dict(nparticle=particles, grid_shape=shape, nneighbor=neighbors, nplane=planes)
    if groups is not None:
        sizes['ngroup'] = groups
        if groups:
            sizes['fiber_materials'] = ' '.join(str(value) for row in MATERIALS for value in row)
    fields = ''.join(f'<numeric name="mpm_{key}" data="{value}"/>' for key, value in sizes.items())
    xml = f'<mujoco><option timestep=".015625" gravity="0 0 -1"/><custom>{fields}</custom></mujoco>'
    return loader.put_model(mujoco.MjModel.from_xml_string(xml))


def _scene(nenv, dtype, **options):
    model = with_extensions(_model(**options), ports.EXTENSION)
    plan = mpm_fiber_batch.build(model, nenv, dtype)
    origin = np.zeros((nenv, 1, 3), dtype)
    origin[:, 0, 0] = np.arange(nenv) % 5 / 16
    nodes = np.indices(plan.grid_shape, dtype=dtype).reshape(3, -1).T
    deformation = np.tile(np.eye(3, dtype=dtype), (nenv, 3, 1, 1))
    deformation[:, 0, 0, 0] = 1.125
    deformation[:, 0, 1, 0] = .125
    deformation[:, 1, 1, 1] = .9375
    group = np.full((nenv, 3, plan.ngroup), -1, np.int32)
    material = group.copy()
    if plan.ngroup:
        group[:, 0] = [34, 17]
        material[:, 0] = [1, 0]
    data = plan.load(dict(
        env_id=np.arange(nenv, dtype=np.int32) * 7 + 31,
        particle_id=np.tile(np.array([9, 2, -1], np.int32), (nenv, 1)),
        particle_valid=np.tile([True, True, False], (nenv, 1)), group_id=group, material_slot=material,
        grid_position=origin + nodes * np.array(SPACING, dtype),
        particle_position=origin + np.array([[.4921875, .25, .125], [.25, .625, .0625], [2, 0, 0]], dtype),
        particle_velocity=np.tile(np.array([[1, .25, -.25], [.5, 0, -.5], [3, 4, 5]], dtype), (nenv, 1, 1)),
        particle_mass=np.arange(nenv, dtype=dtype)[:, None] / 256 + np.array([1, 2, 5], dtype),
        reference_volume=np.full((nenv, 3), .03125, dtype), lame_lambda=np.full((nenv, 3), 2, dtype),
        shear_modulus=np.ones((nenv, 3), dtype), deformation_gradient=deformation,
        external_force=np.full((nenv, plan.nnode, 3), .0001, dtype),
        normal=np.tile(np.array([0, 0, 1], dtype), (nenv, plan.nplane, 1)),
        enabled=np.ones((nenv, plan.nplane), bool), distance=np.full((nenv, plan.nplane), .01, dtype)))
    data.affine[..., 0, 1] = .25
    data.plastic_ratio[:, 0] = .75
    if plan.ngroup:
        data.reference_direction[:, 0, 0] = [1, 1, 0]
        data.activation[:, 0, 1] = .5 + np.arange(nenv) / 512
        data.current_direction.fill(7)
        data.stretch.fill(8)
        data.fiber_energy.fill(9)
    return model, plan, data


def _reference(plan, data):
    dtype = plan.dtype.type
    dt = dtype(.015625)
    active, index, weight, gradient = _stencil(data.particle_position, data.particle_valid,
                                              data.grid_position[:, :1], np.array(SPACING, dtype), plan.grid_shape)
    neighbors = np.broadcast_to(active[..., None], index.shape)
    mass = np.zeros_like(data.grid_mass)
    momentum = np.zeros_like(data.grid_momentum)
    rows, parts = np.nonzero(active)
    for corner in range(8):
        nodes = rows, index[rows, parts, corner]
        amount = weight[rows, parts, corner] * data.particle_mass[rows, parts]
        np.add.at(mass, nodes, amount)
        np.add.at(momentum, nodes, amount[:, None] * data.particle_velocity[rows, parts])

    live = data.group_id >= 0
    materials = np.asarray(MATERIALS, dtype)[data.material_slot]
    axes = np.where(live[..., None], data.reference_direction, np.array([1, 0, 0], dtype))
    stiffness = np.where(live, materials[..., 5] * data.activation, 0)
    stress = mpm_fiber_stress(data.deformation_gradient, data.reference_volume, data.lame_lambda,
                              data.shear_modulus, axes, materials[..., 4], stiffness, index, gradient,
                              active, neighbors, plan.nnode)
    free = mpm_grid_update(mass, momentum, stress.grid_force + data.external_force, np.array([0, 0, -1], dtype), dt)
    _, velocity, impulse, reaction = mpm_grid_boundary(
        data.grid_position, mass, mass[..., None] * free, data.point, data.normal, data.wall_velocity,
        data.distance, data.friction, data.enabled)
    if not plan.nplane:
        velocity = free
    recovered = mpm_grid_to_particle(velocity, index, weight, active, neighbors)
    position = mpm_particle_advection(data.particle_position, recovered, dt, active)
    rate, updated, ratio, valid, flipped = mpm_deformation_update(
        velocity, index, gradient, data.deformation_gradient, dt, active, neighbors)
    return data.replace(
        grid_mass=mass, grid_momentum=momentum, node_index=index.astype(np.int32), weight=weight,
        weight_gradient=gradient, neighbor_valid=neighbors,
        current_direction=np.where(live[..., None], stress.current_direction, 0),
        stretch=np.where(live, stress.stretch, 0), fiber_energy=stress.fiber_energy, piola=stress.first_piola,
        tau=stress.kirchhoff, slot_force=stress.slot_force, grid_force=stress.grid_force, material_valid=stress.valid,
        free_velocity=free, grid_velocity=velocity, impulse=impulse, reaction=reaction, particle_velocity_new=recovered,
        particle_position=position, particle_velocity=np.where(active[..., None], recovered, data.particle_velocity),
        velocity_gradient=rate, deformation_gradient=updated, volume_ratio=ratio, volume=data.reference_volume * ratio,
        deformation_valid=valid, flipped=flipped, stress=np.zeros_like(data.stress),
        pressure=np.zeros_like(data.pressure), abnormal=np.zeros_like(data.abnormal))


def _check(actual, expected):
    for spec in fiber.FIELDS:
        assert_array_equal(getattr(actual, spec.name), getattr(expected, spec.name), strict=True, err_msg=spec.name)


@pytest.mark.parametrize('dtype', PRECISIONS)
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_formal_trajectory(dtype, nenv):
    model, plan, initial = _scene(nenv, dtype)
    data = launcher.bind_batch(model, loader.make_data(model, nenv, dtype), **plan.get(initial))
    _check(launcher.run_plan(model, data, device='reference', nstep=0), initial)
    expected = initial
    for step in range(3):
        replay = _reference(plan, data)
        expected = _reference(plan, expected)
        previous = data
        data = launcher.run_plan(model, previous, device='reference')
        _check(data, replay)
        _check(data, expected)
        if step == 0:
            _check(previous, initial)
            assert np.all(data.fiber_energy[:, 0] > 0)
            assert np.all(data.reaction[:, 0, 2] < 0)
            assert np.all(data.particle_position[:, 0, 0] > data.grid_position[:, 4, 0])


@pytest.mark.parametrize('dtype', PRECISIONS)
def test_migrate_and_reset(dtype):
    model, plan, initial = _scene(7, dtype)
    first = entry.run(model, initial)
    order = [5, 3, 0, 6, 2, 1, 4]
    target = {name: getattr(first, name)[order] for name in (*fiber.IDENTITY, 'particle_valid')}
    for name in ('particle_id', 'particle_valid', 'group_id', 'material_slot'):
        target[name] = target[name][:, [1, 0, 2]]
    for name in ('group_id', 'material_slot'):
        target[name] = target[name][..., ::-1].copy()
    target['material_slot'][0, 1] = [1, 0]
    moved = plan.migrate(first, target)
    layout = state.build(model, 7, dtype)
    layout.validate_exchange(plan.get(first), plan.get(moved), layout.axes)
    second = entry.run(model, moved)
    _check(second, _reference(plan, moved))
    mask = np.array([False, True, False, True, True, False, False])
    reset = plan.reset(second, mask, initial)
    defaults = plan.create()
    for name in batch.STATE + fiber.HISTORY:
        source = getattr(initial, name)[order][:, [1, 0, 2]]
        if name in fiber.HISTORY:
            source = source[:, :, ::-1]
            source[target['group_id'] < 0] = 0
        else:
            source[:, 2] = getattr(defaults, name)[:, 2]
        assert_array_equal(getattr(reset, name)[mask], source[mask])
        assert_array_equal(getattr(reset, name)[~mask], getattr(second, name)[~mask])
    _check(entry.run(model, reset), _reference(plan, reset))


@pytest.mark.parametrize('dtype', PRECISIONS)
def test_scratch_and_outside(dtype):
    model, plan, data = _scene(7, dtype, planes=0)
    data.particle_position[1, 0, 0] = 2
    data.particle_position[2, 0] = data.grid_position[2, -1]
    for name in batch.SCRATCH:
        getattr(data, name).fill(99)
    before = data.replace(**plan.get(data))
    result = entry.run(model, data)
    _check(result, _reference(plan, data))
    _check(data, before)
    for name in ports.BINDING.writes:
        assert not np.shares_memory(getattr(result, name), getattr(data, name))
    assert_array_equal(result.particle_velocity[1, 0], data.particle_velocity[1, 0])
    assert_array_equal(result.current_direction[1, 0], 0)
    assert result.weight[2, 0, -1] == 1


@pytest.mark.parametrize('dtype', PRECISIONS)
def test_tail_material_isolation(dtype):
    model, plan, data = _scene(129, dtype)
    baseline = entry.run(model, data)
    data.activation[-1, 0] = 0
    changed = entry.run(model, data)
    _check(changed, _reference(plan, data))
    for name in ports.BINDING.writes:
        assert_array_equal(getattr(changed, name)[:-1], getattr(baseline, name)[:-1])
    assert_array_equal(changed.fiber_energy[-1], 0)
    assert np.any(changed.grid_force[-1] != baseline.grid_force[-1])
    assert np.any(changed.particle_velocity[-1] != baseline.particle_velocity[-1])


@pytest.mark.simulator
def test_static_isolation():
    from neuron_sim.mpm.core.mpm_step_entry import kernel as base

    original = base.BINDING
    assert original == replace(state.BINDING, segment='mpm_step_entry')
    assert entry.BINDING is ports.BINDING is ports.EXTENSION.binding
    assert ports.BINDING == replace(state.WITH_FIBERS, segment='mpm_fiber_step_entry')
    assert entry.FIELDS is ports.FIELDS is fiber.FIELDS is ports.EXTENSION.state
    plain = _model(groups=None)
    with pytest.raises(ValueError, match='mpm_ngroup'):
        with_extensions(plain, ports.EXTENSION)
    full = _scene(1, np.float64)
    empty = _scene(7, np.float32, groups=0, shape='4 3 2', planes=0)
    for model, plan, data in (full, empty, full):
        assert plan.logical['env_id'].shape == ()
        assert data.env_id.shape == (plan.nenv,)
        _check(entry.run(model, data), _reference(plan, data))
        assert base.BINDING is original
        assert state.build(plain, 1).binding is state.BINDING
        assert not declarations(plain)


def test_zero_capacity():
    model = with_extensions(_model(particles=0, neighbors=0), ports.EXTENSION)
    plan = mpm_fiber_batch.build(model, 7)
    data = plan.create()
    data.grid_force.fill(4)
    result = entry.run(model, data)
    for name in batch.SCRATCH:
        assert not getattr(result, name).any()


def test_reject_non_pic_stencil():
    model, _, data = _scene(1, np.float64, neighbors=4)
    with pytest.raises(ValueError, match='eight neighbors'):
        entry.run(model, data)


@pytest.mark.parametrize('field', ['env_id', 'particle_id', 'group_id', 'material_slot'])
def test_invalid_topology(field):
    model, _, data = _scene(7, np.float32)
    broken = getattr(data, field).copy()
    broken.fill(42)
    with pytest.raises(ValueError):
        entry.run(model, data.replace(**{field: broken}))


@pytest.fixture(scope='module', params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def advance(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.core.mpm_fiber_step_entry import kernel as entry
    from tests.support.kernel_contract_checks import instruction_report, simulator_only
    from tests.mpm.core.test_mpm_step_entry import _check

    with pytest.MonkeyPatch.context() as patch:
        if request.param == 'trn2':
            patch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
            patch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
            from tests.support.compiled import compile_trn2, instruction_counts

        def run(model, data):
            binding = ports.EXTENSION.binding
            assert entry.BINDING is binding and entry.FIELDS is ports.FIELDS
            before = {name: getattr(data, name).copy() for name in binding.reads + binding.writes}
            kernel = entry.build(model)
            assert kernel is entry.build(model)
            assert (kernel.segment, kernel.reads, kernel.writes) == (binding.segment, binding.reads, binding.writes)
            assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
            instruction_report(kernel)
            if request.param == 'nki':
                with simulator_only():
                    actual = launcher.run_segment(model, data, binding.segment, device='sim')
            else:
                chunks = {name: [] for name in kernel.output_names}
                for args in kernel.batches(data):
                    folder = tmp_path_factory.mktemp('fiber_pic')
                    path, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
                    assert Path(path).stat().st_size > 0
                    instruction_counts(folder)
                    for name, array in zip(kernel.output_names, outputs, strict=True):
                        host = before[name]
                        assert array.shape == (128, 1, *host.shape[1:])
                        assert array.dtype == (np.float32 if host.dtype == np.float32 else np.int32)
                        if host.dtype == np.bool_:
                            assert np.isin(array, [0, 1]).all()
                        chunks[name].append(array[:, 0].astype(host.dtype, copy=False))
                updates = {name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()}
                for name in set(binding.writes) - updates.keys():
                    assert before[name].size == 0
                    updates[name] = np.empty_like(before[name])
                actual = data.replace(**updates)
            for name, value in before.items():
                assert_array_equal(getattr(data, name), value, err_msg=name)
                if name not in binding.writes:
                    assert_array_equal(getattr(actual, name), value, err_msg=name)
                else:
                    assert not np.shares_memory(getattr(actual, name), getattr(data, name)), name
            expected = numpy_ref.run(model, data)
            _check(ports.EXTENSION, actual, expected)
            absent = (data.group_id < 0) | ~expected.material_valid[..., None]
            for name in ('current_direction', 'stretch', 'fiber_energy'):
                assert_array_equal(getattr(actual, name)[absent], getattr(expected, name)[absent])
            return actual

        yield run


@pytest.fixture(scope='module')
def frame(advance):
    model, _, data = _scene(129, np.float32)
    for name in state.CLEAR:
        getattr(data, name).fill(7)
    return model, data, advance(model, data)


@pytest.mark.simulator
def test_independent_build(frame):
    from neuron_sim.mpm.core.mpm_fiber_step_entry import kernel as entry
    from neuron_sim.mpm.core.mpm_step_entry import kernel as base

    model, _, _ = frame
    kernel = entry.build(model)
    other = base.build(model)
    assert other is not kernel and other.function is not kernel.function
    assert other.segment == base.BINDING.segment == 'mpm_step_entry'
    assert kernel.segment == 'mpm_fiber_step_entry'
    assert entry.build(model, G=2).G == 2
    assert entry.build(model) is kernel
    with pytest.raises(ValueError, match='mpm_ngroup'):
        entry.build(_model(groups=None))
    with pytest.raises(ValueError, match='eight neighbors'):
        entry.build(_model(neighbors=4))


@pytest.mark.simulator
def test_deposition_and_contact(frame):
    _, data, actual = frame
    assert_array_equal(actual.grid_mass.sum(axis=1), data.particle_mass[:, :2].sum(axis=1))
    assert (actual.reaction[:, 0, 2] < 0).all()
    assert (actual.particle_position[:, 0, 0] > data.grid_position[:, 4, 0]).all()


@pytest.mark.simulator
def test_fiber_response(frame):
    _, data, actual = frame
    assert (actual.fiber_energy[:, 0] > 0).all()
    assert (actual.current_direction[:, 0, 0, 1] > 0).all()
    assert not np.array_equal(actual.deformation_gradient, data.deformation_gradient)
    assert actual.piola.any() and actual.tau.any() and actual.grid_force.any()


@pytest.mark.simulator
def test_tail_activation(advance, frame):
    model, data, first = frame
    activation = data.activation.copy()
    activation[-1] = 0
    changed = advance(model, data.replace(activation=activation))
    for name in ports.BINDING.writes:
        assert_array_equal(getattr(changed, name)[:-1], getattr(first, name)[:-1], err_msg=name)
    assert_array_equal(changed.fiber_energy[-1], 0)
    for name in ('piola', 'grid_force', 'particle_velocity'):
        assert not np.array_equal(getattr(first, name)[-1], getattr(changed, name)[-1])


@pytest.mark.simulator
def test_zero_groups(advance):
    model, _, data = _scene(1, np.float32, groups=0, planes=0)
    actual = advance(model, data)
    assert actual.stretch.size == 0 and actual.grid_force.any()
    assert_array_equal(actual.grid_velocity, actual.free_velocity)


@pytest.mark.simulator
def test_zero_particles(advance):
    model = _model(particles=0, neighbors=0)
    data = mpm_fiber_batch.build(model, 7, np.float32).create()
    for name in state.CLEAR:
        getattr(data, name).fill(9)
    actual = advance(model, data)
    for name in state.GRID:
        assert_array_equal(getattr(actual, name), 0)


@pytest.mark.simulator
def test_outside_and_endpoint(advance):
    model, _, data = _scene(7, np.float32, planes=0)
    data.particle_position[1, 0, 0] = 2
    data.particle_position[2, 0] = data.grid_position[2, -1]
    actual = advance(model, data)
    assert not actual.neighbor_valid[1, 0].any()
    assert_array_equal(actual.current_direction[1, 0], 0)
    assert actual.weight[2, 0, -1] == 1
