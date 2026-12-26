"""Exercise the exported scalar intervals on independent device-style buffers."""

from dataclasses import replace
from math import prod

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import loader, step_extension
from neuron_sim.runtime.shard import shard_assignment
from neuron_sim.mpm.core import step_mpm
from neuron_sim.mpm.core import mpm_shard_layout as shard
from neuron_sim.mpm.core import mpm_step_state as state


def model(groups=None, particles=3):
    numerics = dict(nparticle=particles, grid_shape='2 3 4', nneighbor=8, nplane=1)
    if groups is not None:
        numerics.update(ngroup=groups, fiber_materials='1 0 0 1 1 4 0 1 0 0.5 1 8')
    xml = ''.join(f'<numeric name="mpm_{key}" data="{value}"/>' for key, value in numerics.items())
    return loader.put_model(mujoco.MjModel.from_xml_string(f'<mujoco><custom>{xml}</custom></mujoco>'))


def frame(ports):
    values = {}
    for ordinal, (name, shape) in enumerate(ports.shapes.items(), 1):
        data = np.arange(prod(shape)).reshape(shape) + ordinal * 100000
        values[name] = data.astype(ports.dtypes[name])
    ids = values['particle_id']
    values['particle_valid'][:] = ids % 4 != 0
    ids[~values['particle_valid']] = -1
    values['node_index'] %= 24
    if ports.materials is not None:
        values['group_id'][~values['particle_valid']] = -1
        values['material_slot'][:] = np.where(values['group_id'] == -1, -1, values['group_id'] % 2)
        values['activation'][:] = values['group_id'] % 8 / 8
    ports.validate(values, ports.axes)
    return values


@pytest.mark.parametrize('groups', [None, 0, 3])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_split_and_reassemble(groups, nenv):
    source = model(groups)
    ports = state.build(source, nenv, np.float32)
    committed = frame(ports)
    incoming = {name: np.zeros_like(array) for name, array in committed.items()}
    shards = shard_assignment.assign_shards(nenv, [2, 5], [128], env_ids=list(reversed(range(nenv))))
    for part in shards:
        rows = list(part.env_ids)
        plan = shard.build(source, nenv, part.batch_width, zip(rows, range(len(rows)), strict=True), axes=ports.axes)
        assert plan.binding == ports.binding
        assert tuple(field.name for field in plan.copies) == ports.binding.reads
        assert tuple(field.name for field in plan.rebuild) == state.CLEAR
        assert {field.name for field in plan.rebuild if field.role == 'grid'} == {
            'grid_mass', 'grid_momentum', 'grid_force', 'grid_velocity', 'free_velocity', 'impulse'}
        assert all(not field.transfers for field in plan.rebuild)
        assert plan.padding == tuple(range(len(rows), 128))
        for field in plan.copies + plan.rebuild:
            name = field.name
            assert field.shape == committed[name].shape[1:]
            assert field.axes == ports.axes[name][1:]
            assert field.dtype == (np.float32 if committed[name].dtype == np.float32 else np.int32)
        for field in plan.copies:
            name = field.name
            original = committed[name].astype(field.dtype)
            local = np.full((128, *field.shape), -7, field.dtype)
            for move in field.transfers:
                local.flat[move.target] = original.flat[move.source]
            assert_array_equal(local[:len(rows)], original[rows])
            assert_array_equal(local[len(rows):], -7)
            for move in field.transfers:
                incoming[name].flat[move.source] = local.flat[move.target]
    for name in ports.binding.reads:
        assert incoming[name].tobytes() == committed[name].tobytes()
    ports.validate_exchange(committed, incoming, ports.axes)


def test_sparse_scatter_preserves_unselected_rows_and_holes():
    source = model(2)
    plan = shard.build(source, 7, 6, [(6, 2), (0, 5), (4, 1)])
    assert plan.padding == (0, 3, 4)
    for field in plan.copies:
        width = prod(field.shape)
        local = np.arange(6 * width, dtype=field.dtype).reshape(6, width)
        global_data = np.full((7, width), -9, field.dtype)
        for move in field.transfers:
            global_data.flat[move.source] = local.flat[move.target]
        assert_array_equal(global_data[[0, 4, 6]], local[[5, 1, 2]])
        assert_array_equal(global_data[[1, 2, 3, 5]], -9)


def test_registered_advance_and_lifetimes():
    source = model()
    advance = step_mpm.extension(state.build(source, 3))
    configured = step_extension.with_extensions(source, advance)
    plan = shard.build(configured, 3, 4, [(1, 0)])
    assert plan.binding == advance.binding
    fields = {field.name: field for field in plan.copies}
    assert fields['env_id'].shape == () and fields['env_id'].transfers[0].source == range(1, 2)
    assert fields['particle_id'].role == 'identity'
    assert fields['particle_position'].role == fields['particle_velocity'].role == 'particle_state'
    assert {name for name, field in fields.items() if field.role == 'material_history'} == {
        'deformation_gradient', 'affine', 'volume_ratio', 'plastic_ratio'}
    assert fields['grid_position'].role == fields['external_force'].role == 'input'
    assert fields['grid_position'].shape == (24, 3)
    assert not any(field.role.startswith('fiber') for field in plan.copies)


def test_fiber_declarations_even_without_slots():
    source = model(0, particles=0)
    declaration = step_extension.StepExtension(state.WITH_FIBERS, 'advance', state.build(source, 1).fields)
    plan = shard.build(source, 1, 128, [(0, 127)], extension=declaration)
    assert {field.name for field in plan.copies if field.role == 'fiber_declaration'} == {'group_id', 'material_slot'}
    assert {field.name for field in plan.copies if field.role == 'fiber_history'} == {
        'reference_direction', 'activation', 'current_direction', 'stretch', 'fiber_energy'}
    assert all(not field.transfers for field in plan.copies if 0 in field.shape)
    assert 'mpm_fiber_materials' not in plan.binding.reads


def test_empty_batch():
    plan = shard.build(model(), 0, 0, [])
    assert not plan.padding and all(not field.transfers for field in plan.copies)


def test_registered_binding_cannot_read_last_grid():
    source = model()
    advance = step_mpm.extension(state.build(source, 2))
    binding = replace(advance.binding, reads=(*advance.binding.reads, 'grid_mass'))
    configured = step_extension.with_extensions(source, replace(advance, binding=binding))
    with pytest.raises(ValueError, match='ports'):
        shard.build(configured, 2, 2, [(0, 1)])


@pytest.mark.parametrize('change', ['write_input', 'read_scratch', 'read_unknown'])
def test_registered_extension_cannot_add_other_ports(change):
    source = model()
    advance = step_mpm.extension(state.build(source, 2))
    reads, writes = advance.binding.reads, advance.binding.writes
    if change == 'write_input':
        writes = (*writes, 'particle_mass')
    if change == 'read_scratch':
        reads = (*reads, 'grid_velocity')
    if change == 'read_unknown':
        reads = (*reads, 'not_a_field')
    binding = replace(advance.binding, reads=reads, writes=writes)
    if change == 'read_unknown':
        # A field no model, Data or extension state declares is refused when the extension is registered
        # (step_extension's own check), so the layout sees it only as an unregistered declaration.
        with pytest.raises(ValueError, match='unknown extension fields'):
            step_extension.with_extensions(source, replace(advance, binding=binding))
        with pytest.raises(ValueError, match='ports'):
            shard.build(source, 2, 2, [(0, 1)], extension=replace(advance, binding=binding))
        return
    configured = step_extension.with_extensions(source, replace(advance, binding=binding))
    with pytest.raises(ValueError, match='ports'):
        shard.build(configured, 2, 2, [(0, 1)])


@pytest.mark.parametrize('mapping', [[(1, 0), (1, 1)], [(0, 1), (1, 1)], [(2, 0)], [(0, 3)],
                                     [(-1, 0)], [(0, -1)], [(True, 1)], [(1, np.bool_(False))], [(1.5, 0)]])
def test_bad_rows(mapping):
    with pytest.raises(ValueError):
        shard.build(model(), 2, 3, mapping)


def test_equal_size_particle_group_axes_swapped():
    source = model(3)
    ports = state.build(source, 3)
    axes = dict(ports.axes, stretch=('env', 'group', 'particle'))
    with pytest.raises(ValueError, match='axes'):
        shard.build(source, 3, 3, [(0, 0)], axes=axes)


@pytest.mark.parametrize('fault', ['base', 'extra', 'order', 'write', 'phase', 'entry', 'kind'])
def test_reject_misplaced_fibers(fault):
    source = model(None if fault == 'extra' else 3)
    ports = state.build(model(None if fault == 'base' else 3), 3)
    binding, fields = ports.binding, ports.fields
    if fault == 'order':
        fields = (*fields[:-2], fields[-1], fields[-2])
    if fault == 'write':
        binding = replace(binding, writes=(*binding.writes, 'material_slot'))
    if fault == 'entry':
        binding = replace(binding, segment='mpm_step_entry')
    if fault == 'kind':
        fields = (*fields[:-1], replace(fields[-1], kind='int'))
    extension = step_extension.StepExtension(binding, 'solve' if fault == 'phase' else 'advance', fields)
    with pytest.raises(ValueError, match='MPM|fiber'):
        shard.build(source, 3, 3, [(0, 0)], extension=extension)
