"""Row map of the attached MPM frame onto a shard through ``sim.tool``."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.mpm.core import mpm_shard_layout
from neuron_sim.runtime import step_extension
from tests.mpm.wiring.test_mpm_volume_projection import scene_sim

MAPPING = [(2, 0), (0, 1)]


@pytest.mark.parametrize('fiber', [False, True], ids=['elastic', 'fibers'])
def test_tool_maps_the_attached_frame(fiber):
    sim, _ = scene_sim(nenv=3, fiber=fiber)
    plan = sim.tool('mpm_shard_layout', physical_envs=4, mapping=MAPPING)
    assert plan == mpm_shard_layout.build(sim._model, 3, 4, MAPPING)
    assert plan.padding == (2, 3)
    frame = sim.solver('mpm').read()
    assert tuple(field.name for field in plan.copies) == plan.binding.reads
    for field in plan.copies:
        source = frame[field.name].astype(field.dtype)
        local = np.zeros((4, *field.shape), field.dtype)
        for move in field.transfers:
            local.flat[move.target] = source.flat[move.source]
        assert_array_equal(local[0], source[2])
        assert_array_equal(local[1], source[0])
        assert not local[2:].any()


def _moved(plan, frame):
    """Scatter every copied field of ``frame`` with the plan's transfers and check the shard rows."""
    for field in plan.copies:
        source = frame[field.name].astype(field.dtype)
        assert source.shape[1:] == field.shape
        local = np.zeros((4, *field.shape), field.dtype)
        for move in field.transfers:
            local.flat[move.target] = source.flat[move.source]
        assert_array_equal(local[0], source[2])
        assert_array_equal(local[1], source[0])
        assert not local[2:].any()


def test_tool_maps_the_host_composition():
    sim, _ = scene_sim(nenv=3, stress='mpm_fluid_stress')
    plan = sim.tool('mpm_shard_layout', physical_envs=4, mapping=MAPPING)
    extension, = [item for item in step_extension.declarations(sim._model)
                  if item.binding.segment == 'mpm_step_entry']
    assert plan.binding == extension.binding
    assert tuple(field.name for field in plan.copies) == plan.binding.reads
    assert {field.name for field in plan.rebuild} == set(plan.binding.writes) - set(plan.binding.reads)
    _moved(plan, sim.solver('mpm').read())


def test_tool_maps_the_host_advance_reads():
    zero3, zero33 = np.zeros((1, 3)), np.zeros((1, 3, 3))
    load = ops.Use('mpm_spatial_load', center=zero3, half_extent=np.ones((1, 3)), region_velocity=zero3,
                   acceleration=zero3, gradient=zero33, region_material=np.full(1, -1), enabled=np.zeros(1, bool))
    sim, _ = scene_sim(nenv=3, force_terms=(load,))
    plan = sim.tool('mpm_shard_layout', physical_envs=4, mapping=MAPPING)
    assert 'time' in plan.binding.reads
    time, = [field for field in plan.copies if field.name == 'time']
    assert (time.role, time.shape, time.axes) == ('input', (), ())
    assert [(move.source, move.target) for move in time.transfers] == [(range(2, 3), range(0, 1)),
                                                                     (range(0, 1), range(1, 2))]


def test_tool_maps_added_fields():
    sim, _ = scene_sim(nenv=3, terms=(ops.Use('mpm_species_transport', diffusivity=.5, exchange=False),))
    solver = sim.solver('mpm')
    frame = solver.read()
    frame['material_id'][:] = np.arange(frame['material_id'].size).reshape(frame['material_id'].shape) % 2
    frame['species_fraction'][:] = np.arange(frame['species_fraction'].size).reshape(
        frame['species_fraction'].shape) + 1
    solver.write(material_id=frame['material_id'], species_fraction=frame['species_fraction'])
    plan = sim.tool('mpm_shard_layout', physical_envs=4, mapping=MAPPING)
    names = tuple(field.name for field in plan.copies)
    assert names[:len(plan.binding.reads)] == plan.binding.reads
    added = {field.name: field for field in plan.copies if field.role == 'added_state'}
    assert set(added) == {'material_id', 'species_fraction'}
    for name in added:
        assert added[name].axes == ('particle',)
        assert added[name].shape == solver.fields[name][0]
    assert added['material_id'].dtype == np.int32
    mass, = [field for field in plan.copies if field.name == 'particle_mass']
    assert added['species_fraction'].dtype == mass.dtype
    _moved(plan, frame)
