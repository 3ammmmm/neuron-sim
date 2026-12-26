"""Exact batched MPM frame transitions with real transfer stages.

The kernel cases run identical state transitions in the NKI simulator and on compiler-simulated trn2 programs.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import layout, loader
from neuron_sim.mpm.core.mpm_batch_state import static as schema
from neuron_sim.mpm.core.mpm_batch_state import reference as batch
from neuron_sim.mpm.core.mpm_batch_state import reference as numpy_ref
from neuron_sim.mpm.core import mpm_particle_grid
from neuron_sim.mpm.core.mpm_quadratic_transfer import reference as mpm_quadratic_transfer
from neuron_sim.mpm.material.mpm_elastic_step.reference import mpm_elastic_step
from neuron_sim.mpm.core.mpm_grid_to_particle.reference import mpm_grid_to_particle as gather
from neuron_sim.mpm.core.mpm_grid_update.reference import mpm_grid_update as update
from neuron_sim.mpm.core.mpm_layout import ADVECT, G2P, P2G, UPDATE
from neuron_sim.mpm.core.mpm_particle_advection.reference import mpm_particle_advection as advect
from neuron_sim.mpm.core.mpm_state_layout import AFFINE_G2P, ELASTIC_STEP, QUADRATIC
from neuron_sim.types import Binding, make_data_class

SMALL = (2, (4, 3, 2), 8, 0)
LARGE = (3, (6, 4, 5), 27, 2)
GEOMETRY = dict(origin=[0, 0, 0], spacing=1)
HISTORY = ('particle_position', 'particle_velocity', 'deformation_gradient', 'affine', 'volume_ratio', 'plastic_ratio')


def _model(particles, grid, neighbors, planes):
    values = dict(unrelated=900, mpm_nneighbor=neighbors, mpm_grid_shape=' '.join(map(str, grid)),
                  mpm_nparticle=particles)
    if planes:
        values['mpm_nplane'] = planes
    xml = ''.join(f'<numeric name="{key}" data="{value}"/>' for key, value in values.items())
    return loader.put_model(mujoco.MjModel.from_xml_string(f'<mujoco><custom>{xml}</custom></mujoco>'))


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.fixture(params=[1, 129])
def nenv(request):
    return request.param


def test_binding():
    assert batch.BINDING is schema.BINDING
    assert schema.BINDING == Binding('mpm_batch_state', HISTORY, HISTORY + schema.SCRATCH)
    names = [spec.name for spec in schema.FIELDS]
    assert len(names) == len(set(names))
    assert sorted(names) == sorted(schema.BINDING.writes + schema.READ_ONLY)
    assert not set(names).intersection(layout.table(None))
    assert {'node_index', 'weight', 'neighbor_valid', 'weight_gradient'} <= set(schema.SCRATCH)
    assert {'particle_mass', 'particle_valid', 'grid_position', 'reference_volume'} <= set(schema.READ_ONLY)


@pytest.mark.parametrize('sizes', [SMALL, LARGE])
def test_initialization(sizes, dtype, nenv):
    particles, grid, neighbors, planes = sizes
    model = _model(*sizes).cast(dtype)
    plan = batch.build(model, nenv)
    data = plan.create()
    nodes = int(np.prod(grid))
    assert plan.grid_shape == grid
    assert data.dtype == dtype
    assert data.particle_position.shape == (nenv, particles, 3)
    assert data.grid_mass.shape == (nenv, nodes)
    assert data.grid_momentum.shape == (nenv, nodes, 3)
    assert data.reaction.shape == (nenv, planes, 3)
    assert data.weight_gradient.shape == (nenv, particles, neighbors, 3)
    assert data.node_index.dtype == np.int32
    assert data.neighbor_valid.dtype == np.bool_
    assert plan.logical['grid_velocity'].shape == (*grid, 3)
    identity = np.broadcast_to(np.eye(3, dtype=dtype), (nenv, particles, 3, 3))
    assert_array_equal(data.deformation_gradient, identity, strict=True)
    assert_array_equal(data.volume_ratio, 1)
    assert_array_equal(data.plastic_ratio, 1)
    for name in schema.SCRATCH:
        assert_array_equal(getattr(data, name), 0)
    for name in schema.READ_ONLY:
        assert not getattr(data, name).flags.writeable


def test_static_extension(monkeypatch, dtype):
    original = layout.extensions()
    monkeypatch.setattr(layout, 'extensions', lambda: (*original, schema))
    first, second = _model(*SMALL), _model(*LARGE)
    for model, particles, nodes, neighbors in [(first, 2, 24, 8), (second, 3, 120, 27), (first, 2, 24, 8)]:
        data = loader.make_data(model, 1, dtype)
        assert data.node_index.shape == (1, particles, neighbors)
        assert data.grid_velocity.shape == (1, nodes, 3)
        assert layout.tile_shape(batch.BatchLayout.fields['grid_mass'], model, 2) == (128, 2, nodes)
        data.grid_velocity[0, -1] = [1, 2, 3]
        data.time[0] = 4
        data.particle_position.fill(7)
        fresh = batch.run(model, data)
        assert fresh.time is data.time
        assert_array_equal(fresh.time, 4)
        assert_array_equal(fresh.particle_position, 7)
        assert_array_equal(fresh.grid_velocity, 0)
        assert not np.shares_memory(fresh.particle_position, data.particle_position)
        result = loader.get_data(model, data)
        data.grid_velocity.fill(0)
        assert_array_equal(result['grid_velocity'][0, -1], np.array([1, 2, 3], dtype), strict=True)


def test_selective_reset(dtype, nenv):
    plan = batch.build(_model(*LARGE), nenv, dtype)
    source = np.arange(nenv * 3, dtype=dtype).reshape(nenv, 3) + 2
    initial = plan.load(dict(plastic_ratio=source, particle_mass=source, grid_mass=np.ones((nenv, 120), dtype)))
    current = plan.load(dict(particle_mass=source))
    source.fill(-1)
    for name in schema.BINDING.writes:
        getattr(current, name).fill(7)
    mask = np.arange(nenv) % 3 == 2
    mask[-1] = True
    fresh = plan.reset(current, mask, initial)
    for name in schema.BINDING.writes:
        value = getattr(fresh, name)
        assert_array_equal(value[~mask], True if value.dtype == bool else 7)
        assert_array_equal(value[mask], getattr(initial, name)[mask] if name in HISTORY else 0)
        assert not np.shares_memory(value, getattr(current, name))
    assert_array_equal(fresh.particle_mass, np.arange(nenv * 3).reshape(nenv, 3) + 2)
    assert fresh.particle_mass is current.particle_mass
    assert_array_equal(current.grid_mass, 7)
    default = plan.reset(current, mask)
    assert_array_equal(default.deformation_gradient[-1, 1], np.eye(3, dtype=dtype), strict=True)
    assert_array_equal(default.plastic_ratio[mask], 1)
    assert_array_equal(default.particle_velocity[mask], 0)


def test_swap_all_fields(dtype, nenv):
    plan = batch.build(_model(*LARGE), nenv, dtype)
    data = plan.create()
    for offset, name in enumerate(HISTORY, 1):
        getattr(data, name).fill(offset)
    for name in schema.SCRATCH:
        getattr(data, name).fill(9)
    new = plan.begin_step(data)
    for offset, name in enumerate(HISTORY, 1):
        assert_array_equal(getattr(new, name), offset)
        assert not np.shares_memory(getattr(data, name), getattr(new, name))
    for name in schema.SCRATCH:
        assert_array_equal(getattr(new, name), 0)
        assert getattr(data, name).all()
    exported = plan.get(new)
    exported['affine'].fill(0)
    assert_array_equal(new.affine, 4)


def test_affine_history(dtype):
    plan = batch.build(_model(*SMALL), 1, dtype)
    data = plan.load(dict(particle_valid=np.array([[True, False]])))
    data.affine.fill(4)
    data.particle_velocity.fill(9)
    velocity = np.zeros((1, 2, 3), dtype)
    affine = np.zeros((1, 2, 3, 3), dtype)
    new = plan.commit(AFFINE_G2P, data, (velocity, affine))
    assert_array_equal(new.affine[:, 0], 0)
    assert_array_equal(new.affine[:, 1], 4)
    assert_array_equal(new.particle_velocity[:, 0], 0)
    assert_array_equal(new.particle_velocity[:, 1], 9)


def test_scatter_round_trip(dtype, nenv):
    plan = batch.build(_model(*SMALL), nenv, dtype)
    mass = np.arange(1, nenv + 1, dtype=dtype)
    data = plan.load(dict(particle_position=np.full((nenv, 2, 3), [1, 2, 1], dtype),
                          particle_velocity=np.full((nenv, 2, 3), [2, 0, -1], dtype),
                          particle_mass=np.stack((mass, mass), axis=1), particle_valid=np.ones((nenv, 2), bool)))
    for node in (11, 17):
        result = mpm_particle_grid.run(**plan.arguments(P2G, data, **GEOMETRY))
        frame = plan.store(P2G, data, result)
        expected = np.zeros((nenv, 24), dtype)
        expected[:, node] = 2 * mass
        assert_array_equal(frame.grid_mass, expected, strict=True)
        assert_array_equal(frame.grid_momentum, expected[..., None] * np.array([2, 0, -1], dtype), strict=True)
        data = plan.begin_step(frame)
        assert_array_equal(data.grid_mass, 0)
        data.particle_position[..., 0] += 1


def test_quadratic_commit(dtype, nenv):
    plan = batch.build(_model(*LARGE), nenv, dtype)
    data = plan.load(dict(particle_position=np.ones((nenv, 3, 3), dtype),
                          particle_velocity=np.full((nenv, 3, 3), [[1, 0, 0], [3, 0, 0], [9, 0, 0]], dtype),
                          particle_mass=np.ones((nenv, 3), dtype), particle_valid=np.full((nenv, 3), [1, 1, 0], bool)))
    for center in (26, 46):
        result = mpm_quadratic_transfer.run(**plan.arguments(QUADRATIC, data, **GEOMETRY, dt=0.5))
        assert_array_equal(result.node_index[:, :2, 13], center)
        assert_array_equal(result.grid_mass[:, center], 27 / 32)
        data = plan.commit(QUADRATIC, data, result)
        assert_array_equal(data.particle_velocity[..., 0], np.full((nenv, 3), [2, 2, 9], dtype), strict=True)
        assert_array_equal(data.particle_position[:, 2], 1)
        assert_array_equal(data.grid_mass, 0)
        assert_array_equal(data.neighbor_valid, False)
        assert_array_equal(data.weight_gradient, 0)
    assert_array_equal(data.particle_position[:, :2, 0], 3)


def test_elastic_commit(dtype, nenv):
    plan = batch.build(_model(*SMALL), nenv, dtype)
    data = plan.load(dict(particle_position=np.full((nenv, 2, 3), 0.5, dtype),
                          particle_mass=np.ones((nenv, 2), dtype), particle_valid=np.ones((nenv, 2), bool),
                          reference_volume=np.ones((nenv, 2), dtype)))
    data.deformation_gradient[..., 0, 0] = 2
    for speed, position in [(0.5, 0.625), (1, 0.875)]:
        args = plan.arguments(ELASTIC_STEP, data, **GEOMETRY, gravity=[2, 0, 0], dt=0.25)
        result = mpm_elastic_step(**args)
        assert_array_equal(result.grid_mass.sum(axis=1), 2)
        data = plan.commit(ELASTIC_STEP, data, result)
        assert_array_equal(data.particle_position[..., 0], position)
        assert_array_equal(data.particle_velocity[..., 0], speed)
        assert_array_equal(data.deformation_gradient[..., 0, 0], 2)
        assert_array_equal(data.volume_ratio, 2)
        assert_array_equal(data.grid_velocity, 0)
        assert_array_equal(data.grid_momentum, 0)


@pytest.mark.parametrize('sizes', [(-1, (2, 3, 4), 8, 0), (1, (1, 3, 4), 8, 0), (1, (2, 3, 4), 2.5, 0),
                                   (1, (4096, 4096, 4096), 8, 0)])
def test_bad_dimensions(sizes):
    with pytest.raises(ValueError):
        batch.build(_model(*sizes), 1)


def test_empty_and_rejected_exchange():
    plan = batch.build(_model(0, (3, 2, 4), 0, 0), 0)
    data = plan.begin_step(plan.create())
    assert data.weight.shape == (0, 0, 0)
    assert data.grid_force.shape == (0, 24, 3)
    with pytest.raises(ValueError):
        plan.reset(data, np.zeros(0, np.int32))
    with pytest.raises(ValueError):
        plan.reset(data, np.zeros((0, 1), bool))
    with pytest.raises(ValueError):
        plan.begin_step(batch.build(_model(*SMALL), 0).create())
    with pytest.raises(TypeError):
        plan.load(dict(plastic_ratio=np.zeros((0, 0), np.float32)))
    with pytest.raises(ValueError):
        plan.load(dict(grid_mass=np.zeros((0, 3, 2, 4))))


KERNEL_SMALL = (2, (2, 2, 2), 2, 0)
KERNEL_LARGE = (3, (3, 2, 4), 27, 2)


def model_for(sizes):
    particles, grid, neighbors, planes = sizes
    fields = dict(nparticle=particles, grid_shape=' '.join(map(str, grid)), nneighbor=neighbors, nplane=planes)
    entries = ''.join(f'<numeric name="mpm_{key}" data="{value}"/>' for key, value in fields.items())
    model = mujoco.MjModel.from_xml_string(f'<mujoco><custom>{entries}</custom></mujoco>')
    return loader.put_model(model).cast(np.float32)


@pytest.fixture(params=['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def backend(request, tmp_path, monkeypatch):
    from neuron_sim.runtime.conv import CAPACITY, Kernel

    if request.param == 'level2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from tests.support.compiled import compile_trn2

    launches = []
    simulate_batch = Kernel.simulate_batch

    def launch(kernel, *args):
        assert 0 < kernel.sbuf_peak <= CAPACITY
        launches.append(kernel.segment)
        if request.param == 'level1':
            return simulate_batch(kernel, *args)
        folder = tmp_path / str(len(launches))
        folder.mkdir()
        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return outputs

    monkeypatch.setattr(Kernel, 'simulate_batch', launch)
    yield launches
    assert schema.BINDING.segment in launches


def dirty(plan, seed=13):
    rng = np.random.default_rng(seed)
    values = {}
    for name, tensor in plan.exchange.items():
        if tensor.dtype == bool:
            values[name] = rng.integers(0, 2, tensor.shape).astype(bool)
        elif tensor.dtype == np.int32:
            values[name] = rng.integers(2**25, 2**26, tensor.shape, dtype=np.int32)
        else:
            values[name] = rng.standard_normal(tensor.shape, dtype=np.float32)
    return plan.load(values)


def check(actual, expected, original):
    for name in schema.BINDING.writes + schema.READ_ONLY:
        value = getattr(actual, name)
        assert_array_equal(value, getattr(expected, name), strict=True, err_msg=name)
        if name in schema.READ_ONLY:
            assert value is getattr(original, name)
        else:
            assert not np.shares_memory(value, getattr(original, name))


@pytest.mark.simulator
@pytest.mark.filterwarnings('error::RuntimeWarning')
@pytest.mark.parametrize('nenv,groups', [(1, 1), (7, 2), (129, 1)])
def test_exchange(backend, nenv, groups):
    from neuron_sim.mpm.core.mpm_batch_state import kernel as device

    model = model_for(KERNEL_SMALL)
    plan = numpy_ref.build(model, nenv)
    data = dirty(plan)
    kernel = device.build(model, groups)
    assert device.BINDING is numpy_ref.BINDING is schema.BINDING
    assert (kernel.reads, kernel.writes) == (schema.STATE, schema.STATE + schema.SCRATCH)
    actual = kernel.simulate(data)
    assert len(backend) == (nenv + 128 * groups - 1) // (128 * groups)
    check(actual, plan.begin_step(data), data)
    if nenv == 129:
        args = list(kernel.batches(data))[-1]
        for array in args:
            array[1:] = -987
        outputs = kernel.simulate_batch(*args)
        for name, output in zip(kernel.output_names, outputs, strict=True):
            ref = getattr(actual, name)[-1]
            assert output.shape == (128, groups, *ref.shape)
            assert output.dtype == (np.float32 if ref.dtype == np.float32 else np.int32)
            assert_array_equal(output[0].reshape(ref.shape), ref)
            assert_array_equal(output[1:], -987 if name in schema.STATE else 0)


@pytest.mark.simulator
@pytest.mark.filterwarnings('error::RuntimeWarning')
@pytest.mark.usefixtures('backend')
@pytest.mark.parametrize('restore', [False, True])
def test_local_reset(restore):
    from neuron_sim.mpm.core.mpm_batch_state import kernel as device

    model = model_for(KERNEL_LARGE)
    plan = numpy_ref.build(model, 129)
    data = dirty(plan)
    initial = dirty(plan, 29) if restore else None
    mask = np.arange(plan.nenv) % 3 == 2
    before = plan.get(data)
    expected = plan.reset(data, mask, initial)
    kernel = device.build(model, mode='restore' if restore else 'reset')
    actual = kernel.simulate(device.reset_inputs(data, mask, initial))
    check(actual, expected, data)
    for name, value in before.items():
        assert_array_equal(getattr(data, name), value, strict=True)
    if not restore:
        assert_array_equal(actual.deformation_gradient[-1, 0], np.eye(3, dtype=np.float32), strict=True)


@pytest.mark.simulator
@pytest.mark.filterwarnings('error::RuntimeWarning')
@pytest.mark.usefixtures('backend')
def test_layout_rebuild():
    from neuron_sim.mpm.core.mpm_batch_state import kernel as device

    first, second = model_for(KERNEL_SMALL), model_for(KERNEL_LARGE)
    small, large = device.build(first), device.build(second)
    assert device.build(first) is small and small is not large
    for model, kernel, other in ((first, small, large), (second, large, small)):
        plan = numpy_ref.build(model, 7)
        data = dirty(plan)
        check(kernel.simulate(data), plan.begin_step(data), data)
        with pytest.raises(ValueError, match='layout'):
            other.simulate(data)


@pytest.mark.simulator
@pytest.mark.filterwarnings('error::RuntimeWarning')
@pytest.mark.usefixtures('backend')
@pytest.mark.parametrize('selected', [False, True])
def test_uniform_reset(selected):
    from neuron_sim.mpm.core.mpm_batch_state import kernel as device

    model = model_for(KERNEL_SMALL)
    plan = numpy_ref.build(model, 7)
    data = dirty(plan)
    mask = np.full(7, selected)
    kernel = device.build(model, 2, mode='reset')
    actual = kernel.simulate(device.reset_inputs(data, mask))
    check(actual, plan.reset(data, mask), data)
    with pytest.raises(ValueError, match='boolean mask'):
        device.reset_inputs(data, mask.astype(np.int32))


@pytest.mark.simulator
@pytest.mark.filterwarnings('error::RuntimeWarning')
@pytest.mark.usefixtures('backend')
def test_empty_particles():
    from neuron_sim.mpm.core.mpm_batch_state import kernel as device

    model = model_for((0, (2, 3, 2), 0, 0))
    plan = numpy_ref.build(model, 1)
    data = dirty(plan)
    actual = device.build(model).simulate(data)
    check(actual, plan.begin_step(data), data)
    assert_array_equal(actual.grid_velocity, 0)


@pytest.mark.simulator
@pytest.mark.filterwarnings('error::RuntimeWarning')
@pytest.mark.usefixtures('backend')
@pytest.mark.parametrize('mode', ['affine', 'quadratic'])
def test_promote(mode):
    from neuron_sim.mpm.core.mpm_batch_state import kernel as device

    model = model_for(KERNEL_LARGE)
    plan = numpy_ref.build(model, 7)
    data = dirty(plan).replace(particle_valid=np.tile([True, True, False], (7, 1)),
                               particle_mass=np.tile(np.array([1, 0, 2], np.float32), (7, 1)))
    velocity = np.zeros_like(data.particle_velocity)
    if mode == 'affine':
        result = velocity, -data.affine
        ports = device.affine_inputs(data, *result)
        expected = plan.commit(AFFINE_G2P, data, result)
    else:
        ports = data.replace(particle_velocity_new=velocity, particle_position=-data.particle_position)
        result = tuple(getattr(ports, name) for name in QUADRATIC.writes)
        expected = plan.commit(QUADRATIC, data, result)
    actual = device.build(model, mode=mode).simulate(ports)
    check(actual, expected, data)
    assert_array_equal(actual.particle_velocity[:, 0], 0)


def run_stage(kernel, plan, stage, data, reference, **params):
    args = plan.arguments(stage, data, **params)
    expected = reference(**args)
    values = {}
    for name in kernel.reads:
        value = args[name]
        if name in ('gravity', 'dt'):
            value = np.broadcast_to(value, (plan.nenv, *value.shape))
        values[name] = value
    for port, name in zip(kernel.writes, stage.writes, strict=True):
        values[port] = np.empty(plan.native(stage)[name].shape, np.float32)
    inputs = make_data_class(values)(plan.nenv, plan.dtype, **values)
    outputs = kernel.simulate(inputs)
    result = tuple(getattr(outputs, name) for name in kernel.writes)
    for value, ref in zip(result, expected if stage == P2G else (expected,), strict=True):
        assert_array_equal(value, ref, strict=True)
    return result if stage == P2G else result[0]


@pytest.mark.simulator
@pytest.mark.filterwarnings('error::RuntimeWarning')
def test_stage_roundtrip(backend):
    from neuron_sim.mpm.core.mpm_batch_state import kernel as device
    from neuron_sim.mpm.core.mpm_grid_to_particle import kernel as mpm_grid_to_particle
    from neuron_sim.mpm.core.mpm_grid_update import kernel as mpm_grid_update
    from neuron_sim.mpm.core.mpm_particle_advection import kernel as mpm_particle_advection
    from neuron_sim.mpm.core import mpm_particle_to_grid

    model = model_for(KERNEL_SMALL)
    plan = numpy_ref.build(model, 7)
    data = dirty(plan).replace(particle_position=np.tile(np.array([[0, 0, 0], [1, 1, 1]], np.float32), (7, 1, 1)),
                               particle_velocity=np.arange(42, dtype=np.float32).reshape(7, 2, 3) / 8,
                               particle_mass=np.tile(np.array([1, 2], np.float32), (7, 1)),
                               particle_valid=np.arange(14).reshape(7, 2) % 3 != 1)
    data = device.build(model).simulate(data)
    grid = mpm_particle_to_grid.Grid(plan.nparticle, (0, 0, 0), 1, plan.grid_shape)
    scatter = mpm_particle_to_grid.build(grid)
    result = run_stage(scatter, plan, P2G, data, mpm_particle_grid.run, origin=grid.origin, spacing=grid.spacing)
    data = plan.store(P2G, data, result)
    grid_update = mpm_grid_update.build(nnode=plan.nnode)
    result = run_stage(grid_update, plan, UPDATE, data, update, gravity=[0, -2, 1], dt=.25)
    data = plan.store(UPDATE, data, result)
    data.node_index[:] = [[0, 7], [7, 0]]
    data.weight[:] = [.75, .25]
    data.neighbor_valid[:] = True
    data.neighbor_valid[-1, 0] = False
    transfer = mpm_grid_to_particle.build(nnode=plan.nnode, nparticle=plan.nparticle, nneighbor=plan.nneighbor)
    result = run_stage(transfer, plan, G2P, data, gather)
    data = plan.store(G2P, data, result)
    advance = mpm_particle_advection.build(nparticle=plan.nparticle)
    position = run_stage(advance, plan, ADVECT, data, advect, dt=.125)
    expected = plan.commit(ADVECT, data, position)
    actual = device.build(model, mode='commit').simulate(plan.store(ADVECT, data, position))
    check(actual, expected, data)
    assert_array_equal(actual.particle_velocity[-1, 0], 0)
    assert_array_equal(actual.grid_mass, 0)
    run_stage(scatter, plan, P2G, actual, mpm_particle_grid.run, origin=grid.origin, spacing=grid.spacing)
    assert len(backend) == 7
