"""The cell-sorted SPH advance for Sim (``step_sph_sorted``): the user view, the stored layout and the cpu step.

NumPy only, no marker, except the stage kernels' program (simulator marker, it builds NKI kernels). The cpu step is
the reference model ``sph_sorted_step.reference.run`` on the stored fields, so it is compared to that model exactly.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim.sph.core import step_sph_sorted as sorted_step
from neuron_sim.sph.core.sph_sorted_step import reference
from neuron_sim.sph.core.sph_sorted_step import static
from neuron_sim.types import make_data_class
from tests.runtime.test_step_extension_behaviour import XML

SPACING = 0.05
SUPPORT = 2 * SPACING
SKIN = 0.5 * SPACING
LOWER, UPPER = (-0.1, -0.1, -0.05), (0.35, 0.35, 0.4)


def _config(nboundary=12, viscosity=0.05, pair_outputs=False):
    dims = static.plan(4 * 4 * 5, nboundary, 2 if nboundary else 0, LOWER, UPPER, SUPPORT, SKIN, SPACING,
                       pair_outputs=pair_outputs)
    fields = {name: getattr(dims, name) for name in ('nparticle', 'nboundary', 'nwall', 'neighbors', 'grid_shape',
                                                       'origin', 'cell_size', 'nparam', 'pair_outputs')}
    return sorted_step.Config(**fields, viscosity=viscosity)


def _snapshot(config, nenv=2, seed=3, uniform=True):
    """A jittered block of liquid in shuffled slots and, with boundary samples, a floor (wall 0) and a moving side
    wall (wall 1)."""
    rng = np.random.default_rng(seed)
    snap = sorted_step.state(config, nenv)
    lattice = np.indices((4, 4, 5)).reshape(3, -1).T
    count = len(lattice)
    snap.pos[:] = 0.02 + SPACING * (lattice[rng.permutation(count)] + rng.uniform(-0.1, 0.1, (nenv, count, 3)))
    snap.vel[:] = rng.normal(0, 0.1, (nenv, count, 3))
    snap.mass[:] = 1000 * SPACING ** 3
    snap.material_params[:] = (1000.0, 50.0)
    snap.valid[0, 3] = False
    force = np.array([0.0, 0.0, -9.81]) * snap.mass[..., None]
    snap.external_force[:] = force if uniform else force * rng.uniform(0.5, 1.5, (nenv, count, 1))
    snap.support[:], snap.skin[:], snap.dt[:] = SUPPORT, SKIN, 1e-3
    if config.nboundary:
        b = config.nboundary
        half = b // 2
        floor = np.stack([np.linspace(0, 0.2, half), np.full(half, 0.1), np.full(half, -0.02)], axis=1)
        side = np.stack([np.full(b - half, -0.03), np.linspace(0, 0.2, b - half), np.full(b - half, 0.1)], axis=1)
        snap.boundary_pos[:] = np.concatenate([floor, side])
        snap.boundary_mass[:] = 1000 * SPACING ** 3
        snap.boundary_valid[:] = True
        snap.boundary_valid[1, 0] = False
        snap.wall_id[:] = np.repeat([0, 1], [half, b - half]).astype(np.int32)
        snap.wall_id[~snap.boundary_valid] = -1                             # an invalid sample reads back -1
        snap.wall_vel[:, 1] = (0.1, 0.0, 0.0)
        snap.wall_center[:, 1] = (-0.03, 0.1, 0.1)
    return snap


def _data(stored, nenv, dtype=np.float32):
    return make_data_class(tuple(stored))(nenv, np.dtype(dtype), **stored)


def _entry(config, snap):
    names = ('pos', 'vel', 'mass', 'valid', 'material_params', 'external_force', 'dt')
    if config.nboundary:
        names += ('boundary_pos', 'boundary_mass', 'boundary_valid', 'wall_id', 'wall_center', 'wall_vel',
                  'wall_omega')
    return {name: getattr(snap, name) for name in names}


@pytest.mark.parametrize("nboundary", [0, 12])
def test_store_keeps_the_user_view_and_the_contract(nboundary):
    config = _config(nboundary)
    snap = _snapshot(config)
    stored = sorted_step.store(config, snap)
    assert set(stored) == {'sph_' + spec.name for spec in static.sorted_fields(config)}
    plain = {name.removeprefix('sph_'): value for name, value in stored.items()}
    static.check_sorted_layout(config, static.sorted_fields(config), SimpleNamespace(nenv=2, dtype=np.float32, **plain))
    view = sorted_step.view(config, stored)
    for name in sorted_step.WRITABLE:
        assert_array_equal(view[name], getattr(snap, name), strict=True, err_msg=name)
    for name in sorted_step.DIAGNOSTICS:
        assert not view[name].any(), name
    # the sort of the store is the reference model's build at support + skin
    slots = sorted_step._slots(config, snap)
    cache = reference.build(slots, reference.active(slots), snap.support, snap.skin, config)
    for name, value in zip(reference.Cache._fields, cache, strict=True):
        key = {'pos': 'cache_pos', 'active': 'cache_active', 'support': 'cache_support', 'skin': 'cache_skin'}
        assert_array_equal(plain[key.get(name, name)], np.asarray(value).astype(plain[key.get(name, name)].dtype),
                           err_msg=name)


def test_view_fields_describe_the_view():
    config = _config()
    view = sorted_step.view(config, sorted_step.store(config, _snapshot(config)))
    shapes = sorted_step.view_fields(config)
    assert shapes.keys() == view.keys()
    for name, (tail, dtype) in shapes.items():
        assert view[name].shape == (2, *tail) and view[name].dtype == dtype, name


@pytest.mark.parametrize("nboundary", [0, 12])
def test_cpu_step_is_the_reference_model(monkeypatch, nboundary):
    config = _config(nboundary)
    monkeypatch.setattr(sorted_step, "_config", lambda model: config)
    snap = _snapshot(config)
    stored = sorted_step.store(config, snap)
    data = _data(stored, 2)
    entry = _entry(config, snap)
    _, cache = sorted_step.load(config, stored)                              # the lists the store built
    for turn in range(3):
        data = sorted_step.run(None, data)
        expected = reference.run(config, entry, snap.support, snap.skin, config.viscosity, cache)
        cache = expected['cache']
        view = sorted_step.view(config, data)
        for name in ('pos', 'vel', *sorted_step.DIAGNOSTICS):
            assert_array_equal(view[name], expected[name].astype(view[name].dtype), err_msg=f'{name} {turn}')
        assert_array_equal(view['rebuild'], expected['rebuild'])
        assert_array_equal(view['overflow'], expected['overflow'])
        if nboundary:
            assert_array_equal(view['reaction'], expected['reaction'].astype(np.float32))
        assert_array_equal(view['order'], cache.order)
        entry = {**entry, 'pos': view['pos'], 'vel': view['vel']}
    # the store built the first lists, so the first step kept them (no rebuild without motion past half the skin)
    first = sorted_step.run(None, _data(stored, 2))
    assert not sorted_step.view(config, first)['rebuild'].any()


def test_cpu_step_keeps_each_particle_force_after_a_new_sort(monkeypatch):
    """A per-particle force is stored in cell order: after a step that sorts again it still belongs to its
    particle, and the step is the reference model with that force in slot order."""
    config = _config()
    monkeypatch.setattr(sorted_step, "_config", lambda model: config)
    snap = _snapshot(config, uniform=False)
    stored = sorted_step.store(config, snap)
    slots, cache = sorted_step.load(config, stored)
    n = config.nparticle
    # mirror the fluid in x (it stays in the grid): every slot moves past half the skin and the cells change
    moved = slots['pos'].copy()
    moved[:, :n, 0] = 0.24 - moved[:, :n, 0]
    old = np.array(stored['sph_order'])
    data = _data({**stored, 'sph_pos': sorted_step._to_cells(moved, old)}, 2)
    entry = {**_entry(config, snap), 'pos': moved[:, :n]}
    for turn in range(2):
        data = sorted_step.run(None, data)
        expected = reference.run(config, entry, snap.support, snap.skin, config.viscosity, cache)
        cache = expected['cache']
        view = sorted_step.view(config, data)
        assert_array_equal(view['external_force'], snap.external_force, err_msg=str(turn))
        for name in ('pos', 'vel', 'force', 'total_force'):
            assert_array_equal(view[name], expected[name].astype(view[name].dtype), err_msg=f'{name} {turn}')
        if not turn:
            assert view['rebuild'].all()
            assert (view['order'] != old).any()
        entry = {**entry, 'pos': view['pos'], 'vel': view['vel']}


def test_advance_declares_one_step_and_registers_its_segment():
    from neuron_sim import ops
    from neuron_sim.runtime import step_extension

    config = _config()
    model = ns.Sim(XML, 1, device='reference', dtype=np.float32)._model
    for device, role, entry in (('reference', 'reference', sorted_step.run), ('sim', 'kernel', sorted_step.build)):
        item, = sorted_step.advance(config, device)
        assert item.binding == sorted_step.binding(config) and item.config == config
        assert 'sph_external_force' in item.binding.writes
        assert {spec.name for spec in item.state} == {spec.name for spec in sorted_step.fields(config)}
        module = ops.locate(item.binding.segment, role)
        assert module.BINDING == item.binding and getattr(module, entry.__name__) is entry
        assert step_extension.declarations(step_extension.with_extensions(model, item))[-1] is item
    with pytest.raises(ValueError, match='unknown device'):
        sorted_step.advance(config, 'gpu')


def test_store_lays_diagnostics_out_in_the_new_order():
    config = _config()
    snap = _snapshot(config)
    outputs = sorted_step._zero_outputs(config, 2, np.float32)
    outputs['density'][:] = np.arange(config.nparticle)
    outputs['overflow'][:] = (True, False)
    view = sorted_step.view(config, sorted_step.store(config, snap, outputs))
    assert_array_equal(view['density'], outputs['density'])
    assert_array_equal(view['overflow'], (True, False))


def test_device_takes_one_external_force_per_environment():
    config = _config()
    uniform = _snapshot(config)
    for device in ('reference', 'sim', 'trn'):
        sorted_step.check_device(config, uniform, device)
    varied = _snapshot(config, uniform=False)
    sorted_step.check_device(config, varied, 'reference')
    sorted_step.store(config, varied, device='reference')
    for device in ('sim', 'trn'):
        with pytest.raises(ValueError, match='one external force for every particle'):
            sorted_step.store(config, varied, device=device)
    # the boundary slots carry the first particle's force, so a uniform force is the same at every position
    stored = sorted_step.store(config, uniform)
    force = stored['sph_external_force']
    assert_array_equal(force, np.broadcast_to(uniform.external_force[:, :1], force.shape))


def test_device_refuses_pair_outputs_off_cpu():
    config = _config(pair_outputs=True)
    snap = _snapshot(config)
    sorted_step.check_device(config, snap, 'reference')
    sorted_step.store(config, snap, device='reference')
    item, = sorted_step.advance(config, 'reference')
    assert item.config.pair_outputs
    for device in ('sim', 'trn'):
        with pytest.raises(ValueError, match='pair_outputs=True runs on cpu only'):
            sorted_step.store(config, snap, device=device)
        with pytest.raises(ValueError, match='pair_outputs=True runs on cpu only'):
            sorted_step.advance(config, device)
    sim = SimpleNamespace(_data=SimpleNamespace(nenv=2, dtype=np.dtype(np.float32)), _device='sim')
    with pytest.raises(ValueError, match='pair_outputs=True runs on cpu only'):
        ns.sph.Options(config, snap).attach(sim)


def test_check_state_refusals():
    config = _config()
    snap = _snapshot(config)
    with pytest.raises(ValueError, match='invalid pos'):
        sorted_step.check_state(config, snap.replace(pos=snap.pos[:, :-1]))
    with pytest.raises(ValueError, match='wider than the cell'):
        sorted_step.check_state(config, snap.replace(skin=np.full(2, config.cell_size, np.float32)))
    wall = snap.wall_id.copy()
    wall[0, 0] = 2
    with pytest.raises(ValueError, match='names a wall outside'):
        sorted_step.check_state(config, snap.replace(wall_id=wall))
    with pytest.raises(ValueError, match='viscosity'):
        _config(viscosity=-1.0)


def test_check_state_takes_the_list_radius_limit_of_a_long_grid():
    """Past about 1,000 cells on an axis the cells hold less than ``cell_size / (1 + CELL_MARGIN / 2)``: the check
    refuses what ``reference.build`` would refuse (``static.list_radius_limit``), and the default support fits."""
    dims = static.plan(1, 0, 0, (0.0, 0.0, 0.0), (3000.0, 1.0, 1.0), 0.75, 0.25, 0.5)
    fields = {name: getattr(dims, name) for name in ('nparticle', 'nboundary', 'nwall', 'neighbors', 'grid_shape',
                                                       'origin', 'cell_size', 'nparam', 'pair_outputs')}
    config = sorted_step.Config(**fields)
    limit = static.list_radius_limit(config)
    assert max(config.grid_shape) > 1000 and limit < config.cell_size / (1 + static.CELL_MARGIN / 2)
    snap = sorted_step.state(config, 1)
    assert snap.support[0] <= limit
    sorted_step.check_state(config, snap)
    sorted_step.store(config, snap)
    between = np.float32((limit + config.cell_size / (1 + static.CELL_MARGIN / 2)) / 2)
    assert limit < between
    with pytest.raises(ValueError, match='wider than the cell'):
        sorted_step.check_state(config, snap.replace(support=np.full(1, between, np.float32)))
    # a grid of today's sizes keeps the old default: the radius plan widened by CELL_MARGIN
    small = _config()
    assert sorted_step.state(small, 1).support[0] == np.float32(small.cell_size / (1 + static.CELL_MARGIN))


def test_config_sources():
    """``sources`` (the candidate blocks of the stage kernels) is None or a positive int; cpu ignores it."""
    config = _config()
    assert config.sources is None
    assert sorted_step.Config(**{**vars(config), 'sources': np.int64(4)}).sources == 4
    for bad in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match='sources'):
            sorted_step.Config(**{**vars(config), 'sources': bad})


def test_sph_options_refuse_what_the_sorted_advance_does_not_run():
    config = _config()
    snap = _snapshot(config)
    sim = SimpleNamespace(_data=SimpleNamespace(nenv=2, dtype=np.dtype(np.float32)), _device='reference')
    with pytest.raises(ValueError, match="runs the default Cartesian step only; it excludes terms="):
        ns.sph.Options(config, snap, terms=('sph_scalar_transport',)).attach(sim)
    with pytest.raises(TypeError, match='sorted_state'):
        ns.sph.Options(config, ns.sph.state(ns.sph.Config(nparticle=4, capacity=6))).attach(sim)


def test_sph_rigid_link_refuses_the_sorted_config():
    from neuron_sim.coupling.sph_rigid import sph_rigid_step

    config = _config()
    with pytest.raises(ValueError, match='the sph-rigid link runs on the all-pairs SPH step'):
        sph_rigid_step.prepare(SimpleNamespace(_model=None), config, _snapshot(config), boundary_local=None,
                               wall_body_id=None)


@pytest.mark.simulator
@pytest.mark.parametrize("nboundary", [0, 12])
def test_resident_program_chains_the_stage_kernels(nboundary):
    """The trainium program: five 128-partition leaves whose ports match the stored fields, the scratch tables
    private, every contract field a stage writes committed; the one trainium advance declares the same fields and
    binds exactly the program's inputs and commits."""
    sph_resident = pytest.importorskip("neuron_sim.sph.core.sph_resident")      # imports nki
    from neuron_sim.runtime import step_extension
    from neuron_sim.sph.core.sph_wide_step import static as wide_static

    config = _config(nboundary)
    program = sph_resident.build(config)
    assert [leaf.path for leaf in program.steps] == ['sort', 'ranges', 'lists', 'density', 'forces']
    assert program.partitions == 128
    assert not set(program.commits) & set(wide_static.SCRATCH)
    written = {port for leaf in program.steps for port in leaf.kernel.writes}
    contract = {spec.name for spec in static.sorted_fields(config)}
    assert set(program.commits) == written & contract
    item, = sorted_step.advance(config, 'trn', program.kernels)
    assert item.binding.segment == f'step_sph_sorted_wide_{int(bool(nboundary))}'
    assert set(item.binding.writes) == set(program.commits)
    reads, writes, plan = sorted_step._plan(config, program.kernels)
    assert (item.binding.reads, item.binding.writes) == (reads, writes)
    assert set(plan.inputs) == set(reads) and plan.outputs.keys() == set(writes)
    assert dict(item.stored_as) == {port: 'sph_' + port for port in reads + writes}
    declared = {spec.name: spec for spec in item.state}
    assert set(declared) == {'sph_' + name for name in contract}                # no scratch table is a field
    for kernel in program.kernels:
        for port in kernel.reads + kernel.writes:
            if port in wide_static.SCRATCH:
                continue
            spec = declared['sph_' + port]
            assert spec.tile == kernel.placement(port).tile, port
            assert spec.tile_fill == kernel.placement(port).fill, port
    # sort and forces both write pos and vel: as one extension the step commits each field once
    model = sorted_step.prepare(ns.Sim(XML, 1, device='reference', dtype=np.float32)._model, 'trn')
    declared = step_extension.with_extensions(model, item)
    assert step_extension.declarations(declared)[-1] is item
    # build(model) gives the same stages over the model's own fields, so bind(model, data) finds them in the batch
    stored = sph_resident.build(declared)
    assert [leaf.path for leaf in stored.steps] == ['advance/' + leaf.path for leaf in program.steps]
    assert stored.partitions == 128 and stored.kernels == program.kernels
    assert set(stored.commits) == {'sph_' + port for port in program.commits}
    assert set(stored.specs) - set(stored.slots) == {'sph_' + port for port in reads}
    for port in reads:
        assert stored.specs['sph_' + port] == program.specs[port], port


@pytest.mark.simulator
def test_stage_kernels_take_the_config_sources():
    """The stage kernels of the simulator and trainium read ``Config.sources`` candidate blocks per target block
    (None: the kernels' default, ``min(DEFAULT_SOURCES, rows)``)."""
    pytest.importorskip("nki")
    from neuron_sim.sph.core.sph_wide_step import static as wide_static

    config = _config()
    for item, sources in ((config, min(wide_static.DEFAULT_SOURCES, config.rows)),
                          (sorted_step.Config(**{**vars(config), 'sources': 2}), 2)):
        assert {kernel.layout.sources for kernel in sorted_step._wide_kernels(item)} == {sources}
