"""The wide FEM stages: one environment over P partitions, elements and nodes meeting on the matrix engine.

A mesh whose elastic step does not fit one SBUF partition runs the four ``fem_resident`` stages at 128 partitions
per environment, on the simulator (``fem_step_entry``'s staged form) and on trainium (the resident program).
Tests without a marker check the path choice on the host. Simulator tests build the wide stages and run them in
the NKI simulator against the NumPy reference (``fem_elastic_step``) on the 1,536-tetrahedron beam and a voxel
block of 3,072 tetrahedra, against today's one-partition stages on the 192-tetrahedron beam, and with several
environments sharing a partition block (P = 32).

Tolerances: a gather reads one value per item, so per-element values follow today's kernels; a scatter sums in
the matrix engine's order, so node sums (masses, loads, forces) and what follows from them (inverse mass,
position, velocity, reaction) agree to float32 rounding of the summation order: each value within
``16 eps (1 + |reference|)`` plus ``1e-5`` of the field's largest magnitude in its environment (of the change,
for position and velocity).
"""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.fem.core import fem_step_state as state
from neuron_sim.fem.core import step_fem
from neuron_sim.runtime import launcher, layout
from tests.fem.core.test_step_fem_behaviour import _replay, _snapshot, _start

STAGES = ('fem_deform', 'fem_material', 'fem_reduce', 'fem_advance')
ELEMENT = tuple(name for name in state.BINDING.writes if state.AXES[name][1] == 'element')
NODE = tuple(name for name in state.BINDING.writes if state.AXES[name][1] == 'node')
SCENES = {                      # Box size (m), voxel edge (m), (tetrahedra, nodes)
    'small': ((0.4, 0.1, 0.1), 0.05, (192, 81)),        # the beam of examples/fem/beam.py: fits one partition
    'beam': ((0.4, 0.1, 0.1), 0.025, (1536, 425)),      # the same beam at 0.025 m
    'block': ((0.2, 0.2, 0.2), 0.025, (3072, 729)),     # a voxel cube of 8 x 8 x 8 cells
    'bar': ((0.85, 0.1, 0.1), 0.05, (408, 162)),        # fits one partition on trainium, not on the simulator
}


def _mesh(kind):
    from neuron_sim.deformables import build_fem, samplers, shapes
    from neuron_sim.deformables.materials import FemElastic

    size, spacing, counts = SCENES[kind]
    tets = samplers.tetrahedralize(shapes.Box(size), spacing)
    material = FemElastic(youngs_modulus=2e5, density=1000., bulk_damping=2., shear_damping=1.)
    mesh = build_fem.fem_mesh(tets.points, tets.tets, material)
    assert (mesh.ntet, mesh.nnode) == counts
    return mesh


def _scene(kind, nenv=2, seed=17):
    """A mesh of ``kind`` and a deformed, moving state: one face pinned, some elements inactive, a zero dt."""
    from neuron_sim.deformables import build_fem

    mesh = _mesh(kind)
    rng = np.random.default_rng(seed)
    shape = (nenv, mesh.nnode, 3)
    data = build_fem.fem_state(mesh, nenv, np.float32, position=mesh.reference + rng.uniform(-1e-3, 1e-3, shape),
                               velocity=rng.uniform(-.05, .05, shape), acceleration=(0., 0., -9.81), density=1000.,
                               valid=True, dt=1e-4, inv_mass=0.)
    data.env_id[:] = 40 + np.arange(nenv)
    data.fixed[:, mesh.reference[:, 0] <= mesh.reference[:, 0].min() + 1e-6] = True
    data.valid[1:, ::17] = False
    data.dt[:, 5] = 0.
    data.density[0, 3] = 500.
    return mesh, data


def _close(actual, expected, before, names, rtol=1e-5):
    """Assert every field of ``names`` agrees within the module's tolerance; return the worst ratio."""
    eps = np.finfo(np.float32).eps
    worst = 0.
    for name in names:
        got, want = getattr(actual, name), getattr(expected, name)
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32, name
        assert_array_equal(np.isfinite(got), np.isfinite(want), name)
        finite = np.isfinite(want)
        reference = np.where(finite, want, 0).astype(np.float64)
        change = reference - getattr(before, name) if name in state.MOTION else reference
        scale = np.abs(change).reshape(len(change), -1).max(axis=1).reshape((-1,) + (1,) * (change.ndim - 1))
        bound = 16 * eps * (1 + np.abs(reference)) + rtol * scale
        error = np.abs(np.where(finite, got, 0) - reference)
        ratio = float(np.max(error / bound, initial=0))
        assert ratio <= 1, (name, ratio)
        worst = max(worst, ratio)
    return worst


def _held(actual, before):
    """Held nodes keep their position and velocity bits; inactive elements get zero element values."""
    held = before.fixed | (before.dt == 0)
    for name in state.MOTION:
        assert getattr(actual, name)[held].tobytes() == getattr(before, name)[held].tobytes(), name
    for name in ELEMENT:
        assert_array_equal(getattr(actual, name)[~before.valid], 0, name)
    assert_array_equal(actual.reaction[before.fixed], -actual.total_force[before.fixed])
    assert_array_equal(actual.reaction[~before.fixed], 0)


# The path choice (host only)


@pytest.mark.parametrize(('kind', 'device', 'expected'), [
    ('small', 'sim', 1), ('small', 'trn', 1), ('beam', 'sim', 128), ('beam', 'trn', 128), ('block', 'sim', 128),
    ('block', 'trn', 128), ('bar', 'sim', 128), ('bar', 'trn', 1), ('beam', 'reference', 1), ('beam', None, 1),
])
def test_wide_path_only_for_meshes_beyond_one_partition(kind, device, expected):
    """The wide stages run only where today's kernels do not fit one partition (``build_fem._step_bytes``)."""
    from neuron_sim.deformables import build_fem

    mesh = _mesh(kind)
    assert step_fem._partitions(mesh, device) == expected
    if device in ('sim', 'trn'):
        fits = build_fem._step_bytes(mesh.ntet, mesh.nnode, device) <= build_fem._PARTITION_BYTES
        assert fits == (expected == 1)
    # material history and the terms advance keep one partition
    assert step_fem._partitions(mesh, device, history=True) == 1
    assert step_fem._partitions(mesh, device, advance=step_fem.Advance()) == 1


@pytest.mark.parametrize('device', ['sim', 'trn'])
def test_enable_uses_the_builders_rule_beyond_the_wide_bound(device):
    """``step_fem._partitions`` is ``build_fem._path_partitions``: a mesh beyond the wide bound (the 98,304-tetrahedron
    box of the builder tests) keeps 128 partitions per environment and takes the streamed stages, as ``scene.build``
    chooses it; the stream blocks and their refusals are ``step_fem._stream_blocks`` (tests/fem/core/
    test_fem_stream_stages.py and the builder tests)."""
    from neuron_sim.deformables import build_fem

    for kind in SCENES:
        mesh = _mesh(kind)
        assert step_fem._partitions(mesh, device) == build_fem._path_partitions(mesh.ntet, mesh.nnode, device)
        if step_fem._partitions(mesh, device) == 128:
            assert build_fem._path(mesh.ntet, mesh.nnode, device) == 'wide'
            assert step_fem._stream_blocks(mesh, 2) is None             # the wide stages fit: no stream blocks
    box = SimpleNamespace(ntet=98304, nnode=18785)     # _partitions reads only the two counts
    assert build_fem._path_partitions(box.ntet, box.nnode, device) == 128
    assert build_fem._path(box.ntet, box.nnode, device) == 'stream'
    assert step_fem._partitions(box, device) == 128
    assert step_fem._partitions(box, device, history=True) == 1      # history keeps one partition (no wide form)
    assert step_fem._partitions(box, 'reference') == 1


def test_prepare_records_the_partitions():
    from neuron_sim.sim import Sim
    from tests.fem.core.test_step_fem_behaviour import XML

    mesh, data = _scene('beam')
    base = Sim(XML, data.nenv, 'cpu')._model
    wide, initial = step_fem._prepare(base, mesh, data, False, device='sim')
    assert layout.partitions(wide) == 128 and layout.PARTITIONS not in base.stat
    assert initial.keys() == {spec.name for spec in state.FIELDS}
    assert layout.partitions(step_fem._prepare(base, mesh, data, False)[0]) == 1          # no device: today's
    assert layout.partitions(step_fem._prepare(base, mesh, data, False, partitions=32)[0]) == 32
    assert layout.partitions(step_fem._prepare(base, mesh, data, False, device='sim', partitions=1)[0]) == 1
    small, small_data = _scene('small')
    assert layout.partitions(step_fem._prepare(base, small, small_data, False, device='trn')[0]) == 1
    for partitions in (3, 0, True, 256):
        with pytest.raises(ValueError, match='divide 128'):
            step_fem._prepare(base, mesh, data, False, partitions=partitions)
    uniform = data.replace(dt=np.full_like(data.dt, 1e-4))         # the history advance takes one dt
    with pytest.raises(ValueError, match='elastic FEM advance'):
        step_fem._prepare(base, mesh, uniform, True, partitions=128)


def test_wide_fields_are_the_wide_ports():
    fields = step_fem._wide_fields(state.FIELDS, 128)
    assert step_fem._wide_fields(state.FIELDS, 1) is state.FIELDS
    for before, after in zip(state.FIELDS, fields, strict=True):
        if before.name == 'env_id':
            assert after is before
            continue
        assert after.tile == 'wide' and after.tile_fill == (0. if before.name == 'valid' else None)
        assert (after.name, after.shape, after.kind) == (before.name, before.shape, before.kind)


# The exchange tables (host, the kernel module imports nki)


@pytest.mark.parametrize('partitions', [128, 32])
def test_stage_tables_are_the_step7_layout(partitions):
    """The stages use the step-7 layout in mesh order, its corner table laid out for every environment of a
    launch and padded with NONE."""
    from neuron_sim.fem.core import fem_wide_layout
    from neuron_sim.runtime.exchange_ops import static

    fem_resident = pytest.importorskip('neuron_sim.fem.core.fem_resident')
    mesh = _mesh('beam')
    xs = fem_resident._layout(mesh.tets, mesh.nnode, partitions)
    assert_array_equal(xs.mesh.tet_order, np.arange(mesh.ntet))
    assert_array_equal(xs.mesh.node_order, np.arange(mesh.nnode))
    assert fem_wide_layout.check(xs.mesh) is xs.mesh                    # every corner read once and added once
    rows = layout.wide_rows(mesh.ntet, partitions)
    assert (xs.tet_rows, xs.node_rows) == (rows, layout.wide_rows(mesh.nnode, partitions))
    assert (xs.gather, xs.scatter) == (xs.mesh.gather, xs.mesh.scatter)
    assert xs.corners.shape == (128, rows, 4) and xs.corners.dtype == np.float32
    placement = layout.Placement(partitions, 'wide', static.NONE)
    padding = layout.Placement(partitions, 'wide', 0.).spread(np.ones((1, mesh.ntet, 4), np.float32)) == 0
    for env in range(128 // partitions):
        block = xs.corners[env * partitions:(env + 1) * partitions]
        assert_array_equal(placement.join(block, 1, (mesh.ntet, 4))[0], static.index_table(mesh.tets, partitions))
        assert np.all(block[padding] == static.NONE)


# Simulator: build, then run against the reference


@pytest.fixture
def launches(monkeypatch):
    """Record the FEM kernels launched and run each in the NKI simulator, witnessed."""
    from neuron_sim.runtime import conv as _conv
    from tests.support.kernel_contract_checks import simulator_only

    observed = []
    original = _conv.Kernel.simulate_batch

    def launch(kernel, *args):
        if not kernel.segment.startswith('fem_'):
            return original(kernel, *args)
        observed.append(kernel.segment)
        assert kernel.G == 1 and 0 < kernel.sbuf_peak <= _conv.CAPACITY
        with simulator_only():
            return original(kernel, *args)

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)
    yield observed
    launcher.set_recorder(None)


@pytest.mark.simulator
def test_wide_program_shape():
    """The 1,536-tetrahedron beam: four wide stages at P = 128, every port a wide field, within one partition."""
    from neuron_sim.fem.core import fem_resident, fem_step_entry
    from neuron_sim.runtime import conv as _conv

    mesh, data = _scene('beam')
    model = _start(mesh, data, False)._model
    assert layout.partitions(model) == 128
    program = fem_resident.build(model)
    assert program is fem_resident.build(model) and program.partitions == 128
    assert [leaf.path for leaf in program.steps] == ['deform', 'material', 'reduce', 'advance']
    assert tuple(program.commits) == fem_step_entry.BINDING.writes
    assert program.specs.keys() - program.slots.keys() == set(fem_step_entry.BINDING.reads)
    rows = {'element': layout.wide_rows(mesh.ntet, 128), 'node': layout.wide_rows(mesh.nnode, 128)}
    for leaf in program.steps:
        kernel = leaf.kernel
        assert kernel.partitions == 128 and kernel.batch_envs == 1
        for port in kernel.reads + kernel.writes:
            fill = 0. if port == 'valid' else None
            assert kernel.placement(port) == layout.Placement(128, 'wide', fill), (leaf.path, port)
        for port, shape in zip(kernel.reads, kernel.shapes, strict=True):
            axis = 'element' if port in ('valid', 'density', 'elastic_force', 'viscous_force', 'gradient',
                                         'gradient_rate') else 'node'
            assert shape[:3] == (128, 1, rows[axis]), (leaf.path, port)
        assert 0 < kernel.sbuf_estimate <= kernel.sbuf_peak <= _conv.CAPACITY
        assert kernel.live_peak <= kernel.sbuf_estimate
    # only deform (the corner gathers) and reduce (gathers and node sums) issue matrix-engine instructions
    tensor = {leaf.path: leaf.kernel.instructions.get('Tensor', 0) for leaf in program.steps}
    assert tensor['material'] == tensor['advance'] == 0 and tensor['deform'] > 0 and tensor['reduce'] > 0
    # the simulator's form launches the same kernels
    staged = fem_step_entry.build(model.cast(np.float32))
    assert isinstance(staged, _conv.LocalPlan)
    with pytest.raises(ValueError, match='material history'):
        fem_step_entry.build(model.cast(np.float32), history=True)


@pytest.mark.simulator
def test_meshes_that_fit_keep_todays_kernels():
    """The 192-tetrahedron beam keeps the fused simulator kernel and the one-partition resident stages."""
    from neuron_sim.fem.core import fem_resident, fem_step_entry

    mesh, data = _scene('small')
    model = _start(mesh, data, False)._model
    assert layout.partitions(model) == 1 and layout.PARTITIONS not in model.stat
    assert isinstance(fem_step_entry.build(model.cast(np.float32)), fem_step_entry.StepKernel)
    program = fem_resident.build(model)
    assert program.partitions == 1
    assert all(leaf.kernel.partitions == 1 and not leaf.kernel.port_tiles for leaf in program.steps)


@pytest.mark.simulator
@pytest.mark.parametrize('kind', ['beam', 'block'])
def test_staged_simulator_step_matches_the_reference(launches, kind):
    """One Sim step on the simulator runs the four wide stages, one launch each per environment."""
    mesh, data = _scene(kind)
    sim = _start(mesh, data, False)
    assert layout.partitions(sim._model) == 128
    before = _snapshot(sim)
    sim.step(1)
    assert launches == list(STAGES) * data.nenv
    record = launcher.last_run()['steps'][-1]
    assert record['execution'] == 'simulator' and 0 < record['sbuf_peak']
    actual = _snapshot(sim)
    expected = _replay(mesh, before, False)
    for spec in state.FIELDS:
        if spec.name not in state.BINDING.writes:
            assert getattr(actual, spec.name).tobytes() == getattr(before, spec.name).tobytes(), spec.name
    _held(actual, before)
    _close(actual, expected, before, state.BINDING.writes)
    assert np.any(actual.internal_force != 0) and not np.array_equal(actual.position, before.position)


@pytest.mark.simulator
def test_staged_form_with_another_topic_declared(launches):
    """A Sim that declares another topic's advance next to the FEM one (``ns.fem.Options.attach`` beside a PBD or
    SPH body) gets the same staged form: the stages are built with the FEM advance as their only declaration,
    as on trainium, and the step matches the reference."""
    from dataclasses import replace

    from neuron_sim.fem.core import fem_resident, fem_step_entry
    from neuron_sim.runtime import conv as _conv, plan
    from neuron_sim.types import Binding

    mesh, data = _scene('beam')
    sim = _start(mesh, data, False)
    model = sim._model
    other = plan.StepExtension(Binding('other_topic_advance', (), ()), 'advance')
    shared = replace(model, stat={**model.stat, plan.EXTENSION_KEY: (*plan.declarations(model), other)})
    assert layout.partitions(shared) == 128 and len(plan.declarations(shared)) == 2
    with pytest.raises(ValueError, match='elastic FEM advance'):
        fem_resident.build(shared)                  # the stage builder itself takes the FEM advance alone
    staged = fem_step_entry.build(shared.cast(np.float32))
    assert isinstance(staged, _conv.LocalPlan)
    before = _snapshot(sim)
    after = staged.run(before, lambda kernel, *args: kernel.simulate_batch(*args))
    assert launches == list(STAGES) * data.nenv
    _held(after, before)
    _close(after, _replay(mesh, before, False), before, state.BINDING.writes)


@pytest.mark.simulator
def test_trainium_program_of_the_bar_in_the_simulator(launches, monkeypatch):
    """The 408-tetrahedron bar: the simulator runs it on the wide stages (the fused kernel does not fit one
    partition), trainium on today's four one-partition stages (they fit). Both programs run here in the
    simulator against the reference, so the program trainium runs for the bar is checked too."""
    from neuron_sim.fem.core import fem_step_entry

    mesh, data = _scene('bar')
    assert (step_fem._partitions(mesh, 'sim'), step_fem._partitions(mesh, 'trn')) == (128, 1)

    def run(device):
        with monkeypatch.context() as patch:            # the model trainium's enable makes, built on a sim Sim
            choose = step_fem._partitions
            patch.setattr(step_fem, '_partitions', lambda mesh, _, *args, **kwargs: choose(mesh, device, *args,
                                                                                            **kwargs))
            sim = _start(mesh, data, False)
        program = step_fem._resident_program(sim._model)
        assert program.partitions == layout.partitions(sim._model) == (128 if device == 'sim' else 1)
        before = _snapshot(sim)
        return before, fem_step_entry._run_program(program, before, lambda kernel, *args: kernel.simulate_batch(
            *args))

    for device in ('sim', 'trn'):
        launches.clear()
        before, actual = run(device)
        assert launches == list(STAGES) * (data.nenv if device == 'sim' else 1)
        _held(actual, before)
        _close(actual, _replay(mesh, before, False), before, state.BINDING.writes)


@pytest.mark.simulator
@pytest.mark.parametrize('partitions', [128, 32])
def test_wide_stages_agree_with_one_partition(monkeypatch, partitions):
    """The 192-tetrahedron beam on today's stages and on the wide ones: per-element outputs are equal, node sums
    agree to float32 rounding of the summation order."""
    from neuron_sim.fem.core import fem_resident, fem_step_entry
    from tests.support.kernel_contract_checks import simulator_only

    mesh, data = _scene('small', nenv=5)

    def run(P):
        with monkeypatch.context() as patch:
            patch.setattr(step_fem, '_partitions', lambda *args, **kwargs: P)
            sim = _start(mesh, data, False)
        program = fem_resident.build(sim._model)
        assert program.partitions == P
        before = _snapshot(sim)
        with simulator_only():
            return before, fem_step_entry._run_program(program, before, lambda kernel, *args: kernel.simulate_batch(
                *args))

    before, narrow = run(1)
    _, wide = run(partitions)
    for name in ELEMENT:
        assert_array_equal(getattr(wide, name), getattr(narrow, name), name)
    _close(wide, narrow, before, NODE)
    _close(wide, _replay(mesh, before, False), before, state.BINDING.writes)


@pytest.mark.simulator
def test_shared_blocks_keep_environments_apart(monkeypatch):
    """P = 32: four environments share each exchange block and the last launch is padded. A NaN position in one
    environment leaves the others bit for bit as without it; the node sums of its element forces are NaN."""
    from neuron_sim.fem.core import fem_resident, fem_step_entry
    from tests.support.kernel_contract_checks import simulator_only

    mesh, data = _scene('small', nenv=6)
    monkeypatch.setattr(step_fem, '_partitions', lambda *args, **kwargs: 32)
    sim = _start(mesh, data, False)
    program = fem_resident.build(sim._model)
    clean = _snapshot(sim)
    poisoned = clean.replace(position=clean.position.copy())
    poisoned.position[1, 7, 2] = np.nan

    def step(before):
        with simulator_only():
            return fem_step_entry._run_program(program, before, lambda kernel, *args: kernel.simulate_batch(*args))

    good, bad = step(clean), step(poisoned)
    _close(good, _replay(mesh, clean, False), clean, state.BINDING.writes)
    others = np.arange(data.nenv) != 1
    for name in state.BINDING.writes:
        assert_array_equal(getattr(bad, name)[others], getattr(good, name)[others], name)
    for name in ('internal_force', 'total_force'):
        assert np.isnan(getattr(bad, name)[1]).all(), name
    assert_array_equal(bad.nodal_load[1], good.nodal_load[1])          # its body loads are finite
    assert np.isnan(bad.strain[1]).any()


# Trainium's resident program, with the device runtime stubbed and each stage run in the simulator


def _handle(array):
    return SimpleNamespace(shape=array.shape, dtype=array.dtype, tensor_ref=array)


@pytest.fixture
def resident(monkeypatch):
    from neuron_sim.runtime import conv as _conv, device as _device, resident_plan as _resident_plan
    from tests.support.kernel_contract_checks import simulator_only

    calls = []

    def execute(kernel, inputs, outputs):
        calls.append(kernel.segment)
        args = [inputs[key].reshape(shape) for key, shape in zip(kernel.reads, kernel.shapes, strict=True)]
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        with simulator_only():
            results = kernel.simulate_batch(*args)
        for key, result in zip(kernel.writes, results, strict=True):
            assert result.dtype == outputs[key].dtype
            outputs[key][:] = result.reshape(outputs[key].shape)

    def prepare(step, specs):
        kernel = step.kernel
        return (SimpleNamespace(model_ref=kernel), {key: key for key in kernel.reads},
                {key: key for key in kernel.writes})

    def allocate(name, spec):
        return _handle(np.full(spec.stored_shape, np.nan, spec.dtype))

    monkeypatch.setattr(_device, '_runtime', lambda: (None, SimpleNamespace(execute=execute)))
    monkeypatch.setattr(_resident_plan, '_compile', prepare)
    monkeypatch.setattr(_resident_plan, '_allocate', allocate)
    return calls


def _wide_device_data(model, before):
    """Resident fields of ``before`` stored as the wide stages read them: batches of ``128 / P`` environments."""
    from neuron_sim.runtime import device as _device

    partitions = layout.partitions(model)
    specs = step_fem._wide_fields(state.FIELDS, partitions)
    placements = {spec.name: layout.placement(spec, model) for spec in specs if spec.shape}
    data = _device.DeviceData(before.nenv, before.dtype, {}, {}, {}, placements=placements)
    envs = layout.envs_per_batch(1, partitions)
    for name, item in placements.items():
        array = getattr(before, name)
        data.fields[name] = array.shape[1:], array.dtype
        handles = []
        for start in range(0, before.nenv, envs):
            rows = np.arange(start, start + envs)
            rows[rows >= before.nenv] = 0
            handles.append(_handle(np.ascontiguousarray(item.spread(array[rows]),
                                                        dtype=_device._physical_dtype(array.dtype))))
        data.tensors[name] = handles
    return data


def _wide_read(data, before):
    values = {}
    for name in state.BINDING.writes:
        item = data.placements[name]
        parts = [item.join(handle.tensor_ref, item.envs(), data.fields[name][0]) for handle in data.tensors[name]]
        values[name] = np.concatenate(parts)[:before.nenv].astype(getattr(before, name).dtype)
    return before.replace(**values)


@pytest.mark.simulator
@pytest.mark.parametrize('kind', ['beam', 'block'])
def test_resident_wide_program_matches_the_reference(resident, kind):
    from neuron_sim.fem.core import fem_resident

    mesh, data = _scene(kind)
    sim = _start(mesh, data, False)
    before = _snapshot(sim)
    device = _wide_device_data(sim._model, before)
    bound = fem_resident.bind(sim._model, device)
    assert bound.batches == data.nenv
    launches = bound.run()
    assert [(record['path'], record['batch']) for record in launches] == [
        (leaf.path, batch) for leaf in bound.program.steps for batch in range(data.nenv)]
    assert resident == ['fem_' + record['path'] for record in launches]
    actual = _wide_read(device, before)
    _held(actual, before)
    _close(actual, _replay(mesh, before, False), before, state.BINDING.writes)
