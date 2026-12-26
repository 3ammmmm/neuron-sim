"""The wide FEM path beyond the elastic step alone: the fem-rigid link, body loads and damping, partial reset, and
what stays refused.

A mesh whose elastic step does not fit one SBUF partition runs at 128 partitions per environment (one environment
per launch). On the simulator the fem-rigid link (``attach=``) runs there too: the material response is the four
wide stages, the link exchange keeps the links and bodies whole in every partition and meets the mesh nodes on the
matrix engine (``fem_rigid_exchange.kernel._build_wide``), and the commit is a wide node update
(``fem_rigid_step._wide_nodal``). On trainium the link keeps one partition and is refused beyond it. Terms,
material history, the link's variants and its heat term keep one partition and are refused with the reason.

Tests without a marker check tables, rules and refusals on the host, and partial reset of wide fields against an
in-memory trainium runtime. Simulator tests build the wide kernels and run them in the NKI simulator against the
NumPy reference: the wide exchange against ``fem_rigid_exchange.reference.run`` and against today's one-partition
exchange kernel, the wide node update against ``fem_nodal_step``, and the staged step with a changed body load,
with and without damping, and after a partial reset.

Tolerances: a gather reads one value per item, so the material points and everything the link computes from them
follow today's kernel; a scatter sums in the matrix engine's order, so node sums (node forces, internal forces) and
what follows from them agree to float32 rounding of the summation order: ``16 eps (1 + |reference|)`` plus
``1e-5`` of the field's largest magnitude in its environment (of the change, for position and velocity).
"""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.coupling.fem_rigid import fem_rigid_step
from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import reference as exchange_reference
from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import static as exchange
from neuron_sim.fem.core import fem_step_state as state
from neuron_sim.fem.core import step_fem
from neuron_sim.runtime import launcher, layout
from tests.fem.core.test_fem_wide_stages import SCENES, _close, _held, _mesh, _scene
from tests.fem.core.test_step_fem_behaviour import _replay, _snapshot, _start

LINKED = (0, 1, 2, 700, 1200, 1535)      # elements of the 1,536-tetrahedron beam that carry a link point
NONE = -1.0e6                            # runtime.exchange_ops.static.NONE


def _links(mesh, unbound=True):
    """Exchange links on ``mesh``: one point at the centroid of each element of ``LINKED`` (bound), and with
    ``unbound`` one point far outside its candidate element (owner -1); two bodies, body 1 carries the links."""
    tets = np.asarray(mesh.tets)
    reference = np.asarray(mesh.reference)
    elements = np.array(LINKED + ((0,) if unbound else ()))
    points = reference[tets[elements]].mean(axis=1)
    if unbound:
        points[-1] = reference.max(axis=0) + 1.0
    count = len(points)
    anchors = (np.arange(count * 3).reshape(count, 3) % 5 / 40).astype(reference.dtype)
    return exchange_reference.bind(reference, tets, points.astype(reference.dtype), elements[:, None],
                                   np.ones(count, np.int64), anchors, 2, node_id=np.asarray(mesh.node_id),
                                   element_id=np.asarray(mesh.element_id), link_id=100 + np.arange(count))


def _controls(links, data, seed=5):
    """Exchange inputs on the nodes of ``data``: moving bodies, springs on, one link switched off."""
    rng = np.random.default_rng(seed)
    nenv = data.nenv
    controls = exchange.make_data(links, nenv)
    controls.active[:] = True
    controls.active[1:, 2] = False
    controls.stiffness[:] = rng.uniform(1, 3, controls.stiffness.shape).astype(np.float32)
    controls.damping[:] = rng.uniform(.1, .5, controls.damping.shape).astype(np.float32)
    controls.xpos[:] = rng.uniform(-.1, .1, controls.xpos.shape).astype(np.float32)
    angle = rng.uniform(0, 1, nenv).astype(np.float32)
    controls.xquat[:, 1, 0], controls.xquat[:, 1, 3] = np.cos(angle / 2), np.sin(angle / 2)
    controls.omega[:, 1] = rng.uniform(-1, 1, (nenv, 3)).astype(np.float32)
    controls.body_velocity[:] = np.cross(controls.omega, controls.xpos)
    controls.body_fixed[:, 0] = True
    return controls.replace(position=data.position, velocity=data.velocity, fixed=data.fixed)


def _near(actual, expected, rtol=1e-5):
    """``actual`` within the module's tolerance of ``expected`` (integers exactly)."""
    if expected.dtype.kind != 'f':
        assert_array_equal(actual, expected)
        return
    assert actual.shape == expected.shape
    reference = expected.astype(np.float64)
    scale = np.abs(reference).reshape(len(reference), -1).max(axis=1).reshape((-1,) + (1,) * (reference.ndim - 1))
    bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(reference)) + rtol * scale
    assert np.all(np.abs(actual - reference) <= bound), float(np.max(np.abs(actual - reference) / bound))


# The link exchange tables (host; the kernel module imports nki)


def test_wide_exchange_tables_read_each_corner_and_add_each_link_once():
    kernel = pytest.importorskip('neuron_sim.coupling.fem_rigid.fem_rigid_exchange.kernel')
    mesh = _mesh('beam')
    links = _links(mesh)
    bound, gather, scatter, gathers, schedule = kernel._wide_tables(links)
    assert_array_equal(bound, np.arange(len(LINKED)))                  # the far point is not bound
    nodes = np.asarray(mesh.tets)[np.asarray(links.owner)[bound]]
    assert gather.shape == scatter.shape == (128, len(bound), 4) and gather.dtype == np.float32
    # every partition of a link row reads the same corner node (slot k is node k at P = 128)
    assert_array_equal(gather, np.broadcast_to(nodes.astype(np.float32), gather.shape))
    # the force of link row r is added in partition r % 128 only
    for row in range(len(bound)):
        assert_array_equal(scatter[row % 128, row], nodes[row])
        others = np.delete(np.arange(128), row % 128)
        assert np.all(scatter[others, row] == NONE)
    assert np.count_nonzero(scatter != NONE) == 4 * len(bound)
    rows = layout.wide_rows(mesh.nnode, 128)
    assert len(gathers) == 4
    for corner, entry in enumerate(gathers):
        assert len(entry) == len(bound)
        for row, blocks in enumerate(entry):
            assert nodes[row, corner] // 128 in blocks
    assert len(schedule) == rows
    for block, entry in enumerate(schedule):
        expected = sorted({row for row in range(len(bound)) if np.any(nodes[row] // 128 == block)})
        assert list(entry) == expected


# Rules and refusals (host)


@pytest.mark.parametrize('device', ['reference', 'sim', 'trn'])
def test_link_partitions_follow_the_device(device):
    from neuron_sim.errors import UnsupportedSettingError

    sim = SimpleNamespace(_device=device)
    for value in (None, 1):
        assert fem_rigid_step._link_partitions(sim, value, False) == 1
    if device == 'reference':                    # cpu ignores the partitions, as ns.fem.Options does
        assert fem_rigid_step._link_partitions(sim, 128, True) == 1
        return
    for value in (64, 2, True, 128.0):
        with pytest.raises(ValueError, match='partitions per environment is 1 or 128'):
            fem_rigid_step._link_partitions(sim, value, False)
    with pytest.raises(ValueError, match='material history keeps one partition'):
        fem_rigid_step._link_partitions(sim, 128, True)
    if device == 'sim':
        assert fem_rigid_step._link_partitions(sim, 128, False) == 128
        return
    with pytest.raises(UnsupportedSettingError) as caught:
        fem_rigid_step._link_partitions(sim, 128, False)
    assert isinstance(caught.value, NotImplementedError)
    message = str(caught.value)
    assert 'device "trainium"' in message and 'one SBUF partition per environment' in message
    assert 'cannot yet move a field between those two layouts' in message and '"simulator" or "cpu"' in message


def test_wide_link_refuses_terms_temperature_and_variants():
    from neuron_sim.coupling import solver as coupling

    wide = SimpleNamespace(_device='sim')
    arrays = dict(partitions=128, history=False)
    with pytest.raises(ValueError) as caught:
        coupling._fem_rigid_wide_extras(wide, arrays, ['fem_rigid_heat'], {'temperature': 1}, {'variant': 'fused'})
    message = str(caught.value)
    assert "fem_rigid_heat, temperature, variant='fused'" in message
    assert 'elastic advance and the default exchange only' in message and '"cpu"' in message
    coupling._fem_rigid_wide_extras(wide, arrays, [], None, {})                 # the wide link alone
    coupling._fem_rigid_wide_extras(wide, {}, ['fem_rigid_heat'], None, {})     # one partition: terms as today
    coupling._fem_rigid_wide_extras(SimpleNamespace(_device='reference'), arrays, ['fem_rigid_heat'], None, {})
    with pytest.raises(ValueError, match='the wide path .* takes the default exchange'):
        coupling._fem_rigid(wide, None, None, None, None, variant='fused', partitions=128)


def test_fem_options_refuse_terms_on_the_wide_path():
    from neuron_sim.fem import solver as fem_solver

    terms = (SimpleNamespace(name='fem_volume_heat'), 'fem_surface_convection')      # an ops.Use, a name
    options = SimpleNamespace(terms=terms)
    with pytest.raises(ValueError) as caught:
        fem_solver._refuse_wide_terms(options, 128)
    message = str(caught.value)
    assert 'terms fem_volume_heat, fem_surface_convection' in message and 'partitions=128' in message
    assert 'gravity' in message and 'damping' in message and '"cpu"' in message
    for partitions in (None, 1):
        fem_solver._refuse_wide_terms(options, partitions)
    fem_solver._refuse_wide_terms(SimpleNamespace(terms=()), 128)


def test_prepare_says_why_history_and_terms_keep_one_partition():
    from neuron_sim.sim import Sim
    from tests.fem.core.test_step_fem_behaviour import XML

    mesh, data = _scene('beam')
    base = Sim(XML, data.nenv, 'cpu')._model
    uniform = data.replace(dt=np.full_like(data.dt, 1e-4))         # the history advance takes one dt
    with pytest.raises(ValueError) as caught:
        step_fem._prepare(base, mesh, uniform, True, partitions=128)
    message = str(caught.value)
    assert 'hold the whole mesh in one SBUF partition' in message and 'gravity and the material damping' in message


# Partial reset of wide fields on trainium (in-memory runtime, host only)


@pytest.fixture
def trn(monkeypatch, tmp_path):
    """Route device.py to the in-memory runtime of the partitions-per-environment tests."""
    from neuron_sim.runtime import device as _device
    from tests.runtime.test_device_partitions_per_env import Runtime

    node = tmp_path / 'neuron0'
    node.touch()
    runtime = Runtime()
    monkeypatch.setattr(_device, '_DEVICE', node)
    monkeypatch.setattr(_device, '_runtime', lambda: (runtime, runtime))
    monkeypatch.setattr(_device, 'topology', lambda: dict(lnc=1, visible=2, cores_per_chip=8))
    monkeypatch.setattr(launcher, '_recorder', None)
    return runtime


def _wide_batch(monkeypatch, nenv=3):
    """The FEM fields of the 1,536-tetrahedron beam stored as the wide path stores them on trainium."""
    from neuron_sim.runtime import device as _device
    from neuron_sim.runtime import loader, plan, step_extension
    from neuron_sim.sim import Sim
    from tests.fem.core.test_step_fem_behaviour import XML

    mesh, data = _scene('beam', nenv)
    base = Sim(XML, nenv, 'cpu')._model
    wide, prepared = step_fem._prepare(base, mesh, data, False, device='sim')
    assert layout.partitions(wide) == 128
    state_data = loader.make_data(base, nenv, np.float32)
    uploaded = _device.upload(base, state_data)
    specs = step_fem._wide_fields(state.FIELDS, 128)
    item = step_extension.carried('fem_reset_test', specs)
    monkeypatch.setattr(plan, 'declarations', lambda m: (item,))
    # the initial fields as _prepare gives them to the attach (env_id as the int32 the declared field holds;
    # FemData takes env_id of any integer dtype)
    initial = {spec.name: prepared[spec.name] for spec in specs}
    batch = launcher.bind_batch(wide, uploaded, **initial)
    return batch, initial, specs


def test_wide_fields_are_stored_by_placement(trn, monkeypatch):
    from neuron_sim.io.reset import step_index_reset
    from neuron_sim.runtime import device as _device

    batch, initial, specs = _wide_batch(monkeypatch)
    placed = [spec.name for spec in specs if spec.shape]
    assert all(batch.placements[name].partitions == 128 for name in placed)
    assert 'env_id' not in batch.placements
    assert step_index_reset._placed(batch, ('qpos', 'env_id', 'position', 'strain')) == ('position', 'strain')
    for name in ('position', 'valid', 'strain', 'env_id'):
        assert_array_equal(_device.read_field(batch, name), initial[name], name)


def test_partial_reset_restores_the_wide_rows_of_the_selected_environments(trn, monkeypatch):
    """``Sim.reset(env_ids)`` on trainium writes each declared field's reset value (``spare['reset']``) of the
    selected environments through ``device.write``, which lays out an environment's rows by the field's
    placement; here that write, on the wide FEM fields, after a step changed every environment."""
    from neuron_sim.runtime import device as _device

    batch, initial, specs = _wide_batch(monkeypatch)
    ids = np.array([2, 0])
    changed = {}
    for name in ('position', 'velocity', 'strain', 'valid'):
        values = initial[name]
        moved = ~values if values.dtype == bool else values + np.float32(0.25)
        _device.write(batch, name, np.arange(batch.nenv), np.asarray(moved), batch.recorder)
        changed[name] = moved
    for name, value in batch.spare['reset'].items():           # Sim.reset's loop over the declared fields
        _device.write(batch, name, ids, np.asarray(value)[ids], batch.recorder)
    for name, moved in changed.items():
        expected = moved.copy()
        expected[ids] = initial[name][ids]
        assert_array_equal(_device.read_field(batch, name), expected, name)
    # one environment per batch at P = 128: each environment's rows are its own tensors
    assert len(batch.tensors['position']) == batch.nenv


def test_indexed_reset_resets_named_wide_fields_on_the_host(trn, monkeypatch):
    """The indexed reset on trainium (``step_index_reset._resident_reset``) takes named history fields stored over
    several partitions out of its one-partition programs and resets them after them (``_reset_placed``)."""
    from neuron_sim.io.reset import step_index_reset
    from neuron_sim.runtime import device as _device

    batch, initial, _ = _wide_batch(monkeypatch)
    rows = np.array([1])
    sim = SimpleNamespace(_data=batch, _recorder=batch.recorder)
    defaults = {'strain': 0., 'position': 0., 'valid': 0}
    step_index_reset._reset_placed(sim, ('strain', 'position', 'valid'), rows, defaults)
    for name in ('strain', 'position', 'valid'):
        expected = initial[name].copy()
        expected[rows] = defaults[name]
        assert_array_equal(_device.read_field(batch, name), expected, name)
    step_index_reset._reset_placed(sim, ('strain',), np.array([], np.intp), defaults)       # no rows: no write
    assert_array_equal(_device.read_field(batch, 'velocity'), initial['velocity'])


# Simulator: build the wide kernels, run them against the reference


@pytest.fixture
def launches(monkeypatch):
    """Record the kernels launched (segment, partitions) and run each in the NKI simulator, witnessed."""
    from neuron_sim.runtime import conv as _conv
    from tests.support.kernel_contract_checks import simulator_only

    observed = []
    original = _conv.Kernel.simulate_batch

    def launch(kernel, *args):
        observed.append((kernel.segment, kernel.partitions))
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        with simulator_only():
            return original(kernel, *args)

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)
    yield observed
    launcher.set_recorder(None)


@pytest.mark.simulator
def test_wide_exchange_matches_the_reference_and_todays_kernel(launches):
    from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import kernel
    from neuron_sim.runtime import conv as _conv

    mesh, data = _scene('beam')
    links = _links(mesh).cast(np.float32)
    wide = kernel._cached_wide(links)
    assert wide is kernel._cached_wide(links) and wide.partitions == 128 and wide.batch_envs == 1
    for port in ('position', 'velocity', 'fixed', 'node_force', 'node_reaction'):
        assert wide.placement(port) == layout.Placement(128, 'wide', None), port
    for port in ('xpos', 'stiffness', 'point_force', 'body_force'):
        assert wide.placement(port) == layout.Placement(128, 'replicated', None), port
    assert wide.sbuf_peak == kernel._wide_bytes(links) <= _conv.CAPACITY
    assert wide.instructions.get('Tensor', 0) > 0                  # the gathers and the scatter
    controls = _controls(links, data)
    expected = exchange_reference.run(links, controls)
    actual = wide.simulate(controls)
    assert launches == [('fem_rigid_exchange', 128)] * data.nenv
    for name in exchange.BINDING.writes:
        _near(getattr(actual, name), getattr(expected, name))
    # the gather is exact, so the link and body side is today's kernel's; only the node sums change order
    today = kernel.build(links).simulate(controls)
    for name in exchange.BINDING.writes:
        if name not in ('node_force', 'node_reaction'):
            assert_array_equal(getattr(actual, name), getattr(today, name), name)
    assert np.any(actual.node_force != 0) and np.any(actual.point_force != 0)


@pytest.mark.simulator
def test_wide_nodal_update_matches_the_reference(launches):
    from neuron_sim.deformables import build_fem
    from neuron_sim.fem.core.fem_nodal_step.reference import fem_nodal_step
    from neuron_sim.sim import Sim
    from tests.fem.core.test_step_fem_behaviour import XML

    mesh, data = _scene('beam')
    base = Sim(XML, data.nenv, 'cpu')._model
    wide, _ = step_fem._prepare(base, mesh, data, False, device='sim')
    kernel = fem_rigid_step._wide_nodal(wide)
    assert kernel.partitions == 128 and kernel.placement('valid') == layout.Placement(128, 'wide', 0.)
    assert kernel.sbuf_peak == build_fem._wide_commit_bytes(mesh.ntet, mesh.nnode)      # the scene.build replay
    rng = np.random.default_rng(3)
    force = rng.uniform(-1, 1, (data.nenv, mesh.ntet, 4, 3)).astype(np.float32)
    load = rng.uniform(-1, 1, data.position.shape).astype(np.float32)
    inv_mass = rng.uniform(.5, 2, data.dt.shape).astype(np.float32)
    args = (force, data.valid, load, inv_mass, data.fixed, data.position, data.velocity, data.dt)
    actual = fem_rigid_step._run_wide_nodal(kernel, *args)
    expected = fem_nodal_step(mesh.tets, *args)
    assert launches == [('fem_rigid_nodal', 128)] * data.nenv
    for name in ('internal_force', 'total_force'):
        _near(getattr(actual, name), getattr(expected, name))
    held = data.fixed | (data.dt == 0)
    for name in ('position', 'velocity'):
        got, want = getattr(actual, name), getattr(expected, name)
        assert got[held].tobytes() == getattr(data, name)[held].tobytes(), name
        change = want.astype(np.float64) - getattr(data, name)
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(want)) + 1e-5 * np.abs(change).max()
        assert np.all(np.abs(got - want) <= bound), name


@pytest.mark.simulator
def test_wide_step_carries_a_changed_body_load_and_the_damping(launches):
    """Gravity (``set_acceleration``) and the material damping are part of the wide elastic advance: a changed
    body load and the bulk and shear damping act on the wide result as on the reference, and the material history
    fields the elastic advance carries keep their bits."""
    from neuron_sim.deformables import build_fem, samplers, shapes
    from neuron_sim.deformables.materials import FemElastic

    mesh, data = _scene('beam')
    sim = _start(mesh, data, False)
    assert layout.partitions(sim._model) == 128
    acceleration = np.zeros_like(data.acceleration)
    acceleration[0, :, 2] = -20.
    acceleration[1, :, 0] = 5.
    step_fem.set_acceleration(sim, acceleration)
    before = _snapshot(sim)
    assert_array_equal(before.acceleration, acceleration)
    sim.step(1)
    actual = _snapshot(sim)
    for name in state.HISTORY:
        assert getattr(actual, name).tobytes() == getattr(before, name).tobytes(), name
    _held(actual, before)
    _close(actual, _replay(mesh, before, False), before, state.BINDING.writes)
    # the comparison tells the load and the damping apart: without either the reference moves elsewhere
    free = _replay(mesh, before.replace(acceleration=np.zeros_like(acceleration)), False)
    assert np.abs(free.velocity - actual.velocity).max() > 1e-4
    size, spacing, _ = SCENES['beam']
    tets = samplers.tetrahedralize(shapes.Box(size), spacing)
    still = build_fem.fem_mesh(tets.points, tets.tets, FemElastic(youngs_modulus=2e5, density=1000.))
    undamped = _replay(still, before, False)
    assert np.abs(undamped.viscous_force - actual.viscous_force).max() > 1e-6
    assert np.any(actual.viscous_force != 0)


@pytest.mark.simulator
def test_partial_reset_on_the_wide_simulator_path(launches):
    """``sim.reset(env_ids)`` restores the FEM fields of the selected environments; the next wide step follows the
    reference from there and leaves the other environments where the first step took them."""
    mesh, data = _scene('beam', nenv=3)
    sim = _start(mesh, data, False)
    start = _snapshot(sim)
    sim.step(1)
    stepped = _snapshot(sim)
    sim.reset(np.array([1]))
    after = _snapshot(sim)
    for spec in state.FIELDS:
        name = spec.name
        assert getattr(after, name)[1].tobytes() == getattr(start, name)[1].tobytes(), name
        assert getattr(after, name)[[0, 2]].tobytes() == getattr(stepped, name)[[0, 2]].tobytes(), name
    sim.step(1)
    _close(_snapshot(sim), _replay(mesh, after, False), after, state.BINDING.writes)
