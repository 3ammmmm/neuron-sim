"""Trace each FEM source through the public step and isolate its rigid settlement."""

from itertools import pairwise

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.coupling.fem_rigid import fem_rigid_step
from neuron_sim.runtime import launcher
from neuron_sim.runtime.step_extension import read_state
from neuron_sim.sim import Sim
from neuron_sim.fem.core import fem_step_state
from neuron_sim.fem.core.fem_budgeted_substeps.reference import fem_budgeted_substeps as reference
from tests.support.chip_probe import resources
from tests.solver.core.test_warmstart_writeback_behaviour import _compiled_launch
from tests.coupling.cable_rigid.test_coupling_substep_balance import SOFT, _check
from tests.coupling.fem_rigid.test_fem_rigid_step_behaviour import DT, XML, _frame, _scene
from tests.constraint.core.test_efc_jac import compile_program
from tests.fem.core.test_fem_step_state import _case


@pytest.fixture(scope='module', params=['nki', 'trn2'])
def execute(request, tmp_path_factory):
    """Reuse physical programs only within this fixed mesh, link table and hinge model."""
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    from tests.support.kernel_contract_checks import simulator_only

    original = _conv.Kernel.simulate_batch
    folders = {}

    def launch(leaf, *args):
        if not leaf.segment.startswith(('fem_', 'coupling_')):
            return original(leaf, *args)
        assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            with simulator_only():
                return original(leaf, *args)
        key = leaf.segment, tuple(arg.shape for arg in args)
        if key in folders:
            return _compiled_launch(leaf, args, folders[key])
        folder = tmp_path_factory.mktemp(leaf.segment)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
            result, _, counts = compile_program(leaf, args, folder)
        report = resources(folder)
        assert counts and 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        folders[key] = folder
        return result

    with pytest.MonkeyPatch.context() as patch:
        if request.param == 'trn2':
            patch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
            patch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
            patch.setenv('NKI_LNC1_SHARED_HBM', '0')
        patch.setattr(_conv.Kernel, 'simulate_batch', launch)
        yield launch
    launcher.set_recorder(None)


def _audit(execute, batches, scene, edges):
    sim, _, links, controls = scene
    state = read_state(sim)
    count = len(state['env_id'])
    assert len(batches) == (count + 127) // 128
    times = DT * (np.asarray(edges, np.float32) / np.float32(edges[-1]))
    for batch, (leaf, args) in enumerate(batches):
        rows = slice(128 * batch, 128 * (batch + 1))
        size = len(state['env_id'][rows])
        ports = dict(zip(leaf.input_names, args, strict=True))
        assert_array_equal(ports['step_start'], 0)
        assert_array_equal(ports['step_end'], DT)
        shape = (size, len(edges) - 1, links.nlink)
        for name, expected in [('start', times[:-1, None]), ('end', times[1:, None]),
                               ('body_id', links.body_id), ('active', controls.active[rows, None]),
                               ('gate', state['link_active_id'][rows])]:
            assert_array_equal(ports[name][:size].reshape(shape), np.broadcast_to(expected, shape), err_msg=name)
        for name, field in [('point', 'link_anchor_position'), ('reaction', 'link_point_force')]:
            assert_array_equal(ports[name][:size].reshape(*shape, 3), state[field][rows])
        center = ports['xipos'][:size, 0].astype(float)
        totals = np.zeros((2, size, 2, 3))
        for index, (left, right) in enumerate(pairwise(times.astype(float))):
            width = min(right, float(DT)) - max(left, 0.)
            assert width > 0
            expected = np.zeros_like(totals)
            for slot, body in enumerate(links.body_id):
                force = state['link_point_force'][rows, index, slot].astype(float)
                anchor = state['link_anchor_position'][rows, index, slot]
                expected[0, :, body] -= width * force
                expected[1, :, body] -= width * np.cross(anchor - center[:, body], force)
            totals += expected
            isolated = dict(ports)
            mask = np.zeros_like(ports['active'])
            slots = slice(index * links.nlink, (index + 1) * links.nlink)
            mask[:, :, slots] = ports['active'][:, :, slots]
            isolated['active'] = mask
            result = execute(leaf, *isolated.values())
            for actual, target in zip(result[:2], expected, strict=True):
                _check(actual[:size, 0], target)
        for name, target in zip(('body_impulse', 'angular_impulse'), totals, strict=True):
            _check(state[name][rows], target)
        if controls.active[rows].any():
            assert np.any(expected[0, :, 1] != 0)
        else:
            for name in ('body_impulse', 'angular_impulse', 'qfrc_coupling'):
                assert_array_equal(state[name][rows], 0)


def _run(execute, scene, edges, fault=None):
    from neuron_sim.runtime import conv as _conv

    batches, seen, durations = [], [], []

    def observe(leaf, *args):
        seen.append(leaf.segment)
        if leaf.segment == 'fem_nodal_step':
            durations.append(args[-1].copy())
        if leaf.segment == 'coupling_wrench_merge':
            batches.append((leaf, args))
            if fault == 'omit':
                ports = dict(zip(leaf.input_names, args, strict=True))
                ports['active'] = ports['active'].copy()
                ports['active'][:, :, -scene[2].nlink:] = 0
                args = tuple(ports.values())
        if fault == 'double' and leaf.segment == 'coupled_acceleration':
            # the rigid settlement applies the link load twice
            ports = dict(zip(leaf.input_names, args, strict=True))
            ports['qfrc_coupling'] = 2 * ports['qfrc_coupling']
            args = tuple(ports.values())
        return execute(leaf, *args)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_conv.Kernel, 'simulate_batch', observe)
        _frame(*scene, edges, False)
    for name in ('fem_step_entry', 'fem_rigid_exchange', 'fem_nodal_step'):
        assert seen.count(name) == len(batches) * (len(edges) - 1)
    assert seen.count('coupling_generalized_load') == len(batches)
    for index, width in enumerate(np.diff(edges)):
        for duration in durations[index * len(batches):(index + 1) * len(batches)]:
            assert_array_equal(duration, DT * (np.float32(width) / np.float32(edges[-1])))
    _audit(execute, batches, scene, edges)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('edges', list(dict.fromkeys(SOFT)))
@pytest.mark.parametrize('loaded', [True, False], ids=['loaded', 'zero'])
def test_partition(execute, edges, loaded):
    count = {2: 1, 3: 7, 4: 129, 5: 7}[len(edges)]
    _run(execute, _scene(count, 'sim', False, edges, connected=loaded), edges)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('fault,field', [('omit', 'impulse'), ('double', 'velocity')])
def test_bad_settlement(execute, fault, field):
    edges = (0, 3, 7, 8)
    _run(execute, _scene(7, 'sim', False, edges), edges)
    with pytest.raises(AssertionError, match=field):
        _run(execute, _scene(7, 'sim', False, edges), edges, fault)


def _adaptive_rows(rows):
    """The limiting second tet stays fixed; the first has a mobile attachment node."""
    mesh, nodes = _case(len(rows))
    nodes.env_id[:] = 300 - rows
    nodes.position[:] = mesh.reference
    nodes.velocity.fill(0)
    nodes.fixed.fill(True)
    nodes.fixed[:, 5] = False
    nodes.valid.fill(True)
    nodes.density[:] = np.choose(rows % 3, [96, 24, 12])[:, None] * [1, 2]
    return mesh, nodes


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('count', [7, 129])
def test_async_budget(execute, count):
    from neuron_sim.fem.core.fem_budgeted_substeps import kernel as fem_budgeted_substeps

    rows = np.arange(count)
    mesh, nodes = _adaptive_rows(rows)
    inputs = fem_step_state.elastic_inputs(mesh, nodes)
    program = fem_budgeted_substeps.build(inputs.pop('reference'), inputs.pop('tets'), 1)
    inputs.update(safety=.01, dt=nodes.dt[:, 0])
    widths = []
    for _ in range(3):
        expected = reference(mesh.reference, mesh.tets, **inputs, max_substeps=1)
        result = program.run(**inputs)
        for actual, target in zip(result, expected, strict=True):
            if target.dtype.kind == 'f':
                _check(actual, target)
            else:
                assert_array_equal(actual, target)
        assert_array_equal(result.substeps, inputs['dt'] > 0)
        assert_array_equal(result.actual_dt[inputs['dt'] == 0], 0)
        widths.append(result.actual_dt)
        inputs.update(position=result.position, velocity=result.velocity, dt=result.remaining_dt)
    assert_array_equal(result.remaining_dt, 0)
    widths = np.stack(widths, axis=1)
    lengths = (widths > 0).sum(axis=1)
    assert_array_equal(lengths, 1 + rows % 3)
    _check(widths.sum(axis=1), np.full(count, DT))
    committed = []
    for length in (1, 2, 3):
        group = rows[lengths == length]
        spans = widths[group, :length]
        assert_array_equal(spans, np.broadcast_to(spans[0], spans.shape))
        boundaries = np.cumsum(spans[0], dtype=np.float32)
        assert boundaries[-1] == DT
        ticks = 1 << 24
        edges = (0, *(int(value / DT * ticks) for value in boundaries))
        _check(np.diff(np.asarray(edges, np.float32)) * DT / ticks, spans[0])
        mesh, nodes = _adaptive_rows(group)
        _, _, links, controls = _scene(len(group), 'sim', False, edges)
        controls.active[group % 4 == 0] = False
        controls.stiffness[:] *= 1 + group[:, None] / 256
        sim = Sim(XML, len(group), 'sim')
        sim.write(qvel=np.full((len(group), 1), .5, np.float32), ctrl=np.full((len(group), 1), .125, np.float32),
                  qfrc_applied=np.full((len(group), 1), -.0625, np.float32))
        fem_rigid_step.enable(sim, mesh, nodes, links, controls, edges=edges)
        _run(execute, (sim, mesh, links, controls), edges)
        state = read_state(sim)
        committed.extend(state['env_id'])
        assert_array_equal(state['body_impulse'][group % 4 == 0], 0)
        assert_array_equal(state['position'][nodes.fixed], result.position[group][nodes.fixed])
        if length > 1:
            forces = state['link_point_force']
            assert np.any(forces[:, -1] != forces[:, 0])
    assert_array_equal(sorted(committed), sorted(300 - rows))
