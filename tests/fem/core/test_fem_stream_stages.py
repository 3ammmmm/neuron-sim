"""The streamed FEM stages: one environment over 128 partitions, its fields in HBM, walked through SBUF in groups.

A mesh whose wide stages do not fit one SBUF partition runs the five streamed stages of ``fem_resident``
(``stream_deform``, ``stream_material``, ``stream_load``, ``stream_reduce``, ``stream_advance``) at 128
partitions per environment. The tests force them on the voxel block (3,072 tetrahedra, 729 nodes: 24 element
rows, 6 node rows) and the 1,536-tetrahedron beam with small blocks, so every pass has several groups, an
overlapping last group and loop segments, with one and with two SBUF buffers. Tests without a marker check the
choice on the host; simulator tests build the stages and run them in the NKI simulator against the wide stages
(the same mesh at the same P), the NumPy reference (``fem_elastic_step``) and the builder's byte count.

Tolerances: the streamed gathers read the values the wide gathers read, and the streamed sums visit the wide
sums' blocks in the same order (the union schedules add blocks of exact zeros), so per-element outputs equal the
wide stages' and node sums agree with them to the sign of a zero; against the reference the module tolerance of
``test_fem_wide_stages`` applies.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.fem.core import fem_step_state as state
from neuron_sim.fem.core import fem_stream_layout, step_fem
from neuron_sim.runtime import launcher, layout
from tests.fem.core.test_fem_wide_stages import ELEMENT, NODE, _close, _held, _mesh, _scene
from tests.fem.core.test_step_fem_behaviour import XML, _replay, _snapshot, _start

STAGES = ('fem_stream_deform', 'fem_stream_material', 'fem_stream_load', 'fem_stream_reduce', 'fem_stream_advance')
PATHS = tuple(stage.removeprefix('fem_') for stage in STAGES)
SMALL = {                       # blocks that give every pass of the block several groups and segments
    1: fem_stream_layout.Blocks(2, 1, 5, 1),
    2: fem_stream_layout.Blocks(2, 1, 5, 2),
}


def _streamed(monkeypatch, kind, blocks, nenv=2):
    """A Sim on the simulator with the mesh of ``kind`` on the streamed stages of ``blocks`` (None: the wide
    stages), as ``step_fem.enable`` builds it for a mesh beyond the wide bound."""
    mesh, data = _scene(kind, nenv=nenv)
    with monkeypatch.context() as patch:
        patch.setattr(step_fem, '_stream_blocks', lambda mesh, nenv=None: None if blocks is None else tuple(blocks))
        sim = _start(mesh, data, False)
    assert layout.partitions(sim._model) == 128
    assert sim._model.stat.get(step_fem.STREAM_KEY) == (None if blocks is None else tuple(blocks))
    return mesh, data, sim


def _run(program, before):
    from neuron_sim.fem.core import fem_step_entry
    from tests.support.kernel_contract_checks import simulator_only

    with simulator_only():
        return fem_step_entry._run_program(program, before, lambda kernel, *args: kernel.simulate_batch(*args))


# The choice (host only)


def test_prepare_records_the_stream_blocks(monkeypatch):
    """``_prepare`` records stream blocks only at 128 partitions and only for a mesh that needs them (or when
    asked); the wide path and today's path record nothing."""
    from neuron_sim.sim import Sim

    mesh, data = _scene('block')
    base = Sim(XML, data.nenv, 'cpu')._model
    wide, _ = step_fem._prepare(base, mesh, data, False, device='sim')
    assert layout.partitions(wide) == 128 and step_fem.STREAM_KEY not in wide.stat         # the wide stages fit
    blocks = fem_stream_layout.Blocks(2, 1, 5, 2)
    model, _ = step_fem._prepare(base, mesh, data, False, partitions=128, stream=blocks)
    assert model.stat[step_fem.STREAM_KEY] == tuple(blocks) and step_fem.STREAM_KEY not in base.stat
    assert tuple(blocks) == (2, 1, 5, 2, fem_stream_layout.DEFAULT_BLOCKS.slack)       # the default window slack
    assert step_fem._prepare(base, mesh, data, False, partitions=128, stream=(2, 1, 5, 2))[0].stat[
        step_fem.STREAM_KEY] == tuple(blocks)
    assert step_fem._prepare(base, mesh, data, False, partitions=128, stream=(2, 1, 5, 2, 0))[0].stat[
        step_fem.STREAM_KEY] == (2, 1, 5, 2, 0)
    assert step_fem.STREAM_KEY not in step_fem._prepare(base, mesh, data, False, partitions=128, stream=False)[0].stat
    assert step_fem.STREAM_KEY not in step_fem._prepare(base, mesh, data, False, partitions=32)[0].stat
    assert step_fem.STREAM_KEY not in step_fem._prepare(base, mesh, data, False)[0].stat     # no device: today's
    with pytest.raises(ValueError, match='128 partitions'):
        step_fem._prepare(base, mesh, data, False, partitions=32, stream=blocks)
    with pytest.raises(ValueError, match='buffers'):
        step_fem._prepare(base, mesh, data, False, partitions=128, stream=(2, 1, 5, 3))
    for bad in (True, 0, 1, 2.0, (2, 1, 5, 2, 0, 1)):                  # neither None, False nor blocks
        with pytest.raises(ValueError, match='stream must be|blocks must be'):
            step_fem._prepare(base, mesh, data, False, partitions=128, stream=bad)
    with pytest.raises(ValueError, match='stream must be'):
        step_fem._prepare(base, mesh, data, False, partitions=1, stream=True)
    with pytest.raises(ValueError, match='conflict'):
        step_fem._prepare(model, mesh, data, False, partitions=128, stream=(4, 2, 64, 2))
    # beyond the wide bound the device picks the blocks (step_fem._stream_blocks, the builder's choice)
    monkeypatch.setattr(step_fem, '_stream_blocks', lambda mesh, nenv=None: (4, 2, 64, 2))
    assert step_fem._prepare(base, mesh, data, False, device='trn')[0].stat[step_fem.STREAM_KEY] == (4, 2, 64, 2)
    small, small_data = _scene('small')
    assert step_fem.STREAM_KEY not in step_fem._prepare(base, small, small_data, False, device='trn')[0].stat


def test_stream_blocks_are_the_builders_choice():
    from neuron_sim.deformables import build_fem

    for kind in ('beam', 'block'):
        mesh = _mesh(kind)
        assert step_fem._stream_blocks(mesh, 2) is None                 # the wide stages fit
        blocks, plan, stages = build_fem._stream_choice(mesh.tets, mesh.nnode)
        assert blocks == fem_stream_layout.Blocks(*build_fem._STREAM_TRIES[0], 2)           # small: the first try
        assert stages == build_fem._stream_plan_bytes(plan)


# Simulator: build, then run against the wide stages and the reference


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
@pytest.mark.parametrize('buffers', [1, 2])
def test_streamed_program_shape(monkeypatch, buffers):
    """The block on the streamed stages: five stages at P = 128, every port a wide field in HBM, each kernel's
    bytes the builder's count (``build_fem._stream_stage_bytes``) and within one partition."""
    from neuron_sim.deformables import build_fem
    from neuron_sim.fem.core import fem_resident, fem_step_entry, fem_wide_layout
    from neuron_sim.runtime import conv as _conv

    blocks = SMALL[buffers]
    mesh, _, sim = _streamed(monkeypatch, 'block', blocks)
    model = sim._model
    program = fem_resident.build(model)
    assert program is fem_resident.build(model) and program.partitions == 128
    assert [leaf.path for leaf in program.steps] == list(PATHS)
    assert [leaf.kernel.segment for leaf in program.steps] == list(STAGES)
    assert tuple(program.commits) == fem_step_entry.BINDING.writes
    assert program.specs.keys() - program.slots.keys() == set(fem_step_entry.BINDING.reads)
    rows = {'element': layout.wide_rows(mesh.ntet, 128), 'node': layout.wide_rows(mesh.nnode, 128)}
    elements = ('valid', 'density', 'elastic_force', 'viscous_force', 'gradient', 'gradient_rate', 'element_mass',
                'element_load')
    for leaf in program.steps:
        kernel = leaf.kernel
        assert kernel.partitions == 128 and kernel.batch_envs == 1
        for port in kernel.reads + kernel.writes:
            fill = 0. if port == 'valid' else None
            assert kernel.placement(port) == layout.Placement(128, 'wide', fill), (leaf.path, port)
        for port, shape in zip(kernel.reads, kernel.shapes, strict=True):
            axis = 'element' if port in elements else 'node'
            assert shape[:3] == (128, 1, rows[axis]), (leaf.path, port)
        assert 0 < kernel.sbuf_estimate <= kernel.sbuf_peak <= _conv.CAPACITY
        assert kernel.live_peak <= kernel.sbuf_estimate
    # the builder's replay is what the kernels declare, the identity in the two gathering stages
    plan = fem_stream_layout.plan(fem_wide_layout.build(mesh.tets, mesh.nnode, 128, order='none'), blocks)
    kept = fem_stream_layout.mesh_plan(mesh.tets, mesh.nnode, blocks)          # the plan the kernels were built on
    assert kept.blocks == plan.blocks and all(getattr(kept, name) == getattr(plan, name)
                                              for name in ('elements', 'material', 'nodes', 'advance'))
    peaks = tuple(leaf.kernel.sbuf_peak for leaf in program.steps)
    assert peaks == build_fem._stream_plan_bytes(plan)
    slots = tuple(leaf.kernel.sbuf_estimate for leaf in program.steps)
    assert tuple(a - b for a, b in zip(peaks, slots, strict=True)) == build_fem._STREAM_IDENTITY
    # matrix-engine work only where the corners meet the nodes: the gathers of deform and load, reduce's sums
    tensor = {leaf.path: leaf.kernel.instructions.get('Tensor', 0) for leaf in program.steps}
    assert tensor['stream_material'] == tensor['stream_advance'] == 0
    assert tensor['stream_deform'] > 0 and tensor['stream_load'] > 0 and tensor['stream_reduce'] > 0
    # the simulator's form launches the same kernels; other blocks are another program
    staged = fem_step_entry.build(model.cast(np.float32))
    assert isinstance(staged, _conv.LocalPlan)
    assert staged is fem_step_entry.build(model.cast(np.float32))
    _, _, other = _streamed(monkeypatch, 'block', SMALL[3 - buffers])
    assert fem_resident.build(other._model) is not program


@pytest.mark.simulator
@pytest.mark.parametrize('buffers', [1, 2])
@pytest.mark.parametrize('kind', ['block', 'beam'])
def test_streamed_stages_match_the_wide_stages(monkeypatch, kind, buffers):
    """The same state on the wide stages and on the streamed ones: per-element outputs are equal, node sums equal
    to the sign of a zero (``assert_array_equal`` takes ``-0.0 == 0.0``), both close to the reference."""
    from neuron_sim.fem.core import fem_resident

    _, _, wide_sim = _streamed(monkeypatch, kind, None)
    mesh, _, sim = _streamed(monkeypatch, kind, SMALL[buffers])
    before = _snapshot(sim)
    assert _snapshot(wide_sim).position.tobytes() == before.position.tobytes()
    wide = _run(fem_resident.build(wide_sim._model), before)
    streamed = _run(fem_resident.build(sim._model), before)
    for name in ELEMENT:
        assert_array_equal(getattr(streamed, name), getattr(wide, name), name)
    for name in NODE:
        assert_array_equal(getattr(streamed, name), getattr(wide, name), name)
    _held(streamed, before)
    _close(streamed, _replay(mesh, before, False), before, state.BINDING.writes)
    assert np.any(streamed.internal_force != 0) and not np.array_equal(streamed.position, before.position)


@pytest.mark.simulator
@pytest.mark.parametrize('buffers', [1, 2])
def test_streamed_simulator_step_matches_the_reference(launches, monkeypatch, buffers):
    """One Sim step on the simulator runs the five streamed stages, one launch each per environment, and matches
    the reference; the fields the step does not write keep their bits."""
    mesh, data, sim = _streamed(monkeypatch, 'block', SMALL[buffers], nenv=3)
    before = _snapshot(sim)
    sim.step(1)
    assert launches == list(STAGES) * data.nenv
    record = launcher.last_run()['steps'][-1]
    assert record['execution'] == 'simulator' and 0 < record['sbuf_peak']
    actual = _snapshot(sim)
    for spec in state.FIELDS:
        if spec.name not in state.BINDING.writes:
            assert getattr(actual, spec.name).tobytes() == getattr(before, spec.name).tobytes(), spec.name
    _held(actual, before)
    _close(actual, _replay(mesh, before, False), before, state.BINDING.writes)


@pytest.mark.simulator
def test_trainium_program_of_the_streamed_block_in_the_simulator(launches, monkeypatch):
    """The resident program trainium runs (``step_fem._resident_items`` over ``_resident_program``) for the block
    on the streamed stages, run here in the simulator against the reference."""
    mesh, data, sim = _streamed(monkeypatch, 'block', fem_stream_layout.Blocks(4, 2, 64, 2))
    program = step_fem._resident_program(sim._model)
    assert [leaf.kernel.segment for leaf in program.steps] == list(STAGES)
    items = step_fem._resident_items(sim._model)
    assert [item.binding.segment for item in items] == list(STAGES)
    assert items[0].exclusive == 'fem' and all(item.exclusive is None for item in items[1:])
    before = _snapshot(sim)
    actual = _run(program, before)
    assert launches == list(STAGES) * data.nenv
    _held(actual, before)
    _close(actual, _replay(mesh, before, False), before, state.BINDING.writes)


@pytest.mark.simulator
def test_streamed_stages_with_one_group_per_pass(monkeypatch):
    """Blocks larger than every pass (clamped to its rows): one group each, run once without a loop; the stages
    are then the wide stages with ``reduce`` split in two, and agree with them."""
    from neuron_sim.fem.core import fem_resident

    _, _, wide_sim = _streamed(monkeypatch, 'beam', None)
    mesh, _, sim = _streamed(monkeypatch, 'beam', fem_stream_layout.Blocks(64, 64, 64, 2))
    program = fem_resident.build(sim._model)
    plan = fem_stream_layout.plan(fem_resident.fem_wide_layout.build(mesh.tets, mesh.nnode, 128, order='none'),
                                  (64, 64, 64, 2))
    assert all(len(stream.segments) == stream.groups == 1 for stream in (plan.elements, plan.material, plan.nodes,
                                                                          plan.advance))
    assert [leaf.kernel.segment for leaf in program.steps] == list(STAGES)
    before = _snapshot(sim)
    wide = _run(fem_resident.build(wide_sim._model), before)
    streamed = _run(program, before)
    for name in state.BINDING.writes:
        assert_array_equal(getattr(streamed, name), getattr(wide, name), name)
    _close(streamed, _replay(mesh, before, False), before, state.BINDING.writes)


@pytest.mark.compiled
def test_compiled_streamed_stages_match_the_simulator(monkeypatch, tmp_path_factory):
    """The streamed stages rest on patterns no other kernel of the repo uses: ``nl.fori_loop`` with ``nl.ds``
    offsets affine in the loop counter on HBM inputs and outputs, ``nl.ds`` slices of the ``nl.shared_constant``
    mesh tables inside the loop, and the corner-table rebase (one ``tensor_scalar`` per row with the counter column
    as its per-partition operand). The trn2 compiler must take the five stages of the block with small blocks
    (several segments, odd tails, two buffers), and its compiled program, fed the same inputs stage by stage,
    must give the simulator's values: exactly, but for the Scalar-engine reciprocal tables the compiler's
    simulation models (the inverse mass of ``stream_reduce`` and the advance that reads it)."""
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support.compiled import compile_trn2
    from tests.support.kernel_contract_checks import simulator_only
    from neuron_sim.fem.core import fem_resident, fem_step_entry

    _, _, sim = _streamed(monkeypatch, 'block', SMALL[2], nenv=1)
    program = fem_resident.build(sim._model)
    passes = fem_stream_layout.mesh_plan(sim._model.tets, sim._model.nnode, SMALL[2])[2:]
    assert any(segment.count > 1 for stream in passes for segment in stream.segments)      # loops, not only groups
    compiled = []

    def launch(kernel, *args):
        with simulator_only():
            expected = kernel.simulate_batch(*args)
        expected = expected if isinstance(expected, tuple) else (expected,)
        folder = tmp_path_factory.mktemp(kernel.segment)
        _, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        for name, want, got in zip(kernel.writes, expected, outputs, strict=True):
            want, got = np.asarray(want), np.asarray(got).reshape(np.shape(want))
            if kernel.segment in ('fem_stream_reduce', 'fem_stream_advance'):
                scale = max(1., float(np.abs(want).max()))
                np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6 * scale, err_msg=f'{kernel.segment} {name}')
            else:
                assert_array_equal(got, want, f'{kernel.segment} {name}')
        compiled.append(kernel.segment)
        return expected

    fem_step_entry._run_program(program, _snapshot(sim), launch)
    assert compiled == list(STAGES)
