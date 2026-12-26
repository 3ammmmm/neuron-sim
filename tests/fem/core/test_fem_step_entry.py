"""Run both independent FEM step bindings through the same two execution levels."""

import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.fem.core import fem_step_state as state
from neuron_sim.fem.core.fem_batch_state import reference as fem_batch_state
from neuron_sim.fem.core.fem_elastic_step.reference import fem_elastic_step
from neuron_sim.types import Model, Option
from tests.fem.core.test_fem_step_state import _case
from tests.support import compiled as compiled_support


@pytest.fixture(params=('nki', pytest.param('trn2', marks=pytest.mark.compiled)))
def execute(request, monkeypatch, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.fem.core import fem_step_entry
    from tests.support.kernel_contract_checks import simulator_only

    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        tools = compiled_support.namespace()

        def compiled(program, *ports):
            folder = tmp_path / str(len(list(tmp_path.iterdir())))
            folder.mkdir()
            path, outputs = tools['compile_trn2'](program.function, *ports, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert Path(path).stat().st_size > 0
            assert tools['instruction_counts'](folder)['TENSOR_TENSOR'] > 0
            return outputs

        monkeypatch.setattr(fem_step_entry.StepKernel, 'simulate_batch', compiled)

    def run(program, data):
        def advance():
            if program.segment == 'fem_step_entry' and program.G == 1:
                result, info = _conv.run_segment(program.model, data, program.segment)
                assert info['sbuf_peak'] == program.sbuf_peak
                return result
            return program.simulate(data)

        if request.param == 'nki':
            with simulator_only():
                return advance()
        return advance()

    return run


def _frame(case):
    mesh, data = _case({'rest': 1, 'tail': 129, 'switch': 129}.get(case, 7))
    for name in state.SCRATCH:
        getattr(data, name).fill(37)
    if case in ('rest', 'translation'):
        data.position[:] = mesh.reference
        data.velocity.fill(0)
        data.acceleration.fill(0)
        data.history.fill(0)
        if case == 'translation':
            data.position[:] += np.array([2, -.5, .25], np.float32)
            data.velocity[:] = [.25, -.125, .5]
    elif case == 'distorted':
        rng = np.random.default_rng(902)
        data.position[:] += rng.uniform(-.0625, .0625, data.position.shape)
        data.velocity[:] += rng.uniform(-.25, .25, data.velocity.shape)
        data.dt[:, 2] = 0
        data.density[~data.valid] = np.nan
    elif case == 'fixed':
        data.fixed[::2] = True
        data.valid[1::2] = False
    elif case == 'tail':
        data.valid[-1] = True
    elif case == 'switch':
        mesh.tets[:] = mesh.tets[:, [0, 2, 1, 3]]
        data.velocity[-1, 1] = [.25, -.5, .125]
    elif case == 'same_material':
        mesh.material_index[:] = 2
        mesh.material_id[:] = mesh.material_key[2]
        data.history[:, 1, 2, 2] = -.125
    sizes = {name: getattr(mesh, name) for name in ('nnode', 'ntet', 'nmaterial')}
    arrays = {spec.name: getattr(mesh, spec.name) for spec in state.MODEL_FIELDS}
    return Model(Option(), sizes, arrays, {}, np.float32), data


def _reference(model, data, history):
    if history:
        batch = fem_batch_state.FemBatch(data.nenv, data.dtype, **state.batch_fields(model, data))
        return state.batch_outputs(model, data, fem_batch_state.step(batch, state.batch_dt(data)))
    return state.elastic_outputs(data, fem_elastic_step(**state.elastic_inputs(model, data)))


def _bits(actual, expected):
    assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def _check(program, before, actual, expected):
    ratios = {}
    for spec in state.FIELDS:
        name = spec.name
        got, want = getattr(actual, name), getattr(expected, name)
        assert got.shape == want.shape and got.dtype == want.dtype
        if name not in program.writes:
            assert_array_equal(got, getattr(before, name))
            continue
        assert_array_equal(np.isfinite(got), np.isfinite(want))
        finite = np.isfinite(want)
        assert_array_equal(got[~finite], want[~finite])
        reference = want[finite].astype(np.float64)
        bound = 16 * np.finfo(np.float32).eps * (1 + abs(reference))
        ratio = np.max(abs(got[finite] - reference) / bound, initial=0.)
        assert ratio <= 1, (name, ratio)
        ratios[name] = ratio
        if name in state.MOTION:
            held = before.fixed | (before.dt == 0)
            _bits(got[held], getattr(before, name)[held])
        if state.AXES[name][1] == 'element':
            _bits(got[~before.valid], want[~before.valid])
    for name in state.HISTORY:
        assert not np.shares_memory(getattr(actual, name), getattr(before, name))
    if 'reaction' in program.writes:
        assert_array_equal(actual.reaction[~before.fixed], 0)
        assert_array_equal(actual.reaction[before.fixed], -actual.total_force[before.fixed])
    else:
        plastic = program.model.plastic[program.model.material_index]
        for name in state.HISTORY:
            keep = plastic if name == 'history' else ~plastic
            _bits(getattr(actual, name)[:, keep], getattr(before, name)[:, keep])


@pytest.mark.simulator
@pytest.mark.parametrize('history,case', [
    (False, 'rest'), (False, 'translation'), (False, 'distorted'), (False, 'fixed'),
    (False, 'shared'), (False, 'tail'), (False, 'switch'), (True, 'rest'), (True, 'translation'), (True, 'fixed'),
    (True, 'same_material'), (True, 'shared'), (True, 'tail'),
])
def test_step(execute, history, case):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.fem.core import fem_step_entry

    model, data = _frame(case)
    group = 2 if case == 'tail' else 1
    binding = state.HISTORY_BINDING if history else state.BINDING
    build = fem_step_entry.build_history if history else fem_step_entry.build
    program = build(model, G=group)
    assert program is build(model, G=group)
    assert (program.reads, program.writes) == (binding.reads, binding.writes)
    assert program.sbuf_peak <= _conv.CAPACITY
    expected = _reference(model, data, history)
    first = execute(program, data)
    _check(program, data, first, expected)
    if case in ('rest', 'translation'):
        assert_array_equal(first.internal_force, 0)
    if case not in ('shared', 'tail', 'same_material', 'switch'):
        return
    if case == 'switch':
        first = first.replace(valid=~first.valid, fixed=~first.fixed)
        expected = expected.replace(valid=~expected.valid, fixed=~expected.fixed)
    second = execute(program, first)
    _check(program, first, second, _reference(model, expected, history))
    if case == 'shared':
        assert np.any(second.internal_force != first.internal_force)
        if history:
            assert np.any(second.history != first.history)
            assert np.any(first.equivalent_plastic_strain > 0)
    if case == 'tail':
        def perturb(frame):
            position = frame.position.copy()
            position[-1, 5, 0] += .125
            return frame.replace(position=position)

        changed = perturb(first)
        alternate = execute(program, changed)
        _check(program, changed, alternate, _reference(model, perturb(expected), history))
        for name in program.writes:
            left, right = getattr(second, name), getattr(alternate, name)
            _bits(left[:-1], right[:-1])
            if state.AXES[name][1] == 'node':
                _bits(left[-1, [0, 2]], right[-1, [0, 2]])
            else:
                _bits(left[-1, 1], right[-1, 1])
        assert np.any(second.internal_force[-1, 1] != alternate.internal_force[-1, 1])


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ('stale', 'missing_corner'))
def test_detect_fault(execute, monkeypatch, fault):
    from neuron_sim.fem.core.fem_nodal_step import kernel as fem_nodal_step
    from neuron_sim.fem.core import fem_step_entry

    model, data = _frame('shared')
    if fault == 'missing_corner':
        original = fem_nodal_step.emit

        def omit(cx, tets, force, *args):
            corner = force.rows(1, 1).cols(9, 3)
            cx.issue('fill', corner, corner, 0.)
            return original(cx, tets, force, *args)

        monkeypatch.setattr(fem_nodal_step, 'emit', omit)
    program = fem_step_entry.build(model)
    expected = _reference(model, data, False)
    actual = execute(program, data)
    if fault == 'stale':
        _check(program, data, actual, expected)
        expected = _reference(model, expected, False)
        batches = program.batches
        initial = next(batches(data))[0]

        def stale(frame):
            for ports in batches(frame):
                yield initial, *ports[1:]

        monkeypatch.setattr(program, 'batches', stale)
        data = actual
        actual = execute(program, data)
    with pytest.raises(AssertionError, match='position|velocity|strain|internal_force'):
        _check(program, data, actual, expected)


def _beam(cubes):
    """A voxel bar of cubes x 2 x 2 unit cubes, six tetrahedra per cube: 192 tetrahedra and 81 nodes at 8."""
    shape = (cubes, 2, 2)
    grid = np.stack(np.meshgrid(*(np.arange(size + 1) for size in shape), indexing='ij'), axis=-1).reshape(-1, 3)
    index = {tuple(point): number for number, point in enumerate(grid.tolist())}
    tets = []
    for corner in np.ndindex(*shape):
        for order in itertools.permutations(range(3)):
            point, chain = list(corner), [index[corner]]
            for axis in order:
                point[axis] += 1
                chain.append(index[tuple(point)])
            tets.append(chain)
    count, nodes = len(tets), len(grid)
    mesh = SimpleNamespace(
        nnode=nodes, ntet=count, nmaterial=1, reference=(grid / 8).astype(np.float32),
        tets=np.array(tets, np.int32), node_id=np.arange(nodes), source_id=np.arange(nodes),
        element_id=np.arange(count), material_index=np.zeros(count, np.int64), material_key=np.array([5]),
        material_id=np.full(count, 5), lame_lambda=np.array([7], np.float32), lame_mu=np.array([4], np.float32),
        bulk=np.array([2], np.float32), shear=np.array([1], np.float32), plastic=np.array([False]),
        parameters=np.zeros((1, 5), np.float32))
    sizes = {name: getattr(mesh, name) for name in ('nnode', 'ntet', 'nmaterial')}
    arrays = {spec.name: getattr(mesh, spec.name) for spec in state.MODEL_FIELDS}
    return Model(Option(), sizes, arrays, {}, np.float32)


def _runs(indices):
    return 1 + int(np.count_nonzero(np.diff(indices) != 1))


@pytest.mark.simulator
@pytest.mark.parametrize('mesh,group', [('case', 1), ('case', 2), ('beam', 1), ('beam', 2), ('long_beam', 1)])
def test_live_peak_and_instructions(mesh, group):
    """The elastic step frees each tile at its last use: live bytes 4 G max(57 T + 12 N, 13 T + 26 N), not
    4 G (166 T + 22 N); vector-side instructions 36 T + R + S + 726, not 56 T + 9 N + R + S + 804 (R, S: the
    copy runs of the corner gathers and of the load scatter). The slots it declares in SBUF, which the scene
    builder refuses on, are the builder's replay: 4 G (123 T + 32 N) bytes away from shapes that meet, so the
    576-tetrahedron bar builds here but passes one partition and is refused by scene.build."""
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.deformables import build_fem
    from neuron_sim.fem.core import fem_step_entry

    model = {'case': lambda: _frame('shared')[0], 'beam': lambda: _beam(8), 'long_beam': lambda: _beam(24)}[mesh]()
    program = fem_step_entry.build(model, G=group)
    count, nodes = model.ntet, model.nnode
    bound = 4 * group * max(57 * count + 12 * nodes, 13 * count + 26 * nodes)
    assert program.live_peak <= bound <= _conv.CAPACITY
    assert program.live_peak < 4 * group * (166 * count + 22 * nodes)
    if mesh == 'long_beam':
        assert 4 * (166 * count + 22 * nodes) > _conv.CAPACITY
    assert program.sbuf_estimate == group * build_fem._step_bytes(count, nodes, 'sim')
    assert (program.sbuf_estimate <= _conv.CAPACITY) == (mesh != 'long_beam')
    runs = sum(_runs(column) for column in model.tets.T) + _runs(model.tets.ravel())
    vector = sum(value for engine, value in program.instructions.items() if engine != 'DMA')
    assert vector == 36 * count + runs + 726
    assert program.instructions['DMA'] == len(program.reads) + 3 + len(program.writes)


@pytest.mark.simulator
@pytest.mark.parametrize('case', ('distorted', 'fixed', 'tail', 'switch'))
def test_trimmed_step_matches_fused_kernel(case):
    """Bit for bit the fused fem_elastic_step kernel, with inactive element forces cleared as before."""
    from neuron_sim.fem.core import fem_step_entry
    from neuron_sim.fem.core.fem_elastic_step import kernel as fem_elastic_kernel
    from tests.support.kernel_contract_checks import simulator_only

    model, data = _frame(case)
    program = fem_step_entry.build(model)
    fused = fem_elastic_kernel.build(model.reference, model.tets)
    material = {name: getattr(model, name)[model.material_index] for name in state.ELASTIC}
    with simulator_only():
        actual = program.simulate(data)
        result = fused.run(data.position, data.velocity, *(material[name] for name in state.ELASTIC), data.density,
                           data.acceleration, data.valid, data.fixed, data.dt)
    active = data.valid[:, :, None, None]
    zero = np.float32(0)
    expected = {
        'position': result.nodal.position, 'velocity': result.nodal.velocity, 'strain': result.strain,
        'second_piola': result.second_piola, 'first_piola': result.first_piola,
        'elastic_force': np.where(active, result.elastic_force, zero),
        'viscous_force': np.where(active, result.viscous.element_force, zero),
        'element_mass': result.mass_load.element_mass, 'element_load': result.mass_load.element_load,
        'inv_mass': result.mass_load.inv_mass, 'nodal_mass': result.mass_load.nodal_mass,
        'nodal_load': result.mass_load.nodal_load, 'internal_force': result.nodal.internal_force,
        'total_force': result.nodal.total_force, 'reaction': result.reaction,
    }
    assert set(expected) == set(program.writes)
    for name, want in expected.items():
        got = getattr(actual, name)
        assert got.shape == want.shape, name
        _bits(got, want.astype(np.float32, copy=False))
