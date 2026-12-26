"""Run the resident plan's real handle rotation with simulated device buffers and real NKI leaves.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sph.core.step_sph import host as step_sph
from neuron_sim.sim import Sim
from neuron_sim.sph.core import sph_step_state as step
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.core.test_step_sph_behaviour import _change
from tests.sph.core.test_sph_step_entry import _check, _cloud, _compiled, _reference, _walls
from tests.sph.core.test_sph_step_state import SPECS, initial


def _tensor(array):
    return SimpleNamespace(shape=array.shape, dtype=array.dtype, tensor_ref=array)


def _upload(sim):
    from neuron_sim.runtime import device as _device
    state = _device.DeviceData(sim._data.nenv, np.float32, {}, {}, {})
    for spec in SPECS:
        name = 'sph_' + spec.name
        array = getattr(sim._data, name)
        state.fields[name] = (array.shape[1:], array.dtype)
        batches = state.tensors[name] = []
        for start in range(0, state.nenv, 128):
            rows = np.arange(start, start + 128)
            rows[rows >= state.nenv] = 0
            batches.append(_tensor(array[rows].astype(_device._physical_dtype(array.dtype))))
    return state


def _read(sim, state):
    values = {name: np.concatenate([tensor.tensor_ref for tensor in tensors])[:state.nenv].astype(state.fields[name][1])
              for name, tensors in state.tensors.items()}
    sim._data = sim._data.replace(**values)
    return step_sph.read_state(sim)


def _edit(state, before, walls):
    changed = _change(before, walls)
    for name in step.STATE + step.INPUT:
        old, new = getattr(before, name), getattr(changed, name)
        if np.array_equal(old, new):
            continue
        encoded = step_sph._encode(name, new)
        mask = encoded != step_sph._encode(name, old)
        for index, tensor in enumerate(state.tensors['sph_' + name]):
            rows = slice(128 * index, 128 * (index + 1))
            np.copyto(tensor.tensor_ref[:len(encoded[rows])], encoded[rows], where=mask[rows])


@pytest.fixture(scope='module', params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def runtime(request, tmp_path_factory):
    from neuron_sim.runtime import device as _device
    from neuron_sim.runtime import resident_plan as _resident_plan
    from tests.support import kernel_contract_checks as _testing

    compiled = _compiled(tmp_path_factory.mktemp('resident')) if request.param == 'trn2' else None

    def execute(kernel, inputs, outputs):
        args = tuple(inputs[name].reshape(shape) for name, shape in zip(kernel.reads, kernel.shapes, strict=True))
        if compiled:
            result = compiled(kernel, *args)
        else:
            with _testing.simulator_only():
                result = kernel.simulate_batch(*args)
        for name, array in zip(kernel.writes, result, strict=True):
            assert array.dtype == outputs[name].dtype, name
            outputs[name][:] = array.reshape(outputs[name].shape)

    def compile_leaf(stage, specs):
        return SimpleNamespace(model_ref=stage.kernel), {key: key for key in stage.inputs}, {
            key: key for key in stage.outputs}

    def allocate(name, spec):
        return _tensor(np.empty((128, *spec.shape), spec.dtype))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_resident_plan, '_compile', compile_leaf)
        patch.setattr(_resident_plan, '_allocate', allocate)
        patch.setattr(_device, '_runtime', lambda: (None, SimpleNamespace(execute=execute)))
        yield


def _trajectory(config, source):
    from neuron_sim.sph.core import sph_resident

    sim = Sim(XML, nenv=source.nenv, device='sim')
    step_sph.enable(sim, config, source)
    state = _upload(sim)
    bound = sph_resident.bind(sim._model, state)
    standalone = sph_resident.build(config)
    assert standalone.specs == bound.program.specs
    assert standalone.commits == bound.program.commits
    assert standalone.steps[0].inputs == bound.program.steps[0].inputs
    assert standalone.steps[0].outputs == bound.program.steps[0].outputs
    diagnostics = {'sph_' + name for name in step.SCRATCH}
    assert diagnostics.isdisjoint(bound.program.steps[0].inputs)
    reference = source
    frames = []
    for turn in range(2):
        if turn and config.nparticle > 1:
            _edit(state, frames[-1], config.nwall)
            reference = _change(reference, config.nwall)
        before = _read(sim, state)
        expected = _reference(config, before)
        reference = _reference(config, reference)
        previous = dict(state.tensors)
        launches = bound.run()
        assert [record['batch'] for record in launches] == list(range((state.nenv + 127) // 128))
        for name in state.tensors:
            assert (previous[name] is not state.tensors[name]) == (name in bound.program.commits), name
        actual = _read(sim, state)
        step.check_layout(config, SPECS, actual)
        step.check_fluid_pairs(config, before, actual)
        step.check_batch_pairs(config, before, actual)
        _check(actual, expected, slice(None))
        for name in step.INPUT:
            assert_array_equal(getattr(actual, name), getattr(before, name), strict=True)
        ratios = {}
        for name in step.BINDING.writes:
            target = getattr(reference, name)
            if target.dtype.kind == 'f':
                target = target.astype(np.float64)
                ratio = np.abs(getattr(actual, name) - target) / (1 + np.abs(target)) / (16 * np.finfo(np.float32).eps)
                ratios[name] = ratio.max(initial=0.)
        frames.append(actual)
    return frames


@pytest.fixture(scope='module')
def cloud(runtime):
    config = step_sph.Config(3, 2, origin=(-.125,) * 3, cell_size=.25, viscosity=.03125)
    source = _cloud(config)
    source.particle_id[17, 0] = 0x12345678FEDCBA98
    source.next_id[17] = source.particle_id[17, 0] + 1
    return _trajectory(config, source)


@pytest.fixture(scope='module')
def walls(runtime):
    config = step_sph.Config(3, 3, nboundary=2, nwall=2, nboundary_pair=3, cell_size=.25, viscosity=.03125)
    return _trajectory(config, _walls(config))


@pytest.mark.simulator
def test_empty_neighborhood(runtime):
    config = step_sph.Config(1, 0)
    source = initial(config)
    source.dt[:] = .5
    source.vel[..., 0] = .25
    source.external_force[..., 0] = .5
    source.crossings[..., 2] = -(2**41)
    first, second = _trajectory(config, source)
    assert not first.count.any() and first.pair.size == second.cache_pair.size == 0
    assert first.pos[0, 0, 0] == .25 and second.pos[0, 0, 0] == .625
    assert second.vel[0, 0, 0] == .75 and second.crossings[0, 0, 2] == -(2**41)


@pytest.mark.simulator
def test_disabled_model():
    from neuron_sim.sph.core import sph_resident

    sim = Sim(XML, device='sim')
    with pytest.raises(ValueError, match='SPH is not enabled'):
        sph_resident.build(sim._model)


def _declared(model, advance):
    from dataclasses import replace

    from neuron_sim.runtime.plan import EXTENSION_KEY

    return replace(model, stat={**model.stat, EXTENSION_KEY: (advance,)})


@pytest.mark.simulator
def test_build_finds_resident_advance():
    """A trn Sim declares the advance under its own segment; build and bind still find it."""
    from neuron_sim.sph.core import sph_resident

    config = step_sph.Config(3, 2, origin=(-.125,) * 3, cell_size=.25, viscosity=.03125)
    source = _cloud(config)
    sim = Sim(XML, nenv=source.nenv, device='sim')
    step_sph.enable(sim, config, source)
    advance, = (item for item in step_sph.step_extension.declarations(sim._model)
                if isinstance(item, step_sph._Advance))
    resident = step_sph._resident_advance(config, advance.state)
    assert resident.binding != sph_resident.BINDING
    model = _declared(sim._model, resident)
    program, standalone = sph_resident.build(model), sph_resident.build(config)
    assert program.specs == standalone.specs
    assert program.commits == standalone.commits
    assert program.steps[0].inputs == standalone.steps[0].inputs
    assert program.steps[0].outputs == standalone.steps[0].outputs


@pytest.mark.simulator
def test_build_refuses_variants():
    from dataclasses import replace

    from neuron_sim.sph.core import sph_resident

    config = step_sph.Config(3, 2, origin=(-.125,) * 3, cell_size=.25, viscosity=.03125)
    source = _cloud(config)
    sim = Sim(XML, nenv=source.nenv, device='sim')
    step_sph.enable(sim, config, source)
    advance, = (item for item in step_sph.step_extension.declarations(sim._model)
                if isinstance(item, step_sph._Advance))
    model = _declared(sim._model, replace(advance, variants=(('pressure', 'dual'),)))
    with pytest.raises(ValueError, match='default step'):
        sph_resident.build(model)


@pytest.mark.simulator
@pytest.mark.parametrize('row,counts', [(1, [0, 1]), (2, [1, 0])], ids=['enter', 'leave'])
def test_refilter(cloud, row, counts):
    assert cloud[0].rebuild[row] and not cloud[1].rebuild[row]
    assert [frame.count[row] for frame in cloud] == counts
    assert [frame.cache_pair_valid[row].sum() for frame in cloud] == counts
    assert cloud[counts.index(1)].density[row, 0] > cloud[counts.index(0)].density[row, 0]


@pytest.mark.simulator
def test_replace_endpoints(cloud):
    assert_array_equal([frame.pair[0, 0] for frame in cloud], [[0, 1], [1, 2]])
    assert [frame.count[0] for frame in cloud] == [1, 1]


@pytest.mark.simulator
@pytest.mark.parametrize('row,name,delta', [(10, 'particle_id', 2**48), (11, 'generation', 2**32)])
def test_identity(cloud, row, name, delta):
    first, second = cloud
    assert second.rebuild[row] and not second.rebuild[4]
    assert getattr(second, name)[row, 0] - getattr(first, name)[row, 0] == delta
    assert_array_equal(getattr(second, 'cache_' + name)[row], getattr(second, name)[row])
    assert second.cache_particle_id[17, 0] == 0x12345678FEDCBA98


@pytest.mark.simulator
def test_membership(cloud):
    first, second = cloud
    assert second.rebuild[[14, 15]].all()
    assert second.particle_id[14, 1] == second.generation[14, 1] == -1
    assert not second.mass[14, 1] and second.particle_id[15, 1] == first.next_id[15]


@pytest.mark.simulator
def test_capacity(cloud):
    first, _ = cloud
    assert first.overflow[5] and first.count[5] == 3 and first.pair_valid[5].sum() == 2
    assert not first.count[6] and not first.density[6].any()


@pytest.mark.simulator
def test_forces_and_tail(cloud):
    first, second = cloud
    assert first.pressure_force[4].any() and first.viscous_force[9].any()
    assert_array_equal(second.total_force[128], second.force[128] + second.external_force[128])
    assert not np.array_equal(first.pos[128], second.pos[128])


@pytest.mark.simulator
def test_moving_wall(walls):
    first, second = walls
    assert_array_equal(first.pos[0], second.pos[0])
    assert not np.array_equal(first.reaction[0], second.reaction[0])
    assert second.torque[0].any() and second.boundary_viscous_force[0].any()


@pytest.mark.simulator
def test_remove_links(walls):
    first, second = walls
    assert first.reaction[4].any() and not second.reaction[4].any()
    assert not second.torque[4].any() and not second.density_increment[4].any()


@pytest.mark.simulator
def test_rewire_samples(walls):
    first, second = walls
    assert_array_equal([frame.boundary_pair[5, 2] for frame in walls], [[0, 1], [1, 0]])
    assert not np.array_equal(first.boundary_pressure_force[5], second.boundary_pressure_force[5])
