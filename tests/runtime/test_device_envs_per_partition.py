"""Trainium storage with several environments per SBUF partition, checked against an in-memory runtime.

With ``launcher.envs_per_partition(G)`` in force when state is placed, every field is stored in batches of
``128 * G`` rows, the last batch padded with copies of the first environment. Launches and host access follow
that batch size; routes that only exist for one environment per partition refuse ``G > 1`` with a message
that names only the refused segments. An indexed reset of packed state gives the same rows and receipt as
one of unpacked state. Topic extension fields bound to placed state follow the same batch size; a resident
extension, which plans batches of 128 rows, is refused on packed state. State split across cores with
``launcher.shards`` holds physics fields only: extension fields bound to it, and steps of a model that declares
them, are refused before anything is uploaded or launched.
"""

from math import prod
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import device as _device
from neuron_sim.runtime import launcher, loader, plan, step_extension
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.sim import Sim
from neuron_sim.types import Binding

XML = """
<mujoco>
  <worldbody>
    <body>
      <joint type="hinge"/>
      <geom size=".1"/>
      <body pos="0 0 .3">
        <joint type="slide"/>
        <geom size=".1"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
NENV = 300
EDGE = [0, 255, 256, NENV - 1]


class Tensor:
    """A device tensor kept in host memory; its handle is the tensor itself."""

    def __init__(self, values, name, core=0):
        self.values = values
        self.name = name
        self.core = core

    @property
    def shape(self):
        return self.values.shape

    @property
    def dtype(self):
        return self.values.dtype

    @property
    def tensor_ref(self):
        return self

    def numpy(self):
        return self.values.copy()


class Runtime:
    """The runtime and session calls that placement, host access and launches make."""

    def __init__(self):
        self.NrtpyTensor = self
        self.placed = []
        self.executed = []

    def from_numpy(self, array, name, core_id=0):
        self.placed.append((name, core_id, array.shape))
        return Tensor(np.array(array), name, core_id)

    def __call__(self, ref, shape, dtype, name):
        return Tensor(ref.view(np.dtype(dtype)).reshape(shape), name)

    def allocate_tensor(self, size, core_id, name):
        return np.zeros(size, np.uint8)

    def tensor_write_from_pybuffer(self, ref, array, offset):
        target = ref.values.reshape(-1).view(np.uint8)
        source = np.ascontiguousarray(array).reshape(-1).view(np.uint8)
        assert 0 <= offset and offset + source.size <= target.size, 'write outside the tensor'
        target[offset:offset + source.size] = source

    def slice_from_tensor(self, ref, name):
        return ref

    def execute(self, model_ref, inputs, outputs):
        self.executed.append((model_ref, dict(inputs), dict(outputs)))


def _untouched(*args, **kwargs):
    raise AssertionError('the device must not be reached')


@pytest.fixture
def trn(monkeypatch, tmp_path):
    """Route device.py to an in-memory runtime on a machine without Trainium."""
    node = tmp_path / 'neuron0'
    node.touch()
    runtime = Runtime()
    monkeypatch.setattr(_device, '_DEVICE', node)
    monkeypatch.setattr(_device, '_runtime', lambda: (runtime, runtime))
    monkeypatch.setattr(_device, 'topology', lambda: dict(lnc=1, visible=2, cores_per_chip=8))
    return runtime


@pytest.fixture
def model():
    return loader.put_model(mujoco.MjModel.from_xml_string(XML))


def _data(model, nenv=NENV):
    """Host Data whose positions and velocities differ in every environment."""
    data = loader.make_data(model, nenv, np.float32)
    data.qpos[:] = np.arange(data.qpos.size, dtype=np.float32).reshape(data.qpos.shape)
    data.qvel[:] = -data.qpos
    return data


def _place(model, data, group):
    with launcher.envs_per_partition(group):
        return _device.upload(model, data)


def _stored(state, name):
    """Every stored row of ``name``, padding included, batch after batch."""
    return np.concatenate([tensor.values for tensor in state.tensors[name]])


def _packed(group, nenv=NENV):
    """Placed state with no fields that packs ``group`` environments per partition."""
    return _device.DeviceData(nenv, np.float32, {}, {}, {}, envs_per_partition=group)


def test_build_key():
    assert _device.build_key('fused_step') == (_device.__name__, 'fused_step', 'build')
    assert _device.build_key('fused_step', 1) == (_device.__name__, 'fused_step', 'build')
    assert _device.build_key('fused_step', 2) == (_device.__name__, 'fused_step', 'build', 2)
    assert _device.build_key('fused_step', 2) != _device.build_key('fused_step', 4)


@pytest.mark.parametrize('group', [1, 2, 4])
def test_batch_rows(group):
    assert _device.DeviceData(3, np.float32, {}, {}, {}).envs_per_partition == 1
    assert _packed(group).batch_rows == 128 * group


@pytest.mark.parametrize('group,batches', [(1, 3), (2, 2), (4, 1)])
def test_upload_batches(trn, model, group, batches):
    data = _data(model)
    state = _place(model, data, group)
    rows = 128 * group
    assert state.envs_per_partition == group
    assert state.batch_rows == rows
    assert len(state.tensors['qpos']) == batches
    assert {len(tensor.values) for tensors in state.tensors.values() for tensor in tensors} == {rows}
    assert {shape[0] for _, _, shape in trn.placed} == {rows}
    stored = _stored(state, 'qpos')
    np.testing.assert_array_equal(stored[:NENV], data.qpos)
    np.testing.assert_array_equal(stored[NENV:], np.broadcast_to(data.qpos[0], (batches * rows - NENV, 2)))


def test_upload_default_is_one(trn, model):
    state = _device.upload(model, _data(model))
    assert state.envs_per_partition == 1
    assert [len(tensor.values) for tensor in state.tensors['qpos']] == [128, 128, 128]


def test_setting_holds_from_placement(trn, model):
    state = _place(model, _data(model), 2)
    assert launcher.step_settings().envs_per_partition == 1
    assert state.batch_rows == 256
    with launcher.envs_per_partition(4):
        assert _device.upload(model, state) is state


def test_deferred_field(trn, model):
    data = _data(model)
    data = data.replace(qvel=np.broadcast_to(np.float32(0.25), data.qvel.shape))
    state = _place(model, data, 2)
    assert state.initial['qvel'] == np.float32(0.25)
    assert state.tensors['qvel'] == [None, None]
    np.testing.assert_array_equal(_device.read_field(state, 'qvel'), np.full((NENV, 2), 0.25, np.float32))
    tensor = _device._input(state, 'qvel', 1)
    assert tensor.shape == (256, 2)
    np.testing.assert_array_equal(tensor.values, np.full((256, 2), 0.25, np.float32))


@pytest.mark.parametrize('group', [1, 2])
def test_read_write_across_batch_edge(trn, model, group):
    data = _data(model)
    state = _place(model, data, group)
    ids = np.array(EDGE)
    values = 1000 + np.arange(len(ids) * 2, dtype=np.float32).reshape(len(ids), 2)
    _device.write(state, 'qpos', ids, values, state.recorder)
    np.testing.assert_array_equal(_device.read(state, 'qpos', ids, state.recorder), values)
    expected = data.qpos.copy()
    expected[ids] = values
    np.testing.assert_array_equal(_device.read_field(state, 'qpos'), expected)
    np.testing.assert_array_equal(_device.read(state, 'qpos', ids[::-1], state.recorder), values[::-1])
    rows = 128 * group
    stored = _stored(state, 'qpos')
    np.testing.assert_array_equal(stored[:NENV], expected)
    np.testing.assert_array_equal(stored[NENV:], np.broadcast_to(values[0], (len(stored) - NENV, 2)))
    assert len(state.tensors['qpos'][-1].values) == rows


def test_write_inside_one_packed_batch(trn, model):
    state = _place(model, _data(model), 2)
    values = np.array([[7, 8], [9, 10]], np.float32)
    _device.write(state, 'qpos', np.array([255, 256]), values, state.recorder)
    first, second = state.tensors['qpos']
    np.testing.assert_array_equal(first.values[255], values[0])
    np.testing.assert_array_equal(second.values[0], values[1])


def test_sharded_upload(trn, model):
    data = _data(model)
    with launcher.shards(2), launcher.envs_per_partition(2):
        state = _device.upload(model, data)
    assert state.envs_per_partition == 2
    assert [(start, shard.nenv, shard.core) for start, shard in state.shards] == [(0, 150, 0), (150, 150, 1)]
    for start, shard in state.shards:
        assert shard.envs_per_partition == 2
        assert shard.global_size == NENV
        stored = _stored(shard, 'qpos')
        assert stored.shape == (256, 2)
        np.testing.assert_array_equal(stored[:150], data.qpos[start:start + 150])
        np.testing.assert_array_equal(stored[150:], np.broadcast_to(data.qpos[start], (106, 2)))
    assert {core for _, core, _ in trn.placed} == {0, 1}
    np.testing.assert_array_equal(_device.read_field(state, 'qpos'), data.qpos)
    ids = np.array([149, 150, NENV - 1])
    values = -np.ones((3, 2), np.float32)
    _device.write(state, 'qpos', ids, values, state.recorder)
    np.testing.assert_array_equal(_device.read(state, 'qpos', ids, state.recorder), values)


def test_upload_refuses_declarations(trn, model, monkeypatch):
    monkeypatch.setattr(plan, 'declarations', lambda m: ('render',))
    with pytest.raises(NotImplementedError, match='envs_per_partition > 1 needs a physics-only step'):
        _place(model, _data(model), 2)
    assert trn.placed == []
    assert _place(model, _data(model), 1).envs_per_partition == 1


def test_sim_round_trip(trn, monkeypatch):
    monkeypatch.setattr(launcher, '_recorder', None)
    with launcher.envs_per_partition(2):
        sim = Sim(XML, nenv=NENV, device='trn')
    assert sim._data.batch_rows == 256
    assert {len(tensor.values) for tensors in sim._data.tensors.values() for tensor in tensors} == {256}
    qpos = 1 + np.arange(len(EDGE) * 2, dtype=np.float32).reshape(len(EDGE), 2)
    sim.write(EDGE, qpos=qpos)
    np.testing.assert_array_equal(sim.read('qpos', env_ids=EDGE)['qpos'], qpos)
    np.testing.assert_array_equal(sim.read('qpos', env_ids=[1, 254, 257])['qpos'], np.zeros((3, 2)))


def test_dynamics_queries_refuse_packed_state(trn, monkeypatch):
    from neuron_sim.rigid.core.dynamics_query import host

    monkeypatch.setattr(launcher, '_recorder', None)
    with launcher.envs_per_partition(2):
        sim = Sim(XML, nenv=NENV, device='trn')
    placed, spare = len(trn.placed), dict(sim._data.spare)
    message = 'dynamics queries and inverse dynamics need envs_per_partition 1 on trainium; this simulation keeps 2'
    with pytest.raises(NotImplementedError, match=message):
        host.dynamics_query(sim, [1], np.zeros((1, 3), np.float32), env_ids=[130])
    with pytest.raises(NotImplementedError, match=message):
        host.inverse_dynamics(sim, np.zeros((NENV, sim._model.nv), np.float32))
    assert len(trn.placed) == placed and trn.executed == []
    assert sim._data.spare == spare


def test_dynamics_queries_accept_one_per_partition():
    from neuron_sim.rigid.core.dynamics_query import host

    host._single_partition(_packed(1))
    host._single_partition(loader.make_data(loader.put_model(mujoco.MjModel.from_xml_string(XML)), 3, np.float32))
    with pytest.raises(NotImplementedError, match='this simulation keeps 4'):
        host._single_partition(_packed(4))


HISTORY = FieldSpec('test_history', (3,), 'real', 'pre_step', 'test_history')


def _declare(monkeypatch, item):
    """Declare ``item`` on every model, as an attached topic would, after the state is placed."""
    monkeypatch.setattr(launcher, '_recorder', None)
    monkeypatch.setattr(plan, 'declarations', lambda m: (item,))


@pytest.mark.parametrize('group,batches', [(1, 3), (2, 2)])
def test_extension_fields_follow_batch_rows(trn, model, monkeypatch, group, batches):
    """Extension fields are stored in batches of ``batch_rows`` rows, so an indexed reset accepts them."""
    from neuron_sim.io.reset import step_index_reset

    state = _place(model, _data(model), group)
    _declare(monkeypatch, step_extension.carried('test_carried', (HISTORY,)))
    values = np.arange(NENV * 3, dtype=np.float32).reshape(NENV, 3) + 1
    placed = len(trn.placed)
    batch = launcher.bind_batch(model, state, test_history=values)
    rows = 128 * group
    assert batch.batch_rows == rows and batches == -(-NENV // rows)
    assert batch.fields['test_history'] == ((3,), np.dtype(np.float32))
    assert [tensor.shape for tensor in batch.tensors['test_history']] == [(rows, 3)] * batches
    assert [shape for _, _, shape in trn.placed[placed:]] == [(rows, 3)] * batches
    stored = _stored(batch, 'test_history')
    np.testing.assert_array_equal(stored[:NENV], values)
    np.testing.assert_array_equal(stored[NENV:], np.broadcast_to(values[0], (batches * rows - NENV, 3)))
    step_index_reset._check_packed_layout(batch, ('qpos', 'test_history'))


def test_resident_extension_refuses_packed_state(trn, model, monkeypatch):
    """A resident extension plans batches of 128 rows; on packed state it is refused before any upload."""
    state = _place(model, _data(model), 2)
    binding = Binding('test_resident', ('test_history',), ('test_history',))
    _declare(monkeypatch, step_extension.ResidentExtension(binding, 'advance', (HISTORY,), resident=_untouched))
    placed, tensors = list(trn.placed), dict(state.tensors)
    with pytest.raises(NotImplementedError, match='resident topic extensions need envs_per_partition 1'):
        launcher.bind_batch(model, state)
    assert trn.placed == placed
    assert state.tensors == tensors and 'test_history' not in state.tensors
    assert (plan.EXTENSION_KEY, type(state)) not in model._tables


def _sharded(model):
    with launcher.shards(2):
        return _device.upload(model, _data(model))


def test_sharded_bind_is_refused(trn, model, monkeypatch):
    """State split across cores holds physics fields only; fields declared after placement are refused unbound."""
    state = _sharded(model)
    assert len(state.shards) == 2 and state.tensors == {}
    _declare(monkeypatch, step_extension.carried('test_carried', (HISTORY,)))
    placed = list(trn.placed)
    with pytest.raises(NotImplementedError, match='sharding requires a physics-only plan'):
        launcher.bind_batch(model, state, test_history=np.zeros((NENV, 3), np.float32))
    assert trn.placed == placed
    assert state.tensors == {} and 'test_history' not in state.fields
    assert all('test_history' not in shard.fields and 'test_history' not in shard.tensors
               for _, shard in state.shards)
    assert (plan.EXTENSION_KEY, type(state)) not in model._tables


class _Declaring:
    """The plan module as the launcher sees it, with one render chain declared on every model."""

    def declarations(self, model):
        return ('render',)

    def __getattr__(self, name):
        return getattr(plan, name)


def test_sharded_step_with_declarations_is_refused(trn, model, monkeypatch):
    """A step of sharded state whose model declares extensions or renders is refused before any launch."""
    state = _sharded(model)
    monkeypatch.setattr(launcher, '_recorder', None)
    monkeypatch.setattr(launcher, 'plan', _Declaring())
    monkeypatch.setattr(launcher, 'bind_batch', _untouched)
    monkeypatch.setattr(_device, '_launch', _untouched)
    with pytest.raises(NotImplementedError, match='sharding requires a physics-only plan'):
        launcher.run_plan(model, state, device='trn', nstep=1)
    assert trn.executed == []


def test_sharded_sim_refuses_attached_state(trn, monkeypatch):
    """A Sim places its state before topics attach; carried topic state on a sharded Sim is refused when bound."""
    from neuron_sim.errors import Error, UnsupportedSettingError

    monkeypatch.setattr(launcher, '_recorder', None)
    with launcher.shards(2):
        sim = Sim(XML, nenv=NENV, device='trn')
    assert len(sim._data.shards) == 2
    model, data, placed = sim._model, sim._data, list(trn.placed)
    start = np.arange(NENV * 3, dtype=np.float32).reshape(NENV, 3)
    with pytest.raises(UnsupportedSettingError, match='sharding requires a physics-only plan') as info:
        step_extension.enable(sim, step_extension.carried('test_carried', (HISTORY,)), test_history=start)
    assert isinstance(info.value, Error) and isinstance(info.value, NotImplementedError)
    assert sim._model is model and sim._data is data and plan.declarations(sim._model) == ()
    assert trn.placed == placed and trn.executed == []


@pytest.mark.parametrize('kernel_group,data_group', [(1, 2), (2, 1), (4, 2)])
def test_launch_refuses_other_packing(monkeypatch, kernel_group, data_group):
    monkeypatch.setattr(_device, '_runtime', _untouched)
    kernel = SimpleNamespace(segment='velocity', G=kernel_group)
    message = f'velocity: kernel packs {kernel_group} environments per partition, the batch holds {data_group}'
    with pytest.raises(ValueError, match=message):
        _device._launch(None, _packed(data_group), kernel, [])


def test_launch_refuses_packed_kernel_on_host_data(monkeypatch, model):
    monkeypatch.setattr(_device, '_runtime', _untouched)
    kernel = SimpleNamespace(segment='velocity', G=2)
    with pytest.raises(ValueError, match='the batch holds 1'):
        _device._launch(model, loader.make_data(model, 3, np.float32), kernel, [])


@pytest.mark.parametrize('group,launched', [(1, [128, 128, 44]), (2, [256, 44]), (4, [300])])
def test_launch_covers_each_batch_once(trn, model, monkeypatch, group, launched):
    state = _place(model, _data(model), group)
    rows = 128 * group
    tail = state.fields['qpos'][0]
    state.fields['result'] = (tail, np.dtype(np.float32))
    state.tensors['result'] = [None] * len(launched)
    program = SimpleNamespace(model_ref='program',
                              output_tensors_info={'out': SimpleNamespace(size=rows * prod(tail) * 4)})
    compiled = []

    def compile_kernel(kernel):
        compiled.append(kernel)
        return program, {'in': 'qpos'}, {'out': 'result'}

    monkeypatch.setattr(_device, '_compile', compile_kernel)
    kernel = SimpleNamespace(segment='velocity', G=group, instructions={'Vector': 1}, sbuf_peak=64)
    launches = []
    _device._launch(model, state, kernel, launches)
    assert compiled == [kernel]
    assert (_device.__name__, 'velocity', NENV, group) in model._tables
    assert [item['nenv'] for item in launches] == launched
    assert len(trn.executed) == len(launched)
    for index, (ref, inputs, outputs) in enumerate(trn.executed):
        assert ref == 'program'
        assert inputs['in'] is state.tensors['qpos'][index]
        assert outputs['out'] is state.tensors['result'][index]
        assert outputs['out'].shape == (rows, *tail)
    assert 'result' in state.written


def _locate(monkeypatch, **modules):
    def locate(name, role):
        assert role == 'kernel'
        return modules[name]

    monkeypatch.setattr(_device.ops, 'locate', locate)


@pytest.mark.simulator
@pytest.mark.parametrize('segment,module', [
    ('ray', SimpleNamespace(build=_untouched, build_resident=_untouched)),
    ('raster', SimpleNamespace(build=_untouched, build_resident=_untouched)),
    ('fused_collision', SimpleNamespace(build=_untouched, build_resident=_untouched)),
    ('indexed_reset', SimpleNamespace(build_resident=_untouched)),
])
def test_dispatch_refuses_other_routes(monkeypatch, model, segment, module):
    _locate(monkeypatch, **{segment: module})
    monkeypatch.setattr(_device, '_launch', _untouched)
    monkeypatch.setattr(_device, '_ray_launch', _untouched)
    monkeypatch.setattr(_device, '_resident_launch', _untouched)
    cached = set(model._tables)
    with pytest.raises(NotImplementedError) as error:
        _device._dispatch(model, _packed(2), segment, [], None)
    assert str(error.value) == f'{segment}: envs_per_partition > 1 runs only the whole fused step'
    assert set(model._tables) == cached


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 2, 4])
def test_dispatch_builds_packed_kernel(monkeypatch, model, group):
    kernel = object()
    built, launched = [], []

    def build(m, G):
        built.append((m, G))
        return kernel

    _locate(monkeypatch, velocity=SimpleNamespace(build=build))
    monkeypatch.setattr(_device, '_launch', lambda m, data, item, launches, transfers: launched.append((data, item)))
    state = _packed(group)
    for _ in range(2):
        _device._dispatch(model, state, 'velocity', [], None)
    assert built == [(model, group)]
    assert model._tables[_device.build_key('velocity', group)] is kernel
    assert len(launched) == 2
    assert all(data is state and item is kernel for data, item in launched)


@pytest.mark.simulator
def test_resident_launch_refuses_packed_state():
    leaf = SimpleNamespace(kernel=SimpleNamespace(segment='indexed_reset_pack'))
    program = SimpleNamespace(steps=(leaf,))
    with pytest.raises(NotImplementedError) as error:
        _device._resident_launch(program, _packed(2), _device._LaunchLog(), {})
    assert str(error.value) == 'indexed_reset_pack: envs_per_partition > 1 runs only the whole fused step'


@pytest.mark.chip
def test_indexed_reset_packed_matches_unpacked():
    from neuron_sim.io.reset import step_index_reset

    seed = np.arange(NENV * 2, dtype=np.float32).reshape(NENV, 2) + 1
    ids = [NENV - 1, 0, 255, 256, 7]
    override = -1000 - np.arange(len(ids) * 2, dtype=np.float32).reshape(len(ids), 2)
    results = {}
    for group in (1, 2):
        with launcher.envs_per_partition(group):
            sim = Sim(XML, nenv=NENV, device='trn')
        assert sim._data.batch_rows == 128 * group
        sim.write(qpos=seed, qvel=-seed)
        receipt = step_index_reset.reset(sim, ids, qvel=override)
        results[group] = sim.read('qpos', 'qvel'), receipt
    (unpacked, expected), (packed, receipt) = results[1], results[2]
    for name in ('qpos', 'qvel'):
        np.testing.assert_array_equal(packed[name], unpacked[name], strict=True, err_msg=name)
    np.testing.assert_array_equal(receipt.selected, expected.selected, strict=True)
    np.testing.assert_array_equal(receipt.request_index, expected.request_index, strict=True)
    qpos, qvel = seed.copy(), -seed
    qpos[ids] = 0
    qvel[ids] = override
    np.testing.assert_array_equal(packed['qpos'], qpos)
    np.testing.assert_array_equal(packed['qvel'], qvel)
    order = np.full(NENV, -1, np.intp)
    order[ids] = np.arange(len(ids))
    np.testing.assert_array_equal(receipt.request_index, order, strict=True)
    np.testing.assert_array_equal(receipt.selected, order >= 0, strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 2])
def test_movement_covers_packed_batch(trn, monkeypatch, model, group):
    state = _place(model, _data(model), group)
    launched = []
    monkeypatch.setattr(_device, '_launch', lambda m, data, kernel, launches, transfers: launched.append(kernel))
    step = plan.Step('copy', 'qacc <- qvel', 'acceleration', 'constraints')
    _device.run_segment(model, state, step)
    kernel, = launched
    assert kernel.G == group
    assert kernel.reads == ('qvel',)
    assert kernel.writes == ('qacc',)
    assert kernel.shapes == ((128, group * 2),)
    key = (_device.__name__, step, 'build') if group == 1 else (_device.__name__, step, 'build', group)
    assert _device.build_key(step, group) == key
    assert model._tables[key] is kernel


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 2])
@pytest.mark.parametrize('segment,module', [
    ('fused_collision', SimpleNamespace(build=_untouched, build_resident=_untouched)),
    ('indexed_reset', SimpleNamespace(build_resident=_untouched)),
    ('velocity', SimpleNamespace(build=_untouched)),
])
def test_dispatch_empty_batch_builds_and_refuses_nothing(monkeypatch, model, group, segment, module):
    _locate(monkeypatch, **{segment: module})
    monkeypatch.setattr(_device, '_launch', _untouched)
    monkeypatch.setattr(_device, '_resident_launch', _untouched)
    cached = set(model._tables)
    assert _device._dispatch(model, _packed(group, nenv=0), segment, [], None) is None
    assert set(model._tables) == cached


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 2])
def test_sim_steps_empty_batch(trn, monkeypatch, group):
    monkeypatch.setattr(launcher, '_recorder', None)
    with launcher.envs_per_partition(group):
        sim = Sim(XML, nenv=0, device='trn')
    sim.step(2)
    assert trn.executed == []
    assert sim.read('qpos')['qpos'].shape == (0, 2)
