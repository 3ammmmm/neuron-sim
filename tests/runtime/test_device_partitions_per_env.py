"""Trainium storage of fields that span several SBUF partitions per environment, against an in-memory runtime.

A model whose wide kernels use P partitions per environment (``layout.with_partitions``) stores every declared
field whose ``tile`` is not ``"env"`` in batches of ``128 / P`` environments: a wide field as ``(128,
ceil(n / P), ...)`` rows, a replicated field as 128 rows (each environment's value in its P partitions) and a
compact field as one row per environment. Host reads and writes go through that layout; launches of a kernel
that declares P run ``ceil(nenv * P / 128)`` times and refuse a field stored another way. Fields with the
default layout, and every field of a model with P = 1, keep batches of ``128 * G`` rows exactly as before.
"""

from math import prod
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import device as _device
from neuron_sim.runtime import launcher, layout, loader, plan, step_extension
from neuron_sim.runtime.layout import FieldSpec, Placement

XML = """
<mujoco>
  <worldbody>
    <body>
      <joint type="hinge"/>
      <geom size=".1"/>
    </body>
  </worldbody>
</mujoco>
"""
NENV = 70
P = 4
ENVS = 128 // P
COUNT = 10
ROWS = -(-COUNT // P)
POINTS = FieldSpec('test_points', (COUNT, 3), 'real', 'pre_step', 'test_points', tile='wide')
MASK = FieldSpec('test_mask', (COUNT,), 'int', 'pre_step', 'test_mask', tile='wide', tile_fill=0)
SPEED = FieldSpec('test_speed', (2,), 'real', 'pre_step', 'test_speed', tile='replicated')
LIMIT = FieldSpec('test_limit', (2,), 'real', 'pre_step', 'test_limit', tile='compact')
PLAIN = FieldSpec('test_plain', (3,), 'real', 'pre_step', 'test_plain')
SPECS = (POINTS, MASK, SPEED, LIMIT, PLAIN)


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
    monkeypatch.setattr(launcher, '_recorder', None)
    return runtime


@pytest.fixture
def model():
    return loader.put_model(mujoco.MjModel.from_xml_string(XML))


def _initial(nenv=NENV):
    """Values that differ in every environment and element."""
    base = np.arange(nenv, dtype=np.float32)[:, None]
    return dict(test_points=(base[:, :, None] * 100 + np.arange(COUNT * 3, dtype=np.float32).reshape(COUNT, 3)),
                test_mask=np.ones((nenv, COUNT), np.int32),
                test_speed=base * 10 + np.arange(2, dtype=np.float32),
                test_limit=-base - np.arange(2, dtype=np.float32),
                test_plain=base + np.arange(3, dtype=np.float32))


def _bind(model, monkeypatch, partitions=P, group=1, nenv=NENV):
    """Placed physics state with the test fields declared and bound, as an attached topic would."""
    data = loader.make_data(model, nenv, np.float32)
    with launcher.envs_per_partition(group):
        state = _device.upload(model, data)
    item = step_extension.carried('test_carried', SPECS)
    monkeypatch.setattr(plan, 'declarations', lambda m: (item,))
    wide = layout.with_partitions(model, partitions)
    return wide, launcher.bind_batch(wide, state, **_initial(nenv))


def _stored(state, name):
    return np.concatenate([tensor.values for tensor in state.tensors[name]])


def test_default_layout_helpers():
    data = _device.DeviceData(3, np.float32, {'qpos': ((2,), np.dtype(np.float32))}, {}, {}, envs_per_partition=2)
    assert data.placements == {}
    assert _device.placement(data, 'qpos') is layout.DEFAULT_PLACEMENT
    assert _device.batch_envs(data, 'qpos') == data.batch_rows == 256
    assert _device.stored_shape(data, 'qpos') == (256, 2)
    rows = np.arange(6.).reshape(3, 2)
    assert _device._rows(data, 'qpos', rows) is rows
    assert _device._envs(data, 'qpos', rows) is rows


def test_one_partition_binds_as_before(trn, model, monkeypatch):
    """With P = 1 every declared field, whatever its tile, is stored in batches of 128 rows."""
    _, batch = _bind(model, monkeypatch, partitions=1)
    assert batch.placements == {}
    batches = -(-NENV // 128)
    for spec in SPECS:
        tail = layout.field_shapes(spec, model)[0]
        assert [tensor.shape for tensor in batch.tensors[spec.name]] == [(128, *tail)] * batches
        values = _initial()[spec.name]
        stored = _stored(batch, spec.name)
        np.testing.assert_array_equal(stored[:NENV], values)
        np.testing.assert_array_equal(stored[NENV:], np.broadcast_to(values[0], (128 - NENV, *tail)))


def test_bind_lays_out_by_tile(trn, model, monkeypatch):
    wide, batch = _bind(model, monkeypatch)
    batches = -(-NENV // ENVS)
    assert batches == layout.batch_count(NENV, 1, P) == 3
    assert batch.placements == {'test_points': Placement(P, 'wide'), 'test_mask': Placement(P, 'wide', 0),
                                'test_speed': Placement(P, 'replicated'), 'test_limit': Placement(P, 'compact')}
    assert batch.placements['test_mask'].fill == 0 and batch.placements['test_mask'] != Placement(P, 'wide')
    expected = {'test_points': (128, ROWS, 3), 'test_mask': (128, ROWS), 'test_speed': (128, 2),
                'test_limit': (ENVS, 2), 'test_plain': (128, 3)}
    for name, shape in expected.items():
        count = 1 if name == 'test_plain' else batches
        assert [tensor.shape for tensor in batch.tensors[name]] == [shape] * count, name
        assert _device.stored_shape(batch, name) == shape
    assert [len(tensor.values) for tensor in batch.tensors['qpos']] == [128]
    points = _initial()['test_points']
    first = batch.tensors['test_points'][0].values
    for env in (0, 1, ENVS - 1):
        for element in range(ROWS * P):
            source = points[env, element if element < COUNT else 0]
            np.testing.assert_array_equal(first[env * P + element % P, element // P], source)
    last = batch.tensors['test_points'][-1].values
    np.testing.assert_array_equal(last[(NENV % ENVS) * P:], np.tile(first[:P], (ENVS - NENV % ENVS, 1, 1)))
    mask = batch.tensors['test_mask'][0].values.reshape(ENVS, P, ROWS)
    np.testing.assert_array_equal(mask, np.broadcast_to(layout.wide_valid(COUNT, P, np.int32), (ENVS, P, ROWS)))
    speed = batch.tensors['test_speed'][1].values.reshape(ENVS, P, 2)
    np.testing.assert_array_equal(speed, np.broadcast_to(_initial()['test_speed'][ENVS:2 * ENVS, None],
                                                         (ENVS, P, 2)))
    np.testing.assert_array_equal(batch.tensors['test_limit'][1].values, _initial()['test_limit'][ENVS:2 * ENVS])


def test_read_field_round_trip(trn, model, monkeypatch):
    _, batch = _bind(model, monkeypatch)
    for name, values in _initial().items():
        np.testing.assert_array_equal(_device.read_field(batch, name), values, err_msg=name)


@pytest.mark.parametrize('name', ['test_points', 'test_mask', 'test_speed', 'test_limit', 'test_plain'])
def test_read_write_across_batch_edges(trn, model, monkeypatch, name):
    _, batch = _bind(model, monkeypatch)
    ids = np.array([0, ENVS - 1, ENVS, NENV - 1])
    start = _initial()[name]
    values = (1000 + np.arange(start[:len(ids)].size)).reshape(start[:len(ids)].shape).astype(start.dtype)
    _device.write(batch, name, ids, values, batch.recorder)
    np.testing.assert_array_equal(_device.read(batch, name, ids, batch.recorder), values)
    np.testing.assert_array_equal(_device.read(batch, name, ids[::-1], batch.recorder), values[::-1])
    expected = start.copy()
    expected[ids] = values
    np.testing.assert_array_equal(_device.read_field(batch, name), expected)
    assert name in batch.written
    if name != 'test_plain':
        item = batch.placements[name]
        last = item.join(batch.tensors[name][-1].values, ENVS, start.shape[1:])
        np.testing.assert_array_equal(last[NENV % ENVS:], np.broadcast_to(values[0], (ENVS - NENV % ENVS,
                                                                                     *start.shape[1:])))


def test_deferred_wide_field(trn, model, monkeypatch):
    _, batch = _bind(model, monkeypatch)
    batch.initial['test_points'] = np.float32(0.5)
    batch.tensors['test_points'][1] = None
    tensor = _device._input(batch, 'test_points', 1)
    assert tensor.shape == (128, ROWS, 3)
    np.testing.assert_array_equal(tensor.values, np.full((128, ROWS, 3), 0.5, np.float32))


def test_deferred_wide_field_pads_with_its_fill(trn, model, monkeypatch):
    """A scalar-initial wide field is laid out like an upload, so its padding holds the field's fill."""
    _, batch = _bind(model, monkeypatch)
    batch.initial['test_mask'] = np.int32(1)
    batch.tensors['test_mask'][1] = None
    tensor = _device._input(batch, 'test_mask', 1)
    assert tensor.shape == (128, ROWS)
    np.testing.assert_array_equal(tensor.values.reshape(ENVS, P, ROWS),
                                  np.broadcast_to(layout.wide_valid(COUNT, P, np.int32), (ENVS, P, ROWS)))


@pytest.mark.parametrize('name', ['test_points', 'test_mask', 'test_speed', 'test_limit'])
def test_indexed_reset_refuses_placed_fields(trn, model, monkeypatch, name):
    """An indexed reset finds rows by ``batch_rows``, so it refuses every placed field by name."""
    from neuron_sim.io.reset import step_index_reset

    _, batch = _bind(model, monkeypatch)
    step_index_reset._check_packed_layout(batch, ('qpos', 'test_plain'))
    with pytest.raises(ValueError, match=f'{name}: stored with {P} partitions per environment'):
        step_index_reset._check_packed_layout(batch, ('qpos', name))


def test_packed_state_refuses_wide_fields(trn, model, monkeypatch):
    from neuron_sim.errors import UnsupportedSettingError

    data = loader.make_data(model, NENV, np.float32)
    with launcher.envs_per_partition(2):
        state = _device.upload(model, data)
    item = step_extension.carried('test_carried', SPECS)
    monkeypatch.setattr(plan, 'declarations', lambda m: (item,))
    placed = list(trn.placed)
    with pytest.raises(UnsupportedSettingError, match='need envs_per_partition 1'):
        launcher.bind_batch(layout.with_partitions(model, P), state, **_initial())
    assert trn.placed == placed and 'test_points' not in state.tensors


@pytest.mark.parametrize('stored_as', [(), (('points', 'test_points'),)])
def test_packed_physical_leaves_refuse_wide_fields(trn, model, monkeypatch, stored_as):
    """A resident extension with packed physical leaves plans 128-row batches: a placed field it reads or writes
    is refused before any upload, also when the port is stored under another field name."""
    from neuron_sim.errors import UnsupportedSettingError
    from neuron_sim.types import Binding

    data = loader.make_data(model, NENV, np.float32)
    state = _device.upload(model, data)
    port = 'points' if stored_as else 'test_points'
    item = step_extension.ResidentExtension(Binding('test_resident', (port,), (port,)), 'advance', (POINTS,),
                                            resident=_untouched, stored_as=stored_as)
    monkeypatch.setattr(plan, 'declarations', lambda m: (item,))
    placed = list(trn.placed)
    with pytest.raises(UnsupportedSettingError, match='packed physical leaves'):
        launcher.bind_batch(layout.with_partitions(model, P), state)
    assert trn.placed == placed and 'test_points' not in state.tensors


def _kernel(partitions, tiles, reads=('test_points', 'test_speed'), writes=('test_out',), fills=None):
    fills = fills or {}
    item = SimpleNamespace(segment='test_wide', G=1, partitions=partitions, reads=reads, writes=writes,
                           input_names=None, output_names=None, instructions={'Vector': 1}, sbuf_peak=64)
    item.placement = lambda port: (Placement(partitions, tiles.get(port, 'replicated'), fills.get(port))
                                   if partitions > 1 else layout.DEFAULT_PLACEMENT)
    return item


def _compiled(monkeypatch, outputs):
    compiled = []
    program = SimpleNamespace(model_ref='program',
                              output_tensors_info={key: SimpleNamespace(size=size) for key, size in outputs.items()})

    def compile_kernel(kernel):
        compiled.append(kernel)
        return program, {'points': 'test_points', 'speed': 'test_speed'}, {'out': 'test_out'}

    monkeypatch.setattr(_device, '_compile', compile_kernel)
    return compiled


def test_launch_runs_one_launch_per_partition_batch(trn, model, monkeypatch):
    wide, batch = _bind(model, monkeypatch)
    batch.fields['test_out'] = ((COUNT, 3), np.dtype(np.float32))
    batch.placements['test_out'] = Placement(P, 'wide')
    batches = layout.batch_count(NENV, 1, P)
    batch.tensors['test_out'] = [None] * batches
    compiled = _compiled(monkeypatch, {'out': 128 * ROWS * 3 * 4})
    kernel = _kernel(P, {'test_points': 'wide', 'test_out': 'wide'})
    launches = []
    _device._launch(wide, batch, kernel, launches)
    assert compiled == [kernel]
    assert [item['nenv'] for item in launches] == [ENVS, ENVS, NENV - 2 * ENVS]
    assert len(trn.executed) == batches
    for index, (_, inputs, outputs) in enumerate(trn.executed):
        assert inputs['points'] is batch.tensors['test_points'][index]
        assert inputs['speed'] is batch.tensors['test_speed'][index]
        assert outputs['out'] is batch.tensors['test_out'][index]
        assert outputs['out'].shape == (128, ROWS, 3)
    assert 'test_out' in batch.written


@pytest.mark.parametrize('partitions,tiles,stored', [
    (1, {}, 'test_points'),
    (8, {'test_points': 'wide', 'test_out': 'wide'}, 'test_points'),
    (P, {'test_out': 'wide'}, 'test_points'),
    (P, {'test_points': 'wide', 'test_speed': 'compact', 'test_out': 'wide'}, 'test_speed'),
])
def test_launch_refuses_other_layouts(trn, model, monkeypatch, partitions, tiles, stored):
    wide, batch = _bind(model, monkeypatch)
    batch.fields['test_out'] = ((COUNT, 3), np.dtype(np.float32))
    batch.placements['test_out'] = Placement(P, 'wide')
    batch.tensors['test_out'] = [None] * 3
    monkeypatch.setattr(_device, '_compile', _untouched)
    executed = list(trn.executed)
    with pytest.raises(ValueError, match=f'test_wide: {stored} is stored with'):
        _device._launch(wide, batch, _kernel(partitions, tiles), [])
    assert trn.executed == executed


@pytest.mark.parametrize('fills', [{}, {'test_mask': -1.0}])
def test_launch_refuses_another_fill(trn, model, monkeypatch, fills):
    """A wide port pads like the stored field or the launch is refused: the simulator pads with the port's fill."""
    wide, batch = _bind(model, monkeypatch)
    monkeypatch.setattr(_device, '_compile', _untouched)
    kernel = _kernel(P, {'test_mask': 'wide', 'test_out': 'wide'}, reads=('test_mask',), fills=fills)
    batch.fields['test_out'] = ((COUNT,), np.dtype(np.float32))
    batch.placements['test_out'] = Placement(P, 'wide')
    batch.tensors['test_out'] = [None] * 3
    with pytest.raises(ValueError, match=r'test_wide: test_mask is stored with .*\(fill 0.0\)'):
        _device._launch(wide, batch, kernel, [])


def test_default_kernel_beside_wide_fields(trn, model, monkeypatch):
    """A kernel with the default layout still launches on default fields of a batch that holds wide fields."""
    wide, batch = _bind(model, monkeypatch)
    batch.fields['test_out'] = ((3,), np.dtype(np.float32))
    batch.tensors['test_out'] = [None]
    program = SimpleNamespace(model_ref='program', output_tensors_info={'out': SimpleNamespace(size=128 * 3 * 4)})
    monkeypatch.setattr(_device, '_compile', lambda kernel: (program, {'plain': 'test_plain'}, {'out': 'test_out'}))
    kernel = _kernel(1, {}, reads=('test_plain',))
    launches = []
    _device._launch(wide, batch, kernel, launches)
    assert [item['nenv'] for item in launches] == [NENV]
    assert batch.tensors['test_out'][0].shape == (128, 3)


def test_port_view_maps_placements(model, monkeypatch):
    data = _device.DeviceData(2, np.float32, {'stored_points': ((COUNT, 3), np.dtype(np.float32))},
                              {'stored_points': [None]}, {}, placements={'stored_points': Placement(P, 'wide')})
    monkeypatch.setattr(launcher, '_stored', lambda m, b: {'points': 'stored_points'})
    view = launcher.port_view(model, data, SimpleNamespace())
    assert view.placements['points'] == Placement(P, 'wide')
    assert view.placements['stored_points'] == Placement(P, 'wide')
    assert 'points' not in data.placements
    assert launcher._stored_rows(view, 'points') == (128, ROWS * 3)
    assert launcher._resident_envs(view, 'points') == ENVS


def test_stored_rows_default(model):
    data = _device.DeviceData(2, np.float32, {'qpos': ((2, 3), np.dtype(np.float32))}, {}, {})
    assert launcher._stored_rows(data, 'qpos') == (128, 6)
    assert launcher._resident_envs(data, 'qpos') == 128


@pytest.mark.simulator
def test_movement_keeps_the_stored_layout(model):
    data = _device.DeviceData(NENV, np.float32, {name: ((COUNT, 3), np.dtype(np.float32)) for name in ('a', 'b')},
                              {}, {}, placements={'a': Placement(P, 'wide'), 'b': Placement(P, 'wide')})
    kernel = _device._movement(SimpleNamespace(name='a <- b', kind='copy'), data)
    assert kernel.shapes == ((128, ROWS * 3),)
    assert kernel.partitions == P and kernel.placement('a') == kernel.placement('b') == Placement(P, 'wide')
    zero = _device._movement(SimpleNamespace(name='a', kind='zero'), data)
    assert zero.shapes == () and zero.partitions == P
    plain = _device.DeviceData(NENV, np.float32, {'a': ((COUNT, 3), np.dtype(np.float32))}, {}, {},
                               envs_per_partition=2)
    default = _device._movement(SimpleNamespace(name='a', kind='zero'), plain)
    assert default.partitions == 1 and default.G == 2
    mixed = _device.DeviceData(NENV, np.float32, {name: ((COUNT, 3), np.dtype(np.float32)) for name in ('a', 'b')},
                               {}, {}, placements={'a': Placement(P, 'wide')})
    with pytest.raises(ValueError, match='different layouts'):
        _device._movement(SimpleNamespace(name='a <- b', kind='copy'), mixed)
    filled = _device.DeviceData(NENV, np.float32, {name: ((COUNT,), np.dtype(np.float32)) for name in ('a', 'b')},
                                {}, {}, placements={name: Placement(P, 'wide', -1.0) for name in ('a', 'b')})
    copy = _device._movement(SimpleNamespace(name='a <- b', kind='copy'), filled)
    assert copy.placement('a') == copy.placement('b') == Placement(P, 'wide', -1.0)


def _wide_program(model):
    """A one-leaf resident program at P that reads the wide field and writes it back."""
    from neuron_sim.runtime import conv
    from neuron_sim.runtime import resident_plan as resident

    scope = layout.with_partitions(model, P)
    scope.cache((resident.__name__, 'fields'), lambda: {'test_points': POINTS})
    kernel = conv.Kernel('test_wide', ('test_points',), ('test_next',), 1, {'Vector': 1}, 64, _untouched,
                         ((128, ROWS * 3),), partitions=P,
                         port_tiles={'test_points': 'wide', 'test_next': 'wide'})
    spec = resident.Tensor((COUNT, 3), placement=Placement(P, 'wide'))
    stage = resident.Stage('advance', kernel, {'test_points': 'test_points'}, {'test_next': 'next'},
                           auxiliary={'test_next': spec})
    root = resident.Plan({'test_points': 'test_points'}, {'next': 'test_points'}, (stage,), {'test_points': 'next'})
    return scope, kernel, resident.build(scope, root)


@pytest.mark.simulator
def test_resident_launch_with_partitions(trn, model, monkeypatch):
    from neuron_sim.runtime import resident_plan as resident

    scope, kernel, program = _wide_program(model)
    assert program.partitions == P
    batches = layout.batch_count(NENV, 1, P)
    stored = {'test_points': [Tensor(np.zeros((128, ROWS, 3), np.float32), 'test_points') for _ in range(batches)]}
    data = _device.DeviceData(NENV, np.float32, {'test_points': ((COUNT, 3), np.dtype(np.float32))}, stored, {},
                              placements={'test_points': Placement(P, 'wide')})
    executable = SimpleNamespace(model_ref='program')
    monkeypatch.setattr(resident, '_compile', lambda leaf, specs: (executable, {'in': 'test_points'},
                                                                   {'out': 'test_next'}))
    old = list(data.tensors['test_points'])
    launches = _device._LaunchLog()
    _device._resident_launch(program, data, launches, {})
    assert [item['nenv'] for item in launches] == [ENVS, ENVS, NENV - 2 * ENVS]
    assert len(trn.executed) == batches
    for index, (_, inputs, outputs) in enumerate(trn.executed):
        assert inputs['in'] is old[index]
        assert outputs['out'].shape == (128, ROWS, 3)
        assert outputs['out'] is data.tensors['test_points'][index]
    assert 'test_points' in data.written


@pytest.mark.simulator
def test_resident_launch_refuses_a_default_layout(trn, model):
    scope, kernel, program = _wide_program(model)
    data = _device.DeviceData(NENV, np.float32, {'test_points': ((COUNT, 3), np.dtype(np.float32))},
                              {'test_points': [None]}, {})
    with pytest.raises(ValueError, match='test_points: expected'):
        _device._resident_launch(program, data, _device._LaunchLog(), {})
    assert trn.executed == []


def test_bound_storage_sizes():
    """Stored batch sizes of every layout, as the runtime allocates them."""
    for item, tail, shape in ((Placement(), (COUNT, 3), (128, COUNT, 3)),
                              (Placement(P, 'wide'), (COUNT, 3), (128, ROWS, 3)),
                              (Placement(P, 'replicated'), (2,), (128, 2)),
                              (Placement(P, 'compact'), (2,), (ENVS, 2))):
        assert item.hbm_shape(tail) == shape
        assert prod(shape) * 4 == item.rows() * prod(item.row_tail(tail)) * 4
