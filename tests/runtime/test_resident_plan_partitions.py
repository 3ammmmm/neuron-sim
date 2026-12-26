"""Resident plans whose leaves span P SBUF partitions per environment; no device allocation is real.

A :class:`~neuron_sim.runtime.resident_plan.Tensor` with the default placement keeps 128 rows of the logical
tail per stored batch, as before. A value placed for P partitions stores the rows its placement says, every
leaf of a program shares one P, and a leaf whose ports are laid out another way than its values is refused
when the plan is built. A bound program launches once per ``128 / P`` environments.
"""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import device as _device
from neuron_sim.runtime import layout, loader
from neuron_sim.runtime.layout import FieldSpec, Placement

P = 4
COUNT = 10
ROWS = -(-COUNT // P)
POINTS = FieldSpec('test_points', (COUNT, 3), 'real', 'state', 'test_points', tile='wide')
WIDE = Placement(P, 'wide')


@pytest.fixture
def model():
    return loader.put_model(mujoco.MjModel.from_xml_string('<mujoco><option timestep="0.5"/></mujoco>'))


def _untouched(*args, **kwargs):
    raise AssertionError('the kernel must not run')


@pytest.mark.simulator
def test_default_tensor_is_unchanged():
    from neuron_sim.runtime.resident_plan import Tensor

    spec = Tensor((COUNT, 3))
    assert spec == Tensor((COUNT, 3), np.float32, layout.DEFAULT_PLACEMENT)
    assert spec.rows == 128 and spec.row_shape == (COUNT, 3) and spec.stored_shape == (128, COUNT, 3)
    assert spec.size == 128 * COUNT * 3 * 4
    assert Tensor(()).size == 128 * 4 and Tensor((), np.int32).stored_shape == (128,)


@pytest.mark.simulator
def test_placed_tensors():
    from neuron_sim.runtime.resident_plan import Tensor

    wide = Tensor((COUNT, 3), placement=WIDE)
    assert wide != Tensor((COUNT, 3))
    assert wide.rows == 128 and wide.row_shape == (ROWS, 3) and wide.stored_shape == (128, ROWS, 3)
    assert wide.size == 128 * ROWS * 3 * 4
    compact = Tensor((2,), np.int32, Placement(P, 'compact'))
    assert compact.stored_shape == (128 // P, 2) and compact.size == (128 // P) * 2 * 4
    replicated = Tensor((2,), placement=Placement(P, 'replicated'))
    assert replicated.stored_shape == (128, 2)
    with pytest.raises(ValueError, match='leading axis'):
        Tensor((), placement=WIDE)
    with pytest.raises(ValueError, match='invalid placement'):
        Tensor((2,), placement='wide')


@pytest.mark.simulator
def test_field_tensor():
    from neuron_sim.runtime.resident_plan import Tensor, field_tensor

    fields = {'qpos': ((2,), np.dtype(np.float64)), 'test_points': ((COUNT, 3), np.dtype(np.float32)),
              'test_flag': ((COUNT,), np.dtype(np.int32))}
    plain = _device.DeviceData(3, np.float32, fields, {}, {})
    assert field_tensor(plain, 'qpos') == Tensor((2,))
    assert field_tensor(plain, 'test_points') == Tensor((COUNT, 3))
    placed = _device.DeviceData(3, np.float32, fields, {}, {}, placements={'test_points': WIDE})
    assert field_tensor(placed, 'test_points') == Tensor((COUNT, 3), placement=WIDE)
    assert field_tensor(placed, 'test_flag') == Tensor((COUNT,), np.int32)


def _kernel(partitions=P, shape=(128, ROWS * 3), tiles=None, writes=('test_next',)):
    from neuron_sim.runtime import conv

    tiles = {'test_points': 'wide', 'test_next': 'wide'} if tiles is None else tiles
    options = dict(partitions=partitions, port_tiles=tiles) if partitions > 1 else {}
    return conv.Kernel('test_wide', ('test_points',), writes, 1, {'Vector': 1}, 64, _untouched, (shape,), **options)


def _plan(kernel, spec, stages=1):
    from neuron_sim.runtime import resident_plan as resident

    steps, values, current = [], {}, 'test_points'
    for index in range(stages):
        name = f'next{index}'
        target = kernel[index] if isinstance(kernel, tuple) else kernel
        steps.append(resident.Stage(f'advance{index}', target, {'test_points': current}, {'test_next': name},
                                    auxiliary={'test_next': spec}))
        values[name] = 'test_points'
        current = name
    return resident.Plan({'test_points': 'test_points'}, values, tuple(steps), {'test_points': current})


def _scope(model, partitions=P):
    from neuron_sim.runtime import resident_plan as resident

    scope = layout.with_partitions(model, partitions)
    scope.cache((resident.__name__, 'fields'), lambda: {'test_points': POINTS})
    return scope


@pytest.mark.simulator
def test_build_with_partitions(model):
    from neuron_sim.runtime import resident_plan as resident

    program = resident.build(_scope(model), _plan(_kernel(), resident.Tensor((COUNT, 3), placement=WIDE), 2))
    assert program.partitions == P
    assert program.specs['test_points'] == resident.Tensor((COUNT, 3), placement=WIDE)
    assert program.specs['next1'].stored_shape == (128, ROWS, 3)
    assert [step.path for step in program.steps] == ['advance0', 'advance1']


@pytest.mark.simulator
def test_build_with_one_partition(model):
    from neuron_sim.runtime import resident_plan as resident

    program = resident.build(_scope(model, 1), _plan(_kernel(1, (128, COUNT * 3)), resident.Tensor((COUNT, 3))))
    assert program.partitions == 1
    assert program.specs['test_points'] == resident.Tensor((COUNT, 3))


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['default kernel', 'other tile', 'other count', 'scratch'])
def test_build_refuses_other_layouts(model, case):
    from neuron_sim.runtime import resident_plan as resident

    spec = resident.Tensor((COUNT, 3), placement=WIDE)
    kernel = {'default kernel': lambda: _kernel(1, (128, COUNT * 3)),
              'other tile': lambda: _kernel(tiles={'test_next': 'wide'}),
              'other count': lambda: _kernel(8, (128, 2 * 3)),
              'scratch': lambda: _kernel()}[case]()
    if case == 'scratch':
        spec = resident.Tensor((COUNT, 3))
    with pytest.raises(ValueError, match='advance0'):
        resident.build(_scope(model), _plan(kernel, spec))


@pytest.mark.simulator
def test_build_refuses_a_physical_shape_of_another_layout(model):
    from neuron_sim.runtime import resident_plan as resident

    with pytest.raises(ValueError, match=r'test_points: expected \(128, 9,'):
        resident.build(_scope(model), _plan(_kernel(shape=(128, COUNT * 3)),
                                            resident.Tensor((COUNT, 3), placement=WIDE)))


@pytest.mark.simulator
def test_build_refuses_mixed_partitions(model):
    from neuron_sim.runtime import conv
    from neuron_sim.runtime import resident_plan as resident

    eight = resident.Tensor((COUNT, 3), placement=Placement(8, 'wide'))
    wide = resident.Tensor((COUNT, 3), placement=WIDE)
    fill = conv.Kernel('test_fill', (), ('test_next',), 1, {'Vector': 1}, 64, _untouched, (), partitions=8,
                       port_tiles={'test_next': 'wide'})
    plan = resident.Plan({'test_points': 'test_points'}, {'middle': wide, 'other': eight}, (
        resident.Stage('one', _kernel(), {'test_points': 'test_points'}, {'test_next': 'middle'},
                       auxiliary={'test_next': wide}),
        resident.Stage('two', fill, {}, {'test_next': 'other'}, auxiliary={'test_next': eight})), {})
    with pytest.raises(ValueError, match=r'leaves span different partitions per environment: \[4, 8\]'):
        resident.build(_scope(model), plan)


class _Tensor:
    def __init__(self, values, name):
        self.values, self.name = values, name

    @property
    def shape(self):
        return self.values.shape

    @property
    def dtype(self):
        return self.values.dtype

    @property
    def tensor_ref(self):
        return self


class _Runtime:
    def __init__(self):
        self.NrtpyTensor = self
        self.executed = []

    def __call__(self, ref, shape, dtype, name):
        return _Tensor(ref.view(np.dtype(dtype)).reshape(shape), name)

    def allocate_tensor(self, size, core_id, name):
        return np.zeros(size, np.uint8)

    def execute(self, model_ref, inputs, outputs):
        self.executed.append((model_ref, dict(inputs), dict(outputs)))


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 32, 70])
def test_bound_program_with_partitions(model, monkeypatch, nenv):
    from neuron_sim.runtime import resident_plan as resident

    runtime = _Runtime()
    monkeypatch.setattr(_device, '_runtime', lambda: (runtime, runtime))
    executable = SimpleNamespace(model_ref='program')
    monkeypatch.setattr(resident, '_compile', lambda step, specs: (executable, {'in': 'test_points'},
                                                                   {'out': 'test_next'}))
    program = resident.build(_scope(model), _plan(_kernel(), resident.Tensor((COUNT, 3), placement=WIDE)))
    batches = layout.batch_count(nenv, 1, P)
    stored = [_Tensor(np.zeros((128, ROWS, 3), np.float32), 'test_points') for _ in range(batches)]
    data = _device.DeviceData(nenv, np.float32, {'test_points': ((COUNT, 3), np.dtype(np.float32))},
                              {'test_points': list(stored)}, {}, placements={'test_points': WIDE})
    bound = resident.Bound(program, data)
    assert bound.batches == batches
    assert [tensor.shape for tensor in bound.storage['next0']] == [(128, ROWS, 3)] * batches
    launches = bound.run()
    assert [(item['path'], item['batch']) for item in launches] == [('advance0', batch) for batch in range(batches)]
    assert len(runtime.executed) == batches
    assert all(inputs['in'] is stored[index] for index, (_, inputs, _) in enumerate(runtime.executed))
    assert [tensor.shape for tensor in data.tensors['test_points']] == [(128, ROWS, 3)] * batches
    assert all(new is not old for new, old in zip(data.tensors['test_points'], stored, strict=True))
    assert 'test_points' in data.written


@pytest.mark.simulator
def test_bound_program_refuses_default_storage(model, monkeypatch):
    from neuron_sim.runtime import resident_plan as resident

    monkeypatch.setattr(resident, '_compile', _untouched)
    program = resident.build(_scope(model), _plan(_kernel(), resident.Tensor((COUNT, 3), placement=WIDE)))
    data = _device.DeviceData(3, np.float32, {'test_points': ((COUNT, 3), np.dtype(np.float32))},
                              {'test_points': [None]}, {})
    with pytest.raises(ValueError, match='test_points: expected'):
        resident.Bound(program, data)
