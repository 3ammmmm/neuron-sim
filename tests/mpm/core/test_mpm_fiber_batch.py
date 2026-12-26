"""Static fiber ports, model capacities and committed identity history.

The reference cases are identity-based frame and material checks for the local fiber extension.
The kernel cases run every history and response case in the NKI simulator and as a compiled trn2 program.
"""

from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np
from numpy.testing import assert_array_equal
import pytest

from neuron_sim.runtime import layout, loader
from neuron_sim.mpm.core.mpm_batch_state import static as base
from neuron_sim.mpm.core.mpm_batch_state import static as schema
from neuron_sim.mpm.core.mpm_fiber_batch import static as fiber
from neuron_sim.mpm.core.mpm_fiber_batch import reference as batch
from neuron_sim.mpm.core.mpm_fiber_batch import reference as numpy_ref
from neuron_sim.mpm.material.mpm_fiber_stress.reference import mpm_fiber_stress
from neuron_sim.types import Binding
from tests.support.chip_probe import resources

STATIC_ROWS = ((1, 0, 0, 0.5, 1, 4), (0, 1, 0, 0.25, 1, 8))
IDS = ('env_id', 'particle_id', 'group_id', 'material_slot')
HISTORY = ('reference_direction', 'activation', 'current_direction', 'stretch', 'fiber_energy')


def _static_model(particles=2, groups=2, rows=STATIC_ROWS):
    values = dict(mpm_nparticle=particles, mpm_grid_shape='2 3 4', mpm_nneighbor=4, mpm_nplane=1)
    if groups is not None:
        values['mpm_ngroup'] = groups
    if rows:
        values['mpm_fiber_materials'] = ' '.join(str(value) for row in rows for value in row)
    numeric = ''.join(f'<numeric name="{name}" data="{value}"/>' for name, value in values.items())
    return loader.put_model(mujoco.MjModel.from_xml_string(f'<mujoco><custom>{numeric}</custom></mujoco>'))


def test_independent_import():
    subprocess.run([sys.executable, '-c', '''
import sys
from neuron_sim.mpm.core.mpm_fiber_batch import static
roles = ('reference', 'kernel')
toolchain = ('nki', 'neuronxcc', 'nrtpy')
core = ('neuron_sim.runtime.conv', 'neuron_sim.runtime.device', 'neuron_sim.runtime.resident_plan',
        'tests.support.kernel_contract_checks')


def migrated(name, module):
    if name.startswith('kernels') or name.partition('.')[0] in toolchain or name in core:
        return True
    if not name.startswith('neuron_sim.'):
        return False
    if name.rpartition('.')[2] in roles:
        return True
    operator = getattr(module, 'OPERATOR', None)
    if operator is None or hasattr(module, '__path__'):
        return False
    return any(getattr(operator, role) for role in roles) or bool(set(operator.roles) & set(roles))


assert not any(migrated(name, module) for name, module in list(sys.modules.items()))
'''], check=True)


def _check_binding(binding, expected):
    assert binding.segment == 'mpm_fiber_batch'
    assert binding.reads == IDS + ('particle_valid', 'deformation_gradient', 'reference_volume', 'lame_lambda',
                                   'shear_modulus', 'node_index', 'weight_gradient', 'neighbor_valid') + HISTORY[:2]
    assert binding.writes == HISTORY[2:] + ('piola', 'tau', 'slot_force', 'grid_force', 'material_valid')
    assert binding is expected


def test_shared_contract():
    _check_binding(batch.BINDING, fiber.BINDING)
    assert fiber.IDENTITY == IDS
    assert fiber.HISTORY == HISTORY
    for name in ('FIELDS', 'AXES', 'IDENTITY', 'HISTORY'):
        assert getattr(batch, name) is getattr(fiber, name)
    assert batch.FiberLayout.FIELDS is fiber.FIELDS
    assert not set(fiber.AXES).intersection(layout.table(None))


def test_duplicate_binding_rejected():
    with pytest.raises(AssertionError):
        _check_binding(replace(fiber.BINDING), fiber.BINDING)


@pytest.mark.parametrize('port', HISTORY)
def test_missing_history_port_rejected(port):
    binding = fiber.BINDING
    side = 'reads' if port in HISTORY[:2] else 'writes'
    incomplete = tuple(name for name in getattr(binding, side) if name != port)
    broken = replace(binding, **{side: incomplete})
    with pytest.raises(AssertionError):
        _check_binding(broken, broken)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv,particles,groups,rows', [(1, 0, 0, ()), (7, 3, 0, ()), (129, 2, 5, STATIC_ROWS[:1]),
                                                        (3, 4, 1, STATIC_ROWS)])
def test_layout(nenv, particles, groups, rows, dtype):
    model = _static_model(particles, groups, rows)
    plan = batch.build(model, nenv, dtype)
    data = plan.create()
    assert plan.ngroup == groups
    assert plan.materials.dtype == dtype and not plan.materials.flags.writeable
    assert_array_equal(plan.materials, np.asarray(rows, dtype).reshape(-1, 6))
    assert tuple(spec.name for spec in fiber.FIELDS) == tuple(spec.name for spec in base.FIELDS) + IDS + HISTORY
    assert all(old is new for old, new in zip(base.FIELDS, fiber.FIELDS, strict=False))
    axes = dict(base.AXES, env_id=(), particle_id=('particle',))
    for name in IDS[2:] + HISTORY:
        axes[name] = ('particle', 'group', 'component') if name.endswith('direction') else ('particle', 'group')
    assert fiber.AXES == axes
    sizes = dict(particle=particles, group=groups, node=24, neighbor=4, plane=1, component=3, row=3, column=3)
    kinds = {spec.name: spec.kind for spec in base.FIELDS}
    for spec in fiber.FIELDS:
        name = spec.name
        assert plan.fields[name] is spec
        assert spec.kind == kinds.get(name, 'int' if name in IDS else 'real')
        tail = tuple(sizes[axis] for axis in axes[name])
        assert layout.field_shapes(spec, model) == layout.field_shapes(spec, plan) == (tail, tail)
        tensor = plan.exchange[name]
        value = getattr(data, name)
        assert tensor.axes == ('env', *axes[name])
        assert value.shape == tensor.shape == (nenv, *tail)
        assert value.dtype == tensor.dtype == {'int': np.int32, 'bool': np.bool_, 'real': dtype}[spec.kind]
        if name in IDS + HISTORY:
            assert spec.zero == (-1 if name in IDS else 0)
            assert_array_equal(value, np.arange(nenv) if name == 'env_id' else spec.zero)


def test_equal_extent_wrong_axes():
    plan = batch.build(_static_model(), 2)
    with pytest.raises(ValueError, match='axes'):
        plan.check('stretch', np.zeros((2, 2, 2), plan.dtype), axes=('env', 'group', 'particle'))


@pytest.mark.parametrize('groups', [None, -1, 1.5, '1 2', 2**31])
def test_invalid_capacity(groups):
    model = _static_model(groups=groups)
    with pytest.raises(ValueError, match='mpm_ngroup'):
        layout.field_shapes(batch.FiberLayout.fields['group_id'], model)
    with pytest.raises(ValueError, match='mpm_ngroup'):
        batch.build(model, 1)


@pytest.mark.parametrize('rows', [(), ((1, 0, 0),), ((0, 0, 0, 1, 1, 1),), ((1, 0, 0, 2, 1, 1),),
                                  ((1, 0, 0, 1, 0, 1),), ((1, 0, 0, 1, 1, -1),)])
def test_invalid_materials(rows):
    model = _static_model(rows=rows)
    with pytest.raises(ValueError):
        fiber.group_materials(model)
    with pytest.raises(ValueError):
        batch.build(model, 1)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_two_frames_and_reset(dtype):
    model = _static_model()
    plan = batch.build(model, 2, dtype)
    slots = np.tile(np.array([0, 1], np.int32), (2, 2, 1))
    topology = dict(env_id=np.array([17, 23], np.int32), particle_id=np.array([[4, 9], [4, 9]], np.int32),
                    particle_valid=np.ones((2, 2), bool), group_id=slots + 10, material_slot=slots)
    volume = np.arange(1, 5, dtype=dtype).reshape(2, 2)
    data = plan.load(dict(topology, reference_volume=volume))
    data.volume_ratio[:] = volume + 1
    data.deformation_gradient[:] = np.diag([2, 3, 1])
    activation = np.arange(1, 9, dtype=dtype).reshape(2, 2, 2) / 8
    data.activation[:] = activation
    first = plan.begin_step(batch.run(model, data))
    target = {name: np.flip(value) for name, value in topology.items()}
    target['material_slot'] = slots
    moved = plan.migrate(first, target)
    directions = np.eye(3, dtype=dtype)[np.flip(slots)]
    assert_array_equal(moved.reference_volume, volume[::-1, ::-1])
    assert_array_equal(moved.volume_ratio, volume[::-1, ::-1] + 1)
    assert_array_equal(moved.activation, np.flip(activation))
    assert_array_equal(moved.reference_direction, directions)
    assert_array_equal(moved.current_direction, directions)
    assert_array_equal(moved.stretch, np.flip(slots) + 2)
    assert_array_equal(moved.fiber_energy, np.flip(volume[..., None] * activation * [2, 16]))
    moved.deformation_gradient[..., 0, 0] = 4
    second = plan.begin_step(batch.run(model, moved))
    energy = np.flip(volume[..., None] * activation) * [8, 36]
    assert_array_equal(second.fiber_energy, energy)
    reset = plan.reset(second, np.array([True, False]))
    assert_array_equal(reset.volume_ratio[0], 1)
    assert_array_equal(reset.activation[0], np.array(STATIC_ROWS, dtype)[slots[0], 3])
    assert_array_equal(reset.reference_direction[0], np.eye(3)[slots[0]])
    for name in HISTORY[2:]:
        assert_array_equal(getattr(reset, name)[0], 0)
    for name in HISTORY + base.STATE:
        assert_array_equal(getattr(reset, name)[1], getattr(second, name)[1])
    for name in IDS:
        assert_array_equal(getattr(reset, name), target[name])
    assert_array_equal(second.fiber_energy, energy)


ROWS = ((1, 0, 0, 0.5, 1, 4), (0, 1, 0, 1, 0.75, 8), (0, 0, 1, 0.25, 1, 16))
PARTICLE = ('particle_position', 'particle_velocity', 'deformation_gradient', 'affine', 'volume_ratio', 'plastic_ratio')
FIBER = ('reference_direction', 'activation', 'current_direction', 'stretch', 'fiber_energy')
KEYS = ('env_id', 'particle_id', 'particle_valid', 'group_id', 'material_slot')


def _model(groups=3, rows=ROWS):
    numbers = ' '.join(str(number) for row in rows for number in row)
    xml = f'''<mujoco><custom>
        <numeric name="mpm_nparticle" data="3"/><numeric name="mpm_grid_shape" data="2 3 4"/>
        <numeric name="mpm_nneighbor" data="2"/><numeric name="mpm_ngroup" data="{groups}"/>
        <numeric name="mpm_fiber_materials" data="{numbers}"/></custom></mujoco>'''
    return loader.put_model(mujoco.MjModel.from_xml_string(xml))


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


@pytest.fixture(params=[1, 7, 129])
def nenv(request):
    return request.param


def _topology(nenv):
    groups = np.tile(np.array([[8, 2, 5], [8, -1, 2], [-1, -1, -1]], np.int32), (nenv, 1, 1))
    groups[1::2, 1, 2] = -1
    return dict(env_id=np.arange(nenv, dtype=np.int32) + 17,
                particle_id=np.tile(np.array([41, 19, 30], np.int32), (nenv, 1)),
                particle_valid=np.ones((nenv, 3), bool), group_id=groups,
                material_slot=np.where(groups < 0, -1, np.where(groups == 8, 0, np.where(groups == 2, 1, 2))).astype(
                    np.int32))


def _shuffle(data):
    target = {}
    for name in KEYS:
        value = getattr(data, name)[::-1].copy()
        if value.ndim >= 2:
            value = value[:, [2, 0, 1]]
        if value.ndim == 3:
            value = value[:, :, [1, 2, 0]]
        target[name] = value
    return target


def _frame(plan):
    values = _topology(plan.nenv)
    label = np.arange(plan.nenv * 3, dtype=plan.dtype).reshape(plan.nenv, 3) + 1
    values.update(reference_volume=label, particle_mass=label + 1, lame_lambda=label * 0 + 2,
                  shear_modulus=label * 0 + 1, external_force=np.broadcast_to(label[:, None], (plan.nenv, 24, 3)))
    data = plan.load(values)
    data.deformation_gradient[:] = np.diag([2, 1.5, 1.25])
    data.deformation_gradient[..., 0, 0] += label / 512
    data.volume_ratio[:] = label + 2
    data.plastic_ratio[:] = label / 4
    data.affine[:] = label[..., None, None]
    data.particle_position[:] = label[..., None]
    data.particle_velocity[:] = -label[..., None]
    data.reference_direction[:, 0, 0] = (0, 0, 1)
    data.activation[:, 0, 0] = label[:, 0] / 512
    data.activation[:, 1, 0] = 0
    data.current_direction[..., 1] = data.group_id >= 0
    data.stretch[:] = np.where(data.group_id >= 0, label[..., None] + data.group_id, 0)
    data.fiber_energy[:] = data.stretch * 2
    data.grid_mass.fill(19)
    data.neighbor_valid.fill(True)
    data.node_index[:] = [0, 23]
    data.weight_gradient[:] = [[1, 0, 0], [0, -1, 1]]
    return data


def _records(data):
    records = {}
    for row, env in enumerate(data.env_id.tolist()):
        for part, pid in enumerate(data.particle_id[row].tolist()):
            if data.particle_valid[row, part]:
                records[env, pid] = {name: getattr(data, name)[row, part].copy() for name in PARTICLE}
                for slot, gid in enumerate(data.group_id[row, part].tolist()):
                    if gid >= 0:
                        records[env, pid, gid] = {name: getattr(data, name)[row, part, slot].copy() for name in FIBER}
    return records


def test_contract(dtype, nenv):
    model = _model()
    plan = batch.build(model, nenv, dtype)
    assert batch.FIELDS[:len(schema.FIELDS)] == schema.FIELDS
    assert not set(plan.fields).intersection(layout.table(None))
    assert isinstance(batch.BINDING, Binding)
    assert set(KEYS + FIBER[:2]) <= set(batch.BINDING.reads)
    assert set(batch.BINDING.writes) == set(FIBER[2:] + ('piola', 'tau', 'slot_force', 'grid_force', 'material_valid'))
    assert plan.exchange['reference_direction'].axes == ('env', 'particle', 'group', 'component')
    assert layout.field_shapes(plan.fields['group_id'], model)[0] == (3, 3)
    data = plan.load(_topology(nenv))
    assert data.grid_force.shape == (nenv, 24, 3)
    assert data.activation.dtype == dtype
    assert data.activation.shape == (nenv, 3, 3)
    assert_array_equal(data.reference_direction[0, 0], np.eye(3))
    assert_array_equal(data.activation[0, 0], [0.5, 1, 0.25])
    assert_array_equal(data.reference_direction[:, 2], 0)
    assert all(not getattr(data, name).flags.writeable for name in KEYS)


def test_identity(dtype, nenv):
    plan = batch.build(_model(), nenv, dtype)
    old = _frame(plan)
    expected = _records(old)
    target = _shuffle(old)
    new = plan.migrate(old, target)
    for name in KEYS:
        assert_array_equal(getattr(new, name), target[name])
    actual = _records(new)
    assert expected.keys() == actual.keys()
    for key, fields in expected.items():
        for name, value in fields.items():
            assert_array_equal(actual[key][name], value)
    for name in schema.SCRATCH:
        assert_array_equal(getattr(new, name), 0)
    assert_array_equal(new.external_force, old.external_force[::-1])
    assert_array_equal(new.particle_mass, old.particle_mass[::-1, [2, 0, 1]])
    for name in PARTICLE + FIBER:
        assert not np.shares_memory(getattr(old, name), getattr(new, name))


def test_revoke_and_recreate(dtype, nenv):
    plan = batch.build(_model(), nenv, dtype)
    old = _frame(plan)
    target = _topology(nenv)
    target['group_id'][:, 0, 0] = 77
    target['material_slot'][:, 0, 0] = 2
    target['group_id'][:, 1] = -1
    target['material_slot'][:, 1] = -1
    target['particle_id'][:, 2] = 55
    new = plan.migrate(old, target)
    assert_array_equal(new.reference_direction[:, 0, 0], np.tile([0, 0, 1], (nenv, 1)))
    assert_array_equal(new.activation[:, 0, 0], 0.25)
    assert_array_equal(new.deformation_gradient[:, 2], np.tile(np.eye(3), (nenv, 1, 1)))
    assert_array_equal(new.plastic_ratio[:, 2], 1)
    for name in FIBER:
        assert_array_equal(getattr(new, name)[:, 1], 0)
    for name in FIBER[2:]:
        assert_array_equal(getattr(new, name)[:, 0, 0], 0)
    back = plan.migrate(new, _topology(nenv))
    assert_array_equal(back.activation[:, 1, 0], 0.5)
    assert_array_equal(back.stretch[:, 1], 0)
    assert_array_equal(back.fiber_energy[:, 0, 1], old.fiber_energy[:, 0, 1])


def test_local_reset(dtype, nenv):
    plan = batch.build(_model(), nenv, dtype)
    data = _frame(plan)
    before = plan.get(data)
    mask = np.arange(nenv) % 3 == 0
    reset = plan.reset(data, mask)
    for name, value in before.items():
        assert_array_equal(getattr(data, name), value)
        assert_array_equal(getattr(reset, name)[~mask], value[~mask])
    for name in schema.SCRATCH + FIBER[2:]:
        assert_array_equal(getattr(reset, name)[mask], 0)
    assert_array_equal(reset.activation[mask, 0, 0], 0.5)
    assert_array_equal(reset.reference_direction[mask, 0, 0, 0], 1)
    assert_array_equal(reset.plastic_ratio[mask], 1)
    initial = plan.migrate(data, _shuffle(data))
    restored = plan.reset(reset, mask, initial)
    for name in PARTICLE + FIBER:
        assert_array_equal(getattr(restored, name), before[name])
    assert_array_equal(restored.grid_mass[mask], 0)


def test_reference_two_frames(dtype, nenv, record_property):
    model = _model()
    plan = batch.build(model, nenv, dtype)
    plain = _frame(plan)
    moved = plan.migrate(plain, _shuffle(plain))
    for frame in range(2):
        moved.weight_gradient[:] = [[1, 0, 0], [0, -1, 1]]
        moved.node_index[:] = [0, 23]
        moved.neighbor_valid.fill(True)
        live = plain.group_id >= 0
        axes = np.where(live[..., None], plain.reference_direction, np.array([1, 0, 0], dtype))
        rows = np.array(ROWS, dtype)[plain.material_slot]
        expected = mpm_fiber_stress(plain.deformation_gradient, plain.reference_volume, plain.lame_lambda,
                                    plain.shear_modulus, axes, rows[..., 4], rows[..., 5] * plain.activation,
                                    plain.node_index, plain.weight_gradient, plain.particle_valid,
                                    plain.neighbor_valid, 24)
        assert expected.fiber_energy[0, 0, 2] > 0
        assert_array_equal(expected.fiber_energy[:, 1, 0], 0)
        result = batch.run(model, moved)
        assert result.grid_force.dtype == dtype
        if dtype == np.float32:
            scale = np.zeros_like(expected.grid_force, dtype=np.float64)
            scale[:, [0, 23]] = np.abs(expected.slot_force.astype(np.float64)).sum(axis=1)
            error = np.abs(result.grid_force[::-1].astype(np.float64) - expected.grid_force)
            ratio = error / (16 * np.finfo(np.float32).eps * (scale + 1))
            record_property(f'grid_ratio_{frame}', float(ratio.max()))
            assert ratio.max() <= 1
        else:
            assert_array_equal(result.grid_force, expected.grid_force[::-1])
        for name, value in [('piola', expected.first_piola), ('tau', expected.kirchhoff),
                            ('slot_force', expected.slot_force), ('material_valid', expected.valid)]:
            assert_array_equal(getattr(result, name), value[::-1, [2, 0, 1]])
        for name in FIBER[2:]:
            value = getattr(expected, name).copy()
            value[~live] = 0
            assert_array_equal(getattr(result, name), value[::-1, [2, 0, 1]][:, :, [1, 2, 0]])
        if not frame:
            moved = plan.begin_step(result)
            assert_array_equal(moved.stretch, result.stretch)
            assert_array_equal(moved.grid_force, 0)
            moved.activation[:, 1, 2] = 1
            plain.activation[:, 0, 0] = 1
            moved.deformation_gradient[..., 2, 2] = 2
            plain.deformation_gradient[..., 2, 2] = 2


@pytest.mark.parametrize('name,index,bad', [
    ('env_id', -1, 17), ('particle_id', (-1, 2), 41), ('group_id', (-1, 0, 2), 8),
    ('material_slot', (-1, 0, 1), 3), ('material_slot', (-1, 0, 0), -1),
    ('particle_valid', (-1, 1), False), ('group_id', (-1, 1, 0), -2), ('material_slot', (-1, 2, 0), 0),
])
def test_atomic(dtype, name, index, bad):
    plan = batch.build(_model(), 7, dtype)
    old = _frame(plan)
    before = plan.get(old)
    target = _topology(7)
    target[name][index] = bad
    supplied = {key: value.copy() for key, value in target.items()}
    with pytest.raises(ValueError):
        plan.migrate(old, target)
    for key, value in before.items():
        assert_array_equal(getattr(old, key), value)
    for key, value in supplied.items():
        assert_array_equal(target[key], value)


def test_empty_groups(dtype, nenv):
    plan = batch.build(_model(0), nenv, dtype)
    values = _topology(nenv)
    for name in ('group_id', 'material_slot'):
        values[name] = values[name][:, :, :0]
    data = plan.load(values)
    result = plan.response(data)
    assert result.stretch.shape == (nenv, 3, 0)
    assert_array_equal(result.valid, True)
    assert_array_equal(result.fiber_piola, 0)


def test_material_rebind_and_particle_removal(dtype, nenv):
    plan = batch.build(_model(1), nenv, dtype)
    target = _topology(nenv)
    for name in ('group_id', 'material_slot'):
        target[name] = target[name][:, :, :1].copy()
    target['reference_volume'] = np.ones((nenv, 3), dtype)
    data = plan.load(target)
    data.reference_direction[:, 0, 0] = [0, 0, 1]
    data.activation[:, 0, 0] = 0.75
    data.deformation_gradient[..., 2, 2] = 2
    data.plastic_ratio[:, 1] = 9
    target['material_slot'][:, 0, 0] = 1
    target['particle_valid'][:, 1] = False
    target['group_id'][:, 1] = -1
    target['material_slot'][:, 1] = -1
    moved = plan.migrate(data, target)
    assert_array_equal(moved.activation[:, 0, 0], 0.75)
    assert_array_equal(moved.plastic_ratio[:, 1], 1)
    response = plan.response(moved)
    assert_array_equal(response.fiber_energy[:, 0, 0], 0.5 * 8 * 0.75 * (2 - 0.75) ** 2)
    assert_array_equal(response.valid[:, 1], False)
    assert_array_equal(response.stretch[:, 1:], 0)


def test_invalid_response_and_reset(dtype):
    plan = batch.build(_model(), 7, dtype)
    data = _frame(plan)
    with pytest.raises(ValueError):
        plan.reset(data, np.ones(7, np.int32))
    data.node_index[-1, 0, 0] = 24
    with pytest.raises(ValueError, match='node'):
        plan.response(data)
    data.node_index[-1, 0, 0] = 0
    data.activation[-1, 0, 0] = np.nan
    with pytest.raises(ValueError, match='activation'):
        plan.response(data)


@pytest.mark.parametrize('groups,rows', [(-1, ROWS), (1.5, ROWS), (1, [(0, 0, 0, 1, 1, 1)]),
                                         (2, [(1, 0, 0, 0, 1, -1)]), (1, [(1, 0, 0, 1, 0, 1)])])
def test_invalid_model(groups, rows):
    with pytest.raises(ValueError):
        batch.build(_model(groups, rows), 1)


LIMIT = 16 * np.finfo(np.float32).eps
INHERIT = tuple(name for name in base.READ_ONLY if name != 'particle_valid')


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def backend(request, monkeypatch, tmp_path):
    from nki import _config
    from neuron_sim.runtime import conv as _conv

    simulate = _conv.Kernel.simulate_batch
    launches = []
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from tests.support.compiled import compile_trn2

    def launch(kernel, *args):
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        launches.append(kernel.segment)
        if request.param == 'nki':
            return simulate(kernel, *args)
        folder = tmp_path / str(len(launches))
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            path, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(path).stat().st_size > 0
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        return outputs

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)
    yield launches
    assert launches and set(launches) == {fiber.BINDING.segment}


def setup(count, groups=2, planes=0):
    xml = f'''<mujoco><custom>
        <numeric name="mpm_nparticle" data="2"/><numeric name="mpm_grid_shape" data="2 2 2"/>
        <numeric name="mpm_nneighbor" data="2"/><numeric name="mpm_ngroup" data="{groups}"/>
        <numeric name="mpm_nplane" data="{planes}"/>
        <numeric name="mpm_fiber_materials" data="1 0 0 .5 1 3  0 1 0 .75 .875 2"/>
    </custom></mujoco>'''
    model = loader.put_model(mujoco.MjModel.from_xml_string(xml)).cast(np.float32)
    plan = numpy_ref.build(model, count)
    keys = np.array([2**28, 2**28 + 1], np.int32)
    group = np.tile(keys[:groups], (count, 2, 1))
    if groups:
        group[::2, 1, -1] = -1
    labels = np.arange(2 * count, dtype=np.float32).reshape(count, 2) + 1
    data = plan.load(dict(env_id=np.arange(count, dtype=np.int32) + 2**26,
                          particle_id=np.tile(keys, (count, 1)), particle_valid=np.ones((count, 2), bool),
                          group_id=group, material_slot=np.where(group < 0, -1, group % 2).astype(np.int32),
                          reference_volume=.25 + labels / 1024, particle_mass=labels,
                          shear_modulus=labels * 0 + .75, lame_lambda=labels * 0 + .5,
                          external_force=np.broadcast_to(labels[:, :1, None], (count, 8, 3))))
    data.particle_position[:] = labels[..., None]
    data.particle_velocity[:] = -labels[..., None]
    data.affine[:] = labels[..., None, None] / 8
    data.volume_ratio[:] = labels + 2
    data.plastic_ratio[:] = labels + 4
    data.deformation_gradient[:] = [[1.25, .125, 0], [0, 1.125, 0], [0, 0, 1]]
    data.deformation_gradient[..., 0, 0] += labels / 1024
    if groups:
        data.reference_direction[:, :, 0] = (2, 1, 0)
        data.activation[:, :, 0] = labels / 512 + .125
        data.stretch[:] = np.where(group < 0, 0, labels[..., None] + group % 2)
        data.current_direction[..., 2] = data.stretch
        data.fiber_energy[:] = -data.stretch
    for name in base.SCRATCH:
        getattr(data, name).fill(1)
    return model, plan, data


def topology(data):
    result = {name: getattr(data, name).copy() for name in fiber.IDENTITY + ('particle_valid',)}
    for name, value in result.items():
        if value.ndim > 1:
            result[name] = value[:, ::-1].copy() if value.ndim == 2 else value[:, ::-1, ::-1].copy()
    slots = result['material_slot']
    slots[slots >= 0] = 1 - slots[slots >= 0]
    return result


def check(actual, expected, approximate=()):
    worst = 0.
    for spec in fiber.FIELDS:
        name = spec.name
        value, ref = getattr(actual, name), getattr(expected, name)
        assert value.shape == ref.shape and value.dtype == ref.dtype, name
        if name in approximate and spec.kind == 'real':
            error = np.abs(value.astype(np.float64) - ref) / (1 + np.abs(ref.astype(np.float64)))
            peak = error.max(initial=0.)
            assert peak <= LIMIT, (name, peak, LIMIT)
            assert_array_equal(value[ref == 0], ref[ref == 0], err_msg=name)
            worst = max(worst, peak)
        else:
            assert_array_equal(value, ref, strict=True, err_msg=name)


def transfer(model, plan, data, target, *, aligned=True, groups=1):
    from neuron_sim.mpm.core.mpm_fiber_batch import kernel as device

    inherit = tuple(name for name in INHERIT if name not in target)
    actual = device.migrate(model, data, plan.load(target), inherit=inherit, aligned=aligned, G=groups)
    expected = plan.migrate(data, target)
    check(actual, expected)
    return actual, expected


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 7, 129])
def test_reorder(backend, count):
    model, plan, data = setup(count)
    transfer(model, plan, data, topology(data))
    assert len(backend) == (count + 127) // 128


@pytest.mark.simulator
@pytest.mark.usefixtures('backend')
def test_environment_scan():
    model, plan, data = setup(3, planes=1)
    data = data.replace(enabled=np.array([[True], [False], [False]]),
                        distance=np.array([[1.], [2.], [3.]], np.float32))
    target = topology(data)
    target['env_id'] = target['env_id'][::-1].copy()
    target['env_id'][1] += 9
    transfer(model, plan, data, target, aligned=False)


@pytest.mark.simulator
@pytest.mark.usefixtures('backend')
def test_change_inputs():
    from neuron_sim.mpm.core.mpm_fiber_batch import kernel as device

    model, plan, data = setup(7)
    target = topology(data)
    target['particle_id'][::2, 1] += 4
    target['group_id'][:, 1, 0] += 4
    target['group_id'][1::2, 0] = -1
    target['material_slot'][1::2, 0] = -1
    target['particle_valid'][1::2, 0] = False
    target['particle_mass'] = np.full((7, 2), 5, np.float32)
    inherit = tuple(name for name in INHERIT if name not in target)
    kernel = device.build(model, 2, mode='migrate', inherit=inherit)
    first, _ = transfer(model, plan, data, target, groups=2)
    target['particle_valid'][:, 0] = True
    target['group_id'][:, 0, 0] = 99
    target['material_slot'][:, 0, 0] = 1
    data.activation[:, 0, 0] = .875
    second, _ = transfer(model, plan, data, target, groups=2)
    assert np.any(first.activation != second.activation)
    assert kernel is device.build(model, 2, mode='migrate', inherit=inherit)


@pytest.mark.simulator
@pytest.mark.usefixtures('backend')
def test_inactive_source():
    model, plan, data = setup(7)
    target = topology(data)
    valid = data.particle_valid.copy()
    valid[::2, 1] = False
    source = data.replace(particle_valid=valid, group_id=np.where(valid[..., None], data.group_id, -1),
                          material_slot=np.where(valid[..., None], data.material_slot, -1))
    source.particle_position[~valid] = np.nan
    source.stretch[source.group_id < 0] = 77
    restored, _ = transfer(model, plan, source, target)
    assert_array_equal(restored.particle_position[::2, 0], 0.)


@pytest.mark.simulator
@pytest.mark.usefixtures('backend')
def test_reset():
    from neuron_sim.mpm.core.mpm_fiber_batch import kernel as device

    model, plan, data = setup(7)
    mask = np.arange(7) % 3 == 0
    target = {name: getattr(data, name) for name in fiber.IDENTITY + base.READ_ONLY}
    kernel = device.build(model, mode='reset')
    fresh = plan.load(target)
    check(kernel.simulate(device.reset_inputs(data, mask, fresh)), plan.reset(data, mask))
    snapshot = plan.load(topology(data))
    snapshot.particle_velocity.fill(31)
    snapshot.activation[snapshot.group_id >= 0] = .25
    snapshot.stretch[snapshot.group_id >= 0] = 17
    restored, _ = transfer(model, plan, snapshot, target)
    actual = kernel.simulate(device.reset_inputs(data, ~mask, restored))
    expected = plan.reset(data, ~mask, snapshot)
    check(actual, expected)
    response(model, actual, expected)


def neighbors(data):
    data.node_index[:] = [0, 7]
    data.neighbor_valid[:] = True
    data.neighbor_valid[::2, 0, 1] = False
    data.weight_gradient[:] = [[.5, 0, -.25], [-.25, .5, 0]]
    data.weight_gradient[~data.neighbor_valid] = np.nan


def response(model, actual, expected):
    from neuron_sim.runtime import conv as _conv

    neighbors(actual)
    neighbors(expected)
    result, info = _conv.run_segment(model, actual, fiber.BINDING.segment)
    assert info['executed'] == 'simulator'
    reference = numpy_ref.run(model, expected)
    check(result, reference, fiber.BINDING.writes)
    return result, reference


@pytest.mark.simulator
@pytest.mark.usefixtures('backend')
def test_kernel_two_frames():
    from neuron_sim.mpm.core.mpm_fiber_batch import kernel as device

    model, plan, data = setup(7)
    kernel = device.build(model)
    assert device.BINDING is numpy_ref.BINDING is fiber.BINDING
    assert (kernel.reads, kernel.writes) == (fiber.BINDING.reads, fiber.BINDING.writes)
    actual, expected = transfer(model, plan, data, topology(data))
    first, ref = response(model, actual, expected)
    assert np.any(first.fiber_energy > 0)
    target = topology(first)
    target['group_id'][:, 0, 0] = 11
    target['material_slot'][:, 0, 0] = 0
    second = device.migrate(model, first, plan.load(target), inherit=INHERIT, aligned=True)
    check(second, plan.migrate(first, target))
    expected = plan.migrate(ref, target)
    second.deformation_gradient[:, 0, 1, 1] = 1.375
    expected.deformation_gradient[:, 0, 1, 1] = 1.375
    result, _ = response(model, second, expected)
    assert np.any(result.grid_force != first.grid_force)


@pytest.mark.simulator
@pytest.mark.usefixtures('backend')
@pytest.mark.parametrize('groups', [0, 2])
def test_material_masks(groups):
    model, plan, data = setup(7, groups)
    data.deformation_gradient[::2, 0, 0, 0] = -1
    data.deformation_gradient[1::2, 1, 0, 0] = np.nan
    data.activation[data.group_id < 0] = np.nan
    data.reference_direction[data.group_id < 0] = np.nan
    result, _ = response(model, data, data.replace(**plan.get(data)))
    assert not result.material_valid[::2, 0].any()
    assert not result.material_valid[1::2, 1].any()
