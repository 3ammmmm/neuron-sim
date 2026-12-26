"""Independent scalar checks for fiber identity, transfer and constitutive response.

The kernel cases are differential tests of fiber remeshing on NKI and compiled trn2 instructions.
"""

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.runtime import loader
from neuron_sim.mpm.core.mpm_batch_state import static as batch
from neuron_sim.mpm.domain.mpm_fiber_remesh import static as schema
from neuron_sim.mpm.domain.mpm_fiber_remesh import reference as remesh
from neuron_sim.mpm.core.mpm_fiber_batch.reference import build
from neuron_sim.mpm.domain.mpm_fiber_remesh.reference import mpm_fiber_remesh
from tests.support.chip_probe import resources

PEAK = {}


def check(actual, expected):
    actual = np.asarray(actual)
    expected = np.asarray(expected, np.float64)
    ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(actual.dtype).eps * (1 + abs(expected)))
    peak = float(ratio.max(initial=0))
    PEAK[actual.dtype] = max(peak, PEAK.get(actual.dtype, 0))
    assert peak <= 1, (peak, actual, expected)


@pytest.fixture(scope='module', autouse=True)
def report():
    yield


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def setup_frame(dtype, size=1):
    xml = '''<mujoco><custom>
        <numeric name="mpm_nparticle" data="4"/><numeric name="mpm_grid_shape" data="2 2 2"/>
        <numeric name="mpm_nneighbor" data="1"/><numeric name="mpm_ngroup" data="3"/>
        <numeric name="mpm_fiber_materials" data="1 0 0 1 1 2  0 1 0 1 1 3"/>
    </custom></mujoco>'''
    plan = build(loader.put_model(mujoco.MjModel.from_xml_string(xml)), size, dtype)

    def rows(values, kind=dtype):
        return np.repeat(np.array([values], kind), size, axis=0)

    values = dict(env_id=np.arange(size, dtype=np.int32)[::-1] + 7,
                  particle_id=rows([33, 11, -1, -1], np.int32), particle_valid=rows([1, 1, 0, 0], bool),
                  particle_mass=rows([1, 3, 0, 0]), reference_volume=rows([0.5, 1, 0, 0]),
                  group_id=rows([[7, 9, -1], [9, -1, 7], [-1]*3, [-1]*3], np.int32),
                  material_slot=rows([[1, 0, -1], [0, -1, 1], [-1]*3, [-1]*3], np.int32),
                  activation=rows([[1, 0.25, 0], [0.75, 0, 0.5], [0]*3, [0]*3]))
    data = plan.load(values)
    data.reference_direction[:, 0, :2] = [[0, -2, 0], [-3, -4, 0]]
    data.particle_position[:] = 0.5
    data.deformation_gradient[:] = np.diag([1.5, 1.25, 1])
    for name in ('piola', 'tau', 'stretch', 'fiber_energy', 'current_direction', 'grid_force'):
        getattr(data, name).fill(91)
    return plan, data, rows([4, 4, 0, 0], np.int32), rows([0.25, 0.75, 0, 0])


def merge(size):
    return np.zeros((size, 1, 3), np.int32), np.full((size, 1), 4, np.int32), np.ones((size, 1), np.int32)


def split(dtype, size=1):
    return (np.ones((size, 1), np.int32), np.full((size, 1), 2, np.int32),
            np.tile(np.array([0.25, 0.75], dtype), (size, 1, 1)),
            np.tile(np.array([[0, 0, 0], [0.25, 0, 0]], dtype), (size, 1, 1, 1)))


def rotation(rng):
    quat = rng.standard_normal(4)
    scalar, first, second, third = quat / math.hypot(*quat)
    return np.array([[1-2*(second**2+third**2), 2*(first*second-scalar*third), 2*(first*third+scalar*second)],
                     [2*(first*second+scalar*third), 1-2*(first**2+third**2), 2*(second*third-scalar*first)],
                     [2*(first*third-scalar*second), 2*(second*third+scalar*first), 1-2*(first**2+second**2)]])


def scalar_response(data, env, slot, gradient, volume, groups):
    matrix = gradient.astype(float)
    piola = np.zeros((3, 3))
    for index, (axis, activation, stiffness) in groups.items():
        unit = [component / math.hypot(*axis) for component in axis]
        mapped = [sum(row[col] * unit[col] for col in range(3)) for row in matrix]
        length = math.hypot(*mapped)
        extension = max(0, length - 1)
        tension = stiffness * activation * extension
        key = env, slot, index
        check(data.activation[key], activation)
        check(data.reference_direction[key], unit)
        check(data.current_direction[key], [component / length for component in mapped])
        check(data.stretch[key], length)
        check(data.fiber_energy[key], volume * tension * extension / 2)
        for row in range(3):
            for col in range(3):
                piola[row, col] += mapped[row] * tension * unit[col] / length
    check(data.piola[env, slot], piola)
    check(data.tau[env, slot], [[sum(row[col] * other[col] for col in range(3)) for other in matrix] for row in piola])


def test_round_trip(dtype):
    plan, data, material, species = setup_frame(dtype)
    material[0, 0] = 8
    data.affine[0, 1, 0, 0] = 2
    data.plastic_ratio[0, 1] = 0.875
    result = remesh.mpm_fiber_remesh(plan, data, material, species, split=split(dtype))
    equal(result.child_slot, [[[1, 2]]])
    equal(result.data.particle_id, [[33, 11, 34, -1]])
    equal(result.data.particle_mass, [[1, 0.75, 2.25, 0]])
    equal(result.data.particle_position[0, 1:3, 0], [0.3125, 0.5625])
    equal(result.data.particle_velocity[0, 1:3, 0], [-0.375, 0.125])
    equal(result.material, [[8, 4, 4, 0]])
    groups = {0: ([1, 0, 0], 0.75, 2), 2: ([0, 1, 0], 0.5, 3)}
    for slot, volume in [(1, 0.25), (2, 0.75)]:
        equal(result.data.plastic_ratio[0, slot], 0.875)
        equal(result.data.reference_volume[0, slot], volume)
        scalar_response(result.data, 0, slot, data.deformation_gradient[0, 1], volume, groups)
    back = remesh.mpm_fiber_remesh(plan, *result[:3], merge=merge(1))
    equal(back.target_slot, [[0, 1, 1, -1]])
    equal(back.data.particle_id, data.particle_id)
    equal(back.data.particle_mass, data.particle_mass)
    equal(back.particle_fraction, species)
    equal(back.data.particle_velocity, data.particle_velocity)
    scalar_response(back.data, 0, 1, data.deformation_gradient[0, 1], 1, groups)
    equal(data.piola, 91)
    equal(data.particle_valid, [[1, 1, 0, 0]])


@pytest.mark.parametrize('permuted', [False, True])
def test_rotated_merge(dtype, permuted):
    plan, data, material, species = setup_frame(dtype, 129)
    rng = np.random.default_rng(86)
    for env in range(129):
        data.deformation_gradient[env] = rotation(rng) @ np.diag([1.5, 1.25, 1])
    if permuted:
        values = plan.get(data)
        for name in schema.GROUP:
            values[name][:, 0] = values[name][:, 0, [2, 0, 1]]
        values['reference_direction'][:, 0] *= -1
        data = plan.load(values)
    result = remesh.mpm_fiber_remesh(plan, data, material, species, merge=merge(129))
    equal(result.reason, 0)
    equal(result.retired, np.tile([True, False, False, False], (129, 1)))
    frame = result.data
    equal(frame.env_id, data.env_id)
    equal(frame.particle_id[:, :2], np.tile([-1, 11], (129, 1)))
    equal(frame.particle_mass[:, 1], 4)
    equal(frame.reference_volume[:, 1], 1.5)
    equal(result.particle_fraction[:, 1], 0.625)
    equal(frame.group_id[:, 1], data.group_id[:, 1])
    equal(frame.material_slot[:, 1], data.material_slot[:, 1])
    equal(frame.group_id[:, 0], -1)
    equal(frame.material_slot[:, 0], -1)
    for name in ('reference_direction', 'activation', 'current_direction', 'stretch', 'fiber_energy'):
        equal(getattr(frame, name)[frame.group_id == -1], 0)
    equal(frame.piola[~frame.particle_valid], 0)
    equal(frame.grid_force, 0)
    for env in range(129):
        scalar_response(frame, env, 1, data.deformation_gradient[env, 1], 1.5,
                        {0: ([9, 2, 0], 0.625, 2), 2: ([0, 1, 0], 0.625, 3)})


def test_unload_reload(dtype):
    plan, data, material, species = setup_frame(dtype)
    result = remesh.mpm_fiber_remesh(plan, data, material, species, merge=merge(1))
    assert result.data.fiber_energy.sum() > 0
    frame = plan.begin_step(result.data)
    frame.deformation_gradient[:] = np.eye(3) * 0.75
    unloaded = remesh.mpm_fiber_remesh(plan, frame, result.material, result.particle_fraction, split=split(dtype))
    for name in ('piola', 'tau', 'fiber_energy'):
        equal(getattr(unloaded.data, name), 0)
    next_frame = plan.begin_step(unloaded.data)
    next_frame.deformation_gradient[:] = np.eye(3) * 1.5
    equal(unloaded.child_slot, [[[1, 0]]])
    next_frame.neighbor_valid[..., 0] = next_frame.particle_valid
    next_frame.weight_gradient[..., 0, 0] = 1
    response = plan.response(next_frame)
    check(response.grid_force[0, 0], [-1.5 * 1.5 * 0.625 * factor / 85 for factor in (81, 18, 0)])


def test_mixed_rejections(dtype):
    plan, data, material, species = setup_frame(dtype, 129)
    values = plan.get(data)
    values['group_id'][1::4, 0, 0] = -1
    values['material_slot'][1::4, 0, 0] = -1
    values['material_slot'][2::4, 0, 0] = 0
    values['plastic_ratio'][3::4, 0] = 0.25
    data = plan.load(values)
    result = remesh.mpm_fiber_remesh(plan, data, material, species, merge=merge(129))
    equal(result.reason[:, 0], [0, 6, 7, 5]*32 + [0])
    rejected = np.arange(129) % 4 != 0
    equal(result.retired[rejected], False)
    equal(result.data.particle_mass[~rejected, 1], 4)
    for name in (*schema.GROUP, 'particle_id', 'particle_mass', 'particle_valid', 'plastic_ratio'):
        equal(getattr(result.data, name)[rejected], getattr(data, name)[rejected])


@pytest.mark.parametrize('failure', ['full', 'ids', 'invalid'])
def test_split_atomic(dtype, failure):
    plan, data, material, species = setup_frame(dtype, 2)
    values = plan.get(data)
    request = split(dtype, 2)
    if failure == 'full':
        values['particle_valid'][0] = True
        values['particle_id'][0, 2:] = [17, 18]
    elif failure == 'ids':
        values['particle_id'][0, 0] = np.iinfo(np.int32).max
    else:
        request[2][0, 0, 0] = np.nan
    data = plan.load(values)
    result = remesh.mpm_fiber_remesh(plan, data, material, species, split=request)
    equal(result.unhandled, [True, False])
    equal(result.child_slot[:, 0], [[-1, -1], [1, 2]])
    for name in (*schema.GROUP, 'particle_id', 'particle_mass', 'particle_valid', 'particle_position'):
        equal(getattr(result.data, name)[0], getattr(data, name)[0])


def test_particle_permutation_and_shared_rows(dtype):
    plan, data, material, species = setup_frame(dtype)
    values = plan.get(data)
    for name in (*schema.GROUP, 'particle_id', 'particle_mass', 'reference_volume'):
        values[name][:, :2] = values[name][:, [1, 0]]
    values['material_slot'][values['group_id'] == 7] = 0
    values['activation'][0, 0, 2] = 0.25
    values['reference_direction'][0, 1, 0] = [-1, 0, 0]
    result = remesh.mpm_fiber_remesh(plan, plan.load(values), material, species[:, [1, 0, 2, 3]], merge=merge(1))
    equal(result.target_slot, [[0, 0, -1, -1]])
    equal(result.data.particle_id, [[11, -1, -1, -1]])
    equal(result.data.material_slot[0, 0], [0, -1, 0])
    scalar_response(result.data, 0, 0, data.deformation_gradient[0, 0], 1.5,
                    {0: ([9, 2, 0], 0.625, 2), 2: ([1, 3, 0], 0.4375, 2)})


def test_bucket_atomicity(dtype):
    plan, data, material, species = setup_frame(dtype, 2)
    values = plan.get(data)
    for name in (*schema.GROUP, 'particle_mass', 'reference_volume', 'particle_valid'):
        values[name][:, 2:] = values[name][:, :2]
    values['particle_id'][:] = [1, 2, 3, 4]
    values['activation'][:, 2:] = 0.125
    values['material_slot'][:, 3, 2] = 0
    material[:] = 4
    material[1, [1, 3]] = 5
    data = plan.load(values)
    request = (np.zeros((2, 2, 3), np.int32), np.array([[4, 5], [4, 5]]), np.array([[2, 1], [1, 1]]))
    result = remesh.mpm_fiber_remesh(plan, data, material, species, merge=request)
    equal(result.reason, [[7, 1], [0, 7]])
    equal(result.target_slot, [[0, 1, 2, 3], [0, 1, 0, 3]])
    equal(result.data.particle_mass, [[1, 3, 1, 3], [2, 3, 0, 3]])
    equal(result.data.activation[0], data.activation[0])
    equal(result.data.activation[1, 0], [0.5625, 0.1875, 0])
    equal(result.particle_fraction[0], species[0])
    equal(result.data.particle_id[0], data.particle_id[0])


def test_no_groups_elastic_response(dtype):
    plan, data, material, species = setup_frame(dtype)
    values = plan.get(data)
    values['group_id'].fill(-1)
    values['material_slot'].fill(-1)
    values['shear_modulus'].fill(1)
    result = remesh.mpm_fiber_remesh(plan, plan.load(values), material, species, merge=merge(1))
    equal(result.reason, 0)
    equal(result.data.fiber_energy, 0)
    equal(result.data.piola[0, 1], np.diag([1.5 * 1.25, 1.25 * 0.5625, 0]))
    equal(result.data.material_valid, [[False, True, False, False]])


def test_binding():
    assert remesh.BINDING is schema.BINDING
    assert schema.BINDING.segment == 'mpm_fiber_remesh'
    assert {'activation', 'reference_direction', 'material_slot', 'group_id'} <= set(schema.BINDING.reads)
    assert {'piola', 'tau', 'fiber_energy', 'reason', 'retired', 'unhandled'} <= set(schema.BINDING.writes)
    assert not {'piola', 'tau', 'fiber_energy'} & set(schema.BINDING.reads)


LIMIT = 16 * np.finfo(np.float32).eps
MERGES = ('permuted', 'missing', 'conflict', 'base', 'empty', 'duplicate', 'invalid', 'fraction', 'no_groups',
          'perpendicular', 'bucket', 'independent', 'shared', 'unchanged', 'large_ids', 'opposite', 'four',
          'two_targets', 'inactive', 'inverted', 'subset')
SPLITS = ('two_parents', 'overflow', 'full', 'bad_share', 'disabled', 'duplicate', 'carry', 'one', 'bad_parent',
          'last_id', 'bad_offset')


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def backend(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.domain.mpm_fiber_remesh import kernel as device
    from tests.support import compiled as compiled_support

    with pytest.MonkeyPatch.context() as patch:
        if request.param == 'trn2':
            patch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
            patch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
            compile_trn2 = compiled_support.namespace()['compile_trn2']

            def launch(kernel, *args):
                folder = tmp_path_factory.mktemp(kernel.mode)
                with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                    path, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
                assert Path(path).stat().st_size > 0
                assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
                report = resources(folder)
                assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
                return outputs

            patch.setattr(device._RemeshKernel, 'simulate_batch', launch)
        yield request.param


def model():
    xml = '''<mujoco><custom>
      <numeric name="mpm_nparticle" data="4"/><numeric name="mpm_grid_shape" data="2 2 2"/>
      <numeric name="mpm_nneighbor" data="1"/><numeric name="mpm_ngroup" data="3"/>
      <numeric name="mpm_fiber_materials" data="1 0 0 1 1 2  0 1 0 1 1 3"/>
    </custom></mujoco>'''
    return loader.put_model(mujoco.MjModel.from_xml_string(xml))


def frame(plan, cases):
    size = plan.nenv
    rng = np.random.default_rng(86)

    def rows(value, dtype=np.float32):
        return np.repeat(np.asarray([value], dtype), size, axis=0)

    values = dict(env_id=np.arange(size, dtype=np.int32)[::-1] + 12,
                  particle_id=rows([33, 11, -1, -1], np.int32), particle_valid=rows([1, 1, 0, 0], bool),
                  particle_mass=rows([1, 3, 0, 0]), reference_volume=rows([.5, 1, 0, 0]),
                  group_id=rows([[7, 9, -1], [9, -1, 7], [-1]*3, [-1]*3], np.int32),
                  material_slot=rows([[1, 0, -1], [0, -1, 1], [-1]*3, [-1]*3], np.int32),
                  activation=rows([[.9, .2, 0], [.7, 0, .4], [0]*3, [0]*3]),
                  particle_position=rows([[.25, .4, .6], [.5, .3, .5], [0]*3, [0]*3]),
                  particle_velocity=rng.uniform(-1, 1, (size, 4, 3)).astype(np.float32),
                  affine=rng.uniform(-.5, .5, (size, 4, 3, 3)).astype(np.float32))
    values = plan.get(plan.load(values))
    values['reference_direction'][:, 0, :2] = [[0, -2, 0], [-3, -4, 0]]
    values['activation'][:, 0, 0] = rng.uniform(.1, 1., size)
    material = rows([4, 4, 0, 0], np.int32)
    fraction = rows([[.25, .75], [.875, .125], [0, 0], [0, 0]])
    merge = (rows([[0, 0, 0], [0, 0, 0]], np.int32), rows([4, 5], np.int32), rows([1, 1], np.int32))
    split = (rows([1, 0], np.int32), rows([2, 0], np.int32), rows([[.25, .75], [.6, .4]]),
             rows([[[0, 0, 0], [.25, 0, 0]], [[.1, .2, 0], [0, 0, .1]]]))
    for env in range(size):
        case = cases[env % len(cases)]
        quaternion = rng.standard_normal(4)
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, quaternion / np.linalg.norm(quaternion))
        values['deformation_gradient'][env] = rotation.reshape(3, 3) @ np.diag([1.5, 1.25, 1])
        if case in ('full', 'bucket', 'independent', 'four', 'two_targets'):
            for name in (*schema.GROUP, 'particle_mass', 'reference_volume', 'particle_valid'):
                values[name][env, 2:] = values[name][env, :2]
            values['particle_id'][env] = [1, 2, 3, 4]
            values['activation'][env, 2:] = .125
            if case in ('bucket', 'independent'):
                values['material_slot'][env, 3, 2] = 0
            material[env] = 4
            if case == 'independent':
                material[env, [1, 3]] = 5
            merge[2][env, 0] = 2 if case in ('bucket', 'two_targets') else 1
        elif case == 'inactive':
            values['particle_valid'][env] = False
            values['particle_id'][env] = -1
            values['group_id'][env] = values['material_slot'][env] = -1
        elif case == 'inverted':
            values['deformation_gradient'][env, :, 0] *= -1
        elif case == 'subset':
            values['material_slot'][env, 1, 2] = values['group_id'][env, 1, 2] = -1
        elif case == 'missing':
            values['group_id'][env, 0, 0] = 17
        elif case == 'conflict':
            values['material_slot'][env, 0, 0] = 0
        elif case == 'base':
            values['plastic_ratio'][env, 0] = .25
        elif case == 'empty':
            merge[0][env, 0, 1] = -1
        elif case == 'duplicate':
            merge[1][env] = 4
            split[0][env] = 1
            split[1][env] = 2
        elif case == 'invalid':
            merge[2][env, 0] = 0
        elif case == 'fraction':
            fraction[env, 1, 0] = 1.5
        elif case == 'no_groups':
            values['group_id'][env] = values['material_slot'][env] = -1
            values['shear_modulus'][env] = .5
        elif case == 'perpendicular':
            values['reference_direction'][env, 0, 1] = [0, -1, 0]
        elif case == 'shared':
            values['material_slot'][env][values['group_id'][env] == 7] = 0
        elif case == 'unchanged':
            merge[2][env, 0] = 2
        elif case == 'large_ids':
            values['particle_id'][env, :2] = [2147483647, 2147483646]
            values['group_id'][env, :2] = [[16777217, 16777216, -1], [16777216, -1, 16777217]]
        elif case == 'opposite':
            values['reference_direction'][env, 0] *= -1
        elif case == 'two_parents':
            split[1][env] = 2
        elif case == 'overflow':
            values['particle_id'][env, 0] = 2147483647
        elif case == 'carry':
            values['particle_id'][env, 0] = 0x1234ffff
        elif case == 'last_id':
            values['particle_id'][env, 0] = 2147483646
        elif case == 'bad_offset':
            split[3][env, 0, 1, 0] = np.inf
        elif case == 'disabled':
            split[1][env] = 0
            split[2][env] = np.nan
        elif case == 'bad_share':
            split[2][env, 0, 1] = np.nan
        elif case == 'one':
            split[1][env, 0] = 1
            split[2][env, 0] = [1, np.nan]
        elif case == 'bad_parent':
            split[0][env, 0] = 3
    data = plan.load(values)
    for name in (*batch.SCRATCH, 'current_direction', 'stretch', 'fiber_energy'):
        getattr(data, name).fill(1)
    return data, material, fraction, split, merge


def compare(actual, reference, selection=slice(None)):
    peak = 0.
    equal(actual.env_id[selection], reference.data.env_id[selection])
    untouched = ~reference.retired.copy()
    for env, slot in zip(*np.nonzero(reference.retired), strict=True):
        untouched[env, reference.target_slot[env, slot]] = False
    for env, request, child in zip(*np.nonzero(reference.child_slot >= 0), strict=True):
        untouched[env, reference.child_slot[env, request, child]] = False
    untouched = untouched[selection]
    for name in schema.BINDING.writes:
        expected = getattr(reference if hasattr(reference, name) else reference.data, name)[selection]
        value = getattr(actual, name)[selection]
        assert value.shape == expected.shape, name
        if expected.dtype != np.float32:
            equal(value, expected, err_msg=name)
            continue
        assert value.dtype == np.float32
        equal(np.isfinite(value), np.isfinite(expected), err_msg=name)
        finite = np.isfinite(expected)
        equal(value[~finite], expected[~finite], err_msg=name)
        target = expected[finite].astype(float)
        ratio = abs(value[finite] - target) / (LIMIT * (1 + abs(target)))
        maximum = float(ratio.max(initial=0))
        assert maximum <= 1, (name, maximum)
        peak = max(peak, maximum)
        if name in schema.STATE:
            equal(value[untouched].view(np.uint32), expected[untouched].view(np.uint32), err_msg=name)
        elif name in batch.SCRATCH and name not in ('piola', 'tau'):
            equal(value.view(np.uint32), expected.view(np.uint32), err_msg=name)
        else:
            inactive = ~reference.data.material_valid[selection]
            equal(value[inactive].view(np.uint32), expected[inactive].view(np.uint32), err_msg=name)


@pytest.fixture(scope='module')
def mixed(backend):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.domain.mpm_fiber_remesh import kernel as device

    source = model()
    plan = build(source, 129, np.float32)
    results = {}
    for mode, cases in [('merge', MERGES), ('split', SPLITS)]:
        kernel = device.build(source, mode=mode, requests=2, fraction_shape=(2,))
        assert device.BINDING is schema.BINDING
        assert kernel.reads == schema.BINDING.reads and kernel.writes == schema.BINDING.writes
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        data, material, fraction, split, merge = frame(plan, cases)
        operation = {mode: split if mode == 'split' else merge}
        expected = mpm_fiber_remesh(plan, data, material, fraction, **operation)
        actual = kernel.simulate(kernel.prepare(data, material, fraction, **operation))
        results[mode] = actual, expected
    return results


@pytest.mark.parametrize('case', MERGES)
def test_merge(mixed, case):
    compare(*mixed['merge'], slice(MERGES.index(case), None, len(MERGES)))


@pytest.mark.parametrize('case', SPLITS)
def test_split(mixed, case):
    compare(*mixed['split'], slice(SPLITS.index(case), None, len(SPLITS)))


@pytest.mark.simulator
def test_reclaim_and_reload(backend):
    from neuron_sim.mpm.domain.mpm_fiber_remesh import kernel as device

    source = model()
    kernels = {mode: device.build(source, mode=mode, requests=2, fraction_shape=(2,)) for mode in ('merge', 'split')}
    for size in (1, 7):
        plan = build(source, size, np.float32)
        data, material, fraction, split, merge = frame(plan, ('permuted', 'shared', 'opposite'))
        if size == 7:
            values = plan.get(data)
            values['particle_id'][:, :2] = [81, 17]
            for name in schema.GROUP:
                values[name][:, 1] = values[name][:, 1, [2, 0, 1]]
            values['activation'][:, 1, 0] = .125
            data = plan.load(values)
        state = data, material, fraction
        reference = state
        for step, (mode, request) in enumerate([('merge', merge), ('split', split), ('merge', merge)]):
            kernel = kernels[mode]
            assert kernel is device.build(source, mode=mode, requests=2, fraction_shape=(2,))
            if step:
                gradient = np.eye(3, dtype=np.float32) * (.75 if step == 1 else 1.5)
                state[0].deformation_gradient[:] = gradient
                reference[0].deformation_gradient[:] = gradient
            operation = {mode: request}
            expected = mpm_fiber_remesh(plan, *reference, **operation)
            actual = kernel.simulate(kernel.prepare(*state, **operation))
            compare(actual, expected)
            if step == 1:
                equal(actual.child_slot[:, 0, 1], 0)
                for name in ('piola', 'tau', 'fiber_energy'):
                    equal(getattr(actual, name), 0)
            if step == 2:
                assert (actual.fiber_energy.sum(axis=(1, 2)) > 0).all()
                equal(actual.retired[:, 0], True)
            state = actual, actual.material, actual.particle_fraction
            reference = expected[:3]


@pytest.mark.simulator
def test_cross_group_write(backend, monkeypatch):
    from neuron_sim.mpm.domain.mpm_fiber_remesh import kernel as device

    blend = device._blend

    def corrupt(graph, routes):
        histories, code = blend(graph, routes)
        live, axis, _ = histories[0]
        histories[0] = live, axis, histories[2][2]
        return histories, code

    monkeypatch.setattr(device, '_blend', corrupt)
    source = model()
    plan = build(source, 1, np.float32)
    data, material, fraction, _, merge = frame(plan, ('permuted',))
    expected = mpm_fiber_remesh(plan, data, material, fraction, merge=merge)
    kernel = device.build(source, requests=2, fraction_shape=(2,))
    actual = kernel.simulate(kernel.prepare(data, material, fraction, merge=merge))
    with pytest.raises(AssertionError, match='activation'):
        compare(actual, expected)
