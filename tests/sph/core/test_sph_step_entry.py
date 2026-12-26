"""Replay independent two-frame trajectories of the SPH step entry through both NKI levels.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sph.core import sph_step_state as step
from neuron_sim.sph.core.sph_batch_state import reference as batch
from neuron_sim.sph.boundary.sph_boundary.reference import sph_boundary
from neuron_sim.sph.core.sph_fluid_step.reference import sph_fluid_step
from neuron_sim.sph.core.sph_particle_step import sph_particle_step
from tests.support.chip_probe import resources
from tests.sph.core.test_sph_step_state import SPECS, initial


@dataclass(frozen=True)
class Model(step.Dimensions):
    origin: tuple = (-.125, -.125, -.125)
    cell_size: float = .25
    viscosity: float = .03125
    plans: dict = field(default_factory=dict, compare=False)

    def cache(self, key, factory):
        if key not in self.plans:
            self.plans[key] = factory()
        return self.plans[key]


def _cloud(model):
    data = initial(model, 129)
    data.pos[..., 0] = [0., .375, 2.]
    data.pos[..., 1] = np.arange(129)[:, None] / 8
    data.vel[0, 1, 0] = 1.25
    data.pos[1, 1, 0] = 1.0625
    data.pos[1, 2, 0] = 3.
    data.vel[1, 1, 0] = -.125
    data.pos[2, 1, 0] = .9375
    data.vel[2, 1, 0] = .125
    data.pos[2, 2, 0] = 3.
    data.vel[3] = [.125, -.0625, .03125]
    data.skin[:] = .5
    data.mass[4:] = [.625, 1.25, 1.5]
    data.material_params[4:, :, 1] = [.375, .5, .625]
    data.material_id[:] = 2**46 + np.arange(3)
    data.temperature[:] = [300., 310., 295.]
    data.generation[:] = 2**40 + np.arange(3)
    data.dt[4:] = .015625
    data.external_force[4:, 0, 2] = .125
    data.pos[5, :, 0] = [0., .375, .625]
    data.valid[6] = False
    data.valid[[7, 15], 1] = False
    for name in step.STATE:
        if name not in ('next_id', 'valid'):
            getattr(data, name)[~data.valid] = -1 if name in ('particle_id', 'generation', 'material_id') else 0
    data.dt[8] = 0
    data.vel[9, 1, 1] = -.25
    data.pos[128, :, 0] = [2.5, .25, -.25]
    data.external_force[128, 1] = [.03125, -.25, .125]
    return data


def _walls(model):
    data = initial(model, 7)
    data.dt[:] = .03125
    data.dt[0] = 0
    data.skin[:] = .5
    data.pos[..., 0] = [0., .5, 1.875]
    data.mass[:] = [1.25, .75, 1.]
    data.material_params[..., 1] = .375
    data.boundary_valid[:] = True
    data.boundary_mass[:] = [.5, .75]
    data.wall_id[:] = [0, 1]
    data.boundary_pos[:] = [[.125, -.375, 0.], [.375, .25, 0.]]
    data.boundary_pair[:] = [[0, 0], [1, 1], [0, 1]]
    data.boundary_pair_valid[:] = True
    data.boundary_pair_valid[1, 1:] = False
    data.boundary_valid[2, 0] = False
    data.boundary_pos[3, :, 2] = 2.
    data.wall_center[:, 1, 0] = .5
    data.wall_vel[..., 0] = [.25, -.5]
    data.wall_omega[..., 2] = [.5, -.25]
    data.external_force[:, 0, 1] = .125
    data.wall_vel[6, 0, 2] = -.75
    return data


def _refresh(data, walls):
    data = data.replace(**{name: getattr(data, name).copy() for name in step.BINDING.reads})
    if walls:
        data.wall_vel[..., 0] = [-.75, .125]
        data.boundary_pair[1:, 2] = [1, 0]
        data.boundary_pos[1:, 1, 1] = .3125
    else:
        data.particle_id[10, 0] += 2**48
        data.next_id[10] += 2**48
        data.generation[11, 0] += 2**32
        data.pos[12, 1, 0] = 1.75
        data.skin[13] = .25
        data.valid[14, 1] = False
        data.valid[15, 1] = True
        data.particle_id[15, 1] = data.next_id[15]
        data.next_id[15] += 1
        data.material_id[15, 1] = data.generation[15, 1] = 0
        data.mass[15, 1] = data.smoothing_length[15, 1] = 1
        data.material_params[15, 1] = [1., .25]
        data.pos[15, 1] = [.375, 1.875, 0.]
        data.support[16] = 1.875
    return data


def _reference(model, data):
    layout = batch.BatchLayout(data.nenv, model.nparticle, model.nparam, data.dtype)
    state = layout.empty().replace(**{name: getattr(data, name) for name in batch.BINDING.reads})
    saved, rebuilt = layout.step(state, data.support, data.skin, data.dt, viscosity=model.viscosity)
    fields = {name: getattr(saved, name) for name in (*step.CACHE, *batch.STATE)}
    fields.update(rebuild=rebuilt, cache_pair_valid=saved.pair_valid)
    rest, stiffness = data.material_params[..., 0], data.material_params[..., 1]
    fluid = {}
    for radius in np.unique(data.support):
        rows = data.support == radius
        group = sph_fluid_step(data.pos[rows], data.vel[rows], data.mass[rows], data.valid[rows], model.origin,
                               model.cell_size, radius, model.capacity, rest[rows], stiffness[rows], model.viscosity,
                               data.external_force[rows], data.dt[rows], eos='linear')
        for name, block in group.items():
            if name not in fluid:
                fluid[name] = np.empty((data.nenv, *block.shape[1:]), block.dtype)
            fluid[name][rows] = block
    fields.update({step.FLUID_NAMES.get(name, name): value for name, value in fluid.items()})
    for name in ('pos', 'vel'):
        fields[name][~data.valid] = getattr(saved, name)[~data.valid]
    if model.nboundary:
        boundary = sph_boundary(data.pos, data.vel, data.mass, fluid['density'], data.valid, data.boundary_pos,
                                data.boundary_mass, data.boundary_valid, data.wall_id, data.wall_center,
                                data.wall_vel, data.wall_omega, data.boundary_pair, data.boundary_pair_valid,
                                data.support[0], rest, stiffness, model.viscosity)
        fields.update(zip(step.BOUNDARY_OUTPUTS, boundary, strict=True))
        fields['total_force'] = fluid['force'] + (data.external_force + boundary[3] + boundary[4])
        fields['pos'], fields['vel'], _ = sph_particle_step(data.pos, data.vel, data.mass, fields['total_force'],
                                                            0, data.dt, data.valid)
    return data.replace(**fields)


def _check(actual, expected, rows):
    worst = (0., '')
    for name in step.BINDING.writes:
        value, target = getattr(actual, name)[rows], getattr(expected, name)[rows]
        assert value.shape == target.shape and value.dtype == target.dtype, name
        if target.dtype.kind != 'f' or name in set(step.STATE) - {'pos', 'vel'}:
            assert_array_equal(value, target, err_msg=name, strict=True)
            continue
        finite = np.isfinite(target)
        assert_array_equal(np.isfinite(value), finite, err_msg=name)
        assert_array_equal(value[~finite], target[~finite], err_msg=name)
        assert_array_equal(value[target == 0], target[target == 0], err_msg=name)
        if name in ('pos', 'vel'):
            idle = ~expected.valid[rows] | expected.bad_mass[rows] | (expected.dt[rows, None] == 0)
            assert_array_equal(value[idle], target[idle], err_msg=name)
        ref = target[finite].astype(np.float64)
        ratio = np.abs(value[finite] - ref) / (1 + np.abs(ref)) / (16 * np.finfo(np.float32).eps)
        worst = max(worst, (ratio.max(initial=0.), name))
        assert ratio.max(initial=0.) <= 1, (name, ratio.max())


def _compiled(folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from tests.support import compiled

    compiler = compiled.namespace()['compile_trn2']

    def launch(leaf, *args):
        path = folder / str(len(list(folder.iterdir())))
        path.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiler(leaf.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        stats = resources(path)
        assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        return outputs

    return launch


@pytest.fixture(scope='module', params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.core import sph_step_entry
    from tests.support import kernel_contract_checks as _testing

    if request.param == 'trn2':
        launch = _compiled(tmp_path_factory.mktemp('sph'))

        def run(model, data):
            plan = model.cache('plan', lambda: sph_step_entry.build(model))
            return plan.run(data, launch)
    else:
        def run(model, data):
            with _testing.simulator_only():
                result, info = _conv.run_segment(model, data, 'sph_step_entry')
            assert info['executed'] == 'simulator' and len(info['steps']) == (data.nenv + 127) // 128
            assert 0 < info['sbuf_peak'] <= _conv.CAPACITY
            return result
    return run


def _trajectory(model, data, execute):
    from neuron_sim.sph.core import sph_step_entry

    assert sph_step_entry.BINDING is step.BINDING
    device = data
    reference = data.replace(**{name: getattr(data, name).copy() for name in step.BINDING.reads})
    frames = []
    for turn in range(2):
        if turn:
            device = _refresh(device, model.nboundary)
            reference = _refresh(reference, model.nboundary)
        step.check_layout(model, SPECS, device)
        before = {name: getattr(device, name).copy() for name in step.BINDING.reads}
        expected = _reference(model, reference)
        actual = execute(model, device)
        for name, value in before.items():
            assert_array_equal(getattr(device, name), value, err_msg=name)
        step.check_layout(model, SPECS, actual)
        step.check_fluid_pairs(model, device, actual)
        step.check_batch_pairs(model, device, actual)
        frames.append((actual, expected))
        device, reference = actual, expected
    assert len(model.plans) == 1
    return frames


@pytest.fixture(scope='module')
def cloud(execute):
    model = Model(3, 2)
    return _trajectory(model, _cloud(model), execute)


@pytest.fixture(scope='module')
def walls(execute):
    model = Model(3, 3, nboundary=2, nwall=2, nboundary_pair=3)
    return _trajectory(model, _walls(model), execute)


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['swap', 'enter', 'leave', 'translate', 'mass', 'overflow', 'empty', 'hole',
                                  'paused', 'viscous', 'identity', 'generation', 'position', 'skin', 'release',
                                  'claim', 'support', 'tail'])
def test_cloud(cloud, case):
    first, second = (frame[0] for frame in cloud)
    rows = dict(swap=0, enter=1, leave=2, translate=3, mass=4, overflow=5, empty=6, hole=7, paused=8,
                viscous=9, identity=10, generation=11, position=12, skin=13, release=14, claim=15, support=16, tail=128)
    row = rows[case]
    for actual, expected in cloud:
        _check(actual, expected, slice(row, row + 1))
    if case == 'swap':
        assert first.count[0] == second.count[0] == 1
        assert_array_equal(first.pair[0, 0], [0, 1])
        assert_array_equal(second.pair[0, 0], [1, 2])
    elif case in ('enter', 'leave'):
        assert not second.rebuild[row]
        assert (first.count[row], second.count[row]) == ((0, 1) if case == 'enter' else (1, 0))
    elif case == 'translate':
        assert_array_equal(second.force[row], 0)
        assert_array_equal(second.vel[row], first.vel[row])
    elif case == 'overflow':
        assert first.overflow[row] and first.count[row] == 3 and first.cache_pair_valid[row].all()
    elif case == 'empty':
        assert not second.valid[row].any() and not second.pair_valid[row].any()
    elif case in ('identity', 'generation', 'position', 'skin', 'release', 'claim', 'support'):
        assert second.rebuild[row] and not second.rebuild[4]
    elif case == 'tail':
        for actual, expected in cloud:
            _check(actual, expected, slice(None))
        assert_array_equal(second.pair[row, 0], [1, 2])


@pytest.mark.simulator
def test_moving_wall(walls):
    for actual, expected in walls:
        _check(actual, expected, slice(None))
        assert actual.torque[0].any() and actual.reaction[0].any()
        assert_array_equal(actual.reaction[3], 0)
    assert not walls[1][0].rebuild.any()
    first, second = (frame[0] for frame in walls)
    assert_array_equal(first.boundary_pressure_force[0], second.boundary_pressure_force[0])
    assert not np.array_equal(first.boundary_viscous_force[0], second.boundary_viscous_force[0])
    assert not np.array_equal(first.reaction[0], second.reaction[0])


@pytest.mark.simulator
def test_singleton(execute):
    model = Model(1, 0)
    data = initial(model)
    data.external_force[..., 0] = .25
    _check(execute(model, data), _reference(model, data), slice(None))


@pytest.mark.simulator
def test_reject_stale_pair(cloud):
    first, (actual, expected) = cloud
    corrupted = actual.replace(pair=first[0].pair)
    with pytest.raises(AssertionError, match='pair'):
        _check(corrupted, expected, slice(0, 1))


@pytest.mark.simulator
def test_reject_double_pressure(walls):
    actual, expected = walls[1]
    corrupted = actual.replace(total_force=actual.total_force + actual.pressure_force)
    with pytest.raises(AssertionError, match='total_force'):
        _check(corrupted, expected, slice(None))
