"""Exercise the public rigid + SPH step, replacing only the leaf executor at level two."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import launcher, step_extension
from neuron_sim.sph.core.step_sph import host as step_sph
from neuron_sim.sim import Sim
from neuron_sim.sph.core import sph_step_state as step
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.core.test_sph_step_entry import _check, _cloud, _compiled, _reference, _refresh, _walls
from tests.sph.core.test_sph_step_state import SPECS, initial


@pytest.fixture(scope='module', params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    compiled = _compiled(tmp_path_factory.mktemp('step_sph')) if request.param == 'trn2' else None
    simulate = _conv.Kernel.simulate_batch

    def run(sim, nenv, count=1):
        calls = []

        def launch(leaf, *args):
            if leaf.segment == 'sph_step_entry':
                calls.append(leaf)
                if compiled:
                    return compiled(leaf, *args)
            return simulate(leaf, *args)

        with pytest.MonkeyPatch.context() as patch, _testing.simulator_only():
            patch.setattr(_conv.Kernel, 'simulate_batch', launch)
            sim.step(count)
        records = launcher.last_run()['steps']
        advances = [record for record in records if record['segment'] == step_sph.BINDING.segment]
        assert len(advances) == count and records[-1] is advances[-1]
        batches = (nenv + 127) // 128
        assert len(calls) == batches * count and all(leaf is calls[0] for leaf in calls)
        for record in advances:
            assert record['device'] == 'sim' and 0 < record['sbuf_peak'] <= _conv.CAPACITY
            assert [sub['kernel'] for sub in record['steps']] == ['sph_step_entry'] * batches
        return step_sph.read_state(sim)

    return run


def _change(data, walls):
    updated = _refresh(data, walls)
    if walls:
        updated.wall_id[0] = [1, 0]
        updated.wall_center[0, 1, 1] = .25
        updated.wall_omega[0, 0, 2] = -.375
        updated.boundary_pair_valid[4] = False
    return updated


def _trajectory(config, source, execute):
    sim = Sim(XML, nenv=source.nenv, device='sim')
    step_sph.enable(sim, config, source)
    reference = source
    frames = []
    for turn in range(2):
        if turn:
            reference = _change(reference, config.nwall)
            current = step_sph.read_state(sim)
            changed = _change(current, config.nwall)
            step_sph.write(sim, **{name: getattr(changed, name) for name in step.STATE + step.INPUT
                                   if not np.array_equal(getattr(current, name), getattr(changed, name))})
        before = step_sph.read_state(sim)
        for name in step.BINDING.reads:
            target = getattr(reference, name) if not turn else getattr(changed, name)
            assert_array_equal(getattr(before, name), target, strict=True, err_msg=name)
        expected = _reference(config, before)
        reference = _reference(config, reference)
        actual = execute(sim, source.nenv)
        step.check_layout(config, SPECS, actual)
        step.check_fluid_pairs(config, before, actual)
        step.check_batch_pairs(config, before, actual)
        _check(actual, expected, slice(None))
        for name in step.INPUT:
            assert_array_equal(getattr(actual, name), getattr(reference, name), strict=True)
        ratios = {}
        for name in step.BINDING.writes:
            target = getattr(reference, name)
            value = getattr(actual, name)
            if target.dtype.kind == 'f':
                target = target.astype(np.float64)
                ratio = np.abs(value - target) / (1 + np.abs(target)) / (16 * np.finfo(np.float32).eps)
                ratios[name] = ratio.max(initial=0.)
            else:
                assert_array_equal(value, target, strict=True, err_msg=name)
        assert_array_equal(sim.read('time')['time'], np.full(source.nenv, .5 * (turn + 1), np.float32))
        frames.append(actual)
    return frames


@pytest.fixture(scope='module')
def cloud(execute):
    config = step_sph.Config(3, 2, origin=(-.125,) * 3, cell_size=.25, viscosity=.03125)
    return _trajectory(config, _cloud(config), execute)


@pytest.fixture(scope='module')
def walls(execute):
    config = step_sph.Config(3, 3, nboundary=2, nwall=2, nboundary_pair=3, cell_size=.25, viscosity=.03125)
    return _trajectory(config, _walls(config), execute)


@pytest.mark.simulator
@pytest.mark.parametrize('row,counts', [(1, [0, 1]), (2, [1, 0])], ids=['enter', 'leave'])
def test_refilter_without_rebuild(cloud, row, counts):
    first, second = cloud
    assert first.rebuild[row] and not second.rebuild[row]
    assert [frame.count[row] for frame in cloud] == counts
    assert [frame.cache_pair_valid[row].sum() for frame in cloud] == counts
    assert [frame.pair_valid[row].sum() for frame in cloud] == counts
    assert cloud[counts.index(1)].density[row, 0] > cloud[counts.index(0)].density[row, 0]


@pytest.mark.simulator
def test_same_count_new_endpoints(cloud):
    first, second = cloud
    assert first.count[0] == second.count[0] == 1
    assert_array_equal(first.pair[0, 0], [0, 1])
    assert_array_equal(second.pair[0, 0], [1, 2])
    assert not second.degree[0, 0] and second.degree[0, 2]


@pytest.mark.simulator
@pytest.mark.parametrize('row,name,delta', [(10, 'particle_id', 2**48), (11, 'generation', 2**32)])
def test_high_word_invalidation(cloud, row, name, delta):
    first, second = cloud
    assert second.rebuild[row] and not second.rebuild[4]
    assert getattr(second, name)[row, 0] - getattr(first, name)[row, 0] == delta
    assert_array_equal(getattr(second, 'cache_' + name)[row], getattr(second, name)[row])


@pytest.mark.simulator
def test_release_and_claim(cloud):
    first, second = cloud
    assert second.rebuild[[14, 15]].all()
    assert second.particle_id[14, 1] == second.generation[14, 1] == -1
    assert not second.mass[14, 1] and not second.valid[14, 1]
    assert second.valid[15, 1] and second.particle_id[15, 1] == first.next_id[15]


@pytest.mark.simulator
def test_overflow_and_empty(cloud):
    first, _ = cloud
    assert first.overflow[5] and first.count[5] == 3 and first.pair_valid[5].sum() == 2
    assert not first.count[6] and not first.density[6].any()


@pytest.mark.simulator
def test_tail_and_forces(cloud):
    first, second = cloud
    assert first.pressure_force[4].any() and first.viscous_force[9].any()
    assert second.external_force[128, 1, 2] == .125
    assert_array_equal(second.total_force[128], second.force[128] + second.external_force[128])
    assert not second.total_force[0, :, 2].any()
    assert not np.array_equal(first.pos[128], second.pos[128])


@pytest.mark.simulator
def test_wall_handoff(walls):
    first, second = walls
    assert_array_equal(first.pos[0], second.pos[0])
    assert_array_equal(second.wall_id[0], [1, 0])
    assert not np.array_equal(first.reaction[0], second.reaction[0])
    assert second.torque[0].any() and second.boundary_viscous_force[0].any()


@pytest.mark.simulator
def test_wall_release(walls):
    first, second = walls
    assert first.reaction[4].any() and not second.reaction[4].any()
    assert not second.torque[4].any() and not second.density_increment[4].any()
    assert second.reaction[6].any()


@pytest.mark.simulator
def test_moving_samples(walls):
    first, second = walls
    assert_array_equal(first.boundary_pair[5, 2], [0, 1])
    assert_array_equal(second.boundary_pair[5, 2], [1, 0])
    assert second.boundary_pos[5, 1, 1] != first.boundary_pos[5, 1, 1]
    assert not np.array_equal(first.boundary_pressure_force[5], second.boundary_pressure_force[5])


@pytest.mark.simulator
def test_public_multistep_and_isolation(execute):
    from tests.support import kernel_contract_checks as _testing
    config = step_sph.Config(1, 0)
    source = initial(config)
    source.dt[:] = .5
    source.vel[..., 0] = .25
    source.external_force[..., 0] = .5
    source.crossings[..., 2] = -(2**41)
    sim, other, plain = (Sim(XML, device='sim') for _ in range(3))
    step_sph.enable(sim, config, source)
    source.vel[..., 0] = 3
    step_sph.enable(other, config, source)
    with pytest.raises(ValueError, match='identity'):
        step_sph.write(sim, generation=np.full_like(source.generation, -1), vel=source.vel)
    with pytest.raises(ValueError, match='not writable'):
        step_sph.write(sim, cache_pos=source.pos)
    with pytest.raises(ValueError, match='already enabled'):
        step_sph.enable(sim, config, source)
    with _testing.simulator_only():
        sim.forward()
    assert not any(record['segment'] == step_sph.BINDING.segment for record in launcher.last_run()['steps'])
    snapshot = step_sph.read_state(sim)
    assert snapshot.vel[0, 0, 0] == .25 and snapshot.generation[0, 0] == 0
    snapshot.vel.fill(99)
    assert not snapshot.rebuild.any()
    actual = execute(sim, 1, 2)
    assert actual.pos[0, 0, 0] == .625 and actual.vel[0, 0, 0] == .75
    assert actual.crossings[0, 0, 2] == -(2**41)
    assert step_sph.read_state(other).vel[0, 0, 0] == 3
    assert not step_sph.read_state(other).pos.any()
    plain.step(2)
    assert step_extension.read_state(plain) == {}
    assert not any(record['segment'] == step_sph.BINDING.segment for record in launcher.last_run()['steps'])
    for name, value in plain.read('time', 'qpos', 'qvel').items():
        assert_array_equal(value, sim.read(name)[name], strict=True)
