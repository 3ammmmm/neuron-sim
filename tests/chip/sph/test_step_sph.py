"""Trainium SPH: continuous external drives and public state edits between steps.

Public Trainium steps, with independent SPH entry replay and trajectory checks.
"""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import launcher, step_extension
from neuron_sim.sph.core.step_sph import host as step_sph
from neuron_sim.sim import Sim
from neuron_sim.sph.core import sph_step_state as step
from tests.support.cases.sph_compare_frames import _links, frames, replay, scene, updates
from tests.runtime.test_step_extension_behaviour import XML
from tests.support import extension_case_runner
from tests.sph.core.test_step_sph_behaviour import _change
from tests.sph.core.test_sph_step_entry import _check as _sph_resident_integration_check, _cloud
from tests.sph.core.test_sph_step_entry import _reference as _sph_resident_integration_reference, _walls
from tests.sph.core.test_sph_step_state import SPECS, initial

pytestmark = pytest.mark.chip


def _ports(data, names):
    return {'sph_' + name: step_sph._encode(name, getattr(data, name)) for name in names}


def _expected(config, entry):
    result = replay(config, entry)
    values = _ports(result, step.BINDING.writes)
    fixed = set(step.STATE + step.CACHE) - {'pos', 'vel'}
    rules = {name: dict(kind='exact' if value.dtype.kind != 'f' or name[4:] in fixed else 'float')
             for name, value in values.items()}
    return values, rules


def _reference(config, inputs):
    entry = step_sph._snapshot(SimpleNamespace(nenv=len(inputs['time']), dtype=np.float32, **inputs))
    links = entry.replace(boundary_pair=entry.boundary_pair.copy(),
                          boundary_pair_valid=entry.boundary_pair_valid.copy())
    _links(links)
    np.testing.assert_array_equal(entry.boundary_pair, links.boundary_pair)
    np.testing.assert_array_equal(entry.boundary_pair_valid, links.boundary_pair_valid)
    return _expected(config, entry)


def cases(capability, seed):
    if capability != 'sph':
        raise ValueError('expected sph')
    config, source = scene(129)
    source.temperature[:] += np.random.default_rng(seed).integers(0, 16, source.temperature.shape)
    advance = step_sph._resident_advance(config, tuple(step_sph._field(spec, config) for spec in SPECS))
    drives = [{}]
    entry = source
    for turn in range(1, 6):
        entry = replay(config, entry)
        shift = entry.dt[:, None, None] * entry.wall_vel
        entry.boundary_pos[:] += shift
        entry.wall_center[:] += shift
        if turn == 3:
            entry.wall_vel[:] *= -1
        _links(entry)
        drives.append(_ports(entry, ('boundary_pos', 'wall_center', 'wall_vel',
                                     'boundary_pair', 'boundary_pair_valid')))
    yield dict(name='moving_wall_tail', capability=capability, source=XML, nenv=source.nenv,
               extensions=(advance,), initial=_ports(source, step.BINDING.reads), segments=[advance.binding.segment],
               inputs={}, frames=drives, models={}, outputs=list(_ports(source, step.BINDING.writes)),
               reference=partial(_reference, config))


def _check(config, entry, actual):
    expected, rules = _expected(config, entry)
    values = _ports(actual, step.BINDING.writes)
    checks = extension_case_runner.compare(values, expected, rules, entry.nenv)
    for name, target in expected.items():
        if rules[name]['kind'] == 'float':
            np.testing.assert_array_equal(values[name][target == 0], 0, err_msg=name)
    step.check_fluid_pairs(config, entry, actual)
    step.check_batch_pairs(config, entry, actual)
    return max(item.get('max_ratio', 0) for item in checks.values())


@pytest.mark.parametrize('nenv', [1, 7])
def test_small_batches(nenv):
    config, source = scene(nenv, moving=False)
    sim = Sim(XML, nenv=nenv, device='trn')
    step_sph.enable(sim, config, source)
    sim.step()
    first = step_sph.read_state(sim)
    _check(config, source, first)
    segment = step_extension.declarations(sim._model)[0].binding.segment
    extension_case_runner.measure(sim, nenv, [segment])
    second = step_sph.read_state(sim)
    _check(config, first, second)
    assert second.count[0] > first.count[0] and second.reaction[0].any()


@pytest.fixture(scope='module')
def trajectory():
    config, source = scene(129)
    sim = Sim(XML, nenv=source.nenv, device='trn')
    step_sph.enable(sim, config, source)
    segment = step_extension.declarations(sim._model)[0].binding.segment
    sim.step()
    sim.reset()
    history = []
    previous = source
    worst = independent = 0
    for frame in frames(config, source):
        changes = updates(source, previous, frame.turn) if frame.turn else {}
        if changes:
            step_sph.write(sim, **changes)
        entry = step_sph.read_state(sim)
        for name in step.BINDING.reads:
            assert getattr(entry, name).tobytes() == changes.get(name, getattr(previous, name)).tobytes(), name
        extension_case_runner.measure(sim, source.nenv, [segment])
        actual = step_sph.read_state(sim)
        worst = max(worst, _check(config, entry, actual))
        for name in step.BINDING.writes:
            target = getattr(frame.exit, name)
            if target.dtype.kind == 'f':
                target = target.astype(float)
                error = abs(getattr(actual, name) - target) / (extension_case_runner.EPS * (1 + abs(target)))
                independent = max(independent, error.max())
        history.append(actual)
        previous = actual
    return config, sim, source, history


def test_support_and_pressure(trajectory):
    *_, path = trajectory
    assert [item.count[1] for item in path] == [0, 1, 1, 1, 0, 1]
    assert not any(item.rebuild[1] for item in path[1:])
    assert path[1].density[1, 0] > path[0].density[1, 0]
    assert path[1].pressure[1, 0] > path[0].pressure[1, 0]
    assert path[1].pressure_force[1].any()


def test_wall_reversal(trajectory):
    *_, path = trajectory
    for name in ('reaction', 'torque', 'boundary_pressure_force', 'boundary_viscous_force'):
        assert [bool(getattr(item, name)[1].any()) for item in path] == [True, True, True, False, True, True]
    np.testing.assert_array_equal(path[3].wall_vel[1], -path[2].wall_vel[1])


def test_tail_identity(trajectory):
    _, _, source, path = trajectory
    assert path[0].vel[-1, 1, 2] > 0 and not path[0].vel[:-1, :, 2].any()
    assert not path[2].valid[-1, 2] and path[2].particle_id[-1, 2] == -1
    assert path[3].particle_id[-1, 2] == source.next_id[-1]
    np.testing.assert_array_equal(path[3].particle_id[0], source.particle_id[0, ::-1])
    np.testing.assert_array_equal(path[4].generation[-1], source.generation[-1] + 2**32)
    np.testing.assert_array_equal(np.flatnonzero(path[4].rebuild), [128])


def test_partial_reset(trajectory):
    config, sim, source, path = trajectory
    sim.reset(env_ids=[128])
    entry = step_sph.read_state(sim)
    for spec in SPECS:
        value = getattr(entry, spec.name)
        assert value[:-1].tobytes() == getattr(path[-1], spec.name)[:-1].tobytes(), spec.name
        assert value[-1:].tobytes() == getattr(source, spec.name)[-1:].tobytes(), spec.name
    sim.step()
    _check(config, entry, step_sph.read_state(sim))


@pytest.mark.parametrize('field', ['pair', 'pos', 'vel'])
def test_stale_result_rejected(trajectory, field):
    config, _, source, path = trajectory
    first, second = path[:2]
    entry = first.replace(**updates(source, first, 1))
    stale = getattr(second, field).copy()
    row = 2 if field == 'pair' else -1
    if field == 'pair':
        assert first.count[row] == second.count[row] == 1
    stale[row] = getattr(first, field)[row]
    with pytest.raises(ValueError, match=f'sph_{field}:'):
        _check(config, entry, second.replace(**{field: stale}))


def _advance(sim, nenv, steps=1):
    from neuron_sim.runtime import conv as _conv, device as _device
    sim.step(steps)
    plan = launcher.last_run()
    assert plan['execution'] == 'chip' and plan['nstep'] == steps
    records = [record for record in plan['steps'] if record['segment'].startswith('sph_resident_')]
    assert len(records) == steps
    batches = [min(128, nenv - start) for start in range(0, nenv, 128)]
    for record in records:
        assert record['device'] == 'trn' and record['execution'] == 'chip' and not record['uploads']
        assert [leaf['nenv'] for leaf in record['launches']] == batches
        for leaf in record['launches']:
            assert leaf['executed'] == 'chip' and leaf['kernel'] == record['segment']
            assert 0 < leaf['sbuf_peak'] <= _conv.CAPACITY and leaf['instructions']['DMA'] > 0
    report = sim.accounting()
    assert not report['host_segments'] and not report['copies']['out']
    launches = [item for item in report['launches'] if item['segment'] == records[0]['segment']]
    assert [item['nenv'] for item in launches] == batches * steps
    allocations = _device.last_allocations()
    assert [item['nenv'] for item in allocations] == batches
    assert all(item['kernel'] == records[-1]['segment'] and 0 < item['sbuf_allocated'] <= _conv.CAPACITY
               for item in allocations)
    return step_sph.read_state(sim)


def _verify(config, entry, actual):
    step.check_layout(config, SPECS, actual)
    step.check_fluid_pairs(config, entry, actual)
    step.check_batch_pairs(config, entry, actual)
    _sph_resident_integration_check(actual, _sph_resident_integration_reference(config, entry), slice(None))
    for name in step.INPUT:
        assert_array_equal(getattr(actual, name), getattr(entry, name), strict=True, err_msg=name)


def _run(config, source):
    sim = Sim(XML, nenv=source.nenv, device='trn')
    step_sph.enable(sim, config, source)
    reference = entry = source
    frames = []
    for turn in range(2):
        if turn:
            entry = _change(frames[-1], config.nwall)
            reference = _change(reference, config.nwall)
            step_sph.write(sim, **{name: getattr(entry, name) for name in step.STATE + step.INPUT
                                   if not np.array_equal(getattr(entry, name), getattr(frames[-1], name))})
        before = step_sph.read_state(sim)
        for name in step.BINDING.reads:
            assert_array_equal(getattr(before, name), getattr(entry, name), strict=True, err_msg=name)
        actual = _advance(sim, source.nenv)
        _verify(config, before, actual)
        reference = _sph_resident_integration_reference(config, reference)
        ratios = {}
        for name in step.BINDING.writes:
            value, target = getattr(actual, name), getattr(reference, name)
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
def cloud():
    config = step_sph.Config(3, 2, origin=(-.125,) * 3, cell_size=.25, viscosity=.03125)
    source = _cloud(config)
    source.particle_id[17, 0] = 0x12345678FEDCBA98
    source.next_id[17] = source.particle_id[17, 0] + 1
    return _run(config, source)


@pytest.fixture(scope='module')
def walls():
    config = step_sph.Config(3, 3, nboundary=2, nwall=2, nboundary_pair=3, cell_size=.25, viscosity=.03125)
    return _run(config, _walls(config))


def test_single_particle_multistep():
    config = step_sph.Config(1, 0)
    source = initial(config)
    source.dt[:] = .5
    source.vel[..., 0] = .25
    source.external_force[..., 0] = .5
    source.crossings[..., 2] = -(2**41)
    sim = Sim(XML, device='trn')
    step_sph.enable(sim, config, source)
    first = _advance(sim, 1)
    _verify(config, source, first)
    assert first.pos[0, 0, 0] == .25 and not first.pair.size
    last = _advance(sim, 1, 2)
    _verify(config, _sph_resident_integration_reference(config, first), last)
    assert last.pos[0, 0, 0] == 1.125 and last.vel[0, 0, 0] == 1
    assert last.crossings[0, 0, 2] == -(2**41)
    sim.reset()
    restored = step_sph.read_state(sim)
    for name in step.BINDING.reads:
        assert_array_equal(getattr(restored, name), getattr(source, name), strict=True)


@pytest.mark.parametrize('row,counts', [(1, [0, 1]), (2, [1, 0])])
def test_support_crossing(cloud, row, counts):
    assert cloud[0].rebuild[row] and not cloud[1].rebuild[row]
    assert [frame.count[row] for frame in cloud] == counts
    assert [frame.cache_pair_valid[row].sum() for frame in cloud] == counts
    assert cloud[counts.index(1)].density[row, 0] > cloud[counts.index(0)].density[row, 0]


def test_stale_equal_count_rejected(cloud):
    first, second = cloud
    assert first.count[0] == second.count[0] == 1
    assert_array_equal(first.pair[0, 0], [0, 1])
    assert_array_equal(second.pair[0, 0], [1, 2])
    stale = second.pair.copy()
    stale[0] = first.pair[0]
    with pytest.raises(AssertionError, match='pair'):
        _sph_resident_integration_check(second.replace(pair=stale), second, slice(None))


@pytest.mark.parametrize('name', ['pos', 'vel'])
def test_uncommitted_tail_rejected(cloud, name):
    first, second = cloud
    stale = getattr(second, name).copy()
    stale[128] = getattr(first, name)[128]
    with pytest.raises(AssertionError, match=name):
        _sph_resident_integration_check(second.replace(**{name: stale}), second, slice(None))


def test_identity_and_forces(cloud):
    first, second = cloud
    assert second.rebuild[[10, 11, 14, 15]].all() and not second.rebuild[4]
    assert second.particle_id[10, 0] - first.particle_id[10, 0] == 2**48
    assert second.generation[11, 0] - first.generation[11, 0] == 2**32
    assert first.overflow[5] and first.count[5] == 3 and first.pair_valid[5].sum() == 2
    assert first.pressure[4].any() and first.pressure_force[4].any() and first.viscous_force[9].any()


def test_moving_boundary(walls):
    first, second = walls
    assert_array_equal(first.pos[0], second.pos[0])
    assert_array_equal(second.wall_id[0], [1, 0])
    assert not np.array_equal(first.reaction[0], second.reaction[0])
    assert second.torque[0].any() and second.boundary_viscous_force[0].any()
    assert second.boundary_pos[5, 1, 1] != first.boundary_pos[5, 1, 1]
    assert not np.array_equal(first.boundary_pressure_force[5], second.boundary_pressure_force[5])


def test_released_links(walls):
    first, second = walls
    assert first.reaction[4].any() and not second.reaction[4].any()
    assert not second.torque[4].any() and not second.density_increment[4].any()
    assert second.reaction[6].any()


def test_atomic_write_and_detached_read():
    config = step_sph.Config(1, 0)
    source = initial(config)
    sim = Sim(XML, device='trn')
    step_sph.enable(sim, config, source)
    source.pos[:] = 7
    with pytest.raises(ValueError, match='identity'):
        step_sph.write(sim, pos=source.pos, generation=np.full_like(source.generation, -1))
    with pytest.raises(ValueError, match='not writable'):
        step_sph.write(sim, cache_pos=source.pos)
    snapshot = step_sph.read_state(sim)
    assert not snapshot.pos.any()
    snapshot.pos[:] = 3
    assert not step_sph.read_state(sim).pos.any()


def test_partial_write_checks_current_identity():
    config = step_sph.Config(1, 0)
    source = initial(config)
    sim = Sim(XML, device='trn')
    step_sph.enable(sim, config, source)
    cursor = source.next_id + 2**40
    step_sph.write(sim, next_id=cursor)
    particle = (cursor - 1)[:, None]
    step_sph.write(sim, particle_id=particle)
    with pytest.raises(ValueError, match='identity'):
        step_sph.write(sim, next_id=source.next_id)
    snapshot = step_sph.read_state(sim)
    assert_array_equal(snapshot.particle_id, particle, strict=True)
    assert_array_equal(snapshot.next_id, cursor, strict=True)


def test_disabled():
    sim = Sim(XML, device='trn')
    with pytest.raises(ValueError, match='not enabled'):
        step_sph.read_state(sim)
    sim.step()
    assert_array_equal(sim.read('time')['time'], [.5])
    assert not any('sph' in item['segment'] for item in sim.accounting()['launches'])
