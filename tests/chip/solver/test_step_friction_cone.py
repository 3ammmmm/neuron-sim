"""Resident Newton cone replacement, checked from each actual pre-step state.

Public resident steps.
"""

import numpy as np
import pytest

from neuron_sim.runtime import launcher
from neuron_sim.solver.core.step_friction_cone import FrictionConeSim
from neuron_sim.solver.core.cone_step.static import BINDING as CONE
from neuron_sim.contact.core.contact_assemble.static import BINDING
from neuron_sim.types import ConstraintType
from tests.support.cases.cone_sequence import KEYS, check_keys, model_for
from tests.support.cases.cone_step_reference import check_cone_step, cone_trace, mjref
from tests.support.cases import friction_sequence as sequence
from tests.support import extension_case_runner as gate

pytestmark = pytest.mark.chip

ENTRY = ('qpos', 'qvel', 'time', 'qacc_warmstart', 'qfrc_applied')
OUTPUT = (*ENTRY, *KEYS, *BINDING.writes, 'efc_active', 'efc_J', 'efc_force', 'qacc', 'qfrc_constraint')


@pytest.mark.parametrize('nenv', [1, 7])
def test_mixed_initial_owners(nenv):
    sim = FrictionConeSim(model_for(np.float32), nenv, device='trn')
    expected = {'efc_id': [4, 4, 0, 0, 0, 1, 1, 1, 1],
                'efc_type': [ConstraintType.LIMIT_JOINT] * 2 + [ConstraintType.CONTACT_ELLIPTIC] * 7}
    ids = np.unique([0, nenv - 1])
    for name, values in sim.read(*KEYS).items():
        np.testing.assert_array_equal(values, np.tile(expected[name], (nenv, 1)))
        sim._store(name, ids, np.full_like(values[ids], -1))
    sim.reset([nenv - 1])
    if nenv > 1:
        for name, values in sim.read(*KEYS, env_ids=ids).items():
            np.testing.assert_array_equal(values[0], -1, err_msg=name)
            np.testing.assert_array_equal(values[1], expected[name], err_msg=name)
        sim.reset([0])
    check_keys(sim)


def _advance(sim, model, template, ids, device='trn'):
    entry = sim.read(*ENTRY, env_ids=ids)
    with mjref.blocked() as blocked:
        sim.step()
    assert not blocked
    trace = launcher.last_run()
    assert trace['device'] == device
    if device == 'trn':
        assert trace['execution'] == 'chip'
        steps = trace['steps']
        names = [step['segment'] for step in steps]
        assert names.count('cone_step') == 1 and not {'solve_newton', 'solve_cg'}.intersection(names)
        index = names.index('cone_step')
        assert names.index('constraint_assemble') < names.index('acceleration') < index < names.index('integrate_euler')
        launches = steps[index]['launches']
        nenv = sim._data.nenv
        expected = [(kernel, path, batch, min(128, nenv - start))
                    for kernel, path in [('row_owners', 'owners'), ('cone_step', 'cone_step')]
                    for batch, start in enumerate(range(0, nenv, 128))]
        full, tail = divmod(nenv, 128)
        if tail:
            expected.extend(('resident_splice', f'commit/{name}/0', full, tail) for name in CONE.writes)
        assert [(item['kernel'], item['path'], item['batch'], item['nenv']) for item in launches] == expected
        assert all(item['executed'] == 'chip' for item in launches)
    check_keys(sim)
    output = sim.read(*OUTPUT, env_ids=ids)
    results = []
    for index in range(len(ids)):
        before = template.replace(**{name: value[index:index + 1] for name, value in entry.items()})
        after = template.replace(**{name: value[index:index + 1] for name, value in output.items()})
        results.append(check_cone_step(model, sim._model, before, after))
    return results


@pytest.fixture(scope='module')
def batch():
    frames = list(cone_trace(np.float32))
    model, _, initial, _ = frames[0]
    model.opt.iterations, model.opt.ls_iterations = 4, 5
    sim = FrictionConeSim(model, 129, device='trn')
    check_keys(sim)
    return sim, model, initial, [entry.qfrc_applied for _, _, entry, _ in frames]


@pytest.fixture(scope='module')
def history(batch):
    sim, model, initial, forces = batch
    sim.reset(qpos=initial.qpos.repeat(129, 0), qvel=initial.qvel.repeat(129, 0))
    check_keys(sim)
    ledgers, ratios = [], []
    for step, force in enumerate(forces):
        sim.write(qfrc_applied=force.repeat(129, 0))
        frame = _advance(sim, model, initial, [0, 127, 128])
        if not step:
            next(item for item in launcher.last_run()['steps'] if item['segment'] == 'cone_step')
        ledgers.append(frame[0][0])
        ratios.extend(ratio for _, ratio in frame)
    return ledgers


@pytest.mark.parametrize('step,sign', [(0, 1), (2, -1), (4, 1)])
def test_loaded_reversals(history, step, sign):
    assert len(history[step]) == 2
    velocity, normal, tangent = history[step][0, 1]
    assert normal[2] > 0
    np.testing.assert_array_equal(np.sign(velocity[:2]), [sign, -sign])
    assert np.all(velocity[:2] * tangent[:2] < 0)


def test_release_and_return(history):
    partial = next(index for index, ledger in enumerate(history) if set(ledger) == {(0, 2)})
    assert 4 < partial < history.index({}) < len(history) - 1
    assert set(history[-1]) == {(0, 1), (0, 2)}
    assert all(normal[2] > 0 and velocity @ tangent < 0 for velocity, normal, tangent in history[-1].values())


@pytest.mark.parametrize('name', KEYS)
def test_reset_stale_owner(batch, name):
    sim, model, initial, _ = batch
    ids = np.array([128, 0])
    sim.reset(qpos=initial.qpos.repeat(129, 0), qvel=initial.qvel.repeat(129, 0))
    _advance(sim, model, initial, ids)
    keep = sim.read(*OUTPUT, env_ids=[1, 127])
    old = sim.read(name, env_ids=ids)[name]
    sim._store(name, ids, old[:, ::-1] if name == 'efc_id' else np.zeros_like(old))
    with pytest.raises(AssertionError, match=name):
        check_keys(sim)
    positions = initial.qpos.repeat(2, 0)
    positions[0, 2] = positions[1, 5] = .25
    sim.reset(ids, qpos=positions, qvel=initial.qvel.repeat(2, 0))
    check_keys(sim)
    for field, values in sim.read(*keep, env_ids=[1, 127]).items():
        np.testing.assert_array_equal(values, keep[field], err_msg=field)
    for values in sim.read('qacc_warmstart', 'efc_active', 'efc_force', 'qfrc_constraint', env_ids=ids).values():
        assert not values.any()
    results = _advance(sim, model, initial, [128, 0, 127])
    assert [set(ledger) for ledger, _ in results] == [{(0, 2)}, {(0, 1)}, {(0, 1), (0, 2)}]


@pytest.fixture(scope='module', params=[(np.float32, 'trn'), (np.float64, 'reference')])
def capped(request):
    dtype, device = request.param
    model, _, _, _ = next(cone_trace(dtype, capped=True))
    model.opt.iterations, model.opt.ls_iterations = 2, 4
    return FrictionConeSim(model, device=device, dtype=dtype), model, dtype, device


@pytest.mark.parametrize('offset', [0., 1e-10])
def test_capped_tie(capped, offset):
    sim, model, dtype, device = capped
    _, _, initial, _ = next(cone_trace(dtype, capped=True, offset=offset))
    sim.reset(qpos=initial.qpos, qvel=initial.qvel)
    (ledger, ratio), = _advance(sim, model, initial, [0], device)
    pair, = ledger
    assert ledger[pair][1][2] > 0
    if dtype == np.float64:
        assert pair == (0, 2 if offset else 1)
    else:
        assert pair in {(0, 1), (0, 2)}


def check_trace(report, level):
    assert report['level'] == level and report['device'] == 'trn'
    assert report['nenv'] == 4 and len(report['frames']) == 4
    assert tuple(report['required_segments']) == sequence.REQUIRED
    assert report['warmup_allocations']['bytes'] > 0
    for sample in report['frames']:
        gate.check_step(sample, report['nenv'], sequence.REQUIRED)
        names = [step['segment'] for step in sample['plan']['steps']]
        assert names.count('cone_step') == 1 and not {'solve_newton', 'solve_cg'}.intersection(names)
        assert (names.index('contact_assemble') < names.index('constraint_assemble') < names.index('acceleration')
                < names.index('cone_step') < names.index('integrate_euler'))
        solve = sample['plan']['steps'][names.index('cone_step')]
        kernels = [launch['kernel'] for launch in solve['launches']]
        assert kernels.index('row_owners') < kernels.index('cone_step')
        assert 0 <= sample['max_solve_ratio'] <= 1


def test_resident_sequences(tmp_path):
    for level in (3, 4):
        check_trace(sequence.collect(level, tmp_path), level)


def test_double_replay():
    config = sequence.case(np.float64)
    model = config['source']
    sim = FrictionConeSim(model, nenv=config['nenv'], dtype=np.float64)
    sim.reset(**config['inputs'])
    for _ in range(4):
        entry = sim.read(*sequence.cone.STATE)
        sim.step()
        sequence.check_frame(model, entry, sim.read(*sequence.OUTPUTS))
