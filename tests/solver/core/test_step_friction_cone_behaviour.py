"""Whole-step friction cone checks against the same-frame C ledger."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.core.step_friction_cone import FrictionConeSim, prepare
from neuron_sim.solver.core.cone_step.static import BINDING
from neuron_sim.solver.core.cone_step import reference as cone_step
from tests.support.cases.cone_step_reference import TABLE, _source, check_cone_step, cone_trace, metrics, mjref


def _compiled(monkeypatch, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from tests.support import compiled

    calls = []

    def launch(leaf, *args):
        folder = tmp_path / str(len(calls))
        folder.mkdir()
        neff, outputs = compiled.compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size and 0 < leaf.sbuf_peak <= _conv.CAPACITY
        calls.append(leaf.segment)
        return outputs

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)
    return calls


def _run(model, entry, device):
    with mjref.blocked() as blocked:
        data = launcher.run_plan(model, entry, device=device)
    assert not blocked
    records = launcher.last_run()['steps']
    names = [record['segment'] for record in records]
    assert names.count('cone_step') == 1
    assert not {'solve_newton', 'solve_cg', 'newton_islands'}.intersection(names)
    assert names.index('constraint_assemble') < names.index('acceleration') < names.index('cone_step')
    assert names.index('cone_step') < names.index('integrate_euler')
    assert records[names.index('cone_step')]['execution'] == ('reference' if device == 'reference' else 'simulator')
    return data


def _compare_solve(engine, entry, data, segment):
    from tests.support import kernel_contract_checks as _testing
    assembled = data.replace(qacc_warmstart=entry.qacc_warmstart, flags=entry.flags,
                             overflow_count=entry.overflow_count)
    expected = cone_step.run(engine, assembled)
    actual = {name: getattr(data, name) for name in BINDING.writes}
    reference = {name: getattr(expected, name) for name in BINDING.writes}
    _testing.assert_kernel_fields(segment, '*', actual, reference)


def _batch(entries):
    return entries[0].replace(nenv=len(entries), **{
        name: np.concatenate([getattr(entry, name) for entry in entries])
        for name, value in vars(entries[0]).items() if isinstance(value, np.ndarray)
    })


def _single(data, index):
    return data.replace(nenv=1, **{name: value[index:index + 1] for name, value in vars(data).items()
                                   if isinstance(value, np.ndarray)})


def _history(model, engine, entries, outputs):
    samples = []
    ratios = []
    for entry, data in zip(entries, outputs, strict=True):
        ledger, ratio = check_cone_step(model, engine, entry, data)
        samples.append(ledger)
        ratios.append(ratio)
        assert 0 <= data.solver_niter[0] <= model.opt.iterations
        if not ledger:
            assert not data.solver_niter.any() and not data.qfrc_constraint.any()
            np.testing.assert_array_equal(data.qacc, data.qacc_smooth)
    first, second = sorted(samples[0])
    assert all(sample[first][1][2] > 0 and sample[second][1][2] > 0 for sample in samples[:5])
    for index, sign in ((0, 1), (2, -1), (4, 1)):
        velocity, _, tangent = samples[index][first]
        np.testing.assert_array_equal(np.sign(velocity[:2]), [sign, -sign])
        assert np.all(velocity[:2] * tangent[:2] < 0)
    partial = next(index for index, sample in enumerate(samples) if set(sample) == {second})
    assert 4 < partial < samples.index({}) < len(samples) - 1
    assert set(samples[-1]) == {first, second}
    assert all(normal[2] > 0 and velocity @ tangent < 0 for velocity, normal, tangent in samples[-1].values())


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_replay(level, monkeypatch, tmp_path):
    from tests.support import kernel_contract_checks as _testing
    frames = list(cone_trace(np.float32))
    model = frames[0][0]
    model.opt.iterations, model.opt.ls_iterations = 4, 5
    entries = [frame[2] for frame in frames]
    if level == 'nki':
        entries = (entries * 10)[:129]
    engine, entry = prepare(loader.put_model(model).cast(np.float32), _batch(entries))
    if level == 'trn2':
        calls = _compiled(monkeypatch, tmp_path)
        data = _run(engine, entry, 'sim')
        assert calls.count('cone_step') == 1 and 'integrate_euler' in calls and 'constraint_assemble' in calls
    else:
        with _testing.simulator_only():
            data = _run(engine, entry, 'sim')
    _compare_solve(engine, entry, data, 'solve_newton@validation')
    _history(model, engine, entries[:14], [_single(data, index) for index in range(14)])
    for index in range(14, len(entries)):
        check_cone_step(model, engine, entries[index], _single(data, index))


@pytest.mark.parametrize('dtype,device', [(np.float64, 'reference'), (np.float32, 'reference'),
                                          pytest.param(np.float32, 'sim', marks=pytest.mark.simulator)])
def test_continuous(dtype, device):
    frames = list(cone_trace(dtype))
    model, engine, initial, _ = frames[0]
    if device == 'sim':
        model.opt.iterations, model.opt.ls_iterations = 4, 5
        engine = loader.put_model(model).cast(dtype)
    engine, data = prepare(engine, initial)
    entries, outputs = [], []
    for _, _, driver, _ in frames:
        entry = data.replace(qfrc_applied=driver.qfrc_applied)
        data = _run(engine, entry, device)
        entries.append(entry)
        outputs.append(data)
    _history(model, engine, entries, outputs)


@pytest.mark.parametrize('dtype,device', [(np.float64, 'reference'), (np.float32, 'reference'),
                                          pytest.param(np.float32, 'sim', marks=pytest.mark.simulator)])
@pytest.mark.parametrize('offset', [0., 1e-10])
def test_capped(dtype, device, offset):
    model, _, initial, _ = next(cone_trace(dtype, capped=True, offset=offset))
    model.opt.iterations, model.opt.ls_iterations = 2, 4
    engine, entry = prepare(loader.put_model(model).cast(dtype), initial)
    data = _run(engine, entry, device)
    ledger, ratio = check_cone_step(model, engine, entry, data)
    pair, = ledger
    assert ledger[pair][1][2] > 0
    if dtype == np.float64:
        assert pair == (0, 2 if offset else 1)
    else:
        assert pair in {(0, 1), (0, 2)}


@pytest.mark.parametrize('level', ['reference', pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_cg(level, monkeypatch, tmp_path):
    model, _, initial, _ = next(cone_trace(np.float32))
    model.opt.solver = mujoco.mjtSolver.mjSOL_CG
    model.opt.iterations, model.opt.ls_iterations, model.opt.tolerance = 1, 3, 0
    engine, entry = prepare(loader.put_model(model).cast(np.float32), initial)
    if level == 'trn2':
        calls = _compiled(monkeypatch, tmp_path)
        data = _run(engine, entry, 'sim')
        assert {'assemble', 'cg_start', 'cg_iteration', 'scatter'} <= set(calls)
    else:
        data = _run(engine, entry, 'reference' if level == 'reference' else 'sim')
    if level != 'reference':
        _compare_solve(engine, entry, data, 'solve_cg@training')
    source, mapping = _source(model, entry, data)
    assert len(mapping) == 2 and data.solver_niter[0] == 1
    slots = sorted(mapping, key=mapping.get)
    forces = data.efc_force.reshape(2, 3)[slots].ravel()
    checks = metrics.check_solve(model, source, 'solve_cg@training', TABLE, 'float32', qacc=data.qacc[0],
                                 efc_force=forces, qfrc_constraint=data.qfrc_constraint[0])
    assert len(checks) == 3 and all(check.ok for check in checks), [check.line() for check in checks]
    source.qacc[:] = data.qacc[0]
    mujoco.mj_Euler(model, source)
    fields = ('qpos', 'qvel', 'qacc_warmstart', 'time')
    testing.assert_fields({name: getattr(data, name)[0] for name in fields},
                          {name: getattr(source, name) for name in fields}, 'integrate_euler', dtype=data.dtype)


def test_public_reset_and_forward():
    model, engine, initial, _ = next(cone_trace(np.float64))
    sim = FrictionConeSim(model, 2, dtype=np.float64)
    sim.reset(qpos=initial.qpos.repeat(2, 0), qvel=initial.qvel.repeat(2, 0))
    sim.step()
    sim.reset([1], qpos=initial.qpos, qvel=initial.qvel)
    before = sim.read('qpos', 'qvel', 'time', 'qacc_warmstart')
    sim.forward()
    for name, value in sim.read(*before).items():
        np.testing.assert_array_equal(value, before[name])
    layout = make_constraint_layout(engine)
    for name, value in sim.read('efc_id', 'efc_type').items():
        np.testing.assert_array_equal(value, np.broadcast_to(getattr(layout, name), value.shape))
    sim.step()
    np.testing.assert_array_equal(sim.read('time')['time'], model.opt.timestep * np.array([2, 1]))
    check_cone_step(model, engine, initial, _single(sim._data, 1))


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_constraint_disabled(device):
    model, _, initial, _ = next(cone_trace(np.float32))
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
    sim = FrictionConeSim(model, device=device)
    sim.reset(qpos=initial.qpos, qvel=initial.qvel)
    sim.step()
    assert 'cone_step' not in {step['segment'] for step in launcher.last_run()['steps']}
    fields = sim.read('qacc', 'qacc_smooth', 'qfrc_constraint', 'qacc_warmstart')
    np.testing.assert_array_equal(fields['qacc'], fields['qacc_smooth'])
    np.testing.assert_array_equal(fields['qacc_warmstart'], fields['qacc'])
    np.testing.assert_array_equal(fields['qfrc_constraint'], 0)
