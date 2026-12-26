"""Run the resident plan's actual binding and commit loop with simulator-backed tensor handles."""

from dataclasses import replace
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import flags, launcher, layout_constraint, loader
from neuron_sim.io.usd.usd_step_extension import compile_usd, load_usd
from neuron_sim.primitives.support.static import mass_indices
from tests.io.usd.test_usd_step_extension_behaviour import BASE, LIMITED, SLIDER
from tests.runtime.test_layout_constraint_cases import CG, compile_program, diagnostic_results, metrics, mjref


def problem(count, budget, case):
    scene = BASE + (SLIDER if case == 'free' else LIMITED)
    model = load_usd(scene, nenv=count, device='sim')._model
    mjm = compile_usd(scene)
    mjm.opt.iterations = budget
    mjm.opt.tolerance = 0 if case == 'training' else 1e-5
    if case == 'disabled':
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_WARMSTART
    model = replace(model, opt=replace(model.opt, iterations=budget, tolerance=mjm.opt.tolerance,
                                       disableflags=mjm.opt.disableflags))
    positions = [(0., 0.), (.1, -.3), (.45, -.3), (.1, .1), (.45, -1.1), (0., -.3)]
    sources = []
    for index, position in enumerate(positions):
        source = mujoco.MjData(mjm)
        source.qpos[:] = position[:model.nv]
        mujoco.mj_step1(mjm, source)
        mujoco.mj_fwdActuation(mjm, source)
        mujoco.mj_fwdAcceleration(mjm, source)
        source.qacc_warmstart[:] = (10., -40.)[:model.nv] if index == 0 else 1000.
        mjref.round_data_f32(source)
        mjref.scrub(source, CG.scrub)
        sources.append(source)
    batch = [sources[index % len(sources)] for index in range(count)]
    data = loader.put_data(mjm, batch, model, np.float32)
    data = data.replace(flags=np.arange(count, dtype=np.int32) + 8,
                        overflow_count=np.full_like(data.overflow_count, 11))
    return mjm, batch, model, data


def tensor(array):
    return SimpleNamespace(tensor_ref=array, shape=array.shape, dtype=array.dtype)


def execute(model, data, backend, tmp_path, monkeypatch, repeat=False, plan=None):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg
    from neuron_sim.solver.cg import solve_cg_resident_plan
    from neuron_sim.runtime import resident_plan as resident

    def forbidden(*args):
        pytest.fail('host LocalPlan or late allocation')

    monkeypatch.setattr(solve_cg, '_launch', forbidden)
    if plan is None:
        plan = solve_cg_resident_plan.build(model)
    state = _device.DeviceData(data.nenv, data.dtype, {}, {}, {})
    for name in plan.inputs.keys() | plan.outputs.keys():
        array = getattr(data, name)
        state.fields[name] = array.shape[1:], array.dtype
        state.tensors[name] = []
        for offset in range(0, data.nenv, 128):
            indices = np.arange(offset, offset + 128)
            physical = array[np.where(indices < data.nenv, indices, 0)].astype(_device._physical_dtype(array.dtype))
            state.tensors[name].append(tensor(physical))

    trace = []

    def launch(kernel, inputs, outputs):
        args = tuple(inputs[port].reshape(shape) for port, shape in zip(kernel.input_names, kernel.shapes, strict=True))
        if backend == 'nki':
            with _testing.simulator_only():
                result = kernel.simulate_batch(*args)
        else:
            folder = tmp_path / str(len(trace))
            folder.mkdir()
            result, _, counts = compile_program(kernel, args, folder)
        for port, value in zip(kernel.output_names, result, strict=True):
            target = outputs[port]
            assert target.dtype == value.dtype and value.shape[0] == 128
            np.copyto(target, value.reshape(target.shape))
        trace.append({name: value.copy() for name, value in outputs.items()})

    def prepare(step, specs):
        return SimpleNamespace(model_ref=step.kernel), {key: key for key in step.inputs}, {
            key: key for key in step.outputs}

    monkeypatch.setattr(_device, '_runtime', lambda: (None, SimpleNamespace(execute=launch)))
    monkeypatch.setattr(resident, '_compile', prepare)
    monkeypatch.setattr(resident, '_allocate', lambda name, spec: tensor(np.empty((128, *spec.shape), spec.dtype)))
    bound = resident.bind(model, state, plan)
    monkeypatch.setattr(resident, '_allocate', forbidden)
    program = bound.program
    assert len(bound.storage) == len(set(program.slots.values()))
    if model.opt.iterations >= 3 and data.efc_active.shape[1]:
        assert len(bound.storage) < len(program.slots)
    private = {slot: tuple(map(id, storage)) for slot, storage in bound.storage.items() if slot.startswith('$')}
    for run in range(1 + repeat):
        launches = bound.run()
        assert len(launches) == len(plan.steps) * bound.batches
        assert all(tuple(map(id, bound.storage[slot])) == handles for slot, handles in private.items())
        if run == 0:
            result = data.replace(**{name: np.concatenate([item.tensor_ref for item in state.tensors[name]])[:data.nenv]
                                     for name in program.commits})
        else:
            for name in ('qacc', 'qfrc_constraint', 'efc_force'):
                again = np.concatenate([item.tensor_ref for item in state.tensors[name]])[:data.nenv]
                np.testing.assert_array_equal(again, getattr(result, name))
    stages = []
    for offset in range(0, len(launches), bound.batches):
        batches = trace[offset:offset + bound.batches]
        stages.append({name: np.concatenate([item[name] for item in batches])[:data.nenv] for name in batches[0]})
    return result, stages, program


def check_diagnostics(model, data, got, trace):
    failed = np.zeros(data.nenv, bool)
    if model.opt.tolerance and data.efc_active.shape[1]:
        if not model.opt.iterations:
            failed = data.efc_active.any(axis=1)
        else:
            last = trace[model.opt.iterations]
            mass = data.M[:, mass_indices(model)[2]].sum(axis=1, dtype=float)
            grad = np.linalg.norm(last['grad'].astype(float), axis=1) / mass
            gain = last['improvement'] / mass
            stop = (grad < model.opt.tolerance) | ((gain > 0) & (gain < model.opt.tolerance))
            failed = last['committed'].astype(bool) & ~stop
    counts = data.overflow_count.copy()
    counts[:, flags.counter_index('solver_not_converged')] += failed
    expected = data.flags | (failed.astype(np.int32) << flags.bit('SOLVER_NOT_CONVERGED'))
    np.testing.assert_array_equal(got.flags, expected)
    np.testing.assert_array_equal(got.overflow_count, counts)


@pytest.mark.simulator
@pytest.mark.parametrize('backend', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count,budget', [
    ('free', 1, 3), ('zero', 7, 0), ('disabled', 7, 0), ('training', 129, 2),
    ('capped', 7, 1), ('mixed', 128, 4), ('mixed', 1024, 3),
])
def test_resident(backend, case, count, budget, tmp_path, monkeypatch):
    mjm, sources, model, data = problem(count, budget, case)
    numpy_ref = launcher.run_segment(model, data, 'solve_cg', device='reference')
    got, trace, program = execute(model, data, backend, tmp_path, monkeypatch, count == 128)
    mode = 'training' if case == 'training' else 'validation'
    key = 'solve_cg@' + mode
    tier = 'kernel' if backend == 'trn2' else 'float32'
    tols = metrics.Tolerances.load()
    exported, reference = loader.get_data(model, got), loader.get_data(model, numpy_ref)
    layout = layout_constraint.make_constraint_layout(model)
    worst = {}
    for lane, source in enumerate(sources):
        slots = layout_constraint._destinations(mjm, source, model, layout)
        assert (slots >= 0).all()
        np.testing.assert_array_equal(np.flatnonzero(data.efc_active[lane]), np.sort(slots))
        force = got.efc_force[lane]
        np.testing.assert_array_equal(force[~data.efc_active[lane].astype(bool)], 0.)

        checks = metrics.check_solve(mjm, source, key, tols, tier, qacc=got.qacc[lane], efc_force=force[slots],
                                     qfrc_constraint=got.qfrc_constraint[lane])
        assert len(checks) == 3
        if lane < 6:
            checks += diagnostic_results(mjm, source, '*', mode,
                                         {name: value[lane:lane+1] for name, value in exported.items()},
                                         {name: value[lane:lane+1] for name, value in reference.items()}, tier, tols)
        if lane < 6 and budget and source.nefc:
            start, first = trace[:2]
            checks += metrics.check_cg_direction(mjm, source, start['qacc'][lane], None, None, None, 0.,
                                                key, tols, tier, search=first['direction'][lane])
            if budget > 1 and first['committed'][lane]:
                checks += metrics.check_cg_direction(
                    mjm, source, start['qacc'][lane], first['direction'][lane], start['grad'][lane],
                    first['Mgradold'][lane], first['alpha'][lane], key, tols, tier, search=trace[2]['direction'][lane],
                    grad=first['grad'][lane], Ma0=start['Ma'][lane], Jaref0=start['Jaref'][lane, slots])
        assert all(row.ok for row in checks), (lane, [row.line() for row in checks])
        for row in checks:
            worst[row.field] = max(worst.get(row.field, 0.), row.err)
    assert np.all((got.solver_niter >= 0) & (got.solver_niter <= budget))
    check_diagnostics(model, data, got, trace)
    if case == 'free':
        assert len(trace) == 1 and got.efc_force.size == 0
        np.testing.assert_array_equal(got.qacc, data.qacc_smooth)
        return
    expected = data.qacc_smooth.copy()
    if case != 'disabled':
        expected[::6] = data.qacc_warmstart[::6]
    np.testing.assert_array_equal(trace[0]['qacc'], expected)
    if not budget:
        np.testing.assert_array_equal(got.qacc, expected)
        np.testing.assert_array_equal(got.solver_niter, 0)
    for index in range(1, budget + 1):
        previous, step = program.steps[index - 1:index + 1]
        assert step.inputs['entry_active'] == previous.outputs['entry_active' if index == 1 else 'next_active']
        for port in ('gradold', 'Mgradold', 'searchold'):
            assert step.inputs[port] == previous.outputs['history' if index == 1 else port]
        assert step.inputs['rounds'] == previous.outputs['solver_niter' if index == 1 else 'rounds']
        np.testing.assert_array_equal(trace[index]['rounds'], index)
        frozen = ~trace[index]['committed'].astype(bool)
        for name in ('qacc', 'efc_force', 'qfrc_constraint', 'solver_niter'):
            np.testing.assert_array_equal(trace[index][name][frozen], trace[index - 1][name][frozen])
    if budget:
        np.testing.assert_array_equal(trace[budget]['next_active'], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('backend', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('fault', ['warmstart', 'exit', 'rows', 'residual', 'direction'])
def test_fault(backend, fault, tmp_path, monkeypatch):
    from neuron_sim.solver.cg import solve_cg_resident_plan

    mjm, sources, model, data = problem(7, int(fault == 'direction'), 'mixed')
    plan = solve_cg_resident_plan.build(model)
    start, *rest = plan.steps
    if fault == 'warmstart':
        start = replace(start, inputs=dict(start.inputs, qacc_warmstart='qacc_smooth'))
    elif fault == 'exit':
        rest[-1] = replace(rest[-1], inputs=dict(rest[-1].inputs, entry_active=start.outputs['solver_niter']))
    elif fault == 'residual':
        start = replace(start, inputs=dict(start.inputs, efc_aref='efc_D'))
    elif fault == 'direction':
        rest[0] = replace(rest[0], inputs=dict(rest[0].inputs, grad=start.outputs['history']))
    broken = replace(plan, steps=(start, *rest))
    got, trace, _ = execute(model, data, backend, tmp_path, monkeypatch, plan=broken)
    tier = 'kernel' if backend == 'trn2' else 'float32'
    key, tols = 'solve_cg@validation', metrics.Tolerances.load()
    if fault == 'exit':
        with pytest.raises(AssertionError, match='Arrays are not equal'):
            check_diagnostics(model, data, got, trace)
    elif fault == 'direction':
        checks = metrics.check_cg_direction(mjm, sources[0], trace[0]['qacc'][0], None, None, None, 0.,
                                            key, tols, tier, search=trace[1]['direction'][0])
        assert any(not row.ok for row in checks)
    else:
        slots = layout_constraint._destinations(mjm, sources[0], model, layout_constraint.make_constraint_layout(model))
        if fault == 'rows':
            slots = slots[::-1]
        checks = metrics.check_solve(mjm, sources[0], key, tols, tier, qacc=got.qacc[0],
                                     efc_force=got.efc_force[0, slots], qfrc_constraint=got.qfrc_constraint[0])
        assert any(not row.ok for row in checks)
