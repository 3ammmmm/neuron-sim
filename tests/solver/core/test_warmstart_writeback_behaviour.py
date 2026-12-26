"""Follow the first boxstack CG exit through the warm-start writeback to the next CG start tile."""

import subprocess
from contextlib import nullcontext
from copy import copy, deepcopy
from importlib.util import find_spec
from inspect import signature
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.runtime import launcher, layout_constraint, loader
from tests.support import fixtures as testing
from neuron_sim.solver.cg.solve_cg.static import BINDING
from tests.support.cases.cases import rebuild
from tests.runtime.test_launcher_behaviour import CG, RECIPE, metrics, mjref
from tests.constraint.core.test_efc_jac import compile_program


def _inputs(nenv):
    mjm, initial = rebuild(RECIPE)
    variant = copy(initial)
    variant.qfrc_applied[0] += 1
    starts = [initial, variant]
    following = testing.staged(mjm, starts, 'mj_step')
    stages = ('mj_step1', 'mj_fwdActuation', 'mj_fwdAcceleration')
    first, second = (testing.staged(mjm, states, *stages) for states in (starts, following))
    for state in (*first, *second):
        assert state.nefc > 0 and not state.warning.number.any()
        mjref.round_data_f32(state)
    mjm = mjref.with_options(mjm, CG.variants['training'])
    model = loader.put_model(mjm).cast(np.float32)
    order = (np.arange(nenv) + (nenv > 128)) % 2

    def pack(states):
        return loader.put_data(mjm, [states[index] for index in order], model, np.float32)

    return mjm, model, pack(first), pack(second), [second[index] for index in order]


def _check_exit(mjm, model, sources, warm, result, level):
    layout = layout_constraint.make_constraint_layout(model)
    tols = metrics.Tolerances.load()
    largest = {}
    for env, source in enumerate(sources):
        reference = copy(source)
        reference.qacc_warmstart[:] = warm[env]
        slots = layout_constraint._destinations(mjm, reference, model, layout)
        assert slots.shape == (source.nefc,) and (slots >= 0).all()
        rows = metrics.check_solve(mjm, reference, 'solve_cg@training', tols, level, model='boxstack',
                                   qacc=result.qacc[env], efc_force=result.efc_force[env, slots],
                                   qfrc_constraint=result.qfrc_constraint[env])
        assert len(rows) == 3 and all(row.ok for row in rows), [row.line() for row in rows]
        for row in rows:
            largest[row.field] = max(largest.get(row.field, 0.), row.err)
    return largest


def _compiled_launch(leaf, args, folder):
    """Compile once per leaf; run its lowered program anew on every subsequent batch."""
    from nki import _config
    work = folder / 'sg00'
    if not folder.exists():
        with _config.neuron_cc_flags('--internal-print-after=hbm_usage'):
            outputs, _, _ = compile_program(leaf, args, folder)
        return outputs

    params = tuple(signature(leaf.function).parameters)[:len(args)]
    for name, array in zip(params, args, strict=True):
        np.save(work / f'{name}.npy', array)
    result_files = [work / f'value_output_{index}-birsim.npy'
                    for index in range(len(leaf.output_names or leaf.writes))]
    for path in result_files:
        path.unlink()
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
    subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                    '--enable-check-outputs=false', f'--program-dir={folder}',
                    f'--act-root-json={(work / "act_info.json").resolve()}'], cwd=work, check=True)
    return tuple(np.load(path) for path in result_files)


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('level', [pytest.param('float32', marks=pytest.mark.simulator),
                                   pytest.param('kernel', marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_second_cg_entry(nenv, level, tmp_path, monkeypatch, record_property):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.core import warmstart_writeback
    mjm, model, first, second, sources = _inputs(nenv)
    baseline = deepcopy(second)
    simulate = _conv.Kernel.simulate_batch
    captures = []

    def observe(leaf, *args):
        if leaf.segment == 'cg_start':
            captures.append({key: arg.copy() for key, arg in zip(leaf.input_names, args, strict=True)})
        if level == 'kernel':
            return _compiled_launch(leaf, args, tmp_path / leaf.segment)
        return simulate(leaf, *args)

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', observe)

    def solve(data, expected, warm):
        captures.clear()
        with _testing.simulator_only() if level == 'float32' else nullcontext():
            result = launcher.run_segment(model, data, 'solve_cg', device='sim')
        assert len(captures) == (nenv + 127) // 128
        assert set(captures[0]) == set(BINDING.reads) - {'flags', 'overflow_count'}
        physical = {}
        for key in captures[0]:
            target = warm if key == 'qacc_warmstart' else getattr(expected, key)
            physical[key] = np.concatenate([batch[key].reshape(128, *target.shape[1:]) for batch in captures])[:nenv]
            if key == 'efc_active':
                target = target.astype(np.int32)
            np.testing.assert_array_equal(physical[key], target, err_msg=key, strict=True)
        return result, physical['qacc_warmstart']

    old = first.qacc_warmstart.copy()
    returned, _ = solve(first, deepcopy(first), old)
    fresh = returned.qacc.copy()
    assert np.isfinite(fresh).all() and (fresh != old).any(axis=1).all()
    assert (fresh != baseline.qacc_warmstart).any(axis=1).all()
    if nenv > 1:
        assert (fresh[0] != fresh[1]).any()
    snapshot = warmstart_writeback.build(model).simulate(returned).qacc_warmstart
    chained, _ = solve(second.replace(qacc_warmstart=snapshot), baseline, fresh)
    record_property('fresh_exit', str(_check_exit(mjm, model, sources, fresh, chained, level)))
    replay, _ = solve(deepcopy(baseline).replace(qacc_warmstart=fresh.copy()), baseline, fresh)
    for key in ('qacc', 'efc_force', 'qfrc_constraint', 'flags', 'overflow_count'):
        np.testing.assert_array_equal(getattr(chained, key), getattr(replay, key), strict=True, err_msg=key)

    stale, observed = solve(baseline.replace(qacc_warmstart=old.copy()), baseline, old)
    for previous, current in zip(observed, fresh, strict=True):
        with pytest.raises(AssertionError):
            np.testing.assert_array_equal(previous, current, strict=True)
    record_property('stale_exit', str(_check_exit(mjm, model, sources, old, stale, level)))
