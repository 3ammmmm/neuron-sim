"""Check the public CG exit on the first active boxstack step, including the XML budget."""

import subprocess
from copy import copy
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.runtime import launcher, layout_constraint, loader
from tests.support import fixtures as testing
from tests.runtime.test_launcher_behaviour import CG, RECIPE, _before_constraint, metrics, mjref
from tests.runtime.test_layout_constraint_cases import diagnostic_results, kernel_compare
from tests.constraint.core.test_efc_jac import compile_program


def compiled_launch(leaf, args, folder, record_property):
    """Replay the scheduled BIR with fresh ports on repeat launches."""
    from nki import _config

    if not folder.exists():
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=hbm_usage'):
            values, _, counts = compile_program(leaf, args, folder)
        record_property(leaf.segment, str((leaf.sbuf_peak, leaf.instructions, counts)))
        return values
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    for index, value in enumerate(args):
        np.save(work / f'arg{index}.npy', value)
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(leaf.output_names))]
    for output in outputs:
        output.unlink()
    compiler = Path(find_spec('neuronxcc').origin).parent
    subprocess.run([compiler / 'starfish/bin/walrus_driver', '-i', program, '--pass=bir_sim',
                    '--enable-birsim=true', '--mem-mode=physical', '--enable-check-outputs=false',
                    f'--program-dir={folder}', f'--act-root-json={compiler}/pwp/pwp_bin_trainium/act_info.json',
                    f'--dve-root-json={compiler}/dve/dve_bin_gen3/dve_info.json'], cwd=work, check=True)
    return tuple(np.load(output) for output in outputs)


@pytest.fixture(scope='module')
def snapshots():
    model, original = _before_constraint('training', 0.)
    _, loaded = _before_constraint('training', -10.)
    return model, (original, loaded)


@pytest.mark.parametrize('level', [pytest.param('float32', marks=pytest.mark.simulator),
                                   pytest.param('kernel', marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize(('budget', 'nenv'), [(1, 129), (2, 7), (None, 1)], ids=['one', 'two', 'xml'])
def test_first_exit(snapshots, budget, nenv, level, tmp_path, monkeypatch, record_property):
    from neuron_sim.runtime import conv as _conv

    base, snapshots = snapshots
    native = testing.model(RECIPE.xml).opt
    options = {'iterations': budget} if budget is not None else {
        'iterations': native.iterations, 'tolerance': native.tolerance}
    mjm = mjref.round_model_f32(mjref.with_options(base, options))
    mode = 'training' if mjm.opt.tolerance == 0 else 'validation'
    sources = [copy(snapshot) for snapshot in snapshots[:nenv]]
    for source in sources:
        mjref.round_data_f32(source)
        mjref.scrub(source, CG.scrub)
        source.solver_niter[:] = 0
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, [sources[index % len(sources)] for index in range(nenv)], model, np.float32)
    numpy_ref = launcher.run_segment(model, data, CG.name, device='reference')
    launches = []
    simulate = _conv.Kernel.simulate_batch

    def launch(leaf, *args):
        if level == 'kernel':
            values = compiled_launch(leaf, args, tmp_path / leaf.segment, record_property)
        else:
            values = simulate(leaf, *args)
        launches.append(leaf.segment)
        return values

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)
    with kernel_compare.SimWatch(Path(__file__).resolve().parents[2]) as watch:
        result = launcher.run_segment(model, data, CG.name, device='sim')
    assert not watch.reference_hits, watch.reference_hits
    if level == 'float32':
        verdict = watch.verdict()
        assert all(row.ok for row in verdict), [row.line() for row in verdict]
        assert watch.sim_calls == len(launches)
    else:
        assert watch.sim_calls == 0
    assert launches.count('cg_start') == (nenv + 127) // 128
    assert launches.count('cg_iteration') == launches.count('cg_start') * mjm.opt.iterations
    record_property('solver_niter', str(np.unique(result.solver_niter)))
    tols = metrics.Tolerances.load()
    exported, baseline = (loader.get_data(model, item) for item in (result, numpy_ref))
    for index, source in enumerate(sources):
        slots = layout_constraint._destinations(mjm, source, model, layout_constraint.make_constraint_layout(model))
        np.testing.assert_array_equal(np.sort(slots), np.flatnonzero(data.efc_active[index]))
        rows = np.arange(source.nefc)

        def check(ref_model, env, source=source, slots=slots, rows=rows):
            return metrics.check_solve(ref_model, source, f'{CG.name}@{mode}', tols, level, model='boxstack',
                                       rows=rows, qacc=result.qacc[env], efc_force=result.efc_force[env, slots],
                                       qfrc_constraint=result.qfrc_constraint[env])

        for env in range(index, nenv, len(sources)):
            checks = check(mjm, env)
            assert len(checks) == 3 and all(row.ok for row in checks), [row.line() for row in checks]
        record_property(f'exit_{index}', str([(row.field, row.err, row.tol) for row in checks]))
        if budget == 1:
            stale = check(mjref.with_options(mjm, {'iterations': 2}), index)
            assert any(not row.ok for row in stale if row.field in ('solve:qacc', 'solve:efc_force'))
        diagnostics = diagnostic_results(mjm, source, 'boxstack', mode,
                                         {key: value[index:index+1] for key, value in exported.items()},
                                         {key: value[index:index+1] for key, value in baseline.items()}, level, tols)
        assert all(row.ok for row in diagnostics), [row.line() for row in diagnostics]
