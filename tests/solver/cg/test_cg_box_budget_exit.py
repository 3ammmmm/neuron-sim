"""Check both budgets against independent CG solves of each rounded snapshot.
"""

from copy import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout_constraint, loader
from tests.solver.cg.test_solve_cg_behaviour import FIELDS, KEY
from tests.solver.cg.test_cg_round_handoff_behaviour import launch
from tests.runtime.test_launcher_behaviour import CG, _before_constraint, metrics, mjref


def _check_exit(ref, source, tier, tols, output, lane, slots):
    return metrics.check_solve(ref, source, KEY, tols, tier, model='boxstack',
                               qacc=output['qacc'][lane], efc_force=output['efc_force'][lane, slots],
                               qfrc_constraint=output['qfrc_constraint'][lane])


@pytest.fixture(scope='module')
def snapshots():
    sources = []
    for load in (0., -10.):
        mjm, source = _before_constraint('training', load)
        mjref.round_data_f32(source)
        mjref.scrub(source, CG.scrub)
        source.solver_niter[:] = 0
        sources.append(source)
    return mjref.round_model_f32(mjm), sources


@pytest.mark.parametrize('level', [pytest.param('simulator', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_budget_exit(snapshots, count, level, tmp_path):
    from neuron_sim.solver.cg import cg_box_budget_exit

    mjm, sources = snapshots
    tier = 'kernel' if level == 'compiled' else 'float32'
    tols = metrics.Tolerances.load()
    exits = {}
    for budget in (1, 2):
        ref = mjref.with_options(mjm, {'iterations': budget})
        model = loader.put_model(ref).cast(np.float32)
        data = loader.put_data(ref, sources, model, dtype=np.float32)
        kernel = cg_box_budget_exit.build(model, (count + 127) // 128)
        got = launch(kernel, vars(data), count, level, tmp_path / str(budget))
        exits[budget] = got
        layout = layout_constraint.make_constraint_layout(model)
        for lane, source in enumerate(sources[:count]):
            reference = copy(source)
            mujoco.mj_fwdConstraint(ref, reference)
            assert reference.solver_niter[0] == budget and not reference.warning.number.any()
            slots = layout_constraint._destinations(ref, source, model, layout)
            active = data.efc_active[lane]
            np.testing.assert_array_equal(np.sort(slots), np.flatnonzero(active))
            for name in FIELDS:
                values = got[name][lane::len(sources)]
                assert values.dtype == np.float32
                np.testing.assert_array_equal(values, np.broadcast_to(values[0], values.shape), err_msg=name)
            np.testing.assert_array_equal(got['efc_force'][lane, ~active], 0)

            projected = data.efc_J[lane, active].T @ got['efc_force'][lane, active]
            bounds = tols.for_model('boxstack').lookup(KEY, 'qfrc_constraint', tier)
            projection = metrics.check_array('qfrc_constraint', got['qfrc_constraint'][lane], projected,
                                             *bounds, np.float32)
            assert projection.ok, projection.line()
            checks = _check_exit(ref, source, tier, tols, got, lane, slots)
            assert len(checks) == 3 and all(row.ok for row in checks), [row.line() for row in checks if not row.ok]
            if budget == 2:
                stale = _check_exit(ref, source, tier, tols, exits[1], lane, slots)
                assert any(not row.ok for row in stale)


@pytest.mark.simulator
def test_nan_warmstart_starts_from_smooth(snapshots, tmp_path):
    """A NaN warm start has a NaN cost. Like the reference, the kernel then starts that lane from qacc_smooth."""
    from neuron_sim.solver.cg import cg_box_budget_exit
    from neuron_sim.solver.cg.solve_cg import reference as solve_cg

    mjm, sources = snapshots
    ref = mjref.with_options(mjm, {'iterations': 1})
    model = loader.put_model(ref).cast(np.float32)
    data = loader.put_data(ref, sources, model, dtype=np.float32)
    assert data.efc_active[1].any()
    poisoned = data.qacc_warmstart.copy()
    poisoned[1] = np.nan
    smooth = data.qacc_warmstart.copy()
    smooth[1] = data.qacc_smooth[1]

    expected = solve_cg.run(model, data.replace(qacc_warmstart=poisoned))
    baseline = solve_cg.run(model, data.replace(qacc_warmstart=smooth))
    for name in FIELDS:
        assert np.isfinite(getattr(expected, name)).all(), name
        np.testing.assert_array_equal(getattr(expected, name), getattr(baseline, name), err_msg=name)

    kernel = cg_box_budget_exit.build(model)
    got = launch(kernel, dict(vars(data), qacc_warmstart=poisoned), 2, 'simulator', tmp_path / 'nan')
    clean = launch(kernel, dict(vars(data), qacc_warmstart=smooth), 2, 'simulator', tmp_path / 'smooth')
    for name in FIELDS:
        assert np.isfinite(got[name]).all(), name
        np.testing.assert_array_equal(got[name], clean[name], err_msg=name)
