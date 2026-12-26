"""Check each second-step contact wrench at the CG → Euler handoff."""

from itertools import permutations

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.contact.core.contact_force import contact_force
from tests.support.cases.cases import rebuild
from tests.runtime.test_boxstack_cg_step import CG, RECIPE, TABLE, metrics, mjref, runner
from tests.runtime.test_boxstack_trajectory import SEGMENTS


@pytest.fixture(scope='module', params=[np.float64, np.float32], ids=['float64', 'float32'])
def handoff(request):
    dtype = request.param
    original, initial = rebuild(RECIPE)
    mjm = mjref.with_options(original, CG.variants['validation'])
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    reference = runner.state_only(mjm, initial)
    if dtype == np.float32:
        mjref.round_data_f32(reference)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [reference], model, dtype)
    solved = []
    for _ in range(2):
        for segment in SEGMENTS:
            data = run_segment(model, data, segment, device='reference')
            if segment == 'solve_cg':
                solved.append(data)
    first, current = solved
    mujoco.mj_step(mjm, reference)
    mujoco.mj_forward(mjm, reference)
    assert not reference.warning.number.any()
    wrenches = np.empty((reference.ncon, 6))
    for index in range(reference.ncon):
        mujoco.mj_contactForce(mjm, reference, index, wrenches[index])

    address = make_constraint_layout(model).contact_efc_address
    slots = np.flatnonzero(current.contact_cand[0] >= 0)
    assert len(slots) and (address[slots] >= 0).all() and current.efc_active[0, address[slots]].all()
    indices = np.flatnonzero(reference.contact.efc_address >= 0)
    assert len(indices) == len(slots)
    groups = []
    for pair in np.unique(current.contact_geom[0, slots], axis=0):
        numpy_refs = slots[(current.contact_geom[0, slots] == pair).all(axis=1)]
        refs = indices[(reference.contact.geom[indices] == pair).all(axis=1)]
        assert len(numpy_refs) == len(refs)
        assignments = []
        for order in permutations(refs):
            ordered = list(order)
            for field in ('pos', 'dist', 'frame'):
                actual = getattr(current, 'contact_' + field)[0, numpy_refs]
                expected = getattr(reference.contact, field)[ordered].reshape(actual.shape)
                limits = TABLE.lookup('contact_assemble', 'contact_' + field, current.dtype.name)
                if not metrics.check_array(field, actual, expected, *limits, dtype).ok:
                    break
            else:
                assignments.append(ordered)
        assert assignments, f'no matching second-step records for {pair}'
        if dtype == np.float64:
            positions = current.contact_pos[0, numpy_refs]
            assignments = [min(assignments, key=lambda order: np.linalg.norm(
                positions - reference.contact.pos[order], axis=-1).sum())]
        groups.append((numpy_refs, assignments))
    mujoco.mj_Euler(mjm, reference)
    assert not reference.warning.number.any()
    return model, first, current, wrenches, groups


@pytest.mark.parametrize('stale', [False, True], ids=['current-force', 'first-force'])
def test_second_contact_force(handoff, stale):
    model, first, current, expected, groups = handoff
    entry = current.replace(efc_force=first.efc_force) if stale else current
    actual = contact_force(model, entry)[0]
    limits = TABLE.lookup('solve_cg@validation', 'efc_force', current.dtype.name)
    rejected = []
    for slots, assignments in groups:
        checks = [metrics.check_array('contact_force', actual[slots], expected[order], *limits, current.dtype)
                  for order in assignments]
        assert all(check.n == 6 * len(slots) and np.isfinite(check.err) for check in checks)
        if not any(check.ok for check in checks):
            rejected.append(min(checks, key=lambda check: check.err).line())
    if stale:
        assert rejected, 'first-step row forces passed for every second-step contact'
    else:
        assert not rejected, rejected
