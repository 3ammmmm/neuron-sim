"""Rebuildable capsule/box exchange input; no host contact import or constraint rows."""

from dataclasses import dataclass

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.slots.uncapped_contact_slots import slot_of_candidate
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.broadphase import reference as broadphase
from neuron_sim.contact.convex_ccd.narrowphase_capsule_convex import reference as narrowphase_capsule_convex
from neuron_sim.types import Data, Model

SEGMENT = 'narrowphase_capsule_box'
FIELDS = ('dist', 'pos', 'frame')


@dataclass
class Witness:
    mjm: mujoco.MjModel
    source: mujoco.MjData
    model: Model
    candidates: Data
    candidate_at_slot: np.ndarray
    row_at_slot: np.ndarray


def build_witness(dtype, tied=False):
    """Return collision inputs and independent uncapped tables in original C row order."""
    from tests.support.mujoco_reference import mjref

    mjm = testing.model('primitives')
    capsule, box = (mjm.geom(name).id for name in ('capsule0', 'box0'))
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    source = mujoco.MjData(mjm)
    capsule_pose = [.10, .08, 2.16, 1, 0, 0, 0] if tied else [.035, 0, 2.10, .5, .5, .5, .5]
    for geom, free_pose in ((capsule, capsule_pose), (box, [0, 0, 2, 1, 0, 0, 0])):
        start = mjm.jnt_qposadr[mjm.body_jntadr[mjm.geom_bodyid[geom]]]
        source.qpos[start:start + 7] = free_pose
    source.qpos[:] = source.qpos.astype(dtype)
    mujoco.mj_kinematics(mjm, source)
    source.geom_xpos[:] = source.geom_xpos.astype(dtype)
    source.geom_xmat[:] = source.geom_xmat.astype(dtype)
    mujoco.mj_collision(mjm, source)
    assert source.ncon == 2 and np.all(source.contact.geom == (capsule, box))
    assert np.all(source.contact.dist < source.contact.includemargin)

    model = loader.put_model(mjm)
    inputs = loader.make_data(model, 1, dtype).replace(geom_xpos=source.geom_xpos[None].astype(dtype),
                                                      geom_xmat=source.geom_xmat.reshape(1, -1, 3, 3).astype(dtype))
    result = narrowphase_capsule_convex.run(model, broadphase.run(model, inputs))
    layout = make_contact_layout(model)
    dim = source.contact.dim[0]
    ((_, first, count),) = layout.candidates[capsule, box, dim]
    group = sorted(candidate for (*_, group_dim), entries in layout.candidates.items() if group_dim == dim
                   for _, start, width in entries for candidate in range(start, start + width))
    slots = np.flatnonzero(layout.contact_dim == dim)
    assert len(slots) == len(group) and group.index(first) > 0
    assert count == source.ncon
    candidate_at_slot = np.full(layout.ncon_max, -1)
    row_at_slot = np.full(layout.ncon_max, -1)
    for slot, candidate in zip(slots, group, strict=True):
        if first <= candidate < first + count:
            candidate_at_slot[slot] = candidate
            row_at_slot[slot] = candidate - first
    return Witness(mjm, source, model, result, candidate_at_slot, row_at_slot)


def _check_claims(witness, slots, rows, tied=False):
    result = witness.candidates
    contact = witness.source.contact
    np.testing.assert_array_equal(np.sort(rows), np.arange(contact.dist.size))
    np.testing.assert_array_equal(result.contact_cand[0], witness.candidate_at_slot)
    candidates = witness.candidate_at_slot[slots]
    assert np.all(candidates >= 0) and len(np.unique(candidates)) == len(rows)
    got = {'contact_' + field: getattr(result, 'cand_' + field)[0, candidates] for field in FIELDS}
    want = {'contact_' + field: getattr(contact, field)[rows].reshape(got['contact_' + field].shape)
            for field in FIELDS}
    testing.assert_fields(got, want, SEGMENT, dtype=result.cand_dist.dtype)
    if not tied:
        np.testing.assert_array_equal(witness.row_at_slot[slots], rows)


@pytest.mark.parametrize(('dtype', 'tied'), [(np.float64, False), (np.float32, False), (np.float32, True)])
@pytest.mark.parametrize('reverse', [False, True], ids=['original', 'reversed'])
def test_candidate_identity(dtype, tied, reverse):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    witness = build_witness(dtype, tied)
    records = mjref.contacts(witness.mjm, witness.source)
    assert np.array_equal(*records['pos']) == tied
    if tied:
        assert all(np.array_equal(*records[field]) for field in FIELDS)
    order = np.array([1, 0] if reverse else [0, 1])
    records = {field: values[order] for field, values in records.items()}
    result = witness.candidates
    layout = make_contact_layout(witness.model)
    family = next(group for group in layout.families if group.name == 'capsule_convex')
    params = make_contact_params(witness.model.cast(dtype))
    got = {'contact_' + field: getattr(result, 'cand_' + field)[:, family.slots] for field in FIELDS}
    got['contact_geom'] = params.geom[None, family.slots]
    got['contact_includemargin'] = params.includemargin[None, family.slots].astype(dtype)
    match = metrics.match_contacts(witness.mjm, [records], got, SEGMENT, metrics.Tolerances.load(),
                                   np.dtype(dtype).name, dtype)
    assert all(check.ok for check in match.results), [check.line() for check in match.results if not check.ok]
    offsets, indices = zip(*match.slot_to_mj[0].items(), strict=True)
    dim = records['dim'][0]
    group = np.flatnonzero(params.dim == dim)
    positions = group.searchsorted(family.slots.start + np.asarray(offsets))
    slots = [slot_of_candidate(layout, dim, position) for position in positions]
    _check_claims(witness, slots, order[list(indices)], tied)


@pytest.mark.parametrize('fault', ['reuse_first', 'swap_points', 'pack_slots'])
def test_reject_wrong_claims(fault):
    witness = build_witness(np.float32)
    slots = np.flatnonzero(witness.row_at_slot >= 0)
    rows = witness.row_at_slot[slots]
    assert not np.array_equal(*witness.source.contact.pos)
    if fault == 'reuse_first':
        rows[:] = rows[0]
    elif fault == 'swap_points':
        rows = rows[::-1]
    else:
        layout = make_contact_layout(witness.model)
        slots = [slot_of_candidate(layout, witness.source.contact.dim[row], rank) for rank, row in enumerate(rows)]
    with pytest.raises(AssertionError, match='contact_pos' if fault == 'swap_points' else None):
        _check_claims(witness, slots, rows)
