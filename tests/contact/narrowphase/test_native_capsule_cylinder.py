"""Rebuild the public native CCD failures before and after compaction."""

from itertools import permutations

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.narrowphase.narrowphase_capsule_cylinder import reference as segment
from neuron_sim.contact.narrowphase.capsule_cylinder_contacts import capsule_cylinder_contacts

SEGMENT = 'narrowphase_capsule_cylinder'
FIELDS = ('dist', 'pos', 'frame')
WITNESSES = ((0, 1, (6, 8)), (0, 127, (6, 13)), (1, 42, (6, 13)),
             (1, 44, (11, 13)), (1, 55, (11, 8)), (1, 107, (11, 8)))


@pytest.mark.parametrize('nenv', [1, 4, 7, 129])
@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_public_compare(monkeypatch, nenv, dtype):
    from tests.support.mujoco_reference import compare

    assert compare.main(['--segment', SEGMENT, '--models', 'primitives', '--seed', '0',
                         '--nenv', str(nenv), '--dtype', dtype]) == 0


def _match(values, records, dtype):
    distance, position, frame = values
    assert len(distance) == len(records['dist'])
    if not len(distance):
        return
    order = list(min(permutations(range(len(distance))), key=lambda order:
                     np.linalg.norm(position[list(order)] - records['pos'])))
    testing.assert_fields(dict(cand_dist=distance[order], cand_pos=position[order], cand_frame=frame[order]),
                          dict(cand_dist=records['dist'], cand_pos=records['pos'],
                               cand_frame=records['frame'].reshape(-1, 3, 3)),
                          SEGMENT, 'primitives', dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_missing_candidates(monkeypatch, dtype):
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference import runner
    from tests.support.mujoco_reference import segments

    xml, = mjref.model_files('primitives')
    cases = [runner.build_case(segments.get(SEGMENT), 'primitives', xml, nenv=1, seed=0, group=group,
                               first=1000 * group + env) for group, env, _ in WITNESSES]
    inputs = [case.inputs[0] for case in cases]
    mjm = cases[0].mjm_e
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, inputs, model, dtype)
    mjm.geom_size[:] = model.geom_size
    mjm.geom_rbound[:] = model.geom_rbound
    mjm.opt.ccd_tolerance = dtype(mjm.opt.ccd_tolerance)
    for env, state in enumerate(inputs):
        state.geom_xpos[:] = data.geom_xpos[env]
        state.geom_xmat[:] = data.geom_xmat[env].reshape(-1, 9)
        mujoco.mj_collision(mjm, state)

    layout = make_contact_layout(model)
    params = make_contact_params(model)
    family = next(group for group in layout.families if group.name == 'capsule_cylinder')
    outside = np.r_[0:family.slots.start, family.slots.stop:layout.ncand]
    before = {}
    for name in FIELDS:
        field = getattr(data, 'cand_' + name)
        field[:] = 1 + np.arange(field.size).reshape(field.shape)
        before[name] = field[:, outside].copy()

    candidates = segment.candidates(model, data)
    result = run_segment(model, data, SEGMENT, device='reference')
    for name in FIELDS:
        for output in (candidates, result):
            np.testing.assert_array_equal(getattr(output, 'cand_' + name)[:, outside], before[name])

    counts = np.zeros(len(inputs), dtype=int)
    for first, second in layout.pair_geom[family.pairs]:
        key = (*sorted((first, second)), 3)
        (_, start, width), = layout.candidates[key]
        slots = np.arange(start, start + width)
        mask, *raw = capsule_cylinder_contacts(
            data.geom_xpos[:, first], data.geom_xmat[:, first], model.geom_size[first],
            data.geom_xpos[:, second], data.geom_xmat[:, second], model.geom_size[second],
            margin=params.margin[start] + params.gap[start], disableflags=model.opt.disableflags,
            ccd_tolerance=model.opt.ccd_tolerance, ccd_iterations=model.opt.ccd_iterations)
        for env, state in enumerate(inputs):
            contacts = state.contact
            indices = np.flatnonzero(np.all(contacts.geom == (first, second), axis=1))
            reference = {name: getattr(contacts, name)[indices] for name in FIELDS}
            if (first, second) == WITNESSES[env][2]:
                assert len(indices) == 2
            _match([value[env, mask[env]] for value in raw], reference, dtype)
            active = slots[candidates.cand_dist[env, slots] < params.includemargin[slots]]
            _match([getattr(candidates, 'cand_' + name)[env, active] for name in FIELDS], reference, dtype)
            rows = np.flatnonzero(np.isin(result.contact_cand[env], slots))
            sources = result.contact_cand[env, rows]
            np.testing.assert_array_equal(np.sort(sources), active)
            for name in FIELDS:
                np.testing.assert_array_equal(getattr(result, 'contact_' + name)[env, rows],
                                              getattr(candidates, 'cand_' + name)[env, sources])
            parameters = ('geom', 'dim', 'includemargin', 'friction', 'solref', 'solreffriction', 'solimp')
            testing.assert_fields({'contact_' + name: getattr(result, 'contact_' + name)[env, rows]
                                   for name in parameters},
                                  {'contact_' + name: getattr(contacts, name)[indices] for name in parameters},
                                  SEGMENT, 'primitives', dtype)
            _match([getattr(result, 'contact_' + name)[env, rows] for name in FIELDS], reference, dtype)
            counts[env] += len(indices)
    np.testing.assert_array_equal(result.ncon, counts)
    np.testing.assert_array_equal((result.contact_cand >= 0).sum(axis=1), counts)
    np.testing.assert_array_equal(result.flags, data.flags)
    np.testing.assert_array_equal(result.overflow_count, data.overflow_count)
