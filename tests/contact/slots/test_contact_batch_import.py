"""129-environment reference; the per-source loop is not a batch loader."""

import mujoco
import numpy as np
import pytest

from tests.support.contact.contact_import_env import contact_import_env
from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support.contact.contact_row_identity import contact_row_identity
from tests.support.contact.contact_row_id_exchange import contact_row_id_exchange
from tests.contact.slots.test_capped_contact_import import _model
from tests.contact.slots.test_mixed_group_forward_records import _frame


def _fields(data, address, ids):
    active = data.contact_cand >= 0
    return dict(contact_active=active, contact_geom=np.where(active[..., None], data.contact_geom, -1),
                contact_dist=data.contact_dist, contact_efc_address=address, efc_id=ids)


def single_env_reference(model, sources, dtype):
    """Stack contact_import_env results for sources with the same C row count, environment first."""
    empty = loader.make_data(model, 1, dtype)
    rows = [_fields(*contact_import_env(model, empty, source)) for source in sources]
    return {field: np.concatenate([row[field] for row in rows]) for field in rows[0]}


def _check(actual, reference, order, dtype):
    from tests.support.mujoco_reference import metrics

    for field, values in reference.items():
        want = values[order]
        if field == 'contact_dist':
            testing.assert_fields(actual, {field: want}, 'narrowphase_sphere_sphere', dtype=dtype)
        else:
            result = metrics.check_array(field, actual[field], want, 0, 0, dtype, exact_int=True)
            assert result.ok, result.line()


def build_case(dtype, fixed, capped):
    """Return the original 129 sources plus one tail replacement and their contact_row_identity inputs."""
    from tests.support.mujoco_reference import mjref

    mjm = _model()
    mjm.pair_dim[:] = [fixed, fixed, capped, capped, capped]
    mjm.dof_frictionloss[[0, 2]] = .5
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    candidate = {key: start for key, ((_, start, width),) in layout.candidates.items() if width == 1}
    poses = [(1.08, 1.5, 1.03 + env / 10000, 1.12, 1.19) for env in range(129)]
    poses.append((1.5, 1.08, *poses[-1][2:]))
    sources, packed, candidates = _frame(mjm, model, poses, dtype, candidate)
    return model, layout, sources, packed, candidates


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('fixed,capped', [(1, 3), (3, 1)])
def test_batch_import(monkeypatch, dtype, fixed, capped):
    model, layout, sources, packed, candidates = build_case(dtype, fixed, capped)
    reference = single_env_reference(model, sources, dtype)
    types = np.stack([source.efc_type for source in sources])
    raw_ids = np.stack([source.efc_id for source in sources])
    contact = types >= int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
    fixed_slots = np.flatnonzero(layout.contact_dim == fixed)
    fixed_keys = sorted((key for key in layout.candidates if key[2] == fixed),
                        key=lambda key: layout.candidates[key][0][1])
    capped_slots = np.flatnonzero(layout.contact_dim == capped)
    for env, source in enumerate(sources):
        record, = np.flatnonzero(source.contact.dim == fixed)
        slot = fixed_slots[fixed_keys.index((*source.contact.geom[record], fixed))]
        np.testing.assert_array_equal(reference['contact_active'][env, fixed_slots], fixed_slots == slot)
        ranked = sorted(np.flatnonzero(source.contact.dim == capped), key=source.contact.dist.__getitem__)
        assert len(ranked) == len(capped_slots) + 1
        kept = [record, *ranked[:len(capped_slots)]]
        slots = [slot, *capped_slots]
        np.testing.assert_array_equal(reference['contact_geom'][env, slots], source.contact.geom[kept])
        np.testing.assert_array_equal(reference['contact_efc_address'][env, slots], source.contact.efc_address[kept])
        record_to_slot = np.full(source.ncon, -1)
        record_to_slot[kept] = slots
        expected_ids = raw_ids[env].copy()
        expected_ids[contact[env]] = record_to_slot[expected_ids[contact[env]]]
        np.testing.assert_array_equal(reference['efc_id'][env], expected_ids)
        np.testing.assert_array_equal(raw_ids[env, ~contact[env]], [0, 2])

    original = np.arange(129)
    replaced = original.copy()
    replaced[-1] = len(sources) - 1
    swapped = replaced.copy()
    swapped[[0, -1]] = swapped[[-1, 0]]
    old, new = reference['efc_id'][[original[-1], replaced[-1]]]
    assert np.any(contact[-1] & (old >= 0) & (new >= 0) & (old != new))

    data = loader.make_data(model, len(original), dtype)
    for order in (original, replaced, swapped, original):
        data, address, ids = contact_row_identity(
            data, layout, fixed, capped, {name: values[order] for name, values in candidates.items()},
            [packed[index] for index in order], types[order], raw_ids[order])
        actual = _fields(data, address, ids)
        _check(actual, reference, order, dtype)
        if order is replaced:
            first_map = np.full(sources[0].ncon, -1, dtype=np.int32)
            slots = np.flatnonzero(address[0] >= 0)
            first_map[raw_ids[0, address[0, slots]]] = slots
            wrong = contact_row_id_exchange(types[order], raw_ids[order], np.tile(first_map, (len(order), 1)))
            np.testing.assert_array_equal(wrong[:-1], ids[:-1])
            with pytest.raises(AssertionError, match='efc_id'):
                _check({'efc_id': wrong}, {'efc_id': reference['efc_id']}, order, dtype)
