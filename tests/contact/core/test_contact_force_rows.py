import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.loader import put_data, put_model
from tests.support.fixtures import assert_fields
from neuron_sim.contact.core.contact_force import contact_force
from tests.support.cases.cases import CASES, rebuild


@pytest.fixture
def reference_metrics(monkeypatch):
    from tests.support.mujoco_reference import metrics

    return metrics


def _identity(geom, dim, pos, dist, frame):
    return tuple(geom), dim, tuple(pos), dist, tuple(frame.reshape(3, 3)[0])


def _snapshot(recipe, dtype, reference_metrics):
    mjm, source = rebuild(recipe)
    start = source.time
    mujoco.mj_forward(mjm, source)
    assert source.time == start and not source.warning.number.any()
    model = put_model(mjm)
    data = put_data(mjm, [source], model, dtype)
    assert data.efc_force.dtype == dtype
    assert model.opt.cone == mjm.opt.cone
    addresses = make_constraint_layout(model).contact_efc_address
    occupied = np.flatnonzero(data.contact_cand[0] >= 0)
    slots = {}
    for slot in occupied:
        if addresses[slot] >= 0 and data.efc_active[0, addresses[slot]]:
            key = _identity(data.contact_geom[0, slot], data.contact_dim[0, slot],
                            data.contact_pos[0, slot], data.contact_dist[0, slot], data.contact_frame[0, slot])
            assert key not in slots
            slots[key] = slot

    records = {}
    for index, con in enumerate(source.contact):
        if con.efc_address < 0:
            continue
        key = _identity(con.geom, con.dim, con.pos.astype(dtype), dtype(con.dist), con.frame.astype(dtype))
        assert key not in records
        slot = slots[key]
        pyramid = mjm.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL and con.dim > 1
        width = 2 * (con.dim - 1) if pyramid else con.dim
        rows = slice(con.efc_address, con.efc_address + width)
        fixed = slice(addresses[slot], addresses[slot] + width)
        assert rows.stop <= source.nefc and data.efc_active[0, fixed].all()
        np.testing.assert_array_equal(source.efc_id[rows], index)
        np.testing.assert_array_equal(data.efc_type[0, fixed], source.efc_type[rows])
        np.testing.assert_array_equal(data.efc_force[0, fixed], source.efc_force[rows].astype(dtype))
        want = np.empty(6)
        mujoco.mj_contactForce(mjm, source, index, want)
        reference, _ = reference_metrics.contact_force_terms(mjm, source, index)
        np.testing.assert_array_equal(reference, want)
        records[key] = index, slot, fixed, want
    assert slots.keys() == records.keys() and records
    return mjm, source, model, data, records


def _check(reference_metrics, mjm, source, model, data, records):
    actual = contact_force(model, data)
    assert actual.dtype == data.efc_force.dtype
    ids, slots, _, _ = zip(*records.values(), strict=True)
    result = reference_metrics.check_contact_force(mjm, source, actual[0, slots], actual.dtype.name, ids=ids)
    assert result.ok, result.line()


@pytest.mark.parametrize('recipe', CASES, ids=lambda recipe: recipe.label())
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_first_step_contact_force(recipe, dtype, reference_metrics):
    mjm, source, model, data, records = _snapshot(recipe, dtype, reference_metrics)
    assert_fields({'ncon': data.ncon}, {'ncon': np.array([len(records)])}, 'contact_force')
    _check(reference_metrics, mjm, source, model, data, records)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_swapped_row_ownership_fails(dtype, reference_metrics):
    recipe = next(case for case in CASES if case.xml.startswith('humanoid/') and
                  case.solver == mujoco.mjtSolver.mjSOL_CG)
    mjm, source, model, data, records = _snapshot(recipe, dtype, reference_metrics)
    _check(reference_metrics, mjm, source, model, data, records)
    (_, _, first, first_want), (_, _, second, second_want) = records.values()
    assert not np.array_equal(first_want, second_want)
    force = data.efc_force.copy()
    force[0, first], force[0, second] = data.efc_force[0, second], data.efc_force[0, first]
    with pytest.raises(AssertionError, match='contact_force'):
        _check(reference_metrics, mjm, source, model, data.replace(efc_force=force), records)
