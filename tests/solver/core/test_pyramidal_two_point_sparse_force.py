import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import reference as constraint_contact_pyramidal
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.solver.core.solver_final_generalized_force import final_generalized_force
from tests.contact.slots.test_sparse_contact_transpose import sparse_contact_transpose
from tests.constraint.contact_rows.test_pyramid_same_pair_distinct_lever_arms import _match


def _scene(dtype, hole):
    from tests.support.mujoco_reference import mjref

    prefix = '<pair geom1="other" geom2="box"/>' if hole else ''
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option jacobian="sparse" cone="pyramidal" solver="CG"/>
      <default><geom contype="0" conaffinity="0"/></default>
      <worldbody>
        <geom name="box" type="box" size=".5 .5 .125"/>
        <body pos="0 0 2"><joint type="slide"/><geom name="other" type="capsule" size=".125 .25"/></body>
        <body><freejoint/><geom name="cap" type="capsule" size=".125 .25" quat=".5 .5 .5 .5"/></body>
      </worldbody>
      <contact>{prefix}<pair geom1="cap" geom2="box" condim="3"/></contact>
    </mujoco>''')
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    assert mujoco.mj_isSparse(mjm) and mujoco.mj_isPyramidal(mjm)
    model = loader.put_model(mjm).cast(dtype)
    sources = []
    for height, spin in [(.234375, .13), (.2421875, -.21)]:
        source = mujoco.MjData(mjm)
        source.qpos[3] = dtype(height)
        source.qvel[-2] = dtype(spin)
        mujoco.mj_forward(mjm, source)
        assert source.ncon == 2 and source.nefc == 8
        assert np.all(source.contact.geom == (mjm.geom('cap').id, mjm.geom('box').id))
        assert source.contact.pos[0, 0] != source.contact.pos[1, 0]
        sources.append(source)
    data = loader.make_data(model, len(sources), dtype)
    for name in ('geom_xpos', 'geom_xmat', 'cdof', 'subtree_com'):
        field = getattr(data, name)
        field[:] = np.stack([getattr(source, name) for source in sources]).reshape(field.shape)
    contacts = contact_assemble.run(model, data)
    mappings = _match(mjm, model, contacts, sources)
    return model, constraint_contact_pyramidal.run(model, contacts), sources, mappings


def _blocks(source, layout, data, env, mapping, hole):
    from tests.support.mujoco_reference import mjref

    assert sorted(mapping.values()) == [0, 1]
    slots = sorted(mapping, key=mapping.get)
    assert (min(slots) > 0) == hole
    np.testing.assert_array_equal(np.flatnonzero(data.contact_cand[env] >= 0), sorted(slots))
    kind = mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL
    compact, fixed = [], []
    for record, slot in enumerate(slots):
        contact = source.contact[record]
        assert contact.dim == 3 and contact.efc_address >= 0
        offsets = np.arange(2 * (contact.dim - 1))
        rows = contact.efc_address + offsets
        dest = layout.contact_efc_address[slot] + offsets
        np.testing.assert_array_equal(rows, np.flatnonzero((source.efc_type == kind) & (source.efc_id == record)))
        np.testing.assert_array_equal(dest, np.flatnonzero((layout.efc_type == kind) & (layout.efc_id == slot)))
        compact.append(rows)
        fixed.append(dest)
    compact, fixed = np.stack(compact), np.stack(fixed)
    np.testing.assert_array_equal(np.flatnonzero(data.efc_active[env]), np.sort(fixed.ravel()))
    testing.assert_fields({'efc_J': data.efc_J[env, fixed]},
                          {'efc_J': mjref.efc_J_dense(source.model, source)[compact]},
                          'constraint_contact_pyramidal', dtype=data.dtype)
    return slots, compact, fixed


def _product(source, rows, weights):
    vector = np.zeros(source.nefc)
    vector[rows] = weights
    result = np.zeros(source.model.nv)
    mujoco.mj_mulJacTVec(source.model, source, result, vector)
    return result


def _reference(source, rows, weights):
    """Round each isolated C product and addition in sparse row order."""
    if weights.dtype == np.float64:
        return _product(source, rows, weights)
    terms = [_product(source, row, weight) for row, weight in zip(rows, weights, strict=True)]
    return np.add.accumulate(np.asarray(terms, dtype=weights.dtype), axis=0)[-1]


def _check_points(source, compact, weights, vector, mode):
    dtype = weights.dtype
    values = source.efc_J[:source.nJ].astype(dtype)
    columns = source.efc_J_colind[:source.nJ]
    body = source.model.geom_bodyid[source.contact.geom[0, 0]]
    dofs = source.model.body_dofadr[body] + np.arange(6)
    assert dofs[0] > 0
    for row in compact.ravel():
        start = source.efc_J_rowadr[row]
        np.testing.assert_array_equal(columns[start:start + source.efc_J_rownnz[row]], dofs)

    def transpose(rows, force):
        return sparse_contact_transpose(source.model.nv, source.efc_J_rowadr, source.efc_J_rownnz,
                                        columns, values, rows, force)

    parts = np.stack([transpose(rows, force) for rows, force in zip(compact, weights, strict=True)])
    expected = np.stack([_reference(source, rows, vector[rows]) for rows in compact])
    np.testing.assert_array_equal(parts, expected)
    if mode != 'solved':
        for rows, part in zip(compact, parts, strict=True):
            np.testing.assert_array_equal(part, _product(source, rows, vector[rows]))
    total = transpose(compact.ravel(), weights.ravel())
    np.testing.assert_array_equal(total, _reference(source, compact.ravel(), vector[compact.ravel()]))
    if mode == 'unequal':
        rotation = dofs[3:]
        reused = transpose(compact[0], weights[1])
        np.testing.assert_array_equal(reused[dofs[:3]], parts[1, dofs[:3]])
        with pytest.raises(AssertionError):
            np.testing.assert_array_equal(reused[rotation], expected[1, rotation])
        swapped = transpose(compact[::-1].ravel(), weights.ravel())
        for wrong in (parts[0] + reused, swapped, parts[0], 2 * parts[0]):
            with pytest.raises(AssertionError):
                np.testing.assert_array_equal(wrong[rotation], total[rotation])
    return total


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('hole', [False, True], ids=['full', 'prefix-hole'])
@pytest.mark.parametrize('mode', ['first', 'second', 'unequal', 'solved'])
def test_two_point_sparse_force(monkeypatch, dtype, hole, mode):
    from tests.support.mujoco_reference import metrics

    model, data, sources, mappings = _scene(dtype, hole)
    layout = make_constraint_layout(model)
    totals, references, records = [], [], []
    for env, (source, mapping) in enumerate(zip(sources, mappings, strict=True)):
        slots, compact, fixed = _blocks(source, layout, data, env, mapping, hole)
        source.efc_J[:source.nJ] = source.efc_J[:source.nJ].astype(dtype)
        if mode == 'solved':
            weights = source.efc_force[compact].astype(dtype)
            assert np.all(weights.sum(axis=1) > 0) and weights[0].sum() != weights[1].sum()
        else:
            weights = np.array([[1, 3, 2, 4], [8, 2, 6, 1]], dtype=dtype) * (env + 1)
            if mode != 'unequal':
                weights[1 if mode == 'first' else 0] = 0
        data.efc_force[env, fixed] = weights
        vector = np.zeros(source.nefc, dtype=dtype)
        vector[compact] = weights
        records.append((slots, vector))
        totals.append(_check_points(source, compact, data.efc_force[env, fixed], vector, mode))
        references.append(_product(source, compact, weights))
    decoded = contact_force(model, data)
    for env, (slots, vector) in enumerate(records):
        source = sources[env]
        check = metrics.check_contact_force(source.model, source, decoded[env, slots], data.dtype.name,
                                            efc_force=vector)
        assert check.ok, check.line()
    actual = final_generalized_force(data.efc_force, data.efc_active, data.efc_J)
    np.testing.assert_array_equal(actual, np.stack(totals))
    if mode == 'solved':
        testing.assert_fields({'qfrc_constraint': actual}, {'qfrc_constraint': np.stack(references)},
                              'solve_cg@training', dtype=dtype)
    else:
        np.testing.assert_array_equal(actual, np.stack(references))
