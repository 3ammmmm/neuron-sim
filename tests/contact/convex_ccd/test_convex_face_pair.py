from functools import lru_cache

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.convex_ccd.narrowphase_convex_convex.static import tables
from neuron_sim.contact.convex_ccd.narrowphase_convex_convex import reference as numpy_ref
from tests.contact.convex_ccd.test_convex_face_four import HEIGHT, OFFSETS, _intersection, _mesh, _pentagon
from tests.constraint.core.test_efc_jac import compile_program
from tests.contact.convex_ccd.test_convex_face_selection import SEGMENT, _ids, _inputs, _legal_groups, _polygon

FIELDS = ('cand_dist', 'cand_pos', 'cand_frame')


@lru_cache
def _case(tied, moved, dtype):
    assets = _mesh('solid', 1.25)
    tip = 'solid' if tied else 'tip'
    if not tied:
        assets += _mesh(tip, .625)
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><asset>{assets}</asset><worldbody>
      <geom type="mesh" mesh="solid"/><body><freejoint/><geom type="mesh" mesh="{tip}"/></body>
      </worldbody></mujoco>''')
    state = mujoco.MjData(mjm)
    if tied:
        state.qpos[2] = 2.5 * HEIGHT - .125
        state.qpos[3:] = (np.cos(np.pi / 2), 0, 0, 1)
        polygon = np.column_stack((1.25 * _pentagon(0), np.full(5, 1.25 * HEIGHT - .0625)))
    else:
        offset = OFFSETS[0 if moved else 1]
        state.qpos[:3] = (*offset, 1.875 * HEIGHT - .125)
        polygon = _intersection(offset)
    mujoco.mj_kinematics(mjm, state)
    if moved:
        shift = np.array([.375, -.25, .1875])
        state.geom_xpos[:] += shift
        state.geom_xpos[1, 2] -= .0625
        polygon = polygon + shift - [0, 0, .03125]
    model = loader.put_model(mjm)
    xpos = state.geom_xpos.astype(dtype)
    xmat = state.geom_xmat.astype(dtype)
    data = loader.make_data(model, 1, dtype).replace(geom_xpos=xpos[None], geom_xmat=xmat.reshape(1, 2, 3, 3))
    state.geom_xpos[:] = xpos
    state.geom_xmat[:] = xmat
    mjm.mesh_polynormal[:] = mjm.mesh_polynormal.astype(dtype)
    mujoco.mj_collision(mjm, state)
    assert state.ncon == 4
    native = {key: getattr(state.contact, key[5:]).copy() for key in FIELDS}
    result, ((slots, live),) = numpy_ref.candidates_with_validity(model, data)
    assert live.all() and live.size == 4
    baseline = {key: getattr(result, key)[0, slots.ravel()].reshape(native[key].shape) for key in FIELDS}
    groups = _legal_groups(polygon)
    assert len(groups) == (5 if tied or moved else 1)
    _compare(baseline, native, polygon, groups, dtype, False)
    ((first, second, _, hull_a, hull_b, face_a, face_b, _),) = tables(model)
    order = [first.item(), second.item()]
    args = hull_a.vert.T, hull_b.vert.T, face_a.normal.T, face_b.normal.T, xpos[order], xmat[order]
    return model, args, native, baseline, polygon, groups


def _compare(actual, target, polygon, groups, dtype, kernel):
    from tests.support import kernel_contract_checks as _testing

    selected = _ids(actual['cand_pos'], polygon)
    reference = _ids(target['cand_pos'], polygon)
    group = tuple(sorted(selected))
    assert group in groups and tuple(sorted(reference)) in groups, 'illegal manifold'
    if group == tuple(sorted(reference)):
        order = (selected[:, None] == reference).argmax(axis=1)
        expected = {key: value[order] for key, value in target.items()}
    else:
        assert dtype == np.float32 and len(groups) > 1
        expected = {key: np.broadcast_to(value[0], value.shape) for key, value in target.items() if key != 'cand_pos'}
        testing.assert_fields({key: target[key].astype(dtype) for key in expected}, expected, SEGMENT, dtype=dtype)
        expected['cand_pos'] = polygon[selected]
    if kernel:
        _testing.assert_kernel_fields(SEGMENT, '*', actual, {key: val.astype(dtype) for key, val in expected.items()})
    else:
        testing.assert_fields(actual, expected, SEGMENT, dtype=dtype)
    return [abs(actual[key] - expected[key]).max() for key in FIELDS]


@pytest.mark.simulator
@pytest.mark.parametrize('tied', [True, False], ids=['tied', 'unique'])
def test_double_reference(tied):
    _case(tied, False, np.float64)


@pytest.mark.simulator
def test_whole_group():
    polygon = _polygon((0, 0))
    groups = _legal_groups(polygon)
    _, _, contact = _inputs((0, 0), np.float32)
    target = {key: contact['contact_' + key[5:]] for key in FIELDS}
    actual = {key: value.astype(np.float32) for key, value in target.items()}
    for group in groups:
        actual['cand_pos'] = polygon[list(group)].astype(np.float32)
        _compare(actual, target, polygon, groups, np.float32, True)
    mixed = (0, 1, 2, 3)
    assert all(any(vertex in group for group in groups) for vertex in mixed)
    actual['cand_pos'] = polygon[list(mixed)].astype(np.float32)
    with pytest.raises(AssertionError, match='illegal manifold'):
        _compare(actual, target, polygon, groups, np.float32, True)


@pytest.mark.parametrize('tied,count', [(True, 1), (False, 7), (True, 129)])
@pytest.mark.parametrize('level', [pytest.param(1, marks=pytest.mark.simulator),
                                   pytest.param(2, marks=pytest.mark.compiled)], ids=['nki', 'compiled'])
def test_geometry(tied, count, level, tmp_path):
    from neuron_sim.contact.convex_ccd import convex_face_pair as pair
    from tests.support import kernel_contract_checks as _testing

    cases = [_case(tied, moved, np.float32) for moved in range(min(2, count))]
    group = (count + 127) // 128
    lanes = np.arange(128 * group) % count % len(cases)
    args = []
    for fields in zip(*(case[1] for case in cases), strict=True):
        values = np.stack(fields).astype(np.float32)[lanes]
        args.append(values.reshape(128, group, *values.shape[1:]))
    kernel = pair.build(cases[0][0], group)
    if level == 1:
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)
    else:
        outputs, _, opcodes = compile_program(kernel, args, tmp_path)
    valid, *records = (value.reshape(-1, value.shape[2], 4) for value in outputs)
    np.testing.assert_array_equal(valid[:count], 1)
    errors = []
    for lane in range(count):
        _, _, native, baseline, polygon, groups = cases[lanes[lane]]
        actual = {key: record[lane].T.reshape(native[key].shape) for key, record in zip(FIELDS, records, strict=True)}
        errors.append(_compare(actual, baseline, polygon, groups, np.float32, True))
        errors.append(_compare(actual, native, polygon, groups, np.float32, False))
        if lane == 1:
            duplicate = {key: value[[0, 1, 2, 2]] for key, value in actual.items()}
            mixed = {key: value.copy() for key, value in actual.items()}
            for key, record in zip(FIELDS, records, strict=True):
                mixed[key][-1] = record[0].T.reshape(native[key].shape)[-1]
            frozen = dict(actual, cand_pos=records[1][0].T)
            for broken in (duplicate, mixed, frozen):
                with pytest.raises(AssertionError):
                    _compare(broken, native, polygon, groups, np.float32, True)
