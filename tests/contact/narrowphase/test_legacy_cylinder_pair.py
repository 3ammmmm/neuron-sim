"""Legacy cylinder pair on cap, side and boundary inputs; no contacts are inputs to the wrapper.
"""

from copy import copy
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.contact.narrowphase.cylinder_cylinder_contacts import cylinder_cylinder_contacts
from tests.contact.narrowphase.test_cylinder_side import SCENE, SEGMENT
from tests.support import compiled

LIMITS = (5, 3, 2)


@pytest.fixture(scope='module', autouse=True)
def harness():
    """Nothing to prepare: the MuJoCo comparison helpers are imported from tests.support.mujoco_reference."""


@pytest.fixture(scope='module')
def boundary():
    from tests.support.mujoco_reference.boundary32 import legacy_cylinder_pair_cases

    model, poses, _ = legacy_cylinder_pair_cases(3, 7, False)
    return model, np.array([data.geom_xpos for data in poses]), np.array([data.geom_xmat for data in poses])


def _case(kind, boundary, dtype):
    if kind == 'boundary':
        model, pos, mat = boundary
        model = copy(model)
        mat = mat.reshape(-1, 2, 3, 3)
    else:
        model = mujoco.MjModel.from_xml_string(SCENE)
        if kind == 'caps':
            pos = np.array([[[2, 0, 0], [2.02, .03, .55]]], np.float32)
            mat = np.tile(np.eye(3, dtype=dtype), (1, 2, 1, 1))
        else:
            index = np.arange(129) % 6
            first = np.array([[16384, 0, 0], [0, 0, 0], [-16384, 0, 0]], dtype=dtype)[index % 3]
            mat = np.tile(np.eye(3, dtype=dtype), (len(index), 2, 1, 1))
            mat[index % 3 == 1] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
            mat[index % 3 == 2, 1, :, 1:] *= -1
            offset = np.tile(np.array([.25, 0, .3], dtype), (len(index), 1))
            offset[index >= 3, 0] = .5
            pos = np.stack((first, first + (mat[:, 0] @ offset[..., None])[..., 0]), axis=1)
    pos, mat, size = (field.astype(np.float32).astype(dtype) for field in (pos, mat, model.geom_size))
    model.geom_size[:] = size
    model.geom_rbound[:] = np.linalg.norm(model.geom_size[:, :2], axis=1)
    model.opt.ccd_tolerance = np.float32(model.opt.ccd_tolerance)
    numpy_ref = cylinder_cylinder_contacts(pos[:, 0], mat[:, 0], size[0], pos[:, 1], mat[:, 1], size[1],
                                           ccd_tolerance=dtype(model.opt.ccd_tolerance),
                                           ccd_iterations=model.opt.ccd_iterations)
    return model, pos, mat, numpy_ref


def _reference(model, pos, mat, reverse=False):
    from tests.support.mujoco_reference import mjref

    order = [1, 0] if reverse else [0, 1]
    model = copy(model)
    model.geom_size[:] = model.geom_size[order]
    model.geom_rbound[:] = model.geom_rbound[order]
    data = mujoco.MjData(model)
    data.geom_xpos[:] = pos[order]
    data.geom_xmat[:] = mat[order].reshape(2, 9)
    mujoco.mj_collision(model, data)
    result = mjref.contacts(model, data)
    if reverse:
        result['geom'] = (1 - result['geom'])[:, ::-1]
        result['frame'].reshape(-1, 3, 3)[:, ::2] *= -1
    return result


def _decode(records):
    from tests.support.mujoco_reference import runner

    mask, dist, pos, frame = records
    assert mask.dtype.kind in 'ib' and np.isin(mask, (0, 1)).all()
    np.testing.assert_array_equal(mask, dist < 0)
    for field in (dist, pos, frame):
        assert np.isfinite(field).all() and not field[~mask.astype(bool)].any()
    fields = dict(cand_dist=dist, cand_pos=pos, cand_frame=frame.reshape(*dist.shape, 9))
    table = dict(geom=np.tile([0, 1], (5, 1)), dim=np.full(5, 3), includemargin=np.zeros(5))
    return runner.decode_candidates(fields, table, len(mask))


def _side(centers, point):
    base, other = centers.astype(np.float64)
    axis, offset = other - base, point.astype(np.float64) - base
    return np.sign(axis[0] * offset[1] - axis[1] * offset[0])


def _compare(model, kind, pos, centers, mask, decoded, refs, tols, level):
    from tests.support.mujoco_reference import metrics

    dtype = decoded['cand_pos'].dtype
    errors = []
    for ref in refs:
        match = metrics.match_contacts(model, [ref], decoded, SEGMENT + '@mpr', tols, level, dtype,
                                       pointwise=True)
        failed = [item.line() for item in match.results if not item.ok]
        if match.dropped or (match.boundary and kind != 'boundary'):
            failed.append(f'dropped={match.dropped}, boundary={match.boundary}')
        if kind == 'caps':
            if any(_side(centers, pos[slot]) != _side(centers, ref['pos'][row])
                   for slot, row in match.slot_to_mj[0].items() if slot):
                failed.append('cap witness belongs to the opposite branch')
        if not failed:
            if level == 'float64':
                assert sorted(match.slot_to_mj[0].items()) == list(zip(np.flatnonzero(mask), range(len(ref['dist'])),
                                                                       strict=True))
            return match, ref
        errors.append(failed)
    raise AssertionError(errors)


def _candidate_comparison(model, kind, centers, actual, numpy_ref, match, chosen, tols):
    from tests.support.mujoco_reference import kernel_compare
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import segments

    if kind == 'caps':
        numpy_ref = {key: value.copy() for key, value in numpy_ref.items()}
        for slot, row in match.slot_to_mj[0].items():
            if slot and _side(centers, numpy_ref['cand_pos'][0, slot]) != _side(centers, chosen['pos'][row]):
                assert numpy_ref['cand_frame'][0, slot, :3] @ chosen['frame'][row, :3] < 0
                for name in ('frame', 'pos'):
                    for prefix in ('cand_', 'contact_'):
                        numpy_ref[prefix + name][0, slot] = chosen[name][row]
    case = SimpleNamespace(key=SEGMENT + '@mpr', seg=segments.get(SEGMENT), mjm_r=model, model='*', nenv=1,
                           cand_only=True, undeclared=())
    results = kernel_compare.kernel_vs_reference(case, actual, numpy_ref, metrics.CaseTolerances(tols, {}))
    assert all(item.ok for item in results), [item.line() for item in results if not item.ok]
    return results


@pytest.mark.parametrize('kind', ['caps', 'side', 'boundary'])
@pytest.mark.parametrize('level', ['float64', pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('bir', marks=pytest.mark.compiled)])
def test_pair(kind, level, boundary, tmp_path):
    from tests.support.mujoco_reference import kernel_compare
    from tests.support.mujoco_reference import metrics

    dtype = np.float64 if level == 'float64' else np.float32
    model, centers, rotations, numpy_ref = _case(kind, boundary, dtype)
    count = len(centers)
    decoded_reference = _decode(numpy_ref)
    reference_rows = kernel_compare._reference_contacts(decoded_reference, count)
    records, cuts = numpy_ref, ()
    if level != 'float64':
        from neuron_sim.contact.narrowphase import legacy_cylinder_pair as pair
        from neuron_sim.runtime import conv as _conv
        from tests.support import kernel_contract_checks as _testing

        group = (count + 127) // 128
        kernel = pair.build(loader.put_model(model).cast(dtype), group, capacities=LIMITS)
        assert kernel.sbuf_peak <= _conv.CAPACITY
        lanes = np.arange(128 * group) % count
        args = [field[lanes].reshape(shape) for field, shape in zip((centers, rotations), kernel.shapes, strict=True)]
        if level == 'nki':
            with _testing.simulator_only():
                output = kernel.simulate_batch(*args)
        else:
            compile_trn2 = compiled.namespace()['compile_trn2']
            neff, output = compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        for value, width in zip(output[:4], (1, 1, 3, 9), strict=True):
            assert value.shape == (128, group, 5, width)
        for cut in output[4:]:
            assert cut.shape == (128, group, 1, 7) and cut.dtype == np.int32
        records = tuple(value.reshape(-1, *field.shape[1:])[:count] for value, field in zip(output[:4], numpy_ref,
                                                                                             strict=True))
        cuts = [value.reshape(-1, 7)[:count] for value in output[4:]]
        assert len(cuts) == len(LIMITS)
    decoded = _decode(records)
    raw = kernel_compare._reference_contacts(decoded, count)
    tols = metrics.Tolerances.load().for_model('*')
    errors = {}
    for env, (pos, mat) in enumerate(zip(centers, rotations, strict=True)):
        reference = _reference(model, pos, mat)
        if kind == 'boundary' and env == 0:
            assert len(reference['dist']) == 3 and numpy_ref[0][env].sum() == (3 if level == 'float64' else 4)
        alternatives = [reference]
        if kind == 'caps' and level != 'float64':
            alternatives.append(_reference(model, pos, mat, reverse=True))
        mask = records[0][env].astype(bool)
        if kind != 'boundary':
            np.testing.assert_array_equal(mask, numpy_ref[0][env])
            assert mask.sum() == len(reference['dist']) == (0 if kind == 'side' and env % 6 >= 3 else 3)
        if kind == 'side' and mask.any():
            projected = records[2][env, mask] @ mat[0, :, 2]
            assert np.min(np.diff(np.sort(projected))) > .05 * min(model.geom_rbound)
        one = {name: val[env:env + 1] for name, val in decoded.items()}
        match, chosen = _compare(model, kind, records[2][env], pos, mask, one, alternatives, tols, np.dtype(dtype).name)
        for item in match.results:
            errors[item.field] = max(errors.get(item.field, 0.), item.err)
        if kind == 'side':
            for slot, row in match.slot_to_mj[0].items():
                floor, tol = tols.lookup(SEGMENT, 'contact_pos', np.dtype(dtype).name)
                assert np.max(metrics.scaled(records[2][env, slot] - pos[0], reference['pos'][row] - pos[0],
                                             floor)) <= tol
        if level == 'float64':
            continue
        reference_env = {name: val[env:env + 1] for name, val in decoded_reference.items()}
        for item in _candidate_comparison(model, kind, pos, one, reference_env, match, chosen, tols):
            errors[item.field] = max(errors.get(item.field, 0.), item.err)
        for limit, cut in zip(LIMITS, cuts, strict=True):
            ncon, overflow, *kept = cut[env]
            kept = np.array(kept)
            assert np.isin(kept, (0, 1)).all() and not kept[~mask].any()
            for ref, ref32 in ((reference, False), (reference_rows[env], True)):
                _, problems = metrics.boundary_counts(model, ref, raw[env], 'kernel', capacity=limit, ncon=ncon,
                                                      overflow=overflow, kept=np.flatnonzero(kept[mask]), ref32=ref32)
                assert not problems, (env, limit, problems)


def test_cap_ties_are_whole_records():
    from tests.support.mujoco_reference import metrics

    model, centers, matrices, numpy_ref = _case('caps', None, np.float32)
    refs = [_reference(model, centers[0], matrices[0], reverse) for reverse in (False, True)]
    mask = numpy_ref[0][0]
    tols = metrics.Tolerances.load().for_model('*')
    for ref in refs:
        records = tuple(field.copy() for field in numpy_ref)
        for field, name in zip(records[1:], ('dist', 'pos', 'frame'), strict=True):
            field[0, mask] = ref[name].reshape(field[0, mask].shape)
        actual = _decode(records)
        match, chosen = _compare(model, 'caps', records[2][0], centers[0], mask, actual, refs, tols, 'float32')
        _candidate_comparison(model, 'caps', centers[0], actual, _decode(numpy_ref), match, chosen, tols)
        records[3][0, 4, ::2] *= -1
        with pytest.raises(AssertionError):
            _compare(model, 'caps', records[2][0], centers[0], mask, _decode(records), refs, tols, 'float32')
