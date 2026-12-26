"""Native cylinder pair records against MuJoCo C, then a geometry-only replay through the native four-slot writer.
"""

from contextlib import nullcontext
from itertools import combinations, permutations
from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from tests.support.fixtures import assert_fields
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.narrowphase.native_cylinder_pair.reference import native_cylinder_pair


def _reference(dtype, offset, angles, multiccd, margin=0, sizes=((.21, .31), (.187, .294)),
               base_angles=(0, 0, 0), base_pos=(0, 0, 0)):
    sizes = np.asarray(sizes, dtype=dtype)
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><option><flag nativeccd="enable"
        multiccd="{'enable' if multiccd else 'disable'}"/></option><worldbody>
        <geom name="base" type="cylinder" size="{' '.join(map(str, sizes[0].astype(float)))}"
          euler="{' '.join(map(str, base_angles))}" pos="{' '.join(map(str, base_pos))}"/>
        <body><freejoint/><geom name="tip" type="cylinder" size="{' '.join(map(str, sizes[1].astype(float)))}"/>
        </body></worldbody><contact><pair geom1="base" geom2="tip" margin="{float(dtype(margin))}"/>
        </contact></mujoco>''')
    data = mujoco.MjData(model)
    data.qpos[:3] = model.geom_pos[0] + offset
    mujoco.mju_euler2Quat(data.qpos[3:], np.deg2rad(angles), 'xyz')
    mujoco.mj_kinematics(model, data)
    pos = data.geom_xpos.astype(dtype)
    mat = data.geom_xmat.astype(dtype).reshape(2, 3, 3)
    data.geom_xpos[:] = pos
    data.geom_xmat[:] = mat.reshape(2, 9)
    mujoco.mj_collision(model, data)
    contacts = data.contact
    assert np.all(contacts.geom == [0, 1])
    return (pos[0], mat[0], sizes[0], pos[1], mat[1], sizes[1]), dict(
        contact_dist=contacts.dist.copy(), contact_pos=contacts.pos.copy(),
        contact_frame=contacts.frame.copy().reshape(-1, 3, 3))


def _check(actual, expected, dtype, position_sets=None):
    valid, dist, pos, frame = actual
    count = len(expected['contact_dist'])
    assert valid.dtype == np.bool_ and valid.shape == (4,)
    assert valid.sum() == count
    for values in (dist, pos, frame):
        assert values.dtype == dtype and np.all(values[~valid] == 0)
    if count:
        orders = np.array(list(permutations(range(count))))
        candidates = expected['contact_pos'][None] if position_sets is None else position_sets
        errors = ((pos[valid][orders][None] - candidates[:, None])**2).sum(axis=(-2, -1))
        candidate, permutation = np.unravel_index(errors.argmin(), errors.shape)
        expected = dict(expected, contact_pos=candidates[candidate])
        order = orders[permutation]
        got = dict(contact_dist=dist[valid][order], contact_pos=pos[valid][order],
                   contact_frame=frame[valid][order])
        assert_fields(got, expected, 'narrowphase_cylinder_cylinder', dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('multiccd', [True, False])
@pytest.mark.parametrize(('offset', 'angles', 'count'), [
    ((.061, -.033, .56), (0, 0, 17), 4),
    ((.15, -.087, .55), (3, 1, 23), 4),
    ((.33, .052, .12), (17, 12, 4), 1),
    ((.052, .093, .48), (90, 0, 0), 2),
    ((.84, .071, .12), (17, 12, 4), 0),
])
def test_native_records(dtype, multiccd, offset, angles, count):
    inputs, expected = _reference(dtype, offset, angles, multiccd)
    assert len(expected['contact_dist']) == (count if multiccd else min(count, 1))
    _check(native_cylinder_pair(*inputs, multiccd=multiccd), expected, dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_batch(dtype):
    cases = [_reference(dtype, offset, angles, True, .004) for offset, angles in [
        ((.061, -.033, .56), (0, 0, 17)), ((.84, .071, .12), (17, 12, 4)),
        ((.33, .052, .12), (17, 12, 4)), ((.08, .036, .606), (0, 0, 8))]]
    fields = zip(*(case[0] for case in cases), strict=True)
    inputs = [np.stack(field).reshape((2, 2)+field[0].shape) for field in fields]
    actual = native_cylinder_pair(*inputs[:2], inputs[2][0, 0], *inputs[3:5], inputs[5][0, 0], margin=.004)
    for index, (_, expected) in enumerate(cases):
        _check(tuple(field[index//2, index%2] for field in actual), expected, dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('height', 'count'), [(.55, 4), (.6, 0)])
def test_coaxial_caps(dtype, height, count):
    inputs, expected = _reference(dtype, (0, 0, height), (0, 0, 0), True, sizes=((.2, .3), (.2, .3)))
    assert len(expected['contact_dist']) == count
    candidates = None
    if dtype == np.float32 and count:
        angles = np.arange(16) * (np.pi / 8)
        radius = float(inputs[2][0])
        vertices = np.column_stack((radius * np.cos(angles), radius * np.sin(angles),
                                    np.full(16, float(inputs[3][2]) / 2)))
        quads = vertices[np.array(list(combinations(range(16), 4)))]

        def area(points):
            return .5 * np.linalg.norm(np.cross(points[..., 2, :] - points[..., 0, :],
                                                points[..., 3, :] - points[..., 1, :]), axis=-1)

        reference_area = area(expected['contact_pos'])
        candidates = quads[np.abs(area(quads) - reference_area) <= 16 * np.finfo(dtype).eps * reference_area]
        assert len(candidates) > 1
    _check(native_cylinder_pair(*inputs), expected, dtype, candidates)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_world_frames(dtype):
    inputs, expected = _reference(dtype, (.27, .06, .031), (-23, 3, 62), True,
                                  base_angles=(16, -28, 8), base_pos=(1.3, -.42, .73))
    assert len(expected['contact_dist']) == 1
    _check(native_cylinder_pair(*inputs), expected, dtype)


SEGMENT = 'narrowphase_cylinder_cylinder'
FIELDS = ('cand_dist', 'cand_pos', 'cand_frame')
SIZES = ((.21, .31), (.187, .294))
EQUAL = ((.2, .3),) * 2
COAXIAL = ((0, 0, .55), (0, 0, 0))
TOUCH = ((0, 0, .6), (0, 0, 0))
SEPARATED = ((.84, .071, .12), (17, 12, 4))
OBLIQUE = ((.33, .052, .12), (17, 12, 4))
SIDE = ((.052, .093, .48), (90, 0, 0))
REVERSE = ((.052, .093, .48), (0, 0, 0), (88, 0, 0))
WORLD = ((.27, .06, .031), (-23, 3, 62), (16, -28, 8), (1.3, -.42, .73))
CAP = ((.061, -.033, .56), (0, 0, 17))
TILTED = ((.15, -.087, .55), (3, 1, 23))
BATCHES = [pytest.param(EQUAL, (COAXIAL, TOUCH, SEPARATED), 7, 0., id='coaxial'),
           pytest.param(SIZES, (CAP, TILTED, OBLIQUE, SIDE, SEPARATED, REVERSE, WORLD), 129, 0., id='mixed'),
           pytest.param(SIZES, (SIDE,), 1, 0., id='edge'),
           pytest.param(SIZES, (CAP, SEPARATED, OBLIQUE, ((.08, .036, .606), (0, 0, 8))), 7, .004, id='margin')]


def _ties(inputs, reference):
    angles = np.arange(16) * (np.pi / 8)
    radius = float(inputs[2][0])
    vertices = np.column_stack((radius * np.cos(angles), radius * np.sin(angles),
                                np.full(16, float(inputs[3][2]) / 2)))
    quads = vertices[np.array(list(combinations(range(16), 4)))]

    def area(points):
        return .5 * np.linalg.norm(np.cross(points[..., 2, :] - points[..., 0, :],
                                            points[..., 3, :] - points[..., 1, :]), axis=-1)

    score = area(reference)
    choices = quads[np.abs(area(quads) - score) <= 16 * np.finfo(np.float32).eps * score]
    assert len(choices) > 1
    return choices


def _compare(actual, expected, choices, dtype, kernel=False):
    valid, *fields = actual
    count = len(expected[0])
    mask = np.arange(4) < count
    want = {'cand_valid': mask.astype(np.int32)}
    got = {'cand_valid': valid.astype(np.int32)}
    testing.assert_fields(got, want, SEGMENT, 'primitives', dtype)
    if kernel:
        from tests.support import kernel_contract_checks as _testing

        _testing.assert_kernel_fields(SEGMENT, 'primitives', got, want)
    if not count:
        return np.zeros(3)
    orders = np.array(list(permutations(range(count))))
    positions = expected[1][None] if choices is None else choices
    error = np.sum((fields[1][orders][None] - positions[:, None]) ** 2, axis=(-2, -1))
    group, order = np.unravel_index(error.argmin(), error.shape)
    reference = (expected[0], positions[group], expected[2])
    got = {name: field[orders[order]] for name, field in zip(FIELDS, fields, strict=True)}
    want = dict(zip(FIELDS, reference, strict=True))
    testing.assert_fields(got, want, SEGMENT, 'primitives', dtype)
    if kernel:
        _testing.assert_kernel_fields(SEGMENT, 'primitives', got,
                                      {name: val.astype(np.float32) for name, val in want.items()})
    return np.array([np.max(np.abs(got[name] - want[name])) for name in FIELDS])


def _scene(dtype, sizes, pose, multi, margin):
    inputs, contacts = _reference(dtype, *pose[:2], multi, margin, sizes, *pose[2:])
    expected = contacts['contact_dist'], contacts['contact_pos'], contacts['contact_frame'].reshape(-1, 9)
    tied = dtype == np.float32 and multi and pose == COAXIAL
    choices = _ties(inputs, expected[1]) if tied else None
    valid, dist, pos, frame = native_cylinder_pair(*inputs, multiccd=multi, margin=margin)
    _compare((valid, dist, pos, frame.reshape(4, 9)), expected, choices, dtype)
    numpy_ref = dist[valid], pos[valid], frame[valid].reshape(-1, 9)
    return np.stack(inputs[::3]), np.stack(inputs[1::3]).reshape(2, 9), expected, choices, numpy_ref


@pytest.mark.parametrize('multiccd', [True, False])
@pytest.mark.parametrize('sizes,poses,nenv,margin', BATCHES)
def test_double(sizes, poses, nenv, margin, multiccd):
    for pose in poses:
        _scene(np.float64, sizes, pose, multiccd, margin)


@pytest.mark.simulator
@pytest.mark.parametrize('level', [pytest.param(1, id='nki'), pytest.param(2, marks=pytest.mark.compiled, id='bir')])
@pytest.mark.parametrize('multiccd', [True, False])
@pytest.mark.parametrize('sizes,poses,nenv,margin', BATCHES)
def test_pair(tmp_path, sizes, poses, nenv, margin, multiccd, level):
    from neuron_sim.contact.narrowphase.native_cylinder_pair import kernel as device
    from tests.support.mujoco_reference.kernel_compare import SimWatch

    cases = [_scene(np.float32, sizes, pose, multiccd, margin) for pose in poses]
    padding = _scene(np.float32, sizes, SEPARATED, multiccd, margin)
    groups = (nenv + 127) // 128
    batch = [cases[idx % len(cases)] if idx < nenv else padding for idx in range(128 * groups)]
    with SimWatch(str(Path(device.__file__).resolve().parents[4])) if level == 1 else nullcontext() as watch:
        kernel = device.build(G=groups, geom_size=np.asarray(sizes, np.float32), multiccd=multiccd,
                              margin=float(np.float32(margin)), ccd_tolerance=1e-6, ccd_iterations=35)
        args = [np.stack([case[idx] for case in batch]).reshape(shape) for idx, shape in enumerate(kernel.shapes)]
        if level == 1:
            result = kernel.simulate_batch(*args)
    if level == 1:
        assert watch.sim_calls == 1
        for check in watch.verdict():
            assert check.ok, check.line()
    else:
        from tests.support import compiled

        neff, result = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path),
                                             simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    valid, dist, pos, frame = (field.reshape(-1, 4, field.shape[-1]) for field in result)
    assert valid.dtype == np.int32
    errors = np.zeros((2, 3))
    for idx, (_, _, expected, choices, numpy_ref) in enumerate(batch):
        unused = valid[idx, :, 0] == 0
        np.testing.assert_array_equal(dist[idx, unused], np.float32(CONTACT_INACTIVE_DIST))
        np.testing.assert_array_equal(pos[idx, unused], 0.)
        np.testing.assert_array_equal(frame[idx, unused], 0.)
        actual = valid[idx, :, 0], dist[idx, :, 0], pos[idx], frame[idx]
        for row, reference in enumerate((expected, numpy_ref)):
            errors[row] = np.maximum(errors[row], _compare(actual, reference, choices, np.float32, True))


@pytest.mark.simulator
def test_owned_outputs():
    from neuron_sim.contact.narrowphase.native_cylinder_pair import kernel as device
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(2)
    pos, mat = cx.temp(5, 3), cx.temp(5, 9)
    primary, *rest = device.emit(cx, pos.rows(1, 2), mat.rows(1, 2), SIZES)
    assert not cx.instructions['DMA']
    for tile in (*primary, *rest, pos, mat):
        cx.release(tile)
    assert not cx.live


def test_duplicate_not_a_tie():
    _, _, expected, choices, _ = _scene(np.float32, EQUAL, COAXIAL, True, 0.)
    duplicate = choices[0, [0, 1, 2, 2]].astype(np.float32)
    with pytest.raises(AssertionError, match='cand_pos'):
        actual = np.ones(4, np.int32), expected[0].astype(np.float32), duplicate, expected[2].astype(np.float32)
        _compare(actual, expected, choices, np.float32)
