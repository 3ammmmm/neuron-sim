"""Convex face clipping and contact manifolds: the reference on closed forms, then the kernel against it.

The last part replays saved clip cases through the reference, the NKI simulator and a trn2 compiled program.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.contact.convex_ccd.convex import reference as convex
from neuron_sim.contact.convex_ccd.convex import reference as numpy_ref
from tests.support import compiled
from tests.support.fixtures import assert_fields


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, expected, dtype, field='contact_pos'):
    assert_fields({field: actual}, {field: np.asarray(expected, dtype=dtype)}, 'narrowphase_box_box', dtype=dtype)


def reference_square(dtype):
    return np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=dtype)


def check_set(points, expected, dtype):
    check(np.unique(points, axis=0), np.unique(expected, axis=0), dtype)


@pytest.mark.parametrize('case', ['offset', 'inside', 'outside', 'enclosing'])
def test_clip_squares(case, dtype):
    face = reference_square(dtype)
    normal = np.array([0, 0, 1], dtype=dtype)
    if case == 'offset':
        subject = face + np.array([1, 1, 0], dtype=dtype)
        expected = (face + 1) / 2
        expected[:, 2] = 0
    elif case == 'inside':
        subject = expected = face / 2
    elif case == 'outside':
        subject = face + np.array([3, 0, 0], dtype=dtype)
        expected = face[:0]
    else:
        subject, expected = face * 2, face
    points, mask = convex.clip(face, subject[::-1], normal, -normal)
    assert points.shape == (16, 3) and mask.shape == (16,) and mask.dtype == bool
    check_set(points[mask], expected, dtype)


@pytest.mark.parametrize('reverse', [False, True])
def test_padded_pentagon(reverse, dtype):
    pentagon = np.array([[-1, -1, 0], [1, -1, 0], [1, 0, 0], [0, 1, 0], [-1, 1, 0]], dtype=dtype)
    face = np.pad(pentagon, ((0, 3), (0, 0)), constant_values=100)
    mask = np.arange(8) < 5
    normal = np.array([0, 0, 1], dtype=dtype)
    outer = reference_square(dtype) * 2
    args = (outer, face, None, mask) if reverse else (face, outer, mask, None)
    points, valid = convex.clip(*args[:2], normal, normal, *args[2:])
    assert valid.shape == (24,) and valid.sum() == 10
    check_set(points[valid], pentagon, dtype)


@pytest.mark.parametrize(('start', 'end', 'clipped', 'valid'), [
    ([-3, 0], [3, 0], [[-1, 0], [1, 0]], True),
    ([0, 2], [2, 0], [[1, 1], [1, 1]], True),
    ([2, 1], [3, 1], [[2, 1], [3, 1]], False),
    ([0, 3], [3, 0], [[2, 1], [1, 2]], False),
])
def test_reference_edge(start, end, clipped, valid, dtype):
    planes = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=dtype)
    edge, keep = convex.clip_edge_to_planes(np.array([*start, 0], dtype), np.array([*end, 0], dtype), planes, planes)
    check(edge, np.column_stack((clipped, [0, 0])), dtype)
    np.testing.assert_array_equal(keep, valid, strict=True)


def test_selection(dtype):
    corners = reference_square(dtype)
    poly = np.concatenate((corners, (corners + np.roll(corners, 1, axis=0)) / 2))
    normal = np.array([0, 0, 1], dtype=dtype)
    np.testing.assert_array_equal(convex.manifold_points(poly, np.ones(8, bool), normal), [0, 2, 1, 3])
    poly[0] = 10000
    np.testing.assert_array_equal(convex.manifold_points(poly, np.arange(8) > 0, normal)[:3], [1, 3, 2])


def test_projections(dtype):
    poly = reference_square(dtype)
    vertical = np.array([0, 0, 1], dtype=dtype)
    diagonal = np.array([1, 0, 1], dtype=dtype)
    check(convex.project_poly_onto_plane(poly, vertical, vertical * 3), poly + vertical, dtype)
    check(convex.project_poly_onto_poly_plane(poly, diagonal, poly + vertical, vertical), poly + diagonal, dtype)
    np.testing.assert_array_equal(convex.point_in_front_of_plane(vertical, vertical, poly + 2 * vertical), True)
    np.testing.assert_array_equal(convex.point_in_front_of_plane(vertical, vertical, poly + vertical), False)


def test_manifold(dtype):
    face = reference_square(dtype)
    normal = np.array([0, 0, 1], dtype=dtype)
    for height in [-0.25, 0, 0.25]:
        subject = face[::-1] / 2 + height * normal
        dist, pos, axes = convex.create_contact_manifold(face, subject, normal, -normal, -normal)
        check(dist, np.full(4, height if height < 0 else 1), dtype, 'contact_dist')
        check(axes, np.tile(normal, (4, 1)), dtype, 'contact_frame')
        if height < 0:
            check_set(pos, face / 2, dtype)
    subject = face[::-1] + np.array([2, 2, -1], dtype=dtype)
    dist, pos, _ = convex.create_contact_manifold(face, subject, normal, -normal, normal)
    check(dist, [-1, 1, 1, 1], dtype, 'contact_dist')
    check(pos[:1], [[1, 1, 0]], dtype)


def test_batch(dtype):
    normal = np.array([0, 0, 1], dtype=dtype)
    face = reference_square(dtype)
    rng = np.random.default_rng(22)
    subjects = face[::-1] + rng.uniform(-2, 2, (3, 5, 1, 3)).astype(dtype)
    masks = np.arange(4) < rng.choice([0, 3, 4], (3, 5, 1))
    points, valid = convex.clip(face, subjects, normal, -normal, subject_mask=masks)
    dist, pos, axes = convex.create_contact_manifold(face, subjects, normal, -normal, normal, subject_mask=masks)
    for index in np.ndindex(3, 5):
        single = convex.clip(face, subjects[index], normal, -normal, subject_mask=masks[index])
        check(points[index], single[0], dtype)
        np.testing.assert_array_equal(valid[index], single[1])
        single = convex.create_contact_manifold(face, subjects[index], normal, -normal, normal,
                                                subject_mask=masks[index])
        check(dist[index], single[0], dtype, 'contact_dist')
        check(pos[index], single[1], dtype)
        check(axes[index], single[2], dtype, 'contact_frame')


def test_tilted_subject(dtype):
    face = reference_square(dtype)
    normal = np.array([0, 0, 1], dtype=dtype)
    subject = (face[::-1] / 2).copy()
    subject[:, 2] = subject[:, 0]
    incident_normal = np.array([1, 0, -1], dtype=dtype) / np.sqrt(dtype(2))
    dist, pos, _ = convex.create_contact_manifold(face, subject, normal, incident_normal, normal)
    active = dist < 0
    check_set(pos[active], [[-0.5, -0.5, 0], [-0.5, 0.5, 0]], dtype)
    check(np.sort(dist), [-0.5, -0.5, 1, 1], dtype, 'contact_dist')


def square():
    return np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], 'f')


def batch(values, count):
    return tuple(np.repeat(np.asarray(value)[None], count, axis=0) for value in values)


def pack(value, shape, dtype):
    if shape[2] == 3:
        if value.ndim == 3:
            value = value.swapaxes(-1, -2)
    return np.ascontiguousarray(value, dtype=dtype).reshape(shape)


def kernel_check(operation, values, width, fields, group=1, folder=None, poison=False):
    import nki

    from neuron_sim.contact.convex_ccd.convex import kernel as _convex
    from tests.support import kernel_contract_checks as _testing

    kernel = _convex.build(G=group, operation=operation, width=width)
    expected = getattr(numpy_ref, operation)(*values)
    expected = expected if isinstance(expected, tuple) else (expected,)
    size = len(values[0])
    for start in range(0, size, 128*group):
        used = min(size-start, 128*group)
        rows = np.pad(np.arange(start, start+used), (0, 128*group-used), constant_values=0)
        args = [pack(value[rows], shape, dtype)
                for value, shape, dtype in zip(values, kernel.shapes, kernel.dtypes, strict=True)]
        if folder is None:
            with _testing.simulator_only():
                actual = nki.simulate(kernel.function)(*args)
            if poison and used < len(rows):
                for arg in args:
                    arg.reshape(len(rows), -1)[used:] = 0
                changed = nki.simulate(kernel.function)(*args)
                for old, new in zip(actual, changed, strict=True):
                    np.testing.assert_array_equal(old.reshape(len(rows), -1)[:used], new.reshape(len(rows), -1)[:used])
        else:
            compiler = compiled.fresh()
            neff, actual = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        for result, reference, field in zip(actual, expected, fields, strict=True):
            if result.shape[2] == 3:
                result = result.swapaxes(-1, -2)
            result = result.reshape(len(rows), *reference.shape[1:])[:used]
            want = reference[start:start+used]
            if field is None:
                assert result.dtype == np.int32
                np.testing.assert_array_equal(result, want)
            else:
                _testing.assert_kernel_fields('narrowphase_box_box', '*', {field: result}, {field: want})


def faces(case):
    ref = square()
    sub = ref[::-1].copy()
    if case == 'offset':
        sub[:, :2] += 1
    elif case == 'inside':
        sub *= .5
    elif case == 'outside':
        sub[:, 0] += 3
    elif case == 'corner':
        sub[:, :2] += 2
    elif case == 'pentagon':
        ref = np.pad(np.insert(ref, 2, [1.5, 0, 0], axis=0), ((0, 2), (0, 0)), mode='edge')
        sub = np.pad(sub, ((0, 3), (0, 0)), mode='edge')
    sub[:, 2] -= .25
    normal = np.array([0, 0, 1], 'f')
    ref_mask = np.arange(len(ref)) < (5 if case == 'pentagon' else 4)
    return ref, sub, normal, -normal, -normal, ref_mask, np.arange(len(sub)) < 4


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['offset', 'inside', 'outside', 'pentagon', 'corner'])
def test_faces(case):
    values = batch(faces(case), 1)
    width = values[0].shape[1]
    kernel_check('clip', values[:4] + values[5:], width, ('contact_pos', None))
    kernel_check('create_contact_manifold', values, width, ('contact_dist', 'contact_pos', 'contact_frame'))


@pytest.mark.simulator
@pytest.mark.parametrize(('start', 'end'), [((-3, 0), (3, 0)), ((2, 1), (3, 1)), ((0, 3), (3, 0))])
def test_kernel_edge(start, end):
    planes = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], 'f')
    values = batch((np.array((*start, 0), 'f'), np.array((*end, 0), 'f'), planes, planes), 1)
    kernel_check('clip_edge_to_planes', values, 4, ('contact_pos', None))


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_first_tie_and_padding(nenv):
    poly, _, normal, *_ = faces('inside')
    poly = np.tile(poly, (3, 1))
    values = batch((poly, np.ones(12, bool), normal), nenv)
    values[1][1::2, :4] = False
    values[1][2::3] = False
    indices = numpy_ref.manifold_points(*values)
    np.testing.assert_array_equal(indices[0], [0, 2, 1, 3])
    if nenv > 1:
        np.testing.assert_array_equal(indices[1], [4, 6, 5, 7])
    kernel_check('manifold_points', values, 12, (None,), group=4 if nenv == 7 else 1, poison=True)


def random_faces():
    values = batch(faces('inside'), 128)
    rng = np.random.default_rng(122)
    for poly, sign in zip(values[:2], (1, -1), strict=True):
        angles = np.arange(4) * np.pi/2 + rng.uniform(-.45, .45, (128, 4))
        poly[:, :, 0] = np.cos(angles) + rng.uniform(-.5, .5, (128, 1))
        poly[:, :, 1] = sign*np.sin(angles) + rng.uniform(-.5, .5, (128, 1))
    return values


def tilted_faces(seed):
    values = random_faces()
    rng = np.random.default_rng(seed)
    values[1][:, :, :2] += rng.uniform(-.6, .6, (128, 1, 2)).astype('f')
    values[1][:, :, 2] += .13 * values[1][:, :, 0]
    values[3][:] = np.array([.13, 0, -1], 'f') / np.sqrt(np.float32(1.0169))
    rotation = np.linalg.qr(rng.normal(size=(128, 3, 3)))[0].astype('f')
    return (*(value @ rotation for value in values[:2]),
            *((value[:, None] @ rotation)[:, 0] for value in values[2:5]), *values[5:])


@pytest.mark.simulator
@pytest.mark.parametrize('tilted', [False, True])
def test_independent_polygons(tilted):
    values = tilted_faces(823) if tilted else random_faces()
    kernel_check('clip', values[:4]+values[5:], 4, ('contact_pos', None))
    kernel_check('create_contact_manifold', values, 4, ('contact_dist', 'contact_pos', 'contact_frame'))


@pytest.mark.simulator
def test_grouped_tilt_and_empty_masks():
    values = batch(faces('inside'), 7)
    ref, sub, ref_norm, sub_norm, axis, ref_mask, sub_mask = values
    sub[:, :, 2] += .5 * sub[:, :, 0]
    sub_norm[:] = np.array([.5, 0., -1.], 'f') / np.sqrt(np.float32(1.25))
    ref_norm *= 2
    axis[:] = -sub_norm
    ref_mask[1] = False
    sub_mask[2] = False
    sub[:, :, 0] += np.arange(7, dtype='f')[:, None] / 8
    sub[:, :, 2] += np.arange(7, dtype='f')[:, None] / 16
    ref[:, :, 0] -= .125
    kernel_check('clip', values[:4]+values[5:], 4, ('contact_pos', None), group=4)
    kernel_check('create_contact_manifold', values, 4, ('contact_dist', 'contact_pos', 'contact_frame'), group=4)


@pytest.mark.compiled
def test_trn2(tmp_path):
    values = tilted_faces(831)
    for index, case in enumerate(('inside', 'corner', 'offset', 'outside')):
        for arg, tied in zip(values, faces(case), strict=True):
            arg[index] = tied
    kernel_check('create_contact_manifold', values, 4, ('contact_dist', 'contact_pos', 'contact_frame'),
                 folder=tmp_path)


@pytest.mark.simulator
def test_capacity():
    from neuron_sim.contact.convex_ccd.convex import kernel as _convex
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    for width in (4, 7, 20):
        for group in (1, 4):
            kernel = _convex.build(G=group, width=width)
            assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    with pytest.raises(_conv.CapacityError, match='nfv_max=20, G=1024: .*212984'):
        _convex.build(G=1024, width=20)
    for model, width in (('boxstack', 4), ('convex', 5)):
        for group in (1, 4):
            assert _testing.check_capacity('_convex', model, group) == _convex.build(G=group, width=width).sbuf_peak


check_reference_points = check


def save_cases(path):
    names = np.array(['inside', 'crossing', 'outside', 'enclosing'])
    ref = np.stack([square()] * len(names))
    subject = np.full_like(ref, 32)
    subject[:, :3, 2] = -.25
    subject[:, :3, :2] = [((0, -.5), (0, .5), (.5, 0)),
                          ((0, -.5), (0, .5), (2, 0)),
                          ((3, -.5), (3, .5), (5, 0)),
                          ((-4, -3), (0, 5), (4, -3))]
    normal = np.tile(np.array([0, 0, 1], np.float32), (len(names), 1))
    points = np.zeros((len(names), 16, 3), np.float32)
    mask = np.zeros(points.shape[:2], bool)
    mask[0, :6] = mask[1, :6] = mask[1, 12:14] = mask[3, 8:] = True
    points[0, :6] = subject[0, [2, 0, 0, 1, 1, 2]]
    lower, upper = (1, -.25, -.25), (1, .25, -.25)
    bottom, top = subject[1, :2]
    points[1, mask[1]] = [lower, bottom, bottom, top, top, upper, lower, upper]
    points[3, 8:] = ref[3, [3, 0, 0, 1, 1, 2, 2, 3]]
    points[3, 8:, 2] = -.25
    np.savez(path, names=names, clipping_poly=ref, subject_poly=subject, clipping_norm=normal,
             subject_norm=-normal, clipping_mask=np.ones(ref.shape[:2], bool),
             subject_mask=np.tile([True, True, True, False], (len(names), 1)), clipping_edge=ref[:, 1:3],
             points=points, mask=mask, count=np.array([6, 8, 0, 8]))


@pytest.fixture(scope='module')
def replay(tmp_path_factory):
    path = tmp_path_factory.mktemp('clip') / 'clip.npz'
    save_cases(path)
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def check_mask(mask, saved, rows):
    valid = saved['mask'][rows]
    np.testing.assert_array_equal(mask.sum(axis=1), saved['count'][rows])
    np.testing.assert_array_equal(mask, valid)
    return valid


def check_points(points, mask, saved, rows):
    from tests.support import kernel_contract_checks as _testing

    valid = check_mask(mask, saved, rows)
    _testing.assert_kernel_fields('narrowphase_box_box', '*', {'contact_pos': points[valid]},
                                  {'contact_pos': saved['points'][rows][valid]})


@pytest.mark.parametrize('row', range(4))
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_closed_form(replay, row, dtype):
    rows = [row]
    args = [replay[key][rows] for key in ('clipping_poly', 'subject_poly', 'clipping_norm', 'subject_norm',
                                          'clipping_mask', 'subject_mask')]
    points, mask = numpy_ref.clip(*(field.astype(dtype) for field in args[:4]), *args[4:])
    assert mask.dtype == np.bool_
    valid = check_mask(mask, replay, rows)
    check_reference_points(points[valid], replay['points'][rows][valid], dtype)
    np.testing.assert_array_equal(replay['clipping_edge'][row], args[0][0, 1:3])


@pytest.mark.simulator
@pytest.mark.parametrize('backend', ['nki', pytest.param('trn2_bir', marks=pytest.mark.compiled)])
def test_replay(replay, backend, tmp_path):
    import nki

    from neuron_sim.contact.convex_ccd.convex import kernel as _convex
    from tests.support import kernel_contract_checks as _testing

    kernel = _convex.build(operation='clip', width=4, G=1)
    if backend == 'trn2_bir':
        compiler = compiled.fresh()
    for count in (1, 7, 129):
        for start in range(0, count, 128):
            rows = np.arange(start, min(start + 128, count)) % len(replay['names'])
            batch = np.pad(rows, (0, 128 - len(rows)), mode='edge')
            args = [pack(replay[key][batch], shape, dtype) for key, shape, dtype in
                    zip(kernel.reads, kernel.shapes, kernel.dtypes, strict=True)]
            if backend == 'nki':
                with _testing.simulator_only():
                    points, mask = nki.simulate(kernel.function)(*args)
            else:
                neff, (points, mask) = compiler.compile_trn2(kernel.function, *args, simulate_compiled=True,
                                                             artifacts_dir=str(tmp_path / f'{count}-{start}'))
                assert Path(neff).stat().st_size > 0
            assert points.shape == (128, 1, 3, 16) and points.dtype == np.float32
            assert mask.shape == (128, 1, 1, 16) and mask.dtype == np.int32
            points = points[:len(rows), 0].swapaxes(-1, -2)
            mask = mask[:len(rows), 0, 0]
            check_points(points, mask, replay, rows)


@pytest.mark.simulator
def test_endpoint_substitution(replay):
    row, = np.flatnonzero(replay['names'] == 'crossing')
    wrong = replay['points'][[row]]
    wrong[0, 0] = replay['subject_poly'][row, 2]
    with pytest.raises(AssertionError, match='contact_pos'):
        check_points(wrong, replay['mask'][[row]], replay, [row])
