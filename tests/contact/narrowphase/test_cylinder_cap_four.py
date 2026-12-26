"""Four-slot reduction of a cylinder cap contour: the reference replay, then the kernel simulated and compiled.
"""

from itertools import combinations, permutations
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.contact.narrowphase.native_cylinder_pair import reference as numpy_ref
from tests.contact.narrowphase.test_native_cylinder_pair import _check, _reference


def wrapper(group, width, dedup=True):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.contact.narrowphase import cylinder_cap_four as _cylinder_cap_four
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(group)
    poly, count = cx.temp(3, width), cx.temp(1, 1, nl.int32)
    ports = [tile.slot for tile in _cylinder_cap_four.emit(cx, poly, count, dedup=dedup)]
    assert cx.live == 4 * group * (3*width + 1 + 8)
    specs, ops = tuple(zip(cx.shapes, cx.dtypes, strict=True)), tuple(cx.ops)

    @nki.jit
    def kernel(vertices, lengths):
        slots = [nl.ndarray(shape, dtype, buffer=nl.sbuf) for shape, dtype in specs]
        nisa.dma_copy(dst=slots[0], src=vertices)
        nisa.dma_copy(dst=slots[1], src=lengths)
        _cylinder_cap_four.execute_ops(slots, ops)
        outputs = []
        for port in ports:
            value = nl.ndarray(specs[port][0], nl.int32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=value, src=slots[port])
            outputs.append(value)
        return tuple(outputs)

    return kernel, cx.peak


def replay(dtype):
    inputs, expected = _reference(dtype, (0, 0, .55), (0, 0, 0), True, sizes=((.2, .3), (.2, .3)))
    packs = []
    pack = numpy_ref._pack

    def observe(points, keep):
        result = pack(points, keep)
        packs.append(result)
        return result

    with patch.object(numpy_ref, '_pack', observe):
        actual = numpy_ref.native_cylinder_pair(*inputs)
    contour, count = packs[16]
    assert count.item() == (24 if dtype == np.float32 else 16)
    contour = contour[0, :count.item()]
    depth = contour[:, 2] - (inputs[0][2] + inputs[2][1])
    positions = contour.copy()
    positions[:, 2] -= dtype(.5)*depth
    frames = np.tile(numpy_ref._math.make_frame(np.array([0, 0, 1], dtype)), (len(contour), 1, 1))
    candidates = None
    if dtype == np.float32:
        angles = np.arange(16) * (np.pi/8)
        radius = float(inputs[2][0])
        vertices = np.column_stack((radius*np.cos(angles), radius*np.sin(angles), np.full(16, float(inputs[3][2])/2)))
        quads = vertices[np.array(list(combinations(range(16), 4)))]

        def area(points):
            return .5*np.linalg.norm(np.cross(points[..., 2, :] - points[..., 0, :],
                                               points[..., 3, :] - points[..., 1, :]), axis=-1)

        target = area(expected['contact_pos'])
        candidates = quads[np.abs(area(quads)-target) <= 16*np.finfo(dtype).eps*target]
        assert len(candidates) > 1
    _check(actual, expected, dtype, candidates)
    if dtype == np.float64:
        for field, name in zip(actual[1:], ('contact_dist', 'contact_pos', 'contact_frame'), strict=True):
            np.testing.assert_array_equal(field, expected[name])
    return contour, (depth, positions, frames), expected, candidates


def check_group(indices, records, expected, candidates):
    from tests.support import kernel_contract_checks as _testing

    actual = (np.ones(4, bool), *(field[indices] for field in records))
    _check(actual, expected, np.float32, candidates)
    orders = np.array(list(permutations(range(4))))
    errors = ((actual[2][orders][None] - candidates[:, None])**2).sum(axis=(-2, -1))
    candidate, order = np.unravel_index(errors.argmin(), errors.shape)
    target = dict(expected, contact_pos=candidates[candidate])
    got = {key: field[orders[order]] for key, field in zip(('contact_dist', 'contact_pos', 'contact_frame'),
                                                           actual[1:], strict=True)}
    _testing.assert_kernel_fields('narrowphase_cylinder_cylinder', '*', got,
                                  {key: field.astype(np.float32) for key, field in target.items()})
    return [np.abs(got[key] - target[key]).max() for key in got]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reference(dtype):
    replay(dtype)


@pytest.mark.simulator
@pytest.mark.parametrize('duplicate', [False, True])
def test_reject_wrong_group(duplicate):
    _, records, expected, candidates = replay(np.float32)
    legal = candidates[0]
    indices = np.linalg.norm(records[1][:, None] - legal, axis=2).argmin(axis=0)
    check_group(indices, records, expected, candidates)
    indices[-1] = indices[0] if duplicate else np.linalg.norm(records[1] - candidates[-1, 0], axis=1).argmin()
    with pytest.raises(AssertionError, match='contact_pos'):
        check_group(indices, records, expected, candidates)


@pytest.mark.simulator
@pytest.mark.parametrize(('nenv', 'compiled'), [(1, False), (7, False), (129, False),
                                                pytest.param(7, True, marks=pytest.mark.compiled),
                                                pytest.param(129, True, marks=pytest.mark.compiled)])
def test_reduction(nenv, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    contour, records, expected, candidates = replay(np.float32)
    square = np.array([[1, 0, 0], [0, 2, 0], [-1, 0, 0], [0, -1, 0]], np.float32)
    cases = [(contour, None), (square[[0, 1, 1, 2, 3, 0]], [1, 3, 4, 5]),
             (square[[0, 1, 1, 0]], [0, 1, 2, 3]), (square[:0], []),
             (square[[2]*8], [0]), (square[:2], [0, 1]), (square[[0, 0, 1, 1, 0]], [2, 4])]
    irregular = square[[0, 1, 2, 3, 3]].copy()
    irregular[-1] = [.75, -.4, 0]
    cases.append((irregular, [0, 1, 2, 3]))
    near = square[[0, 1, 2, 0, 0]].copy()
    near[3, 2] = 1e-9
    cases.append((near, [1, 2, 3, 4]))
    rng = np.random.default_rng(148)
    for size in range(6, 24):
        angles = np.arange(size)*2*np.pi/size + rng.uniform(-.3, .3, size)/size
        points = (np.column_stack((np.cos(angles), np.sin(angles))) @ rng.normal(size=(2, 3))).astype(np.float32)
        chosen = numpy_ref._hull4(points[None], np.array([size]))[0]
        source = np.nonzero((chosen[:, None] == points).all(axis=2))[1]
        assert len(source) == 4
        cases.append((points, source))
    group, width = (nenv+127)//128, len(contour)
    kernel, peak = wrapper(group, width)
    vertices = np.full((128*group, 3, width), 123, np.float32)
    lengths = np.zeros((128*group, 1, 1), np.int32)
    for env in range(nenv):
        points, _ = cases[env % len(cases)]
        vertices[env, :, :len(points)] = points.T
        lengths[env] = len(points)
    args = vertices.reshape(128, group, 3, width), lengths.reshape(128, group, 1, 1)
    if compiled:
        from tests.support.compiled import fresh

        compiler = fresh()
        neff, result = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size
    else:
        with _testing.simulator_only():
            result = nki.simulate(kernel)(*args)
    indices, valid = (value.reshape(-1, 4) for value in result)
    assert indices.dtype == valid.dtype == np.int32
    errors = np.zeros(3)
    for env in range(nenv):
        points, wanted = cases[env % len(cases)]
        size = 4 if wanted is None else len(wanted)
        np.testing.assert_array_equal(valid[env], np.arange(4) < size)
        selected = indices[env, :size]
        assert np.all((0 <= selected) & (selected < len(points)))
        assert np.all(indices[env, size:] == 0)
        if wanted is not None:
            np.testing.assert_array_equal(selected, wanted)
        else:
            assert np.all(np.any(points[selected] != points[(selected-1) % len(points)], axis=1))
            assert np.count_nonzero(selected <= np.roll(selected, 1)) == 1
            errors = np.maximum(errors, check_group(selected, records, expected, candidates))


def _repeated_contours():
    """Clipped face rings longer than four with exact repeats, as the face clip can emit them."""
    square = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], np.float32)
    cases = [square[[0, 1, 1, 3, 2]], square[[0, 1, 1, 2, 3]], square[[0, 0, 1, 2, 3, 3]],
             square[[0, 1, 2, 2, 3, 0]]]
    rng = np.random.default_rng(311)
    for size in range(4, 9):
        angles = np.sort(rng.uniform(0, 2*np.pi, size))
        ring = np.column_stack((np.round(8*np.cos(angles))/8, np.round(8*np.sin(angles))/8, np.zeros(size)))
        cases.append(np.repeat(ring, rng.integers(1, 3, size), axis=0).astype(np.float32))
    return [points for points in cases if len(points) > 4]


def test_repeated_contour_reference():
    from neuron_sim.contact.convex_ccd.narrowphase_convex_convex import reference as face_ref

    points = _repeated_contours()[0]
    selected = face_ref._reduce(points[None].astype(np.float64), np.ones((1, len(points)), bool),
                                np.array([False]), points[None, :2])[0]
    np.testing.assert_array_equal(selected, [0, 1, 2, 3])
    assert len(np.unique(points[selected], axis=0)) == 3


@pytest.mark.simulator
def test_face_reduce_keeps_repeats():
    """The convex face reduction asks for the walk without deduplication."""
    import nki.language as nl

    from neuron_sim.contact.convex_ccd.narrowphase_convex_convex import kernel as face_kernel
    from neuron_sim.runtime import conv as _conv

    calls = []
    emit = face_kernel._cylinder_cap_four.emit

    def observe(*args, **kwargs):
        calls.append(kwargs)
        return emit(*args, **kwargs)

    cx, width = _conv.Context(1), 6
    tiles = [cx.temp(rows, width) for rows in (3, 1, 3, 9)]
    mask, edge = cx.temp(1, width, nl.int32), cx.temp(1, 1)
    polygon, dist, pos, frames = tiles
    with patch.object(face_kernel._cylinder_cap_four, 'emit', observe):
        face_kernel._reduce(cx, polygon, mask, dist, pos, frames, edge)
    assert calls == [{'dedup': False}]


@pytest.mark.simulator
def test_reduction_without_dedup():
    import nki

    from neuron_sim.contact.convex_ccd.narrowphase_convex_convex import reference as face_ref
    from tests.support import kernel_contract_checks as _testing

    cases = _repeated_contours()
    width = max(len(points) for points in cases)
    kernel, _ = wrapper(1, width, dedup=False)
    vertices = np.full((128, 3, width), 123, np.float32)
    lengths = np.zeros((128, 1, 1), np.int32)
    for env, points in enumerate(cases):
        vertices[env, :, :len(points)] = points.T
        lengths[env] = len(points)
    with _testing.simulator_only():
        result = nki.simulate(kernel)(vertices.reshape(128, 1, 3, width), lengths.reshape(128, 1, 1, 1))
    indices, valid = (value.reshape(-1, 4) for value in result)
    for env, points in enumerate(cases):
        wanted = face_ref._reduce(points[None].astype(np.float64), np.ones((1, len(points)), bool),
                                  np.array([False]), points[None, :2])[0]
        np.testing.assert_array_equal(valid[env], [1, 1, 1, 1])
        np.testing.assert_array_equal(indices[env], wanted)
    np.testing.assert_array_equal(indices[0], [0, 1, 2, 3])
