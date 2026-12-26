import itertools
import sys
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.convex_ccd.convex_triangle_witness.reference import triangle_witness
from tests.constraint.core.test_efc_jac import compile_program
from tests.primitives.test_prim_recip import program
from tests.support.fixtures import assert_fields


def _reference(first, second):
    vertices = first.astype(np.float64) - second.astype(np.float64)
    basis = (vertices[1:] - vertices[0]).T
    coords = np.linalg.solve(basis.T @ basis, -basis.T @ vertices[0])
    plane = np.r_[1 - coords.sum(), coords]
    candidates = [plane] if np.all(plane >= 0) else []
    for start, end in itertools.combinations(range(3), 2):
        delta = vertices[end] - vertices[start]
        frac = np.clip(-(vertices[start] @ delta) / (delta @ delta), 0, 1)
        weights = np.zeros(3)
        weights[start], weights[end] = 1 - frac, frac
        candidates.append(weights)
    weights = min(candidates, key=lambda row: np.linalg.norm(row @ vertices))
    return weights, weights @ first, weights @ second


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('shift', 'size'), [((-1, -1), 3), ((-1, 1), 2), ((1, 1), 1)],
                         ids=['interior', 'edge', 'vertex'])
def test_nearest_subface(dtype, shift, size):
    coords = np.array([[0, 0], [4, 0], [0, 4]]) + shift
    offset = coords @ [[1, 2, 2], [2, 1, -2]] + [-2, 2, -1]
    second = np.array([[3, 1, 4], [-2, 0, 2], [5, 3, -1]], dtype=dtype)
    first = second + offset.astype(dtype)
    orders = np.array(list(itertools.permutations(range(3))))
    result = triangle_witness(first[orders], second[orders])
    assert np.all(np.count_nonzero(result[0], axis=-1) == size)
    for batch, order in enumerate(orders):
        expected = _reference(first[order], second[order])
        for field, want in zip(result, expected, strict=True):
            assert field.dtype == dtype
            np.testing.assert_array_equal(field[batch], want)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_tied_edges_choose_complete_pair(dtype):
    second = np.array([[0, 1, 2], [1, 3, 5], [2, 4, 8]], dtype=dtype)
    first = second + np.array([[-1, 0, 2], [1, 0, 2], [-1, 0, 2]], dtype=dtype)
    got = triangle_witness(first, second)
    legal = [[0, .5, .5], [.5, .5, 0]] if dtype == np.float32 else [[0, .5, .5]]
    assert any(all(np.array_equal(actual, want) for actual, want in
                   zip(got, (row, row @ first, row @ second), strict=True)) for row in np.array(legal))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_vertex_face_c_contact(dtype):
    model = mujoco.MjModel.from_xml_string('''<mujoco><asset>
      <mesh name="tip" vertex="0 0 -1 0 0 1 1 0 0 -1 0 0 0 1 0 0 -1 0"/></asset>
      <worldbody><geom type="box" size="2 2 .5" pos="0 0 -.5"/>
      <body><freejoint/><geom type="mesh" mesh="tip" margin=".2"/></body></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    center = np.array([.31234567, -.27345678, 1.06234567], dtype=dtype)
    data.qpos[:3] = center
    mujoco.mj_forward(model, data)
    assert data.ncon == 1 and 0 < data.contact[0].dist < model.geom_margin[1]

    corner = center - np.array([0, 0, 1], dtype=dtype)
    face = np.array([[-2, -2, 0], [2, -2, 0], [2, 2, 0]], dtype=dtype)
    weights, tip, base = triangle_witness(np.broadcast_to(corner, face.shape), face)
    assert np.all(weights > 0)
    got = {'contact_dist': np.linalg.norm(tip - base), 'contact_pos': (tip + base) * .5}
    want = {'contact_dist': data.contact[0].dist, 'contact_pos': data.contact[0].pos}
    assert_fields(got, want, 'narrowphase_box_mesh', dtype=dtype)


def _run(first, second, folder=None):
    import nki

    from neuron_sim.contact.convex_ccd.convex_triangle_witness.kernel import emit
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    count = len(first)
    group = (count + 127) // 128
    packed = np.zeros((128 * group, 6, 3), np.float32)
    packed[:count] = np.concatenate((first, second), axis=1)
    data = packed.reshape(128, group, 6, 3)
    kernel, context = program(lambda cx, points: emit(cx, points.rows(0, 3), points.rows(3, 3)), data.shape)
    assert context.peak <= _conv.CAPACITY
    if folder is None:
        with _testing.simulator_only():
            result = nki.simulate(kernel)(data)
    else:
        result, seconds, opcodes = compile_program(SimpleNamespace(function=kernel), (data,), folder)
    assert all(tile.shape == (128, group, 1, 3) and tile.dtype == np.float32 for tile in result)
    return tuple(tile.reshape(-1, 3)[:count] for tile in result)


def _pairs(count):
    orders = list(itertools.permutations(range(3)))
    shifts = ((-1, -1), (-1, 1), (1, 1))
    for index in range(count):
        kind = index % 4
        second = np.array([[3, 1, 4], [-2, 0, 2], [5, 3, -1]], np.float32) + index / np.float32(16)
        if kind == 3:
            diff = [[-1, 0, 2], [1, 0, 2], [-1, 0, 2]]
        else:
            coords = np.array([[0, 0], [4, 0], [0, 4]]) + shifts[kind]
            diff = coords @ [[1, 2, 2], [2, 1, -2]] + [-2, 2, -1]
        order = list(orders[(index // 4) % len(orders)])
        first = second + np.array(diff, np.float32)
        if (index // 4) % 2:
            first, second = second, first
        yield first[order], second[order], order, kind


@pytest.mark.simulator
@pytest.mark.parametrize(('count', 'compiled'), [(1, False), (7, False), (129, False),
                                                 pytest.param(129, True, marks=pytest.mark.compiled)])
def test_subfaces(count, compiled, tmp_path):
    cases = list(_pairs(count))
    first_rows, second_rows, _, _ = zip(*cases, strict=True)
    actual = _run(np.stack(first_rows), np.stack(second_rows), tmp_path if compiled else None)
    errors = np.zeros(3)
    for index, (first, second, order, kind) in enumerate(cases):
        record = np.stack([array[index] for array in actual])
        if kind == 3:
            legal = [np.array(row)[order] for row in ((.5, .5, 0), (0, .5, .5))]
            matches = [row for row in legal if np.array_equal(row > 0, record[0] > 0)]
            assert len(matches) == 1
            row, = matches
            expected = (row, row @ first, row @ second)
        else:
            expected = _reference(first, second)
            assert np.count_nonzero(record[0]) == 3 - kind
            np.testing.assert_array_equal(triangle_witness(first, second), expected)
        np.testing.assert_array_max_ulp(record[0], np.asarray(expected[0], np.float32), maxulp=1)
        for value, target in zip(record[1:], expected[1:], strict=True):
            _check_position(value, target)
        errors = np.maximum(errors, abs(record - expected).max(axis=1))


def _check_position(value, target):
    from tests.support import kernel_contract_checks as _testing

    _testing.assert_kernel_fields('narrowphase_box_mesh', '*', {'contact_pos': value},
                                  {'contact_pos': np.asarray(target, np.float32)})


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)])
def test_face_projection_axes(compiled, tmp_path):
    first, second, expected = [], [], []
    support = np.array([[3, -5, 2], [-2, 4, 1], [6, 1, -3]], np.float32)
    for height, axis, order in itertools.product((0, 3), range(3), ([0, 1, 2], [1, 0, 2])):
        vertices = np.array([[-1, -2, height], [7, -2, height], [-1, 2, height]], np.float32)
        first.append((support + np.roll(vertices, axis, axis=1))[order])
        second.append(support[order])
        weights = np.array([3/8, 1/8, 1/2], np.float32)[order]
        expected.append((weights, weights @ first[-1], weights @ second[-1]))
    result = _run(np.stack(first), np.stack(second), tmp_path if compiled else None)
    weights, witness_a, witness_b = np.swapaxes(expected, 0, 1)
    np.testing.assert_array_max_ulp(result[0], weights, maxulp=1)
    _check_position(result[1], witness_a)
    _check_position(result[2], witness_b)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)])
def test_c_witness_exchange(compiled, tmp_path, monkeypatch):
    numpy_ref = triangle_witness

    def check(first, second):
        result = _run(np.stack((first, second)), np.stack((second, first)), tmp_path if compiled else None)
        weights, tip, base = result
        np.testing.assert_array_equal(weights[0], weights[1])
        np.testing.assert_array_equal(tip[0], base[1])
        np.testing.assert_array_equal(base[0], tip[1])
        expected = numpy_ref(first, second)
        errors = []
        np.testing.assert_array_max_ulp(weights[0], expected[0], maxulp=1)
        for tile, target in zip(result[1:], expected[1:], strict=True):
            _check_position(tile[0], target)
        for tile, target in zip(result, expected, strict=True):
            errors.append(np.max(abs(tile[0] - target)))
        return weights[0], tip[0], base[0]

    monkeypatch.setattr(sys.modules[__name__], 'triangle_witness', check)
    test_vertex_face_c_contact(np.float32)


def test_float64_c_choice():
    test_tied_edges_choose_complete_pair(np.float64)
    test_vertex_face_c_contact(np.float64)
