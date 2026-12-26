from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support import compiled
from tests.support.fixtures import assert_fields
from neuron_sim.contact.convex_ccd.convex_segment_witness import segment_witness


def _probe(group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.contact.convex_ccd import separated_segment_witness as _separated_segment_witness
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(group)
    inputs = [cx.temp(2, 3) for _ in range(2)]
    indices = tuple(point.slot for point in _separated_segment_witness.emit(cx, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(support1, support2):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=support1)
        nisa.dma_copy(dst=slots[1], src=support2)
        _conv.execute_ops(slots, ops)
        result = []
        for index in indices:
            point = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=point, src=slots[index])
            result.append(point)
        return tuple(result)

    return kernel, cx.peak


def _edge_tip(dtype):
    tip = np.array([1.042, .213, 1.023], dtype=dtype)
    center = tip.astype(np.float64) + [1, 0, 0]
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><asset>
      <mesh name="oct" vertex="-1 0 0  1 0 0  0 -1 0  0 1 0  0 0 -1  0 0 1"/>
      </asset><worldbody><geom type="box" size="1 1 1" margin=".1"/>
      <body pos="{' '.join(map(str, center))}"><freejoint/><geom type="mesh" mesh="oct"/></body>
      </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    points = np.empty((2, 3))
    assert 0 < mujoco.mj_geomDistance(model, data, 0, 1, .1, points.ravel()) < .1
    assert data.ncon == 1
    edge = [[1, -1, 1], [1, 1, 1]]
    return np.array([edge, [tip, tip]], dtype=dtype), points


SHIFT = np.array([8, -3, 2])
CASE_COUNT = 10


def _cases(count, dtype):
    mesh, mesh_points = _edge_tip(dtype)
    pairs, references = [], []
    for lane in range(count):
        case = lane % CASE_COUNT
        start = {1: 2, 2: -6}.get(case, -1)
        base = np.array([[4, -2, 3], [0, 6, 7]]) + lane // CASE_COUNT
        offset = np.array([2, 1, -2]) + np.outer([start, start + 4], [1, 2, 2])
        pair = np.array([base + offset, base], dtype=dtype)
        if case == 3:
            pair = pair[:, ::-1].copy()
        elif case == 4:
            pair += SHIFT
        elif case == 5:
            pair[0] = pair[1] + [1, -1, 0]
        elif case == 6:
            pairs.append(mesh)
            references.append(mesh_points)
            continue
        elif case in (7, 8):
            scale = 2.**(-53 if case == 7 else -50)
            pair = np.array([[[scale, 3, 0], [-3 * scale, 7, 0]], [[0, 2, 0], [0, 6, 0]]], dtype=dtype)
        elif case == 9:
            pair[0, 1] += np.array([.31, -.23, .17], dtype=dtype)
        points = pair.astype(np.float64)
        start_diff, end_diff = points[0] - points[1]
        direction = end_diff - start_diff
        curvature = mujoco.mju_dot3(direction, direction)
        if curvature < 1e-30:
            expected = points[:, 1]
        else:
            weight = np.zeros(1)
            gradient = mujoco.mju_dot3(start_diff, direction) / curvature
            rank = mujoco.mju_boxQP(weight, np.empty((1, 8)), None, np.ones((1, 1)),
                                    np.array([gradient]), np.zeros(1), np.ones(1))
            assert rank >= 0
            expected = np.empty((2, 3))
            for side in range(2):
                mujoco.mju_addScl3(expected[side], points[side, 0], points[side, 1] - points[side, 0], weight[0])
        pairs.append(pair)
        references.append(expected)
    return np.stack(pairs), np.stack(references)


def _check(actual, pairs, expected):
    dtype = pairs.dtype
    assert actual.shape == expected.shape and actual.dtype == dtype
    cases = np.arange(len(pairs)) % CASE_COUNT
    for lane in np.flatnonzero(cases == 5):
        legal = (0, 1) if dtype == np.float32 else (1,)
        assert any(np.array_equal(actual[lane], pairs[lane, :, endpoint]) for endpoint in legal)
    unique = cases != 5
    points, reference = actual[unique], expected[unique]
    for side in range(2):
        assert_fields(dict(contact_pos=points[:, side]), dict(contact_pos=reference[:, side]),
                      'narrowphase_box_mesh', dtype=dtype)
    assert_fields(dict(contact_dist=np.linalg.norm(points[:, 0] - points[:, 1], axis=-1),
                       contact_pos=points.mean(axis=1)),
                  dict(contact_dist=np.linalg.norm(reference[:, 0] - reference[:, 1], axis=-1),
                       contact_pos=reference.mean(axis=1)), 'narrowphase_box_mesh', dtype=dtype)
    exact = (cases < 5) | np.isin(cases, (7, 8))
    np.testing.assert_array_equal(actual[exact], expected[exact])
    if len(actual) >= 7:
        np.testing.assert_array_equal(actual[3], actual[0])
        np.testing.assert_array_equal(actual[4] - actual[0], np.broadcast_to(SHIFT, (2, 3)))
        np.testing.assert_array_equal(actual[4, 0] - actual[4, 1], actual[0, 0] - actual[0, 1])


def test_double_reference():
    pairs, expected = _cases(CASE_COUNT, np.float64)
    _check(np.stack(segment_witness(pairs[:, 0], pairs[:, 1]), axis=1), pairs, expected)


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('level', [1, pytest.param(2, marks=pytest.mark.compiled)], ids=['nki', 'bir'])
def test_segment_witness(count, level, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    pairs, expected = _cases(count, np.float32)
    group = (count + 127) // 128
    kernel, peak = _probe(group)
    padded = pairs[np.arange(128 * group) % count]
    args = [np.ascontiguousarray(padded[:, side].reshape(128, group, 2, 3)) for side in range(2)]
    if level == 1:
        with _testing.simulator_only():
            outputs = nki.simulate(kernel)(*args)
    else:
        compiler = compiled.fresh()
        neff, outputs = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    assert len(outputs) == 2 and all(point.shape == (128, group, 1, 3) for point in outputs)
    actual = np.stack([point.reshape(128 * group, 3)[:count] for point in outputs], axis=1)
    _check(actual, pairs, expected)
    numpy_ref = np.stack(segment_witness(pairs[:, 0], pairs[:, 1]), axis=1)
    unique = np.arange(count) % CASE_COUNT != 5
    _testing.assert_kernel_fields('narrowphase_box_mesh', '*', dict(contact_pos=actual[unique]),
                                  dict(contact_pos=numpy_ref[unique]))
