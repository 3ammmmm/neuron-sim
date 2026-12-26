from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.slots.single_candidate_lookup import candidate_position
from tests.contact.slots.test_single_candidate_lookup import scene
from tests.support.compiled import fresh


def check(layout, queries, expected, compiled, directory):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.slots import single_pair_candidate_lookup as device

    nenv, records, _ = queries.shape
    group = (nenv + 127) // 128
    cx = _conv.Context(group)
    geom, dim = cx.temp(records, 2, nl.int32), cx.temp(records, 1, nl.int32)
    result = device.emit(cx, layout, geom, dim)
    assert cx.live == 4 * group * records * 4
    shapes, dtypes, ops, target = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops), result.slot

    @nki.jit
    def probe(pairs, dims):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[0], src=pairs)
        nisa.dma_copy(dst=slots[1], src=dims)
        device.execute_ops(slots, ops)
        out = nl.ndarray(shapes[target], nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[target])
        return out

    padded = np.full((128 * group, records, 3), -1, np.int32)
    padded[:nenv] = queries
    packed = padded.reshape(128, group, records, 3)
    args = tuple(np.ascontiguousarray(part) for part in (packed[..., :2], packed[..., 2:]))
    if compiled:
        compiler = fresh()
        neff, actual = compiler.compile_trn2(probe, *args, artifacts_dir=str(directory), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            actual = nki.simulate(probe)(*args)
    assert actual.shape == (128, group, 1, records) and actual.dtype == np.int32
    reference = [[candidate_position(layout, *identity) for identity in row] for row in queries]
    np.testing.assert_array_equal([[pos if pos is not None else -1 for pos in row] for row in reference], expected)
    np.testing.assert_array_equal(actual.reshape(-1, records)[:nenv], expected)
    np.testing.assert_array_equal(actual.reshape(-1, records)[nenv:], -1)


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'bir'])
@pytest.mark.parametrize('nenv,dtype', [(1, np.float32), (7, np.float64), (129, np.float32)])
def test_c_active_rows(compiled, nenv, dtype, tmp_path):
    dims = (1, 3, 3, 3, 1)
    model, _, layout = scene(['sphere'] * 5, [('floor', f's{index}', dim) for index, dim in enumerate(dims)])
    heights = [[1, 1, .11, .12, 1], [.13, .14, 1, 1, .15], [1] * 5, [.11, .12, .13, .14, .15]]
    state = mujoco.MjData(model)
    queries = np.full((nenv, 5, 3), -1, np.int32)
    expected = np.full((nenv, 5), -1, np.int32)
    for env in range(nenv):
        state.qpos[:] = np.asarray(heights[env % 4], dtype=dtype)
        mujoco.mj_forward(model, state)
        active = np.flatnonzero(state.qpos < .25) + 1
        np.testing.assert_array_equal(np.sort(state.contact.geom[:, 1]), active)
        for row, contact in enumerate(state.contact):
            first, second = contact.geom
            assert first == 0 and contact.dim == dims[second - 1]
            queries[env, row] = (second, first, contact.dim) if env % 2 else (first, second, contact.dim)
            expected[env, row] = dims[:second - 1].count(contact.dim)
    check(layout, queries, expected, compiled, tmp_path)


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'bir'])
@pytest.mark.parametrize('cap', [None, 2])
def test_unsupported_ranges(compiled, cap, tmp_path):
    _, _, layout = scene(['capsule', 'sphere', 'sphere', 'sphere'],
                         [('floor', 's0', 3), ('s1', 's2', 3), ('s0', 's1', 1),
                          ('s0', 's1', 1), ('s2', 's3', 6)], cap)
    queries = np.array([[(1, 0, 3), (3, 2, 3), (1, 2, 1), (4, 3, 6), (3, 4, 3), (0, 4, 6)]], np.int32)
    check(layout, queries, [[-1, 2 if cap is None else -1, -1, 0, -1, -1]], compiled, tmp_path)
