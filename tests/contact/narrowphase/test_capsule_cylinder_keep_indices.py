from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.contact.narrowphase.capsule_cylinder_kept_indices import kept_indices
from tests.contact.narrowphase.test_kept_indices import CASES, _c_indices
from tests.constraint.core.test_efc_jac import compile_program

SEGMENT = 'narrowphase_capsule_cylinder'
TIE = ([True] * 4, [(1, 2**-13, 0), (1.5, 0, 0), (4, 0, 0), (7, 0, 0)])


def _program(group):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.narrowphase.capsule_cylinder_keep_indices import emit

    cx = _conv.Context(group)
    inputs = [cx.temp(1, 3), cx.temp(4, 1, nl.int32), cx.temp(4, 3), cx.temp(1, 1)]
    outputs = emit(cx, *inputs)
    assert cx.live == 4 * group * sum(np.prod(tile.shape) for tile in (*inputs, *outputs))
    indices = tuple(tile.slot for tile in outputs)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(main, valid, pos, tolerance):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate((main, valid, pos, tolerance)):
            nisa.dma_copy(dst=slots[index], src=value)
        _conv.execute_ops(slots, ops)
        results = []
        for index in indices:
            out = nl.ndarray(shapes[index], nl.int32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return kernel, cx.peak


def _batch(count, first, dtype):
    cases = [first, 'invalid_then_new', 'duplicate_kept', 'all_distinct', 'tie', 'miss', 'duplicate_main']
    names = [cases[index % len(cases)] for index in range(count)]
    samples = {**CASES, 'tie': TIE, 'miss': ([False] * 4, CASES['all_distinct'][1])}
    valid, offsets = zip(*(samples[name] for name in names), strict=True)
    main = np.tile(np.array([2, -1, 4], dtype=dtype), (count, 1))
    scale = np.where(np.arange(count) % 2, .5, 1).astype(dtype)
    pos = main[:, None] + np.array(offsets, dtype=dtype) * scale[:, None, None]
    return names, (main, np.array(valid), pos, scale)


def _fields(indices, counts):
    return dict(source_indices=indices, valid_length=counts)


def _reference(names, inputs, actual):
    rows, lengths = [], []
    for name, got, args in zip(names, actual, zip(*inputs, strict=True), strict=True):
        main, valid, pos, tolerance = args
        kept = _c_indices(*args)
        if name == 'tie' and main.dtype == np.float32:
            distance = mujoco.mju_dist3(main.astype('d'), pos[0].astype('d'))
            assert abs(distance - float(tolerance)) <= 16 * np.finfo('f').eps * distance
            alternative = valid.copy()
            alternative[0] = False
            other = _c_indices(main, alternative, pos, tolerance)
            if got.tolist() == other + [-1] * (5 - len(other)):
                kept = other
        rows.append(kept + [-1] * (5 - len(kept)))
        lengths.append(len(kept))
    return _fields(np.array(rows), np.array(lengths))


def test_double_reference():
    names, inputs = _batch(7, 'duplicate_main', np.float64)
    indices = kept_indices(*inputs)
    assert_fields(_fields(indices, (indices >= 0).sum(1)), _reference(names, inputs, indices), SEGMENT)


@pytest.mark.simulator
@pytest.mark.parametrize(('count', 'case'), [(1, 'duplicate_main'), (7, 'all_distinct'), (129, 'invalid_then_new')])
@pytest.mark.parametrize('level', ['nki', pytest.param('compiled', marks=pytest.mark.compiled)])
def test_selection(count, case, level, tmp_path):
    import nki
    from tests.support import kernel_contract_checks as _testing

    names, inputs = _batch(count, case, np.float32)
    main, valid, pos, tolerance = inputs
    group = (count + 127) // 128
    lanes = np.arange(128 * group) % count
    args = [value[lanes].reshape(128, group, *value.shape[1:]) for value in
            (main[:, None], valid[:, :, None].astype('i'), pos, tolerance[:, None, None])]
    kernel, peak = _program(group)
    if level == 'nki':
        with _testing.simulator_only():
            indices, length = nki.simulate(kernel)(*args)
    else:
        (indices, length), _, opcodes = compile_program(SimpleNamespace(function=kernel), args, tmp_path)
    assert indices.shape == (128, group, 5, 1) and length.shape == (128, group, 1, 1)
    got = _fields(indices.reshape(-1, 5)[:count], length.ravel()[:count])
    assert_fields(got, _reference(names, inputs, got['source_indices']), SEGMENT, dtype=np.float32)
    numpy_ref = kept_indices(*inputs)
    assert_fields(_fields(numpy_ref, (numpy_ref >= 0).sum(1)), _reference(names, inputs, numpy_ref), SEGMENT,
                  dtype=np.float32)
    unique = np.array(names) != 'tie'
    _testing.assert_kernel_fields(SEGMENT, '*', {key: val[unique] for key, val in got.items()},
                                  _fields(numpy_ref[unique], (numpy_ref[unique] >= 0).sum(1)))
