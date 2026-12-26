"""The keep leaf of the resident coupling programs holds a row whose flag is 0 and passes every other row through.

A batch of 128 rows (one environment per row) holds rows whose flag is 0.0 (held) and rows whose flag is 1.0
(stepping). A held row commits the value at the start of the step, or a number, even where the step computed a NaN
or an Inf. A stepping row commits the step's value with the same bits, even where the value at the start of the
step was a NaN.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.coupling.wiring import _keep
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.resident_plan import Tensor

# The keep leaf is an NKI kernel: building it (every test here) needs the nki package.
pytestmark = pytest.mark.simulator

ROWS = 128
TENSORS = (Tensor((4, 3)), Tensor((4, 2), np.int32), Tensor((3,)), Tensor((), np.int32), Tensor((2, 2, 3)))
FALLBACKS = (None, None, 0., -1, None)


def _bits(value):
    return np.asarray(value).view(np.uint32)


def _run(kernel, values):
    from tests.support.kernel_contract_checks import simulator_only

    args = [np.ascontiguousarray(values[name], dtype).reshape(shape)
            for name, shape, dtype in zip(kernel.reads, kernel.shapes, kernel.dtypes, strict=True)]
    with simulator_only():
        outputs = kernel.simulate_batch(*args)
    outputs = outputs if isinstance(outputs, tuple) else (outputs,)
    return {name: np.asarray(value).reshape(ROWS, -1) for name, value in zip(kernel.writes, outputs, strict=True)}


def _values(rng, tensor):
    width = int(np.prod(tensor.shape))
    if tensor.dtype == np.int32:
        return rng.integers(-1000, 1000, (ROWS, width)).astype(np.int32)
    return rng.uniform(-1, 1, (ROWS, width)).astype(np.float32)


def test_ports_and_groups():
    leaf = _keep.leaf('test_keep', TENSORS, FALLBACKS)
    assert leaf.reads == ('keep_flag', 'keep_old0', 'keep_new0', 'keep_old1', 'keep_new1', 'keep_new2', 'keep_new3',
                          'keep_old4', 'keep_new4')
    assert leaf.writes == tuple(f'keep_out{index}' for index in range(len(TENSORS)))
    assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
    # one group holds as many values as the input limit allows, and every value lands in one group
    many = (Tensor((2, 3)),) * 30
    groups = _keep.groups(many, (None,) * 30)
    assert [index for group in groups for index in group] == list(range(30))
    assert all(1 + 2 * len(group) <= _keep.MAX_INPUTS for group in groups)
    assert len(groups) == -(-30 // ((_keep.MAX_INPUTS - 1) // 2))
    # a value shown as a number takes one input
    shown = _keep.groups(many, (0.,) * 30)
    assert all(1 + len(group) <= _keep.MAX_INPUTS for group in shown)
    # a group never asks for more than one partition holds: one of these fits, two do not
    large = (Tensor((1000, 20)),) * 4
    assert all(len(group) == 1 for group in _keep.groups(large, (None,) * 4))
    with pytest.raises(ValueError, match='needs a number'):
        _keep.stages('test_keep', [('a', Tensor((1,)), 'a', 'new_a', None, None)], 'flag')


def test_stages_name_the_ports():
    items = [('a', Tensor((4, 3)), 'a', 'new_a', 'a', None), ('b', Tensor((3,)), 'b', 'new_b', None, 0.)]
    steps, values, outputs = _keep.stages('test_keep', items, 'held_flag')
    stage, = steps
    assert stage.name == 'test_keep_0' and stage.target.segment == 'test_keep'
    assert stage.inputs == {'keep_flag': 'held_flag', 'keep_old0': 'a', 'keep_new0': 'new_a', 'keep_new1': 'new_b'}
    assert stage.outputs == {'keep_out0': 'keep_a', 'keep_out1': 'keep_b'}
    assert stage.auxiliary['keep_flag'] == _keep.FLAG and stage.auxiliary['keep_out1'] == 'b'
    assert values == {'keep_a': 'a', 'keep_b': 'b'} and outputs == {'a': 'keep_a', 'b': 'keep_b'}


def test_held_rows_keep_and_stepping_rows_pass_through():
    leaf = _keep.leaf('test_keep', TENSORS, FALLBACKS)
    rng = np.random.default_rng(0)
    held = np.zeros(ROWS, bool)
    held[[1, 2, 5, 64, 127]] = True
    values = {'keep_flag': np.where(held, 0., 1.).astype(np.float32)[:, None]}
    for index, tensor in enumerate(TENSORS):
        values[f'keep_new{index}'] = _values(rng, tensor)
        if FALLBACKS[index] is None:
            values[f'keep_old{index}'] = _values(rng, tensor)
    # the step computed a NaN or an Inf in held rows; the value at the start of the step was a NaN in a stepping row
    values['keep_new0'][1, 2] = np.nan
    values['keep_new2'][2, 0] = np.inf
    values['keep_new4'][5, 7] = -np.inf
    values['keep_old0'][3, 1] = np.nan
    values['keep_old4'][4, 0] = np.nan
    actual = _run(leaf, values)
    for index, fallback in enumerate(FALLBACKS):
        result, new = actual[f'keep_out{index}'], values[f'keep_new{index}']
        equal(_bits(result[~held]), _bits(new[~held]), err_msg=str(index))
        if fallback is None:
            equal(_bits(result[held]), _bits(values[f'keep_old{index}'][held]), err_msg=str(index))
        else:
            equal(result[held], fallback, err_msg=str(index))
