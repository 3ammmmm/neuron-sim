from types import MappingProxyType

import numpy as np
import pytest

from neuron_sim.io.usd.usd_xform_declarations import XformOp, XformStack, read_xform_declarations

RESET = '!resetXformStack!'
INV = '!invert!'
OUTER = 'xformOp:translate:rig:pivot'
INNER = 'xformOp:translate:scalePivot'
TURN = 'xformOp:rotateZ'
SIZE = 'xformOp:scale'


@pytest.mark.parametrize('attributes, reset', [
    ({}, None), ({'xformOpOrder': [], SIZE: None}, None), ({'xformOpOrder': [RESET]}, 0),
])
def test_empty_stack(attributes, reset):
    assert read_xform_declarations(attributes) == XformStack((), reset, ())


def test_nested_pivots_and_raw_indices():
    order = [RESET, OUTER, TURN, INNER, SIZE, INV + INNER, INV + OUTER]
    attributes = {SIZE: [1, 2, 3], INNER: [4, 0, 0], TURN: 45, OUTER: [1, 1, 1], 'xformOpOrder': order}
    result = read_xform_declarations(attributes)
    assert result.reset_index == 0
    assert result.pivot_groups == ((1, 6), (3, 5))
    assert result.operations == (
        XformOp(1, OUTER, OUTER, 'translate', 'rig:pivot', None),
        XformOp(2, TURN, TURN, 'rotateZ', '', None),
        XformOp(3, INNER, INNER, 'translate', 'scalePivot', None),
        XformOp(4, SIZE, SIZE, 'scale', '', None),
        XformOp(5, INV + INNER, INNER, 'translate', 'scalePivot', 3),
        XformOp(6, INV + OUTER, OUTER, 'translate', 'rig:pivot', 1),
    )


def test_disjoint_groups_ignore_unpaired_translation():
    offset = 'xformOp:translate'
    order = (offset, OUTER, TURN, INV + OUTER, INNER, SIZE, INV + INNER)
    attributes = {offset: [0] * 3, INNER: [1] * 3, OUTER: [2] * 3, SIZE: [0] * 3, TURN: 0}
    result = read_xform_declarations({'xformOpOrder': order, **attributes})
    assert result.pivot_groups == ((1, 3), (4, 6))
    assert tuple(op.name for op in result.operations) == order
    assert result.reset_index is None


@pytest.mark.parametrize('kind, value', [
    ('rotateX', 10), ('rotateZYX', [0, 30, 60]), ('scale', [-1, 2, 3]), ('scaleY', -3),
    ('orient', [0, 0, 0, 1]), ('transform', np.diag([1e-100, 1e-100, 1e-100, 1e-100])),
])
def test_non_pivot_inverse(kind, value):
    source = 'xformOp:' + kind + ':local'
    result = read_xform_declarations({'xformOpOrder': [source, INV + source], source: value})
    assert result.operations == (
        XformOp(0, source, source, kind, 'local', None),
        XformOp(1, INV + source, source, kind, 'local', 0),
    )
    assert result.pivot_groups == ()


@pytest.mark.parametrize('order, index, reason', [
    ([TURN, RESET], 1, 'reset must'),
    ([RESET, RESET], 1, 'reset must'),
    ([OUTER, RESET, INV + OUTER], 1, 'reset must'),
    ([TURN, TURN], 1, r'duplicate of xformOpOrder\[0\]'),
    ([OUTER, INV + OUTER, INV + OUTER], 2, r'duplicate of xformOpOrder\[1\]'),
    ([INV + OUTER, OUTER], 0, 'no preceding'),
    ([OUTER, INV + INNER], 1, 'no preceding'),
    ([OUTER, INNER, INV + OUTER, INV + INNER], 2, 'crossing pivot'),
    ([TURN, 'xformOp:rotateZ:absent'], 1, 'missing source attribute xformOp:rotateZ:absent'),
    ([INV + SIZE], 0, 'missing source attribute xformOp:scale'),
    ([INV + RESET], 0, 'invalid operation'),
    ([INV + INV + TURN], 0, 'invalid operation'),
    (['xformOp:rotateXX'], 0, 'invalid operation'),
    (['xformOp:translate:'], 0, 'invalid operation'),
    (['xformOp:translate::pivot'], 0, 'invalid operation'),
    (['xformOp:scale:bad-name'], 0, 'invalid operation'),
    (['translate'], 0, 'invalid operation'),
    ([TURN, 3], 1, 'string token'),
])
def test_located_errors(order, index, reason):
    attributes = {'xformOpOrder': order, TURN: 90, OUTER: [1, 2, 3], INNER: [4, 5, 6]}
    with pytest.raises(ValueError, match=rf'^xformOpOrder\[{index}\] .*{reason}') as caught:
        read_xform_declarations(attributes)
    assert repr(order[index]) in str(caught.value)


def test_inverse_cannot_author_a_second_value():
    attributes = {'xformOpOrder': [TURN, INV + TURN], TURN: 30, INV + TURN: -30}
    with pytest.raises(ValueError, match=r'\[1\].*conflicts with xformOp:rotateZ'):
        read_xform_declarations(attributes)


@pytest.mark.parametrize('order', [None, TURN, {TURN}, np.array([[TURN]]), np.array(TURN)])
def test_invalid_order_container(order):
    with pytest.raises(ValueError, match='xformOpOrder.*token array'):
        read_xform_declarations({'xformOpOrder': order})


@pytest.mark.parametrize('source, value', [
    (SIZE, 1), (TURN, [1]), (TURN, True), (TURN, '90'), (OUTER, [1, 2, np.nan]),
    (SIZE, [1, np.inf, 2]), ('xformOp:transform', np.eye(3)), ('xformOp:orient', [1, [0, 0, 0]]),
])
def test_bad_attribute(source, value):
    with pytest.raises(ValueError, match=rf'\[0\].*{source}.*numeric'):
        read_xform_declarations({'xformOpOrder': [source], source: value})


@pytest.mark.parametrize('source, value, reason', [
    (SIZE, [1, 0, -2], 'zero scale'), ('xformOp:scaleX', 0, 'zero scale'),
    ('xformOp:orient', [0] * 4, 'zero quaternion'), ('xformOp:transform', np.ones((4, 4)), 'singular matrix'),
])
def test_non_invertible_source(source, value, reason):
    with pytest.raises(ValueError, match=rf'\[1\].*!invert!{source}.*non-invertible {reason}'):
        read_xform_declarations({'xformOpOrder': [source, INV + source], source: value})


def test_input_unchanged_on_success_and_failure():
    order = np.array([RESET, SIZE, INV + SIZE])
    scale = np.array([2, -3, 4], dtype=np.float32)
    attributes = {'xformOpOrder': order, SIZE: scale, 'extra': [42]}
    result = read_xform_declarations(MappingProxyType(attributes))
    np.testing.assert_array_equal(scale, [2, -3, 4])
    scale[0] = 0
    with pytest.raises(ValueError, match='zero scale'):
        read_xform_declarations(attributes)
    assert list(attributes) == ['xformOpOrder', SIZE, 'extra']
    assert attributes[SIZE] is scale and attributes['xformOpOrder'] is order
    assert attributes['extra'] == [42]
    np.testing.assert_array_equal(order, [RESET, SIZE, INV + SIZE])
    np.testing.assert_array_equal(scale, [0, -3, 4])
    order[1] = 'changed'
    assert result.operations[0].name == SIZE
