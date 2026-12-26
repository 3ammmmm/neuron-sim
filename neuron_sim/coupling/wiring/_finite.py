"""Per-environment finite flags for the resident coupling programs on trainium.

A resident program keeps one environment per partition (G=1). These helpers emit, into a ``runtime.conv``
context, a ``(1, 1)`` float32 flag per environment: 1.0 where every value of the given tiles is finite, else 0.0.
The programs use it to hold a diverged environment, or to put no load on its bodies, with a ``select`` (a copy
into a zero tile under a mask) and never with a product, since a NaN times zero is a NaN. Every executor that
falls back to ``conv.execute_ops`` runs the operations they emit (``mask_bits``, ``le``, ``min_cols``, ``copy``,
``mul``, ``fill``, ``copy_if`` and ``mul_rows``).
"""

import numpy as np


def finite_rows(cx, values):
    """A new ``(1, 1)`` tile: 1.0 in an environment whose ``values`` (a float32 ``(rows, width)`` tile, borrowed)
    are all finite, else 0.0. The magnitude (sign bit cleared) of a finite value is at most the float32 maximum; a
    NaN or an Inf compares false. A wider tile takes the least flag of each row first; the rows are reduced in the
    partition by products of the 0/1 flags."""
    flag = cx.temp(1, 1)
    if not values.shape[0]:
        cx.issue('fill', flag, flag, 1.)
        return flag
    magnitude = cx.binary('mask_bits', values, 0x7fffffff)
    finite = cx.binary('le', magnitude, float(np.finfo(np.float32).max))
    cx.release(magnitude)
    if values.shape[1] > 1:
        least = cx.temp(values.shape[0], 1)
        cx.issue('min_cols', least, finite)
        cx.release(finite)
        finite = least
    cx.issue('copy', flag, finite.rows(0, 1))
    for row in range(1, values.shape[0]):
        cx.issue('mul', flag, flag, finite.rows(row, 1))
    cx.release(finite)
    return flag


def finite_all(cx, tiles):
    """A new ``(1, 1)`` tile: 1.0 in an environment whose float32 ``tiles`` (borrowed) are all finite, else 0.0."""
    flag = None
    for tile in tiles:
        part = finite_rows(cx, tile)
        if flag is None:
            flag = part
        else:
            cx.issue('mul', flag, flag, part)
            cx.release(part)
    return flag


def masked(cx, values, valid):
    """A new float32 tile shaped as ``values``: ``values`` where the ``(rows, 1)`` tile ``valid`` is not zero,
    else 0.0. A NaN or an Inf on a slot that is not valid (padding) then does not count in :func:`finite_rows`."""
    result = cx.temp(*values.shape)
    cx.issue('fill', result, result, 0.)
    for column in range(values.shape[1]):
        cx.issue('copy_if', result.cols(column), values.cols(column), valid)
    return result


def row_mask(cx, like, flag):
    """A new float32 tile shaped as ``like``: 1.0 in every element where the ``(1, 1)`` float32 ``flag`` is 1.0,
    else 0.0. It is the mask of a ``select`` (``cx.select(row_mask(...), value, 0.)``) that clears a whole row."""
    mask = cx.temp(*like.shape)
    cx.issue('fill', mask, mask, 1.)
    for column in range(like.shape[1]):
        cx.issue('mul_rows', mask.cols(column), mask.cols(column), flag)
    return mask
