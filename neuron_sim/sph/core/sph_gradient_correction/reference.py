"""First-order SPH gradients on a supplied undirected pair list."""

import numpy as np


def correct(pos, volume, valid, pair, pair_valid, grad_i, scalar, vector):
    """Recover scalar gradients and vector Jacobians (component, coordinate).

    pos and vector are (E,N,3); volume, valid and scalar are (E,N).
    Each enabled pair (E,P,2) contributes grad_i (E,P,3) at its first
    endpoint and -grad_i at its second. Repeated slots count separately.
    Nonfinite samples, nonpositive volumes and nonfinite gradients are omitted.

    M = sum_j V_j grad_i W_ij (x_j-x_i)^T. Apply M^-1 to the analogous
    field-difference sums only at rank three. Otherwise correction and both
    gradients are zero. Rank zero means no response, including empty rows;
    neighbor_count distinguishes empty rows from zero moments with neighbors.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    shape = pos.shape[:2]
    volume = np.asarray(volume, dtype=dtype)
    scalar = np.asarray(scalar, dtype=dtype)
    vector = np.asarray(vector, dtype=dtype)
    valid = np.asarray(valid, dtype=bool)
    if not volume.shape == scalar.shape == valid.shape == shape or vector.shape != pos.shape:
        raise ValueError('particle fields must match pos')
    pair = np.asarray(pair)
    enabled = np.asarray(pair_valid, dtype=bool)
    grad_i = np.asarray(grad_i, dtype=dtype)
    if (enabled.ndim != 2 or len(enabled) != len(pos) or pair.shape != (*enabled.shape, 2)
            or pair.dtype.kind not in 'iu'):
        raise ValueError('expected integer pair (env, slot, 2) and pair_valid (env, slot)')
    if grad_i.shape != (*enabled.shape, 3):
        raise ValueError('expected grad_i (env, slot, 3)')
    env, slot = np.nonzero(enabled)
    left, right = pair[env, slot].T
    if np.any((left == right) | (left < 0) | (right < 0) | (left >= shape[1]) | (right >= shape[1])):
        raise ValueError('enabled pairs require distinct local particle IDs')

    active = valid & np.isfinite(volume) & (volume > 0) & np.isfinite(pos).all(axis=-1)
    active &= np.isfinite(scalar) & np.isfinite(vector).all(axis=-1)
    keep = active[env, left] & active[env, right] & np.isfinite(grad_i[env, slot]).all(axis=-1)
    ends = pair[env[keep], slot[keep]]
    row = (env[keep, None], ends)
    other = (row[0], ends[:, ::-1])
    grad = grad_i[env[keep], slot[keep]]
    weight = volume[other][..., None] * np.stack((grad, -grad), axis=1)
    count = np.zeros(shape, np.int32)
    np.add.at(count, row, 1)
    fields = np.concatenate((pos, scalar[..., None], vector), axis=-1)
    sums = np.zeros((*shape, 3, 7), dtype)
    delta = fields[other] - fields[row]
    np.add.at(sums, row, weight[..., :, None] * delta[..., None, :])

    moment = sums[..., :3]
    singular = np.linalg.svd(moment, compute_uv=False)
    cutoff = 3 * np.finfo(dtype).eps * singular[..., :1]
    rank = np.sum(singular > cutoff, axis=-1, dtype=np.int32)
    full = rank == 3
    correction = np.zeros_like(moment)
    correction[full] = np.linalg.inv(moment[full])
    gradients = correction @ sums[..., 3:]
    return dict(moment=moment, correction=correction, neighbor_count=count, rank=rank,
                corrected=full, no_response=rank == 0, scalar_grad=gradients[..., 0],
                vector_grad=gradients[..., 1:].swapaxes(-1, -2))
