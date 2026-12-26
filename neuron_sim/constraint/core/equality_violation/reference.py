"""Position and rotation error of each equality constraint, reduced from the rows the step wrote."""

import numpy as np

from neuron_sim.types import ConstraintType, EqType

# Number of leading translation rows of each supported kind and the rotation rows of a weld (row ranks).
_TRANSLATION = {int(EqType.CONNECT): 3, int(EqType.WELD): 3, int(EqType.JOINT): 1, int(EqType.TENDON): 1}
_WELD_ROTATION = (3, 6)


def equality_violation(efc_pos, efc_type, efc_id, efc_active, eq_type, *, eq_ids=None):
    """Position and rotation error of the chosen equality constraints, one value per environment.

    The rows of an equality are those with ``efc_type == ConstraintType.EQUALITY``, ``efc_active`` set and
    ``efc_id`` equal to the equality id, taken in row order. Each kind writes a fixed block of rows
    (the ``constraint_equality_*`` units):

    - connect: 3 rows, the world-frame vector from the anchor on body 2 (or site 2) to the anchor on
      body 1 (or site 1). ``position`` is its length.
    - weld: 6 rows. Rows 0..2 are the same anchor-to-anchor vector as a connect; ``position`` is its length.
      Rows 3..5 are ``torquescale`` times the vector part of the relative quaternion
      ``conj(q2) * q1`` (``q1`` is the frame of body 1 times the weld's relative pose, or the frame of
      site 1; ``q2`` the frame of body 2 or site 2). ``rotation`` is the length of those rows, so it equals
      ``torquescale * |sin(theta / 2)|`` for a relative rotation by angle ``theta``; with the default
      ``torquescale`` of 1 it is the sine of half the angle, not the angle.
    - joint: 1 row, ``qpos1 - qpos0_1 - polycoef[0]`` minus the polynomial ``polycoef[1:]`` in
      ``qpos2 - qpos0_2`` when a second joint is named. ``position`` is its absolute value, in the joint's
      unit (metres for a slide joint, radians for a hinge).
    - tendon: 1 row, the same expression on tendon lengths (``length0`` in place of ``qpos0``).
      ``position`` is its absolute value, in metres.

    ``rotation`` is 0 for every kind but weld. An equality that is inactive in an environment (``eq_active``
    off, or a tendon equality with an empty Jacobian) has no active row there: its ``rows`` is 0 and its
    errors are 0.

    Parameters
    ----------
    efc_pos : ndarray, shape (nenv, nefc), float
        Constraint violation of every row (``data.efc_pos``).
    efc_type : ndarray, shape (nenv, nefc), integer
        Row kind (``data.efc_type``, values of ``ConstraintType``).
    efc_id : ndarray, shape (nenv, nefc), integer
        Owner id of every row (``data.efc_id``); the equality id for equality rows.
    efc_active : ndarray, shape (nenv, nefc), bool
        True for the rows the step filled (``data.efc_active``).
    eq_type : ndarray, shape (neq,), integer
        Kind of every equality of the model (``model.eq_type``, values of ``EqType``).
    eq_ids : sequence of int, optional
        Equality ids to report, in the order given (repeats allowed); None (default) reports every
        equality in model order.

    Returns
    -------
    dict of str to ndarray
        ``position`` ``(nenv, k)`` of the ``efc_pos`` dtype: length of the translation rows (connect, weld) or
        absolute value of the single row (joint, tendon). ``rotation`` ``(nenv, k)`` of the same dtype: length
        of the weld rotation rows, 0 for other kinds. ``rows`` ``(nenv, k)`` int32: active rows found (3 for a
        connect, 6 for a weld, 1 for a joint or tendon equality; 0 where it is inactive).

    Raises
    ------
    ShapeError
        ``efc_pos`` is not two-dimensional, ``efc_type``, ``efc_id`` or ``efc_active`` has another shape,
        ``eq_type`` is not one-dimensional or ``eq_ids`` is not a flat sequence (also a ValueError).
    InvalidArgumentError
        ``efc_pos`` is not a float array, ``efc_type``, ``efc_id``, ``eq_type`` or ``eq_ids`` is not an integer
        array, ``efc_active`` is not boolean, or a chosen equality is of a kind other than connect, weld,
        joint or tendon (also a ValueError).
    OutOfRangeError
        An id of ``eq_ids`` is not in ``[0, neq)`` (also an IndexError).
    """
    from neuron_sim.errors import InvalidArgumentError, OutOfRangeError, ShapeError

    efc_pos = np.asarray(efc_pos)
    if efc_pos.ndim != 2:
        raise ShapeError(f'equality_violation: efc_pos must be (nenv, nefc), got shape {efc_pos.shape}')
    if efc_pos.dtype.kind != 'f':
        raise InvalidArgumentError(f'equality_violation: efc_pos must be a float array, got {efc_pos.dtype}')
    rows_in = {'efc_type': np.asarray(efc_type), 'efc_id': np.asarray(efc_id), 'efc_active': np.asarray(efc_active)}
    for name, value in rows_in.items():
        if value.shape != efc_pos.shape:
            raise ShapeError(f'equality_violation: {name} must have the shape of efc_pos {efc_pos.shape}, '
                             f'got {value.shape}')
    for name in ('efc_type', 'efc_id'):
        if rows_in[name].dtype.kind not in 'iu':
            raise InvalidArgumentError(f'equality_violation: {name} must be an integer array, '
                                       f'got {rows_in[name].dtype}')
    if rows_in['efc_active'].dtype != np.bool_:
        raise InvalidArgumentError(f'equality_violation: efc_active must be a boolean array, '
                                   f'got {rows_in["efc_active"].dtype}')
    eq_type = np.asarray(eq_type)
    if eq_type.ndim != 1:
        raise ShapeError(f'equality_violation: eq_type must be (neq,), got shape {eq_type.shape}')
    if eq_type.dtype.kind not in 'iu':
        raise InvalidArgumentError(f'equality_violation: eq_type must be an integer array, got {eq_type.dtype}')
    neq = len(eq_type)

    if eq_ids is None:
        ids = np.arange(neq)
    else:
        ids = np.asarray(eq_ids)
        if ids.ndim != 1:
            raise ShapeError(f'equality_violation: eq_ids must be a flat sequence of ids, got shape {ids.shape}')
        if ids.size == 0:
            ids = ids.astype(np.int64)
        if ids.dtype.kind not in 'iu':
            raise InvalidArgumentError(f'equality_violation: eq_ids must hold integer ids, got {ids.dtype}')
        outside = ids[(ids < 0) | (ids >= neq)]
        if outside.size:
            raise OutOfRangeError(f'equality_violation: equality id {int(outside[0])} is out of range; '
                                  f'the model has {neq} equalities')
    kinds = eq_type[ids].astype(np.int64)
    for eq, kind in zip(ids, kinds, strict=True):
        if int(kind) not in _TRANSLATION:
            name = {int(item): item.name for item in EqType}.get(int(kind), str(int(kind)))
            raise InvalidArgumentError(f'equality_violation: equality {int(eq)} is of kind {name}; '
                                       'only connect, weld, joint and tendon equalities have rows')

    nenv = efc_pos.shape[0]
    position = np.zeros((nenv, len(ids)), efc_pos.dtype)
    rotation = np.zeros((nenv, len(ids)), efc_pos.dtype)
    rows = np.zeros((nenv, len(ids)), np.int32)
    equality = (rows_in['efc_type'] == int(ConstraintType.EQUALITY)) & rows_in['efc_active']
    square = np.square(efc_pos)
    for column, (eq, kind) in enumerate(zip(ids, kinds, strict=True)):
        match = equality & (rows_in['efc_id'] == eq)
        rank = np.cumsum(match, axis=1) - 1
        rows[:, column] = match.sum(axis=1)
        translation = match & (rank < _TRANSLATION[int(kind)])
        position[:, column] = np.sqrt(np.where(translation, square, 0).sum(axis=1))
        if int(kind) == EqType.WELD:
            first, stop = _WELD_ROTATION
            turn = match & (rank >= first) & (rank < stop)
            rotation[:, column] = np.sqrt(np.where(turn, square, 0).sum(axis=1))
    return {'position': position, 'rotation': rotation, 'rows': rows}
