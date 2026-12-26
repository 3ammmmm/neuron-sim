"""Net force, torque and impulse that one body exerts on another through the current contacts."""

import numpy as np

from neuron_sim import ops
from neuron_sim.contact.wiring import _state, nonconvex_mesh


def _ids(name, value, nenv, low, high):
    """``value`` as an integer array of shape ``(Q, 2)`` or ``(nenv, Q, 2)`` with every id in ``[low, high)``.

    Raises
    ------
    TypeError
        ``value`` holds booleans or values that are not integers (a float id such as 2.7 is not cut).
    ValueError
        ``value`` has another shape.
    IndexError
        An id is out of range.
    """
    if not isinstance(value, np.ndarray) and any(
            isinstance(item, (bool, np.bool_)) for item in np.asarray(value, dtype=object).ravel()):
        raise TypeError(f'contact_wrench_view: {name} must not contain booleans')
    array = np.asarray(value)
    if array.size and array.dtype.kind not in 'iu':
        raise TypeError(f'contact_wrench_view: {name} must hold integer ids, got dtype {array.dtype}')
    if array.ndim not in (2, 3) or array.shape[-1] != 2 or (array.ndim == 3 and array.shape[0] != nenv):
        raise ValueError(f'contact_wrench_view: {name} must have shape (Q, 2) or ({nenv}, Q, 2), got {array.shape}')
    if array.size and (array.min() < low or array.max() >= high):
        raise IndexError(f'contact_wrench_view: {name} ids must be in [{low}, {high - 1}]; '
                         f'got {int(array.min())} to {int(array.max())}')
    return array.astype(np.int32)


def _reference(value, nenv, nquery, dtype):
    """``value`` as a finite float array of shape ``(Q, 3)`` or ``(nenv, Q, 3)``; a ``(3,)`` point is taken as
    ``(1, 3)`` when there is one query.

    Raises
    ------
    ValueError
        ``value`` has another shape, does not hold numbers, or holds NaN or Inf.
    """
    try:
        array = np.asarray(value, dtype)
    except (TypeError, ValueError) as error:
        raise ValueError(f'contact_wrench_view: reference must hold numbers ({error})') from None
    if array.shape == (3,) and nquery == 1:
        array = array.reshape(1, 3)
    elif array.size == 0 and nquery == 0:
        array = array.reshape(0, 3)
    if array.shape not in ((nquery, 3), (nenv, nquery, 3)):
        raise ValueError(f'contact_wrench_view: reference must have shape ({nquery}, 3) or ({nenv}, {nquery}, 3), '
                         f'one world point per body pair; got {array.shape}')
    if not np.all(np.isfinite(array)):
        raise ValueError('contact_wrench_view: reference must be finite; it holds NaN or Inf')
    return array


def run(sim, device, geom_bodyid, body_pairs, reference, dt=None, geom_pairs=None, local_force=None, valid=None):
    """Return the ``contact_wrench_view`` mapping: ``force``, ``torque``, ``linear_impulse``,
    ``angular_impulse`` (nenv, Q, 3) and ``count`` (nenv, Q).

    ``body_pairs`` (Q, 2) or (nenv, Q, 2) names (source, receiver) bodies, ``reference`` (Q, 3) or
    (nenv, Q, 3) the world point the torque is taken about; ``geom_pairs`` optionally restricts the
    geoms (-1 = any). Body ids are in ``[0, nbody)`` and geom ids in ``[-1, ngeom)`` (MJCF geoms); both
    must be integers: booleans, floats, other shapes and ids out of range are refused (TypeError,
    ValueError, IndexError), so a typo is not read as "no contact". ``reference`` must be finite and have
    one point per body pair (a ``(3,)`` point is accepted for one query); otherwise ValueError. ``dt`` defaults to the model timestep and ``valid`` to ``contact_cand >= 0``.

    The load per slot comes from the solved rows through ``contact_force`` (``local_force``
    (nenv, ncon_max, 6) replaces it when given). ``contact_force`` gives the load on geom 2 of a
    slot, which is the load the operator sums as exerted by the body of geom 1 on the body of
    geom 2 (its tests pass ``contact_force`` unchanged); no sign is changed here.

    ``geom_pairs`` names MJCF geom ids. On a Sim with decomposed meshes the slots' piece ids are mapped
    to their source geoms and the bodies are looked up in the source-geom body table (``source_body``)
    in place of ``geom_bodyid``, which is indexed by piece ids.
    """
    fields = _state.raw(sim, 'contact_cand', 'contact_frame', 'contact_pos', 'contact_geom')
    if nonconvex_mesh.decomposed(sim._model):
        fields['contact_geom'] = nonconvex_mesh.source_geoms(sim._model, fields['contact_geom'])
        geom_bodyid = nonconvex_mesh.source_bodies(sim._model)
    nenv = fields['contact_cand'].shape[0]
    if local_force is None:
        local_force = _state.local_force(sim)
    dtype = local_force.dtype
    if valid is None:
        valid = fields['contact_cand'] >= 0
    if dt is None:
        dt = sim._model.opt.timestep

    def per_env(value, kind):
        value = np.asarray(value, kind)
        return np.ascontiguousarray(np.broadcast_to(value, (nenv, *value.shape[-2:])))

    model = sim._model
    ngeom = int(model.nsourcegeom) if nonconvex_mesh.decomposed(model) else int(model.ngeom)
    body_pairs = _ids('body_pairs', body_pairs, nenv, 0, int(model.nbody))
    nquery = body_pairs.shape[-2]
    if geom_pairs is not None:
        geom_pairs = _ids('geom_pairs', geom_pairs, nenv, -1, ngeom)
        if geom_pairs.shape[-2] != nquery:
            raise ValueError(f'contact_wrench_view: geom_pairs has {geom_pairs.shape[-2]} queries and body_pairs '
                             f'{nquery}; give one geom pair per body pair')
        geom_pairs = per_env(geom_pairs, np.int32)
    body_pairs = per_env(body_pairs, np.int32)
    reference = per_env(_reference(reference, nenv, nquery, dtype), dtype)
    return ops.run('contact_wrench_view', local_force, fields['contact_frame'], fields['contact_pos'],
                   fields['contact_geom'], np.asarray(geom_bodyid), valid, body_pairs, reference,
                   np.asarray(dt, dtype), geom_pairs=geom_pairs, device=device)
