"""World position, velocity and acceleration of points fixed on bodies, for ``sim.query``.

The other body views of this topic take ordinary world velocities of body points. When their
caller does not give them, :func:`body_motion` takes them from the current state with this operator:
``view_material_points`` transports ``cvel`` to the point, and the angular velocity is the angular
half of ``cvel`` (world axes), zero for bodies welded to the world, as the operator reads it.

The step computes ``cacc`` (``rne_postconstraint``) only for a model with an accelerometer, force,
torque, framelinacc or frameangacc sensor, so the query, which returns accelerations, refuses any
other model (:func:`require_accelerations`); :func:`body_motion` uses positions and velocities only.
"""

from types import SimpleNamespace

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime.plan import SENSOR_FAMILIES
from neuron_sim.types import DisableBit

FIELDS = ("xpos", "xmat", "subtree_com", "cvel", "cacc")


def batch(sim, *names):
    """The current fields ``names`` as one host batch with ``nenv`` and ``dtype`` (copies, on every device)."""
    return SimpleNamespace(nenv=sim._data.nenv, dtype=np.dtype(sim._data.dtype), **sim.read(*names))


def model(sim):
    """The simulation's model with its real arrays in the precision of the state."""
    return sim._model.cast(np.dtype(sim._data.dtype))


def requests(nenv, ids, offsets=None):
    """Body IDs ``[P]`` or ``[nenv, P]`` and offsets ``[P, 3]`` or ``[nenv, P, 3]`` (zero when None), per env."""
    ids = np.asarray(ids)
    if ids.ndim == 1:
        ids = np.broadcast_to(ids, (nenv, ids.shape[0]))
    if offsets is None:
        offsets = np.zeros((*ids.shape, 3))
    offsets = np.asarray(offsets)
    if offsets.ndim == 2:
        offsets = np.broadcast_to(offsets, (nenv, *offsets.shape))
    return np.ascontiguousarray(ids), np.ascontiguousarray(offsets)


def require_accelerations(opt, sensor_type, operator):
    """Refuse a model whose step leaves ``cacc``, ``cfrc_int`` and ``cfrc_ext`` uncomputed.

    The step computes them (``rne_postconstraint``) only when the model has an accelerometer, force,
    torque or frame acceleration sensor and sensors are enabled.
    """
    kinds = [int(kind) for kind in SENSOR_FAMILIES['sensor_acc_frame'][1]]
    if opt.disableflags & DisableBit.SENSOR or not np.isin(sensor_type, kinds).any():
        raise ValueError(f'{operator}: the step computes body accelerations and forces only for a model with an '
                         'accelerometer, force, torque, framelinacc or frameangacc sensor; add one to the model')


def points(sim, device, body_ids, local_offsets=None, valid=None):
    """The operator on the current state, with no check that the step computed ``cacc`` (arguments of :func:`run`)."""
    data = batch(sim, *FIELDS)
    ids, offsets = requests(data.nenv, body_ids, local_offsets)
    return ops.run("view_material_points", model(sim), data, ids, offsets.astype(data.dtype), valid, device=device)


def run(sim, device, body_ids, local_offsets=None, valid=None):
    """Points fixed on bodies, from the current ``xpos``, ``xmat``, ``subtree_com``, ``cvel`` and ``cacc``.

    ``body_ids`` is ``[P]`` (the same bodies in every environment) or ``[nenv, P]``; ``local_offsets``
    is ``[P, 3]`` or ``[nenv, P, 3]`` from the body origin in body axes (zero when None). ``valid``
    ``[nenv, P]`` masks requests. Returns ``MaterialPoints`` (position, velocity, acceleration
    ``[nenv, P, 3]`` and valid); the acceleration keeps the gravity convention of ``cacc``. Raises
    ValueError for a model without an acceleration-stage sensor (the step leaves ``cacc`` unset).
    """
    require_accelerations(sim._model.opt, sim._model.sensor_type, "view_material_points")
    return points(sim, device, body_ids, local_offsets, valid)


def origin_accelerations(sim, device, operator, cacc=None):
    """Ordinary world linear and angular accelerations of every body origin, both ``[nenv, nbody, 3]``.

    Linear: ``view_material_points`` at the origin plus the model's gravity (``cacc`` carries minus
    gravity, the accelerometer convention). Angular: the angular half of ``cacc`` (the current one when
    ``cacc`` is None). Raises ValueError, naming ``operator``, for a model without an acceleration-stage
    sensor.
    """
    require_accelerations(sim._model.opt, sim._model.sensor_type, operator)
    bodies = model(sim)
    dtype = np.dtype(sim._data.dtype)
    if cacc is None:
        cacc = sim.read("cacc")["cacc"]
    found = points(sim, device, np.arange(bodies.nbody))
    gravity = np.asarray(bodies.opt.gravity, dtype)
    linear = np.ascontiguousarray(found.acceleration + gravity, dtype=dtype)
    return linear, np.ascontiguousarray(cacc[..., :3])


def body_records(sim):
    """Each environment's body mass, centre of mass and inertia that the step uses, or None.

    With per-environment body records declared (``ns.rigid.Options(body_override=...)`` or ``ns.randomize``
    body mass, centre of mass or inertia), return ``(body_mass [nenv, nbody], body_ipos [nenv, nbody, 3],
    body_inertia [nenv, nbody, 3, 3])`` read from the current state on every device, in its precision.
    ``body_ipos`` is in body axes from the body origin, ``body_inertia`` the central inertia in body axes.
    Return None when the step uses the model's own ``body_mass``, ``body_ipos`` and ``body_inertia``.
    """
    from neuron_sim.rigid.core.body_override_com_pos.static import body_records as declared

    found = declared(sim._model, strict=False)
    if found is None:
        return None
    values = sim.read(*found[1])
    dtype = np.dtype(sim._data.dtype)
    return tuple(np.ascontiguousarray(values[name], dtype=dtype) for name in found[1])


def body_motion(sim, device, at="origin", *, ipos=None):
    """World linear velocity of every body at its origin (``at="origin"``) or centre of mass (``at="com"``)
    and world angular velocity, both ``[nenv, nbody, 3]``, from the current state.

    The centre of mass is ``ipos`` (``[nbody, 3]`` or ``[nenv, nbody, 3]``, body axes) when given; otherwise
    the body records of the step (:func:`body_records`) when it uses them, else the model's ``body_ipos``.
    """
    if at not in ("origin", "com"):
        raise ValueError(f'at must be "origin" or "com", not {at!r}')
    bodies = model(sim)
    offsets = None
    if at == "com":
        if ipos is None:
            found = body_records(sim)
            ipos = bodies.body_ipos if found is None else found[1]
        offsets = ipos
    found = points(sim, device, np.arange(bodies.nbody), offsets)
    moving = bodies.body_dofnum[bodies.body_weldid] != 0
    cvel = sim.read("cvel")["cvel"]
    angular = np.where(moving[None, :, None], cvel[..., :3], 0).astype(cvel.dtype)
    return np.ascontiguousarray(found.velocity), np.ascontiguousarray(angular)
