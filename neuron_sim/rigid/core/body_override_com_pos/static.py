"""Static topology is shared; the last three reads come from randomize_step."""

import numpy as np

from neuron_sim.rigid.core.com_pos.static import BINDING as COM_POS
from neuron_sim.io.randomization.randomize_step.static import INERTIA
from neuron_sim.types import Binding, JointType

OVERRIDES = INERTIA[:3]
# The pass also publishes ``xipos`` (the record centre of mass in world axes), which kinematics first
# computed from the model's ``body_ipos``, so every later reader of ``xipos`` sees the record.
BINDING = Binding('body_override_com_pos', (*COM_POS.reads, *OVERRIDES), (*COM_POS.writes, 'xipos'))

# Offset below which the model compiler treats an inertial frame as the body frame (length units).
_FRAME_TOLERANCE = 1e-6


def diagonal_bodies(m):
    """Bodies whose mass-matrix rows leave out the entries between their own rotating dofs.

    The model compiler gives a "simple" body (a root body, or a child of a fixed child of the
    world, whose centre of mass is at the body origin with an unrotated inertial frame) diagonal
    mass-matrix rows: the entries between two of its own dofs get no place in ``M``. Those entries
    stay zero only while the centre of mass stays at the body origin and the central inertia
    stays diagonal in the body frame. A body whose dofs all slide is left out: its entries are zero
    for any mass properties. A body with one dof has no such entry. A model that declares a
    centre-of-mass pass (``ns.rigid.Options(body_override=...)``, ``ns.randomize.Options``) has the
    full layout and lists no body.

    Parameters
    ----------
    m : Model
        The engine model.

    Returns
    -------
    ndarray
        Read-only int32 body ids in increasing order, cached on the model.
    """
    def build():
        found = set()
        for dof in range(m.nv):
            start = int(m.M_rowadr[dof])
            present = set(m.M_colind[start:start + int(m.M_rownnz[dof])].tolist())
            parent = int(m.dof_parentid[dof])
            while parent >= 0:
                if parent not in present:
                    found.add(int(m.dof_bodyid[dof]))
                    break
                parent = int(m.dof_parentid[parent])
        kinds = np.asarray(m.jnt_type)
        owners = np.asarray(m.jnt_bodyid)
        bodies = np.asarray([body for body in sorted(found) if np.any(kinds[owners == body] != JointType.SLIDE)],
                            dtype=np.int32)
        bodies.flags.writeable = False
        return bodies

    return m.cache(('body_override_com_pos', 'diagonal_bodies'), build)


def _body_name(m, body):
    start = int(m.name_bodyadr[body])
    name = bytes(np.asarray(m.names[start:], dtype=np.uint8)).split(b'\0', 1)[0].decode()
    return repr(name) if name else f'{body}'


def check_records(m, ipos, inertia):
    """Refuse body records that the mass-matrix layout of ``m`` cannot hold.

    A body of :func:`diagonal_bodies` must keep its centre of mass at the body origin
    (``body_ipos`` zero) and a diagonal ``body_inertia``; otherwise the entries between its own
    dofs are not zero and ``M`` has no place for them. A simulation that declares the pass has the
    full layout, so this guards direct calls on a compiled model only. Arrays whose trailing shape
    is not ``(nbody, 3)`` or ``(nbody, 3, 3)`` are left to the caller's own shape check.

    Parameters
    ----------
    m : Model
        The engine model.
    ipos : ndarray or None
        ``body_ipos`` records ``(..., nbody, 3)``; None skips the offset check.
    inertia : ndarray or None
        ``body_inertia`` records ``(..., nbody, 3, 3)``, central inertia in the body frame; None skips
        the inertia check.

    Raises
    ------
    InvalidArgumentError
        A body of :func:`diagonal_bodies` gets an offset centre of mass or off-diagonal inertia
        (also a ValueError).
    """
    bodies = diagonal_bodies(m)
    if not bodies.size:
        return
    bad = np.zeros(len(bodies), dtype=bool)
    if ipos is not None and np.shape(ipos)[-2:] == (m.nbody, 3):
        offset = np.abs(np.asarray(ipos)[..., bodies, :])
        bad |= (offset >= _FRAME_TOLERANCE).any(axis=-1).reshape(-1, len(bodies)).any(axis=0)
    if inertia is not None and np.shape(inertia)[-3:] == (m.nbody, 3, 3):
        tensor = np.asarray(inertia)[..., bodies, :, :]
        scale = np.abs(np.diagonal(tensor, axis1=-2, axis2=-1)).max(axis=-1)
        coupling = np.abs(tensor[..., (0, 0, 1, 1, 2, 2), (1, 2, 0, 2, 0, 1)]).max(axis=-1)
        bad |= (coupling > _FRAME_TOLERANCE * scale).reshape(-1, len(bodies)).any(axis=0)
    if bad.any():
        from neuron_sim.errors import InvalidArgumentError

        name = _body_name(m, int(bodies[np.argmax(bad)]))
        raise InvalidArgumentError(
            f'body_override: body {name} was compiled as a simple body, so the mass matrix has no entries '
            'between its own dofs; it needs body_ipos zero and a diagonal body_inertia. Use the model of a '
            'Sim with ns.rigid.Options(body_override=True) attached, which has the full mass-matrix layout, '
            'or compile the body with simple="false" (<body simple="false">)')


def body_records(model, strict=True):
    """The body records the step uses in place of the model's, when it uses its own.

    A declared step item that replaces the centre-of-mass pass (``ns.rigid.Options(body_override=...)`` or
    randomized body mass, centre of mass or inertia) reads per-environment body mass, centre of mass and
    inertia. Return ``(segment, fields)``: that item's segment and the batch fields holding the three
    records, in the order of :data:`OVERRIDES`. Return None when the step uses the model's own body records.

    Parameters
    ----------
    model : Model
        The engine model, with its declared step items.
    strict : bool, optional
        True (default) raises for a centre-of-mass pass whose reads are not the three records; False
        returns None for it.

    Raises
    ------
    UnsupportedSettingError
        ``strict`` and the declared centre-of-mass pass does not read the three records.
    """
    from neuron_sim.errors import UnsupportedSettingError
    from neuron_sim.runtime import plan

    base = COM_POS.reads
    for item in plan.declarations(model):
        if isinstance(item, plan.StepExtension) and item.phase == 'replace_com_pos':
            reads = item.binding.reads
            if reads[:len(base)] != base or len(reads) != len(base) + len(OVERRIDES):
                if not strict:
                    return None
                raise UnsupportedSettingError('dynamics queries do not support the centre-of-mass pass '
                                              f'{item.binding.segment!r}')
            return item.binding.segment, tuple(plan.batch_field(item, port) for port in reads[len(base):])
    return None


def records(model, data):
    """The per-environment body records of ``data`` the step uses, or None when it uses the model's.

    Returns
    -------
    tuple of ndarray or None
        ``(body_mass (nenv, nbody), body_ipos (nenv, nbody, 3), body_inertia (nenv, nbody, 3, 3))``, the
        last the central inertia in the body frame, read from the batch fields of :func:`body_records`
        (the ``ns.rigid.Options(body_override=...)`` fields or the ``ns.randomize`` ones). None when
        no centre-of-mass pass with body records is declared.
    """
    found = body_records(model, strict=False)
    if found is None:
        return None
    return tuple(np.asarray(getattr(data, field)) for field in found[1])


def record_consumers(model):
    """Passes of ``model`` whose device kernels take body mass and inertia as model constants.

    Gravity compensation (bodies with ``gravcomp``, gravity on, passive forces not disabled) and fluid forces
    (``density`` or ``viscosity`` above zero, passive forces not disabled) compute from the model's
    ``body_mass`` (and ``body_inertia``) on devices ``"simulator"`` and ``"trainium"``. Their host references
    read the per-environment records (:func:`records`). The subtree momentum kernel reads the records on every
    device, so the subtree velocity sensors are not listed.

    Returns
    -------
    tuple of str
        ``'gravity compensation'`` and/or ``'fluid forces'``; empty when none runs.
    """
    from neuron_sim.rigid.core.passive_gravcomp.static import body_ids
    from neuron_sim.types import DisableBit

    disabled = model.opt.disableflags
    found = []
    if not ((disabled & DisableBit.SPRING) and (disabled & DisableBit.DAMPER)):
        if body_ids(model).size and not disabled & DisableBit.GRAVITY and np.any(model.opt.gravity):
            found.append('gravity compensation')
        if model.opt.density > 0 or model.opt.viscosity > 0:
            found.append('fluid forces')
    return tuple(found)


def needs_host_records(model):
    """True when ``model`` declares body records and a pass of :func:`record_consumers` runs.

    Such a model computes gravity compensation or fluid forces from the records only with the host reference
    (device ``"cpu"``); the simulator and trainium kernels would use the model's mass.
    """
    return body_records(model, strict=False) is not None and bool(record_consumers(model))
