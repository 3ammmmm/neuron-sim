"""Model-cached passive joint groups and cable/compensation masks."""

import numpy as np

from neuron_sim.types import Binding, JointType, TendonType

BINDING = Binding(
    segment="passive",
    reads=("qpos", "qvel", "ten_length", "ten_velocity", "ten_J", "xipos", "ximat",
           "cvel", "subtree_com", "cdof"),
    writes=("qfrc_spring", "qfrc_damper", "qfrc_gravcomp", "qfrc_fluid", "qfrc_passive"),
    calls=("passive_gravcomp", "passive_fluid"),
)


def cable_mask(m):
    """Return the boolean mask of slack-cable tendons: spatial, springlength "0 L" with L > 0."""
    return ((m.tendon_type == TendonType.SPATIAL) & (m.tendon_lengthspring[:, 0] == 0)
            & (m.tendon_lengthspring[:, 1] > 0))


def _tendon_name(m, index):
    names, addresses = getattr(m, "names", None), getattr(m, "name_tendonadr", None)
    if names is None or addresses is None:
        return f"tendon {index}"
    name = bytes(names[int(addresses[index]):]).split(b"\0", 1)[0].decode()
    return f"tendon {index} ({name!r})" if name else f"tendon {index}"


def check_springlength(m):
    """Refuse a tendon spring range whose lower end is above its upper end.

    MuJoCo's compiler refuses such a range ("invalid springlength in tendon"); its runtime only reaches it when
    a compiled model is edited. The engine refuses it too, so every device gives the same forces.

    Raises
    ------
    InvalidArgumentError
        A tendon has ``tendon_lengthspring[i, 0] > tendon_lengthspring[i, 1]``; the message names the first
        such tendon and both values.
    """
    if not m.ntendon:
        return
    lower, upper = np.asarray(m.tendon_lengthspring, dtype=np.float64).T
    bad = np.flatnonzero(lower > upper)
    if bad.size:
        from neuron_sim.errors import InvalidArgumentError

        index = int(bad[0])
        raise InvalidArgumentError(
            f"{_tendon_name(m, index)}: springlength lower {lower[index]:g} > upper {upper[index]:g}; "
            "a tendon spring range needs lower <= upper (MuJoCo refuses this: invalid springlength in tendon)")


def tables(m):
    """Return read-only structural tables shared with kernel builds.

    Raises InvalidArgumentError when a tendon spring range has lower > upper (:func:`check_springlength`).
    """
    def build():
        if m.nflex or m.nplastic or m.nplugin:
            raise NotImplementedError("passive: flex, plasticity or plugins")
        check_springlength(m)
        for name in ("jnt_stiffnesspoly", "dof_dampingpoly", "tendon_stiffnesspoly",
                     "tendon_dampingpoly", "actuator_dampingpoly", "actuator_damping",
                     "geom_adhesion", "pair_adhesion"):
            if np.any(getattr(m, name)):
                raise NotImplementedError(f"passive: {name}")
        if not np.all(np.isin(m.jnt_type, tuple(JointType))):
            raise NotImplementedError("passive: unknown joint type")
        if not np.all(np.isin(m.tendon_type, tuple(TendonType))):
            raise NotImplementedError("passive: unknown tendon type")
        groups = []
        for kind in JointType:
            joints = np.flatnonzero((m.jnt_type == kind) & (m.jnt_stiffness != 0)).astype(np.int32)
            qwidth, dwidth = {JointType.FREE: (7, 6), JointType.BALL: (4, 3),
                              JointType.SLIDE: (1, 1), JointType.HINGE: (1, 1)}[kind]
            qpos = m.jnt_qposadr[joints, None] + np.arange(qwidth, dtype=np.int32)
            dofs = m.jnt_dofadr[joints, None] + np.arange(dwidth, dtype=np.int32)
            for array in (joints, qpos, dofs):
                array.flags.writeable = False
            groups.append((kind, joints, qpos, dofs))
        iscable = cable_mask(m)
        gravcomp = ~m.jnt_actgravcomp[m.dof_jntid].astype(bool)
        iscable.flags.writeable = False
        gravcomp.flags.writeable = False
        return tuple(groups), iscable, gravcomp

    return m.cache(("passive", "tables"), build)
