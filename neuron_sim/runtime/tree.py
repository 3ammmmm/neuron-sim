"""Cached model-only topology tables; no NumPy reference or runtime physics dependency.

All index arrays are ordinary, read-only NumPy int32 arrays. Containers and
their arrays are cached per Model; callers must treat the containers as static.
Groups are dictionaries from type keys to indices in original model order.
"""

import numpy as np

from neuron_sim.types import TrnType


def _indices(values):
    result = np.asarray(values, dtype=np.int32)
    result.flags.writeable = False
    return result


def _levels(parents, world=False):
    depths = np.zeros(len(parents), dtype=np.int32)
    for index, parent in enumerate(parents):
        if world and index == 0:
            continue
        if parent < -1 or parent >= index:
            raise ValueError("Parent indices must precede children (world is self-parented).")
        depths[index] = 0 if parent == -1 else depths[parent] + 1
    if not len(depths):
        return ()
    return tuple(_indices(np.flatnonzero(depths == depth)) for depth in range(int(depths.max()) + 1))


def body_levels(model):
    """Tuple of body-id arrays by depth; level zero contains world body 0."""
    return model.cache(("tree", "body_levels"), lambda: _levels(model.body_parentid, world=True))


def dof_levels(model):
    """Tuple of dof-id arrays by dof_parentid-chain depth; roots have depth 0.

    A free or ball joint's internal DoFs occupy successive levels, unlike the
    body tree. An empty model has no DoF levels.
    """
    return model.cache(("tree", "dof_levels"), lambda: _levels(model.dof_parentid))


def _group(indices, key_fn):
    groups = {}
    for index in indices:
        groups.setdefault(key_fn(index), []).append(index)
    return {key: _indices(groups[key]) for key in sorted(groups)}


def _body_key(model, body):
    return tuple(int(value) for value in model.jnt_type[model.jnt_bodyid == body])


def body_groups(model):
    """One dict per body level: ordered joint-type tuple -> body-id array.

    Empty joint tuples include world and welded bodies. Within a group joint,
    qpos and DoF widths agree, so per-body arrays can be stacked directly.
    """
    return model.cache(
        ("tree", "body_groups"),
        lambda: tuple(_group(level, lambda body: _body_key(model, body)) for level in body_levels(model)),
    )


def type_groups(model, kind):
    """Type key -> object-id array, using flat's static grouping semantics.

    Kinds (long names or aliases): joint/j, body/b, actuator/u, sensor/s,
    wrap/w, camera/c. Joint, sensor and wrap keys are integer type codes;
    body keys are joint-type sequences (across all depths). Actuator keys are
    (bias, gain, dynamics, transmission, joint type or -1, no refsite, actnum),
    preserving the associated qpos/DoF/activation widths. Camera keys are
    (mode, has target). No absent joint is indexed through a -1 sentinel.
    """
    aliases = {"j": "joint", "b": "body", "u": "actuator", "s": "sensor", "w": "wrap", "c": "camera"}
    kind = aliases.get(kind, kind)

    def build():
        fields = {"joint": "jnt_type", "sensor": "sensor_type", "wrap": "wrap_type"}
        if kind in fields:
            values = getattr(model, fields[kind])
            return _group(range(len(values)), lambda index: int(values[index]))
        if kind == "body":
            return _group(range(model.nbody), lambda body: _body_key(model, body))
        if kind == "camera":
            return _group(
                range(model.ncam), lambda index: (int(model.cam_mode[index]), bool(model.cam_targetbodyid[index] >= 0))
            )
        if kind != "actuator":
            raise ValueError(f"Unknown grouping kind: {kind!r}")

        def actuator_key(index):
            transmission = int(model.actuator_trntype[index])
            joint_type = -1
            if transmission in (TrnType.JOINT, TrnType.JOINTINPARENT):
                joint_type = int(model.jnt_type[model.actuator_trnid[index, 0]])
            return (
                int(model.actuator_biastype[index]),
                int(model.actuator_gaintype[index]),
                int(model.actuator_dyntype[index]),
                transmission,
                joint_type,
                bool(model.actuator_trnid[index, 1] == -1),
                int(model.actuator_actnum[index]),
            )

        return _group(range(model.nu), actuator_key)

    return model.cache(("tree", "type_groups", kind), build)
