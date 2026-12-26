"""Binds the attached maximal-body population to checkpoints of its committed state by stable body ID."""

from neuron_sim.constraint.maximal.maximal_joint_step.static import Sweep
from neuron_sim.constraint.wiring import _maximal
from neuron_sim.runtime import attach


def _inputs(solver, bodies):
    from neuron_sim.constraint.maximal import maximal_joint_restart

    values = solver.read(*maximal_joint_restart.STATE, 'mass', 'fixed', 'kinematic')
    joints = bodies.joints if isinstance(bodies.joints, Sweep) else tuple(bodies.joints)
    return dict(values, joints=joints)


def _refuse_carried(bodies, nbody):
    """``NotImplementedError`` when the population feeds joint or sweep state back into the next step."""
    from neuron_sim.constraint.maximal import step_maximal_joint

    carried = step_maximal_joint._carried(nbody, bodies.joints)
    if carried:
        raise NotImplementedError(
            f"maximal_joint_restart: this population carries {', '.join(carried)} between steps (screw, rack "
            "or latch joints, hinge or slider latch, warm start, or the 'wake' or 'breakable' Sweep method), "
            "which the checkpoint does not hold; it saves and restores only xpos, xquat, velocity and omega "
            "of populations without carried state")


def run(sim, action, body_ids=None, saved=None, src_ids=None, dst_ids=None):
    """``action='save'`` returns a ``Snapshot`` of the population; ``action='restore'`` writes one back.

    ``body_ids`` names the bodies of this population in order (their indices when None). Save copies
    the committed ``xpos``, ``xquat``, ``velocity`` and ``omega`` with the ordered joints and the body
    supports. Restore matches bodies by ID, maps the snapshot's environments ``src_ids`` onto this
    simulation's ``dst_ids`` (all of them, in order, when both are None), writes the restored state for
    the following steps and returns it by name. On device ``"trainium"`` the population is resident on
    the device and its pose and velocity are not writable from the host: save works, restore raises
    ``NotImplementedError``. Every joint kind and param without carried state is accepted, with the
    ordered sweep or ``Sweep(method='iterated')``; the joint endpoints must form a forest (each body has
    at most one parent joint), else ``ValueError``. A population that carries joint or sweep state between
    steps (``Joint('screw')``, ``Joint('rack')``, ``Joint('latch')``, hinge or slider
    ``params={'latch': True}``, ``Sweep(warmstart=True)``, ``Sweep(method='wake')`` or
    ``Sweep(method='breakable')``) is refused on save and restore with ``NotImplementedError``: that state
    (twist angles, latch locks, warm-start history, break clocks, sleep state) is not part of the checkpoint.
    """
    from neuron_sim.constraint.maximal import maximal_joint_restart

    solver, bodies = _maximal.population(sim, 'maximal_joint_restart')
    inputs = _inputs(solver, bodies)
    _refuse_carried(bodies, inputs['xpos'].shape[1])
    if body_ids is None:
        body_ids = range(inputs['xpos'].shape[1])
    if action == 'save':
        if saved is not None or src_ids is not None or dst_ids is not None:
            raise ValueError("maximal_joint_restart: action='save' takes no saved snapshot or environment IDs")
        return maximal_joint_restart.save(body_ids, inputs)
    if action != 'restore':
        raise ValueError(f"maximal_joint_restart: action is 'save' or 'restore', not {action!r}")
    if sim._device == 'trn':
        raise NotImplementedError("maximal_joint_restart: action='restore' writes xpos, xquat, velocity and "
                                  "omega, which are resident on device 'trainium' and not writable from the host")
    if saved is None:
        raise ValueError("maximal_joint_restart: action='restore' needs saved=<the Snapshot of action='save'>")
    restored = maximal_joint_restart.restore(saved, body_ids, inputs, src_ids=src_ids, dst_ids=dst_ids)
    attach.write_state(sim, **{'maximal_' + name: value for name, value in restored.items()})
    return restored
