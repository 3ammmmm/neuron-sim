"""Binds the attached loop graph and its state to checkpoint save and restore at a committed step boundary."""

from neuron_sim.constraint.wiring import _loop


def run(sim, action, saved=None, src_ids=None, dst_ids=None):
    """``action='save'`` returns the checkpoint fields of the loop state; ``action='restore'`` writes one back.

    Save copies the committed loop state of the ``loop='sweep'`` recovery (the ``ns.constraint`` handle
    fields of supported_loop_step) with the graph sizes and identities, ready for ``np.savez``. The
    outputs that ``loop='moving'`` adds are rewritten by every step and are not part of the checkpoint;
    ``loop='wake'`` raises ``NotImplementedError``, because its carried sleep state is not part of it. Restore takes such a checkpoint as ``saved``, maps its
    environments ``src_ids`` onto this simulation's ``dst_ids`` (all of them, in order, when both are
    None), keeps only the edge histories the current graph still owns, writes the restored loop state
    for the following steps and returns the restored record.
    """
    from neuron_sim.constraint.maximal import closed_loop_restore
    from neuron_sim.constraint.maximal.supported_loop_step import static as schema

    solver, graph = _loop.graph(sim, 'closed_loop_restore')
    _loop.refuse_carried(solver, 'closed_loop_restore')
    current = _loop.record(solver.read())
    if action == 'save':
        if saved is not None or src_ids is not None or dst_ids is not None:
            raise ValueError("closed_loop_restore: action='save' takes no saved checkpoint or environment IDs")
        return closed_loop_restore.save(graph, current)
    if action != 'restore':
        raise ValueError(f"closed_loop_restore: action is 'save' or 'restore', not {action!r}")
    if saved is None:
        raise ValueError("closed_loop_restore: action='restore' needs saved=<the fields of action='save'>")
    restored = closed_loop_restore.restore(graph, current, saved, src_ids=src_ids, dst_ids=dst_ids)
    _loop.write(sim, {spec.name: getattr(restored, spec.name) for spec in schema.ADVANCE.state})
    return restored
