"""Binds the attached loop graph and its state to the checkpoints of the loop exchange."""

from neuron_sim.constraint.wiring import _loop


def _exchange(solver):
    from neuron_sim.constraint.maximal.maximal_loop_step import static as base

    values = solver.read(*(spec.name for spec in base.FIELDS))
    position = values['xpos']
    return base.LoopData(len(position), position.dtype, **values)


def run(sim, action, saved=None, src_ids=None, dst_ids=None):
    """``action='save'`` returns the checkpoint fields of the loop exchange; ``action='restore'`` writes one back.

    The exchange fields are the ``ns.constraint`` handle fields without ``resident`` and ``cycle``; the
    checkpoint also keeps the ``resident`` mask, because the attached graph is recovered by
    supported_loop_step, where an edge is active when it lies on a cycle or is enabled and resident.
    Restore maps the checkpoint's environments ``src_ids`` onto this simulation's ``dst_ids`` (all of
    them, in order, when both are None), makes active the cycle edges and the enabled resident edges of
    the current graph, keeps the histories of resident edges with unchanged endpoints and of other
    edges whose fundamental cycles are unchanged, writes the restored exchange state for the following
    steps and returns the restored record. ``NotImplementedError`` with ``loop='wake'``, whose carried
    sleep state is not part of the checkpoint.
    """
    from neuron_sim.constraint.maximal import loop_edge_restart
    from neuron_sim.constraint.maximal.maximal_loop_step import static as base

    solver, graph = _loop.graph(sim, 'loop_edge_restart')
    _loop.refuse_carried(solver, 'loop_edge_restart')
    current = _exchange(solver)
    resident = solver.read('resident')['resident']
    if action == 'save':
        if saved is not None or src_ids is not None or dst_ids is not None:
            raise ValueError("loop_edge_restart: action='save' takes no saved checkpoint or environment IDs")
        return loop_edge_restart.save(graph, current, resident=resident)
    if action != 'restore':
        raise ValueError(f"loop_edge_restart: action is 'save' or 'restore', not {action!r}")
    if saved is None:
        raise ValueError("loop_edge_restart: action='restore' needs saved=<the fields of action='save'>")
    restored = loop_edge_restart.restore(graph, current, saved, src_ids=src_ids, dst_ids=dst_ids,
                                         resident=resident)
    _loop.write(sim, {_loop.PREFIX + spec.name: getattr(restored, spec.name) for spec in base.FIELDS})
    return restored
