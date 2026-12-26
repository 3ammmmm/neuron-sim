"""The attached loop graph and its state as the loop operators take them."""

from neuron_sim.runtime import attach

PREFIX = 'loop_'


def graph(sim, name):
    """The constraint handle and its ``LoopModel``; ``ValueError`` without an attached graph."""
    try:
        solver = sim.solver('constraint')
    except KeyError:
        solver = None
    if solver is None or solver.options.graph is None:
        raise ValueError(f'{name} needs a loop graph: attach ns.constraint.Options(graph=..., inputs=...)')
    return solver, solver.options.graph


def refuse_carried(solver, name):
    """``NotImplementedError`` when the attached ``loop`` method carries state of its own between steps.

    The checkpoints and copy plans of the loop tools hold the fields of ``loop='sweep'``
    (supported_loop_step). ``loop='moving'`` adds only outputs that every step rewrites, so the tools
    serve it; ``loop='wake'`` carries ``qacc_warmstart``, ``sleeping``, ``quiet_time`` and
    ``previous_valid`` into the next step, which these tools do not save, restore or move.
    """
    from neuron_sim.constraint.maximal import maximal_loop_extension

    method = solver.options.loop
    carried = maximal_loop_extension._CARRIED.get(method, ())
    if carried:
        raise NotImplementedError(
            f"{name}: loop={method!r} carries {', '.join(carried)} between steps, which {name} does not "
            "save, restore or move; it serves loop='sweep' and loop='moving'")


def record(values, rows=None):
    """Handle fields (``solver.read()``) as a ``supported_loop_step`` record with ``loop_`` field names.

    ``rows`` selects and orders environments (all of them when None). Fields that a ``loop`` method
    other than ``'sweep'`` adds are not part of the record.
    """
    from neuron_sim.constraint.maximal.supported_loop_step import static as schema

    names = {spec.name for spec in schema.FIELDS}
    values = {name: value for name, value in values.items() if PREFIX + name in names}
    if rows is not None:
        values = {name: value[rows] for name, value in values.items()}
    position = values['xpos']
    return schema.LoopData(len(position), position.dtype, **{PREFIX + name: value for name, value in values.items()})


def write(sim, fields):
    """Replace loop state fields, given by their ``loop_`` names, for the following steps."""
    attach.write_state(sim, **fields)
