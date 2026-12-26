"""The attached maximal-coordinate body population of the rigid topic."""


def population(sim, name):
    """The rigid handle and its ``MaximalBodies``; ``ValueError`` without an attached population."""
    try:
        solver = sim.solver('rigid')
    except KeyError:
        solver = None
    if solver is None or solver.options.maximal is None:
        raise ValueError(f'{name} needs maximal bodies: attach ns.rigid.Options(maximal=ns.rigid.MaximalBodies(...))')
    return solver, solver.options.maximal
