"""Hinge damping switched on with Options(terms=...): the row against the operator, then one step.

The helpers here serve the other cloth force-term tests as well.
"""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.runtime import attach
from tests.cloth.core.test_cloth_step_entry import LIMIT
from tests.cloth.wiring.case import DT, attached, panel


def applied(model, snapshot, name, **constants):
    """Run the row of ``name`` once on the attached snapshot; return the cloth state and the applied force."""
    sim = attached(model, snapshot, terms=(ops.Use(name, **constants),))
    solver = sim.solver('cloth')
    before = solver.read()
    attach.call(sim, 'cloth', name, solver.OPERATORS[name], constants)
    return before, solver.read('cloth_applied_force')['cloth_applied_force']


def per_row(before, function):
    """Node forces of ``function(row, nodes)`` placed in the live slots of every row."""
    total = np.zeros_like(before['position'])
    for row, live in enumerate(before['count']):
        nodes = slice(row, row + 1), slice(None, live)
        total[nodes] = function(row, nodes)
    return total


def check_step(model, snapshot, name, force, **constants):
    """One step with the term changes free velocities by dt * force / mass and leaves no applied force."""
    plain, wired = attached(model, snapshot), attached(model, snapshot, terms=(ops.Use(name, **constants),))
    plain.step(1)
    wired.step(1)
    without, result = plain.solver('cloth').read(), wired.solver('cloth').read()
    free = ~snapshot.fixed & (np.arange(model.nnode) < snapshot.count[:, None])
    expected = DT * force[free] / snapshot.mass[free][:, None]
    scale = LIMIT * (1 + np.abs(result['velocity']).max())
    assert_allclose(result['velocity'][free] - without['velocity'][free], expected, rtol=0, atol=scale)
    assert_array_equal(result['velocity'][~free], without['velocity'][~free])
    assert_array_equal(result['cloth_applied_force'], 0)


def test_cloth_bend_damping_term():
    model, snapshot = panel()
    before, force = applied(model, snapshot, 'cloth_bend_damping', damping=.5)

    def expected(row, nodes):
        return ops.reference('cloth_bend_damping')(
            before['position'][nodes], before['velocity'][nodes], before['hinges'][row], damping=.5,
            active=before['active'][row:row + 1], fixed=before['fixed'][nodes]).node_force

    target = per_row(before, expected)
    assert np.any(target)
    assert_array_equal(force, target)
    check_step(model, snapshot, 'cloth_bend_damping', target, damping=.5)
