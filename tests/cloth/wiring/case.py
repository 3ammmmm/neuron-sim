"""Cloth cases for the wiring tests: small models with snapshots, a reference Sim with the cloth advance attached,
and the node update recomputed from the forces a step stored."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import cloth, ops
from neuron_sim.cloth.core import cloth_step_state as state
from neuron_sim.cloth.core.cloth_batch_state import reference as batch
from neuron_sim.cloth.wiring import _glue
from neuron_sim.runtime import attach
from neuron_sim.sim import Sim
from tests.cloth.core.test_cloth_batch_state import POINTS, binding, masks, shuffled

DT = .03125
XML = f'''<mujoco><option timestep="{DT}" gravity="0 0 0"/>
<worldbody><body><joint type="slide"/><geom size="0.1" mass="1"/></body></worldbody></mujoco>'''

PANEL_POINTS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, -1, 0]], np.float32)
PANEL_UV = PANEL_POINTS[:, :2].copy()
SEAMED_UV = np.array(POINTS, np.float32)[:, :2].copy()
SHELL_POINTS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
SHELL_FACES = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
SHELL_UV = np.array([[[0, 0], [0, 1], [1, 0]], [[0, 0], [1, 0], [0, 1]], [[0, 0], [1, 0], [0, 1]],
                     [[0, 0], [1, 0], [0, 1]]], np.float32)
UV = {'panel': PANEL_UV, 'seamed': SEAMED_UV, 'shell': SHELL_UV}
CHAMBER_POINTS = np.concatenate((SHELL_POINTS, SHELL_POINTS + np.float32([1.5, 0, 0])))
CHAMBER_FACES = np.concatenate((SHELL_FACES, SHELL_FACES + 4))
CHAMBER_SIDES = np.array([[0, -1]] * 4 + [[1, -1]] * 4)
CHAMBER_SEAMS = [[[3, 0], [4, 0]]]


def panel(nenv=3):
    """Two triangles sharing one hinge, nodes 0 and 2 fixed; node 1 stretched and node 3 lifted per row."""
    model = state.bind(batch.bind(PANEL_POINTS, np.zeros_like(PANEL_POINTS), np.array([[0, 1, 2], [1, 0, 3]]),
                                  1., 2., 4, fixed=[True, False, True, False]))
    initial = batch.create(model.binding, np.arange(nenv))
    initial.position[:, 1, 0] += np.arange(1, nenv + 1) / 32
    initial.position[:, 3, 2] = np.linspace(-.5, .5, nenv)
    initial.velocity[:, :, 1] = [.5, -.25, .375, .75]
    return model, state.pack(model, initial)


def seamed(nenv=3):
    """The four-face strip with three seams, released differently and shuffled per row."""
    model = state.bind(binding(np.float32))
    ids = np.arange(nenv)
    return model, state.pack(model, shuffled(model.binding, ids, masks(ids + 1), 341))


def shell(nenv=2):
    """A closed tetrahedron, one face pushed in per row."""
    model = state.bind(batch.bind(SHELL_POINTS, np.zeros_like(SHELL_POINTS), SHELL_FACES, 1., 1., 4))
    initial = batch.create(model.binding, np.arange(nenv))
    initial.position[:, 3, 2] -= np.arange(1, nenv + 1) / 16
    return model, state.pack(model, initial)


def chambers(nenv=2, failed=False):
    """Two closed tetrahedra (chambers 0 and 1 by ``CHAMBER_SIDES``) and one seam between an edge of each,
    one top vertex pushed in per row; ``failed`` starts the stitch fully damaged and released."""
    model = state.bind(batch.bind(CHAMBER_POINTS, np.zeros_like(CHAMBER_POINTS), CHAMBER_FACES, 1., 1., 8,
                                  seam_sides=CHAMBER_SEAMS, coordinate=.5))
    initial = batch.create(model.binding, np.arange(nenv))
    initial.position[:, 3, 2] -= np.arange(1, nenv + 1) / 16
    initial.position[:, 7, 2] -= np.arange(1, nenv + 1) / 32
    initial.velocity[:, :len(CHAMBER_POINTS), 0] = np.linspace(-.25, .25, len(CHAMBER_POINTS))
    if failed:
        initial.seam_damage[:] = 1
        initial.seam_active[:] = False
    return model, state.pack(model, initial)


def attached(model, snapshot, **options):
    """A reference Sim with zero gravity and the cloth advance of ``model`` over ``snapshot`` attached."""
    sim = Sim(XML, snapshot.nenv, 'reference')
    sim.attach(cloth.Options(model, snapshot, dt=DT, **options))
    return sim


def motion(before, after, damping=0.):
    """Positions and velocities of one advance recomputed with cloth_node_step from the stored forces."""
    node_step = ops.reference('cloth_node_step')
    position, velocity = before['position'].copy(), before['velocity'].copy()
    for row, count in enumerate(before['count']):
        live = (slice(row, row + 1), slice(None, count))
        step = node_step(before['faces'][row], after['triangle_force'][row:row + 1], before['hinges'][row],
                         after['bending_force'][row:row + 1], after['external_force'][live], before['mass'][live],
                         before['position'][live], before['velocity'][live], before['fixed'][live],
                         before['position'][live], np.full(count, DT, np.float32),
                         np.full(count, damping, np.float32))
        position[live], velocity[live] = step.position, step.velocity
    return position, velocity


def stepped(model, snapshot, **options):
    """``(sim, before, after)``: the cloth state of a Sim with ``options`` before and after one step."""
    sim = attached(model, snapshot, **options)
    before = sim.solver('cloth').read()
    sim.step(1)
    return sim, before, sim.solver('cloth').read()


def check_motion(before, after, damping=0.):
    """The stored positions and velocities are cloth_node_step of the stored forces."""
    position, velocity = motion(before, after, damping)
    assert np.array_equal(after['position'], position)
    assert np.array_equal(after['velocity'], velocity)


def face_uv(uv, model, order):
    """Warp/weft coordinates of the faces ``order`` (material face rows), (V, 2) or (F, 3, 2) given."""
    uv = np.asarray(uv, np.float32)
    corners = uv[model.binding.initial.faces] if uv.ndim == 2 else uv
    return corners[order]


def check_after_term(model, snapshot, use, expected, **options):
    """An ``after`` row of the cloth table switched on with ``use`` (an ``ops.Use``).

    One call of the row on the attached state writes ``expected(state)`` (field name -> array). One step
    advances the cloth exactly as without the term and then writes ``expected`` of the advanced state.
    Returns ``(before, called, after)``: the attached state, the fields of the call, the stepped state.
    """
    from neuron_sim.cloth.solver import OPERATORS

    sim = attached(model, snapshot, terms=(use,), **options)
    solver = sim.solver('cloth')
    before = solver.read()
    want = expected(before)
    attach.call(sim, 'cloth', use.name, OPERATORS[use.name], use.options())
    called = solver.read(*want)
    for name, value in want.items():
        assert_array_equal(called[name], value)

    _, start, after = stepped(model, snapshot, terms=(use,), **options)
    _, _, plain = stepped(model, snapshot)
    for name in ('position', 'velocity', 'triangle_force', 'external_force'):
        assert_array_equal(after[name], plain[name])
    advanced = {**after, **{name: start[name] for name in start if name in _glue.OPTIONAL}}
    for name, value in expected(advanced).items():
        assert_array_equal(after[name], value)
    return before, called, after


def slot_of(state, row, vertices):
    """Live node slots of the material ``vertices`` in one row of ``state`` (each has one slot)."""
    keys = list(state['node_id'][row, :state['count'][row], 0])
    return np.vectorize(keys.index, otypes=[np.int64])(np.asarray(vertices))


def check_before_term(model, snapshot, use, expected, **options):
    """A ``before`` row of the cloth table that adds force, switched on with ``use`` (an ``ops.Use``).

    One call of the row on the attached state writes ``expected(state)`` (field name -> array, with
    ``cloth_applied_force``). One step adds that force to the external force of the plain advance, moves
    the nodes with cloth_node_step from the state the row wrote, keeps the written fields and leaves no
    applied force. Returns ``(before, called, after)``.
    """
    from neuron_sim.cloth.solver import OPERATORS

    sim = attached(model, snapshot, terms=(use,), **options)
    solver = sim.solver('cloth')
    before = solver.read()
    want = expected(before)
    assert want[_glue.APPLIED].any()
    attach.call(sim, 'cloth', use.name, OPERATORS[use.name], use.options())
    called = solver.read(*want)
    for name, value in want.items():
        assert_array_equal(called[name], value)

    _, start, after = stepped(model, snapshot, terms=(use,), **options)
    _, _, plain = stepped(model, snapshot)
    assert_allclose(after['external_force'], plain['external_force'] + want[_glue.APPLIED], rtol=1e-6, atol=1e-7)
    assert not after[_glue.APPLIED].any()
    check_motion({**start, **{name: value for name, value in called.items() if name != _glue.APPLIED}}, after)
    for name, value in called.items():
        if name != _glue.APPLIED:
            assert_array_equal(after[name], value)
    return before, called, after
