"""nonconvex_contacts in the step: a model with decomposed meshes assembles its contacts on the convex pieces
and reports them on the source geoms."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.contact.wiring import _state, nonconvex_mesh
from neuron_sim.sim import Sim

pytest.importorskip('scipy')

from tests.contact.core.test_nonconvex_mesh import PROBES, scene  # noqa: E402

CONTACT = ('ncon', 'contact_geom', 'contact_dist', 'contact_pos', 'contact_frame')
# Ball centers above three top faces (z = 1) of the groove: two in the first piece's cells, one in a later piece.
ABOVE_THE_TOP = np.array([[.5, .5, 1.5], [2.5, 1.5, 1.5], [.5, 2.5, 1.5]])
STEPS = 300


def ball_resting_on_the_groove(device='reference'):
    """The groove mesh (MJCF geom 0, three pieces on the world body) and a ball (MJCF geom 1, model geom 3)
    dropped from .25 m above its top faces and stepped until it rests there."""
    sim = Sim(scene('groove'), len(ABOVE_THE_TOP), device, options=(ns.contact.Options(nonconvex=True),))
    qpos = sim.read('qpos')['qpos']
    qpos[:, :3] = ABOVE_THE_TOP
    qpos[:, 3:7] = (1, 0, 0, 0)
    sim.write(qpos=qpos)
    sim.step(STEPS)
    return sim


def test_nonconvex_contacts_in_the_step():
    nenv = 4
    sim = Sim(scene('groove'), nenv, options=(ns.contact.Options(nonconvex=True),))
    qpos = sim.read('qpos')['qpos']
    qpos[:, :3] = PROBES[:nenv]
    qpos[:, 3] = 1
    sim.write(qpos=qpos)
    sim.forward()
    expected = ns.ops.reference('nonconvex_contacts')(sim._model.cast(np.float32), sim._data)
    # the step keeps the model (piece) geom ids that the contact rows index model tables with
    stored = _state.raw(sim, *CONTACT)
    for name in CONTACT:
        np.testing.assert_array_equal(stored[name], getattr(expected, name), err_msg=name, strict=True)
    np.testing.assert_array_equal(sim._model.geom_source, [0, 0, 0, 1])
    active = stored['contact_dist'] < 0
    assert active.any()
    assert (stored['contact_geom'][active][:, 0] == 3).all()


def test_read_reports_the_source_geoms():
    """sim.read('contact_geom') names MJCF geom ids; the other contact fields are the stored ones."""
    nenv = 4
    sim = Sim(scene('groove'), nenv, options=(ns.contact.Options(nonconvex=True),))
    qpos = sim.read('qpos')['qpos']
    qpos[:, :3] = PROBES[:nenv]
    qpos[:, 3] = 1
    sim.write(qpos=qpos)
    sim.forward()
    result, stored = sim.read(*CONTACT), _state.raw(sim, *CONTACT)
    np.testing.assert_array_equal(result['contact_geom'],
                                  nonconvex_mesh.source_geoms(sim._model, stored['contact_geom']), strict=True)
    for name in ('ncon', 'contact_dist', 'contact_pos', 'contact_frame'):
        np.testing.assert_array_equal(result[name], stored[name], err_msg=name, strict=True)
    active = result['contact_dist'] < 0
    assert active.any()
    assert result['contact_geom'][active].max() < 2


def test_ball_rests_on_the_decomposed_mesh():
    """Stepping pushes the ball out of the mesh: the contact normal of every piece points from the mesh to the ball."""
    sim = ball_resting_on_the_groove()
    state = sim.read('qpos', 'qvel')
    height = state['qpos'][:, 2]
    assert ((height > 1.2) & (height < 1.27)).all(), height
    np.testing.assert_allclose(state['qpos'][:, :2], ABOVE_THE_TOP[:, :2], atol=1e-3)
    assert np.abs(state['qvel'][:, :3]).max() < .1


def test_source_geoms_keeps_ids_of_other_models():
    sim = Sim(scene('groove'), 1)
    geom = np.array([[[1, 0], [-1, 0]]], np.int32)
    np.testing.assert_array_equal(nonconvex_mesh.source_geoms(sim._model, geom), geom, strict=True)
    np.testing.assert_array_equal(nonconvex_mesh.source_bodies(sim._model), sim._model.geom_bodyid)
    decomposed = Sim(scene('groove'), 1, options=(ns.contact.Options(nonconvex=True),))._model
    pieces = np.array([[[3, 2], [3, 0]], [[-1, 1], [0, 3]]], np.int32)
    np.testing.assert_array_equal(nonconvex_mesh.source_geoms(decomposed, pieces),
                                  np.array([[[1, 0], [1, 0]], [[-1, 0], [0, 1]]], np.int32), strict=True)
    np.testing.assert_array_equal(nonconvex_mesh.source_bodies(decomposed), [0, 1])


def test_material_table_with_one_row_per_mjcf_geom():
    """A material table sized from the MJCF (2 geoms) is expanded to the 4 model geoms: each piece takes the row
    of its source geom; the handle reads and writes piece rows."""
    nenv = 2
    table = np.float32([[[.25, .5], [.75, .125]], [[.5, .25], [1, 0]]])
    sim = Sim(scene('groove'), nenv, options=(ns.contact.Options(nonconvex=True, material=table),))
    assert sim._model.ngeom == 4 and int(sim._model.nsourcegeom) == 2
    solver = sim.solver('contact')
    assert solver.fields['geom_material'][0] == (4, 2)
    expected = table[:, [0, 0, 0, 1]]
    np.testing.assert_array_equal(solver.read('geom_material')['geom_material'], expected, strict=True)
    sim.step()
    np.testing.assert_array_equal(solver.read('geom_material')['geom_material'], expected, strict=True)
    pieces = expected.copy()
    pieces[:, 1] = (.125, .0625)
    solver.write(geom_material=pieces)
    np.testing.assert_array_equal(solver.read('geom_material')['geom_material'], pieces, strict=True)


def test_material_table_with_one_row_per_piece():
    """A material table with one row per model (piece) geom is used as given."""
    table = np.float32([[[.25, .5], [.5, .25], [.75, .125], [1, 0]]])
    sim = Sim(scene('groove'), 1, options=(ns.contact.Options(nonconvex=True, material=table),))
    np.testing.assert_array_equal(sim.solver('contact').read('geom_material')['geom_material'], table, strict=True)


def test_material_table_of_another_size_is_refused():
    table = np.zeros((1, 3, 2), np.float32)
    with pytest.raises(ValueError, match='geom_material'):
        Sim(scene('groove'), 1, options=(ns.contact.Options(nonconvex=True, material=table),))
