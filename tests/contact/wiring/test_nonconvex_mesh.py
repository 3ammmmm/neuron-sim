"""nonconvex_mesh through contact Options(nonconvex=...): the Sim builds its model with decomposed meshes."""

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.runtime import plan
from neuron_sim.sim import Sim

pytest.importorskip('scipy')

from tests.contact.core.test_nonconvex_mesh import scene  # noqa: E402


def test_nonconvex_mesh_builds_the_model():
    source = scene('groove')
    sim = Sim(source, 2, options=(ns.contact.Options(nonconvex={'meshes': ['part']}),))
    _, expected = ns.ops.locate('nonconvex_mesh', 'host').load(source, meshes=['part'])
    np.testing.assert_array_equal(sim._model.geom_source, expected.geom_source, strict=True)
    np.testing.assert_array_equal(sim._model.geom_source, [0, 0, 0, 1])
    assert sim._model.ngeom == expected.ngeom
    names = [step.name for step in plan.build_plan(sim._model).steps]
    assert plan.NONCONVEX_ASSEMBLY in names and 'contact_assemble' not in names


def test_nonconvex_mesh_engine_model_source():
    _, model = ns.ops.locate('nonconvex_mesh', 'host').load(scene('split'))
    sim = Sim(model, 1, options=(ns.contact.Options(nonconvex=True),))
    assert sim._model is model


def test_nonconvex_mesh_refusals():
    with pytest.raises(TypeError, match='compiled model'):
        Sim(mujoco.MjModel.from_xml_string(scene('angle')), 1, options=(ns.contact.Options(nonconvex=True),))
    sim = Sim(scene('angle'), 1)
    with pytest.raises(ValueError, match='when the model is built'):
        sim.attach(ns.contact.Options(nonconvex=True))
    with pytest.raises(ValueError, match='unknown'):
        ns.contact.Options(nonconvex={'parts': 4})


def test_nonconvex_unsupported_model_is_an_unsupported_model_error():
    """The nonconvex path refuses an unsupported model feature as the plain path does: with the class and hint."""
    pgs = '<mujoco><option solver="PGS"/><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
    with pytest.raises(ns.errors.UnsupportedModelError, match='solver PGS$') as caught:
        Sim(pgs, 1, options=(ns.contact.Options(nonconvex=True),))
    assert 'Newton' in str(caught.value)
    assert isinstance(caught.value.__cause__, NotImplementedError)
    implicit = ('<mujoco><option integrator="implicit"/><worldbody><body><freejoint/><geom size=".1"/></body>'
                '</worldbody></mujoco>')
    with pytest.raises(ns.errors.UnsupportedModelError, match='implicitfast'):
        Sim(implicit, 1, options=(ns.contact.Options(nonconvex=True),))


def test_source_pieces_and_piece_table():
    from neuron_sim.contact.wiring.nonconvex_mesh import piece_table, source_geoms, source_pieces

    _, model = ns.ops.locate('nonconvex_mesh', 'host').load(scene('groove'))
    np.testing.assert_array_equal(model.geom_source, [0, 0, 0, 1])
    np.testing.assert_array_equal(source_pieces(model, [0]), [0, 1, 2])
    np.testing.assert_array_equal(source_pieces(model, [1]), [3])
    np.testing.assert_array_equal(source_pieces(model, [1, 0]), [0, 1, 2, 3])
    # the ids are MJCF ids: one past the last MJCF geom or a negative id is refused, not read as a piece id
    for bad in ([2], [-1]):
        with pytest.raises(IndexError, match='source_pieces'):
            source_pieces(model, bad)
    np.testing.assert_array_equal(piece_table(model, np.array([5, 7])), [5, 5, 5, 7])
    np.testing.assert_array_equal(piece_table(model, np.arange(4)), np.arange(4))
    rows = np.arange(4).reshape(1, 2, 2)
    np.testing.assert_array_equal(piece_table(model, rows, axis=1), rows[:, [0, 0, 0, 1]])
    # -1 and ids past the last model geom are kept
    np.testing.assert_array_equal(source_geoms(model, np.array([-1, 0, 1, 2, 3, 9])), [-1, 0, 0, 0, 1, 9])
    plain = Sim(scene('groove'), 1)._model
    np.testing.assert_array_equal(source_pieces(plain, [1, 0]), [0, 1])
    np.testing.assert_array_equal(piece_table(plain, np.array([5, 7])), [5, 7])
