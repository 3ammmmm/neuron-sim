"""MJCF contact sensors on a Sim with decomposed meshes: a sensor that names a split mesh by geom sees every piece.

The scene is the groove mesh (MJCF geom 0, three convex pieces, model geoms 0 to 2, on the world body) with a
ball (MJCF geom 1, model geom 3) resting on its top faces; in the third environment the ball rests on a later
piece. A sensor on the world body matches every piece through the body, so it is the expected reading.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.contact.wiring import _state
from neuron_sim.sim import Sim

pytest.importorskip('scipy')

from tests.contact.core.test_nonconvex_mesh import scene  # noqa: E402
from tests.contact.wiring.test_nonconvex_contacts import ABOVE_THE_TOP, STEPS  # noqa: E402

SENSORS = '''<sensor>
  <contact name="mesh" geom1="solid" data="found force" reduce="netforce"/>
  <contact name="world" body1="world" data="found force" reduce="netforce"/>
  <contact name="ball_on_mesh" geom1="ball" geom2="solid" data="found force" reduce="netforce"/>
  <contact name="mesh_force" geom1="solid" data="force" reduce="netforce"/>
</sensor>'''
NAMES = ('mesh', 'world', 'ball_on_mesh', 'mesh_force')
# The fused writeback must write every CONTACT sensor of its model: only force-only netforce sensors on geoms.
FORCE_ONLY = '''<sensor>
  <contact name="mesh_force" geom1="solid" data="force" reduce="netforce"/>
  <contact name="ball_on_mesh_force" geom1="ball" geom2="solid" data="force" reduce="netforce"/>
</sensor>'''
FORCE_ONLY_NAMES = ('mesh_force', 'ball_on_mesh_force')
# Ball centres in contact with the top faces: one in the first piece's cell, one on a later piece.
ON_THE_GROOVE = np.array([[.5, .5, 1.24], [.5, 2.5, 1.24]])


def source():
    return scene('groove').replace('</mujoco>', f'{SENSORS}</mujoco>')


def place(sim, centres):
    qpos = sim.read('qpos')['qpos']
    qpos[:, :3] = centres
    qpos[:, 3:7] = (1, 0, 0, 0)
    sim.write(qpos=qpos)


@pytest.fixture(scope='module')
def sim():
    sim = Sim(source(), len(ABOVE_THE_TOP), 'reference', options=(ns.contact.Options(nonconvex=True),))
    place(sim, ABOVE_THE_TOP)
    sim.step(STEPS)
    return sim


def reading(sim, name, data=None, names=NAMES):
    """The values of sensor ``name`` in ``data``, default the Sim's sensordata.

    Sensors keep their MJCF order, given by ``names``.
    """
    model, index = sim._model, names.index(name)
    start, dim = int(model.sensor_adr[index]), int(model.sensor_dim[index])
    values = sim.read('sensordata')['sensordata'] if data is None else np.asarray(data)
    return values[:, start:start + dim]


def test_model_accepts_a_geom_sensor_on_a_split_mesh(sim):
    assert sim._model.nsensor == 4
    assert_array_equal(sim._model.geom_source, [0, 0, 0, 1])


def test_found_counts_every_piece(sim):
    stored = _state.raw(sim, 'contact_cand', 'contact_geom')
    present = stored['contact_cand'] >= 0
    # the third environment rests on a later piece only: the first piece's id is not among its contacts
    pieces = stored['contact_geom'][2][present[2]][:, 1]
    assert len(pieces) and (pieces > 0).all(), pieces
    mesh, world, pair = (reading(sim, name)[:, 0] for name in ('mesh', 'world', 'ball_on_mesh'))
    assert_array_equal(world, present.sum(axis=1))
    assert_array_equal(mesh, world)
    assert_array_equal(pair, world)
    assert (mesh > 0).all(), mesh


def test_net_force_sums_every_piece_with_one_sign(sim):
    mesh, world, pair = (reading(sim, name)[:, 1:4] for name in ('mesh', 'world', 'ball_on_mesh'))
    assert_allclose(mesh, world, rtol=1e-5, atol=1e-6)
    assert_allclose(pair, -mesh, rtol=1e-5, atol=1e-6)
    # the mesh carries the ball's weight in every environment, with the same sign
    weight = float(np.asarray(sim._model.body_mass)[1]) * 9.81
    assert_allclose(np.abs(mesh[:, 2]), weight, rtol=5e-2)
    assert len(set(np.sign(mesh[:, 2]).tolist())) == 1, mesh[:, 2]
    assert_allclose(reading(sim, 'mesh_force'), mesh, rtol=1e-5, atol=1e-6)


def test_netforce_writeback_reference_sums_every_piece(sim):
    """The force-only netforce writeback (used by Options(writeback=...)) matches by source geom too."""
    data = sim._data
    written = ops.reference('contact_netforce_writeback')(sim._model.cast(data.dtype), data)
    assert_allclose(reading(sim, 'mesh_force', written.sensordata), reading(sim, 'mesh')[:, 1:4],
                    rtol=1e-5, atol=1e-6)


@pytest.mark.simulator
def test_postconstraint_writeback_on_a_split_mesh():
    """The fused force-only writeback reads the same net force as the step's contact sensor on every piece."""
    options = (ns.contact.Options(nonconvex=True),)
    force_only = scene('groove').replace('</mujoco>', f'{FORCE_ONLY}</mujoco>')
    plain = Sim(force_only, len(ON_THE_GROOVE), 'simulator', options=options)
    fused = Sim(force_only, len(ON_THE_GROOVE), 'simulator',
                options=(*options, ns.sensors.Options(writeback='postconstraint_contact_net_direction')))
    for each in (plain, fused):
        place(each, ON_THE_GROOVE)
        each.step(3)
    expected = plain.read('sensordata')['sensordata']
    assert_allclose(fused.read('sensordata')['sensordata'], expected, rtol=1e-5, atol=1e-6)
    mesh, pair = (reading(fused, name, names=FORCE_ONLY_NAMES) for name in FORCE_ONLY_NAMES)
    assert np.any(mesh != 0), mesh
    assert_allclose(pair, -mesh, rtol=1e-5, atol=1e-6)
