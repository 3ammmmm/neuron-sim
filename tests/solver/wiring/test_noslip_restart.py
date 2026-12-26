"""noslip_restart as a tool: the NoSlip restart contract on the attached Newton and NoSlip schedule."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.sim import Sim
from neuron_sim.solver.noslip import noslip_restart
from neuron_sim.solver.solver import Options

XML = '''<mujoco><option solver="Newton" cone="elliptic"><flag island="disable"/></option>
  <worldbody><geom type="plane" size="4 4 .1"/>
    <body pos="-1 0 .12"><freejoint/><geom type="sphere" size=".125" mass="1"/></body>
    <body pos="1 0 .12"><freejoint/><geom type="sphere" size=".125" mass="1"/></body>
  </worldbody></mujoco>'''


# Ball centers just inside the top faces (z = 1) of the groove: one in the first piece's cells, one in a later piece.
ON_THE_GROOVE = np.array([[.5, .5, 1.24], [.5, 2.5, 1.24]])


def groove(*options, island=False):
    """A ball pressed onto the decomposed groove mesh (MJCF geom 0, three pieces; the ball is MJCF geom 1, model
    geom 3) in two environments, stepped twice. The step stores contacts in model (piece) geom ids while
    ``sim.read`` reports MJCF ids. ``island=False`` disables islands and uses the elliptic cone."""
    pytest.importorskip('scipy')
    from tests.contact.core.test_nonconvex_mesh import scene

    source = scene('groove')
    if not island:
        source = source.replace('<mujoco>', '<mujoco><option cone="elliptic"><flag island="disable"/></option>', 1)
    sim = Sim(source, len(ON_THE_GROOVE), 'reference', options=(ns.contact.Options(nonconvex=True), *options))
    qpos = sim.read('qpos')['qpos']
    qpos[:, :3] = ON_THE_GROOVE
    qpos[:, 3:7] = (1, 0, 0, 0)
    sim.write(qpos=qpos)
    sim.step(2)
    assert 'geom_source' in sim._model.arrays
    assert (sim._data.contact_dist < 0).any()
    return sim


def _sim(nenv=2):
    sim = Sim(XML, nenv, 'reference', options=(Options(method='newton', noslip_iterations=2),))
    sim.step(2)
    return sim


def test_noslip_restart_save_and_restore():
    sim = _sim()
    archive = sim.tool('noslip_restart')
    assert archive == noslip_restart.snapshot(sim._data) == {}
    noslip_restart.restore(sim._model, sim._data, archive)
    assert sim.tool('noslip_restart', archive=archive) == {}


def test_noslip_restart_checks_contact_keys_once_set():
    """A Sim leaves efc_type and efc_id at 0 on contact rows, which restore reads as the layout keys; keys that
    are set (cone groups, TGS) are still checked against the layout."""
    from neuron_sim.runtime.layout_constraint import make_constraint_layout

    sim = _sim()
    rows = make_constraint_layout(sim._model)
    start = rows.nefc_max - rows.nc
    assert sim._data.efc_active[:, start:].any()
    keyed = sim._data.replace(efc_type=np.broadcast_to(rows.efc_type, sim._data.efc_type.shape).copy(),
                              efc_id=np.broadcast_to(rows.efc_id, sim._data.efc_id.shape).copy())
    noslip_restart.restore(sim._model, keyed, {})
    batch, local = np.argwhere(sim._data.efc_active[:, start:])[0]
    kinds = keyed.efc_type.copy()
    kinds[batch, start + local] = 0 if kinds[batch, start + local] else 1
    with pytest.raises(ValueError, match='invalid contact slot'):
        noslip_restart.restore(sim._model, keyed.replace(efc_type=kinds), {})


def test_noslip_restart_refuses_history():
    sim = _sim()
    with pytest.raises(ValueError, match='no persistent fields'):
        sim.tool('noslip_restart', archive={'efc_force': None})


def test_noslip_restart_needs_noslip():
    sim = Sim(XML, 1, 'reference', options=(Options(method='newton'),))
    with pytest.raises(ValueError, match='noslip_iterations'):
        sim.tool('noslip_restart')


def test_noslip_restart_on_decomposed_meshes():
    """The restore check compares the contacts with the candidates in model (piece) geom ids."""
    sim = groove(Options(method='newton', noslip_iterations=2))
    archive = sim.tool('noslip_restart')
    assert archive == {}
    assert sim.tool('noslip_restart', archive=archive) == {}
