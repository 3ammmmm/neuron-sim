"""cable_fem_attachment on the joined fem-cable link: one call of the row writes the operator's FEM velocities and
adds its cable node forces to the cable's bound frame; then the Sim steps."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.coupling.wiring.test_cable_pbd_heat import cable_options, cable_sim
from tests.coupling.wiring.test_cloth_cable_coupling import call, controls
from tests.coupling.wiring.test_cloth_pbd_heat import NENV
from tests.fem.core.test_fem_step_state import _case as fem_case

USE = ops.Use('cable_fem_attachment', faces=np.array([[0, 1, 3], [3, 4, 5]]),
              weights=np.array([.25, .25, .5], np.float32), arc_length=np.array([.5, 2.], np.float32),
              stiffness=2., damping=.5)


def fem_options():
    """The FEM unit case with ``dt`` the timestep of the cable model."""
    mesh, data = fem_case(NENV)
    data.dt.fill(cases.DT)
    return ns.fem.Options(mesh, data)


@pytest.mark.simulator
def test_cable_fem_attachment():
    sim = cable_sim(fem_options(), cable_options(),
                    ns.coupling.Options(ns.coupling.Link('fem', 'cable'), terms=(USE,)))
    fem = sim.solver('fem').read('position', 'velocity', 'inv_mass', 'fixed')
    snapshot = sim.solver('cable').committed()
    before = controls(sim)
    call(sim, USE)
    held = snapshot['fixed'][:, 0]
    constants = USE.options()
    expected = ops.reference('cable_fem_attachment')(
        snapshot['position'][:, 0], snapshot['velocity'][:, 0], before[:, 0, :, 0], held, fem['position'],
        fem['velocity'], fem['inv_mass'], fem['fixed'], snapshot['reference_length'][:, 0],
        constants['arc_length'], constants['faces'], constants['weights'], 2., .5, np.float32(cases.DT))
    assert np.any(expected.cable_force)
    close(sim.solver('fem').read('velocity')['velocity'], expected.fem_velocity)
    close(controls(sim)[:, 0, :, 1:4] - before[:, 0, :, 1:4], np.where(held[..., None], 0, expected.cable_force))
    sim.step()


def test_cable_fem_attachment_hole_before_last_slot(monkeypatch):
    """A cable with an interior hole whose last live node sits in the last slot: the segment lengths are the
    lower live slot's, and the padded tail gathers nothing past the segment axis."""
    from types import SimpleNamespace

    from neuron_sim.coupling.wiring import _joined
    from neuron_sim.coupling.wiring import cable_fem_attachment as wiring

    nenv, capacity = 2, 5
    node_id = np.array([[[0, 1, 2, -1, 3]], [[0, 1, 2, 3, 4]]])
    position = np.arange(nenv * capacity * 3, dtype=np.float32).reshape(nenv, 1, capacity, 3)
    snapshot = dict(node_id=node_id, position=position, velocity=-position, fixed=np.zeros((nenv, 1, capacity), bool),
                    reference_length=np.array([[[.1, .2, .3, .4]], [[.5, .6, .7, .8]]], np.float32))
    fem = dict(position=np.zeros((nenv, 6, 3), np.float32), velocity=np.ones((nenv, 6, 3), np.float32),
               inv_mass=np.ones((nenv, 6), np.float32), fixed=np.zeros((nenv, 6), bool),
               dt=np.full(nenv, cases.DT, np.float32))
    written, loaded, seen = {}, [], {}

    def run(name, *args, **options):
        seen['args'] = args
        return SimpleNamespace(fem_velocity=2 * fem['velocity'], cable_force=np.ones((nenv, capacity, 3), np.float32))

    sim = SimpleNamespace(_model=SimpleNamespace(opt=SimpleNamespace(timestep=cases.DT)),
                          solver=lambda topic: SimpleNamespace(read=lambda *names: {n: fem[n] for n in names},
                                                               write=written.update))
    monkeypatch.setattr(wiring, 'ops', SimpleNamespace(run=run))
    monkeypatch.setattr(wiring, '_joined', SimpleNamespace(
        chain=_joined.chain, committed=lambda sim: snapshot, load=lambda sim, snapshot, force: loaded.append(force),
        inverse_mass=lambda sim, snapshot: np.ones(node_id.shape, np.float32),
        # no environment diverged: the divergence helpers pass every row through
        diverged=lambda sim: np.zeros(nenv, bool), stand_in=_joined.stand_in, keep=_joined.keep))
    wiring.entry(sim, 'reference', faces=np.array([[0, 1, 3]]), weights=np.array([.25, .25, .5], np.float32),
                 arc_length=np.array([.5], np.float32), stiffness=2., damping=.5)
    pos, rest = seen['args'][0], seen['args'][8]
    np.testing.assert_allclose(rest, np.float32([[.1, .2, .3, 0], [.5, .6, .7, .8]]))
    np.testing.assert_array_equal(pos[0], position[0, 0, [0, 1, 2, 4, 4]])
    np.testing.assert_array_equal(pos[1], position[1, 0])
    np.testing.assert_array_equal(seen['args'][3][0], [False, False, False, False, True])
    np.testing.assert_array_equal(written['velocity'], 2 * fem['velocity'])
    force = loaded[0]
    np.testing.assert_array_equal(force[0, 0, :, 0], [1, 1, 1, 0, 1])
    np.testing.assert_array_equal(force[1, 0, :, 0], [1, 1, 1, 1, 1])
