"""A liquid coupled to rigid bodies follows drawn body masses and inertias.

The sph-rigid link projects the boundary load onto the bodies and solves it with the step's mass matrix,
which follows the per-environment body records of ``ns.randomize.Options``. A body drawn at twice the
model's mass and inertia must respond exactly as a body compiled with those values, and at half the
velocity change of the undrawn body. The exchange's own free-body advance is not committed, so the model's
mass reaches no result. On device "trainium" the link is refused next to any ``ns.randomize.Options``.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

import neuron_sim as ns
from neuron_sim.coupling.sph_rigid import sph_rigid_step as coupled
from neuron_sim.errors import UnsupportedSettingError
from neuron_sim.io.randomization.randomize_com_entry.static import BINDING as RANDOMIZE_COM
from neuron_sim.runtime import plan
from tests.sph.core.test_sph_step_state import initial

XML = '''<mujoco><option gravity="0 0 0" timestep="0.015625"/>
<worldbody><body><freejoint/><inertial pos="0 0 0" mass="{mass}" diaginertia="{inertia} {inertia} {inertia}"/>
<geom type="sphere" size=".05" contype="0" conaffinity="0"/>
</body></worldbody></mujoco>'''
NENV = 3
CONFIG = coupled.Config(2, 1, nboundary=1, nwall=1, nboundary_pair=2, viscosity=.125)


def _link():
    data = initial(CONFIG, NENV)
    data.dt[:] = .015625
    data.pos[..., 0] = [.25, .75]
    data.pos[..., 1] = np.arange(NENV)[:, None] / 1024
    data.material_params[..., 1] = .5
    data.boundary_valid[:] = data.boundary_pair_valid[:] = True
    data.boundary_pair[:] = [[0, 0], [1, 0]]
    data.boundary_mass[:] = .5
    data.wall_id[:] = 0
    local = np.zeros_like(data.boundary_pos)
    local[..., 1] = .25
    owner = np.ones_like(data.wall_id)
    return ns.coupling.Link('sph', 'rigid', config=CONFIG, initial=data, boundary_local=local, wall_body_id=owner)


def _step(device, mass, inertia, options=()):
    # Options attach once: the drawn records and the link go in together
    sim = ns.Sim(XML.format(mass=mass, inertia=inertia), NENV, device,
                 options=[*options, ns.coupling.Options(_link())])
    speed = np.zeros((NENV, 6), np.float32)
    speed[:, 0] = .125 + np.arange(NENV) / 512
    speed[:, 5] = -.375
    sim.write(qvel=speed)
    before = sim.read('qvel')['qvel'].astype(np.float64)
    sim.step()
    after = sim.read('qvel')['qvel'].astype(np.float64)
    fluid = sim.solver('coupling').read('pos', 'vel')
    return after - before, fluid


@pytest.fixture(params=['reference', pytest.param('simulator', marks=pytest.mark.simulator)])
def device(request):
    return request.param


def test_drawn_mass_matches_compiled_mass(device):
    drawn, drawn_fluid = _step(device, 2, 1, [ns.randomize.Options(mass=(2., 2.), seed=5)])
    compiled, compiled_fluid = _step(device, 4, 2)
    plain, plain_fluid = _step(device, 2, 1)
    assert np.abs(plain).max() > 1e-6, 'the liquid must push the body for the comparison to mean anything'
    assert_allclose(drawn, compiled, rtol=1e-4, atol=1e-8)
    assert_allclose(drawn, plain / 2, rtol=1e-4, atol=1e-8)
    for name in ('pos', 'vel'):
        assert_allclose(drawn_fluid[name], compiled_fluid[name], rtol=1e-6, atol=1e-9)
        assert_allclose(drawn_fluid[name], plain_fluid[name], rtol=1e-6, atol=1e-9)


def _fake_sim(device, declared):
    items = (plan.StepExtension(RANDOMIZE_COM, 'replace_com_pos'),) if declared else ()
    return SimpleNamespace(_device=device, _model=SimpleNamespace(stat={plan.EXTENSION_KEY: items}))


def test_trainium_refuses_body_records():
    with pytest.raises(UnsupportedSettingError, match='trainium'):
        coupled._refuse_com_pass(_fake_sim('trn', True))
    for device in ('reference', 'sim'):
        coupled._refuse_com_pass(_fake_sim(device, True))
    coupled._refuse_com_pass(_fake_sim('trn', False))


@pytest.mark.chip
@pytest.mark.parametrize('first', ['randomize', 'coupling'])
def test_trainium_attach_refuses_randomize(first):
    # A body range: a material range (friction) commits the step's contact material, which needs contacts, and the
    # link needs unconstrained dynamics, so the two are refused together on every device before the link checks
    # the centre-of-mass pass.
    randomize = ns.randomize.Options(mass=(.5, 2.))
    sim = ns.Sim(XML.format(mass=2, inertia=1), NENV, 'trainium')
    coupling = ns.coupling.Options(_link())
    # Options attach once, so the two go in one call, in either argument order
    with pytest.raises(UnsupportedSettingError, match='sph-rigid'):
        sim.attach(*((randomize, coupling) if first == 'randomize' else (coupling, randomize)))
