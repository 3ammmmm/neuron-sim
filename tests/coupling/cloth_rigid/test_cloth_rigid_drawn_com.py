"""A cloth tied to a rigid body keeps its tie points when the body's centre of mass is drawn per environment.

The attachment offsets are measured from the model's centre of mass and the step places them from ``xipos``.
Under a centre-of-mass pass (``ns.randomize.Options(com=...)``) ``xipos`` follows the drawn record, so the host
step (cpu and simulator) shifts each offset by the drawn offset: the tie points stay where the cloth was
attached. Without that shift a free box would settle with the attached points held 0.02 m off their tie
points. On device "trainium" the link is refused next to a centre-of-mass pass.
"""

from types import SimpleNamespace

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import deformables as nd
from neuron_sim.errors import UnsupportedSettingError
from neuron_sim.io.randomization.randomize_com_entry.static import BINDING as RANDOMIZE_COM
from neuron_sim.runtime import plan

OFFSET = 0.02
COM = ((OFFSET, OFFSET), (0.0, 0.0), (0.0, 0.0))


def _middle(points):
    return np.abs(points[:, 0]) < 0.01


def _gaps(device, options=()):
    """Attachment gaps after 50 steps of a weightless sheet tied to a free box, without gravity."""
    scene = ns.Scene(dt=1e-3, gravity=(0.0, 0.0, 0.0), options=list(options))
    scene.add_box((0.1, 0.1, 0.1), name='crate', pos=(0.0, 0.0, 0.8), mass=1.0)
    sheet = scene.add_deformable('cloth', nd.Sheet((0.2, 0.2)), name='sheet',
                                 material=nd.Cloth(youngs_modulus=50.0, bending_stiffness=1e-6), pos=(0.0, 0.0, 1.0),
                                 resolution=0.05, weight=False, attach=[(_middle, 'crate')])
    scene.build(nenv=2, device=device)
    scene.step(50)
    gaps, = sheet.attachment_gaps(refresh=True)
    return gaps


@pytest.fixture(params=['cpu', pytest.param('simulator', marks=pytest.mark.simulator)])
def device(request):
    return request.param


def test_drawn_centre_of_mass_keeps_the_tie_points(device):
    plain = _gaps(device)
    drawn = _gaps(device, [ns.randomize.Options(com=COM)])
    assert np.isfinite(drawn).all()
    assert plain.max() < 0.25 * OFFSET
    assert drawn.max() < 0.25 * OFFSET, 'the tie points moved with the drawn centre of mass'
    np.testing.assert_allclose(drawn, plain, atol=0.1 * OFFSET)


def _model(declared):
    items = (plan.StepExtension(RANDOMIZE_COM, 'replace_com_pos'),) if declared else ()
    return SimpleNamespace(stat={plan.EXTENSION_KEY: items})


@pytest.mark.simulator
def test_trainium_refuses_a_centre_of_mass_pass():
    from neuron_sim.coupling.cloth_rigid import cloth_rigid_resident as resident

    with pytest.raises(UnsupportedSettingError, match='cloth-rigid'):
        resident._refuse_com_pass(_model(True))
    resident._refuse_com_pass(_model(False))
