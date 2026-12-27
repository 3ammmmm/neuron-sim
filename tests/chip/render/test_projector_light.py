"""Direct spotlight shading modulated by a bilinear projector pattern with percentage-closer shadows on Trainium.

The simulator cases of tests/render/lighting/test_projector_light.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.lighting.test_projector_light', globals())
