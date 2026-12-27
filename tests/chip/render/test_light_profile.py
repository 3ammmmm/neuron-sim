"""Point-light irradiance from tabulated angular intensity profiles on Trainium.

The simulator cases of tests/render/lighting/test_light_profile.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.lighting.test_light_profile', globals())
