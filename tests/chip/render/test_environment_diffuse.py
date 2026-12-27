"""Project dynamic cubemaps onto nine real harmonics and recover diffuse light on Trainium.

The simulator cases of tests/render/lighting/test_environment_diffuse.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.lighting.test_environment_diffuse', globals())
