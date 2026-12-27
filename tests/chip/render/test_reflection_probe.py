"""Box-projected local reflections from shared RGB cubemaps on Trainium.

The simulator cases of tests/render/lighting/test_reflection_probe.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.lighting.test_reflection_probe', globals())
