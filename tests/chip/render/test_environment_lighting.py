"""Runtime latitude-longitude environment lighting for float32 pixel batches on Trainium.

The simulator cases of tests/render/lighting/test_environment_lighting.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.lighting.test_environment_lighting', globals())
