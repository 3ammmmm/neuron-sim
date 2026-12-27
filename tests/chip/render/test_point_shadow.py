"""Point-light cube depth lookup and seamless four-tap shadow comparison on Trainium.

The simulator cases of tests/render/lighting/test_point_shadow.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.lighting.test_point_shadow', globals())
