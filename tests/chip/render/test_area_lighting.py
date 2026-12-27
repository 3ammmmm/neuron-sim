"""Direct lighting of surface points from one-sided rectangular emitters by fixed sample patterns on Trainium.

The simulator cases of tests/render/lighting/test_area_lighting.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.lighting.test_area_lighting', globals())
