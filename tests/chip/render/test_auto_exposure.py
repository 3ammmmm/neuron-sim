"""Per-view survival counts, trimmed log metering and temporal exposure adaptation on Trainium.

The simulator cases of tests/render/texture/test_auto_exposure.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.texture.test_auto_exposure', globals())
