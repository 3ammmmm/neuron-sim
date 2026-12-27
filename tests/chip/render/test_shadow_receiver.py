"""Receiver-plane depth bias and bilinear four-tap percentage-closer shadow comparison on Trainium.

The simulator cases of tests/render/lighting/test_shadow_receiver.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.lighting.test_shadow_receiver', globals())
