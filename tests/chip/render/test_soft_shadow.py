"""Batched blocker search and variable-width percentage-closer shadow filtering on Trainium.

The simulator cases of tests/render/lighting/test_soft_shadow.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.lighting.test_soft_shadow', globals())
