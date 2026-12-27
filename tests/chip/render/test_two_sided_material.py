"""Thin-surface shading with independent front and back materials and opposite-side transmission on Trainium.

The simulator cases of tests/render/core/test_two_sided_material.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.core.test_two_sided_material', globals())
