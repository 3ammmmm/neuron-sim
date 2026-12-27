"""Reprojects previous camera frames and blends accepted history into linear RGB on Trainium.

The simulator cases of tests/render/texture/test_temporal_resolve.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.texture.test_temporal_resolve', globals())
