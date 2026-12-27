"""Selects animation frames at runtime and filters seven texture channels jointly on Trainium.

The simulator cases of tests/render/texture/test_texture_sequence.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.texture.test_texture_sequence', globals())
