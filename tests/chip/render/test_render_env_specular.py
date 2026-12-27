"""Specular environment lighting from a shared prefiltered cubemap on Trainium.

The simulator cases of tests/render/lighting/test_render_env_specular.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.lighting.test_render_env_specular', globals())
