"""Budgeted direct light selection for world-space draw instances on Trainium.

The simulator cases of tests/render/lighting/test_instance_light_budget.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.lighting.test_instance_light_budget', globals())
