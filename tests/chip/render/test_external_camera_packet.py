"""Batched, column-vector camera transforms for external renderers on Trainium.

The simulator cases of tests/render/export/test_external_camera_packet.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.export.test_external_camera_packet', globals())
