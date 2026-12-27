"""pbd_chamber_valves on Trainium: its simulator tests with every kernel launch on the chip."""

from tests.pbd.shape import test_pbd_chamber_valves as unit
from tests.support.chip_rerun import export

globals().update(export(unit))
