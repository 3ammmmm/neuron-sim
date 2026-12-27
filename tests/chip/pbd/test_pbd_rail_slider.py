"""pbd_rail_slider on Trainium: its simulator tests with every kernel launch on the chip."""

from tests.pbd.chains import test_pbd_rail_slider as unit
from tests.support.chip_rerun import export

globals().update(export(unit))
