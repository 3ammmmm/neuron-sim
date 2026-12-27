"""pbd_guide_ring on Trainium: its simulator tests with every kernel launch on the chip."""

from tests.pbd.chains import test_pbd_guide_ring as unit
from tests.support.chip_rerun import export

globals().update(export(unit))
