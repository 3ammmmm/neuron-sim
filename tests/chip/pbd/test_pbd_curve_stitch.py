"""pbd_curve_stitch on Trainium: its simulator tests with every kernel launch on the chip."""

from tests.pbd.chains import test_pbd_curve_stitch as unit
from tests.support.chip_rerun import export

globals().update(export(unit))
