"""pbd_triangle_conformal on Trainium: its simulator tests with every kernel launch on the chip."""

from tests.pbd.material import test_pbd_triangle_conformal as unit
from tests.support.chip_rerun import export

globals().update(export(unit))
