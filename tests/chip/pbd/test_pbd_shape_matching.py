"""pbd_shape_matching on Trainium: its simulator tests with every kernel launch on the chip."""

from tests.pbd.shape import test_pbd_shape_matching as unit
from tests.support.chip_rerun import export

globals().update(export(unit))
