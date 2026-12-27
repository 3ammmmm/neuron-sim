"""pbd_region_volume on Trainium: its simulator tests with every kernel launch on the chip."""

from tests.pbd.shape import test_pbd_region_volume as unit
from tests.support.chip_rerun import export

globals().update(export(unit))
