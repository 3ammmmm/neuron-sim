"""pbd_zip_front on Trainium: its simulator tests with every kernel launch on the chip."""

from tests.pbd.chains import test_pbd_zip_front as unit
from tests.support.chip_rerun import export

globals().update(export(unit))
