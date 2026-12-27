"""pbd_release_energy on Trainium: its simulator tests with every kernel launch on the chip."""

from tests.pbd.material import test_pbd_release_energy as unit
from tests.support.chip_rerun import export

globals().update(export(unit))
