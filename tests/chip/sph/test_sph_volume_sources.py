"""sph_volume_sources on Trainium: the simulator kernel cases of tests/sph/boundary/test_sph_volume_sources.py, launched on the chip.

Each case checks the downloaded outputs against the reference with the simulator case's own assertions and
tolerances; see tests/support/chip_cases.py.
"""

from tests.sph.boundary import test_sph_volume_sources as simulator
from tests.support.chip_cases import cases

globals().update(cases(simulator))
