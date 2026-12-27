"""cloth_moisture_transport on a NeuronCore: the simulator kernel cases, graded against the reference with their limits."""

import pytest

from tests.cloth.thermal import test_cloth_moisture_transport as kernel_cases
from tests.support.chip_launch import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('level', ['nki'])
@pytest.mark.parametrize(('case', 'count'), [('shared', 7), ('limits', 1), ('recycle', 1), ('sealed', 7), ('slots', 7), ('invalid', 7), ('cycle', 7), ('isolated', 1), ('tail', 129)])
def test_transport(level, case, count, tmp_path):
    with on_chip():
        kernel_cases.test_transport(level, case, count, tmp_path)
