"""NaN lanes through the path tracer's ``x > 0`` masks on a NeuronCore.

The simulator test ``tests/render/pathtrace/test_pathtrace_math.py::test_emitter_nan_matches_reference`` runs the
same kernel; here the Vector engine's comparisons decide: every module's ``_positive`` is 0 for NaN, as the NumPy
reference's ``x > 0``, and so are the masks the emitters build on it.
"""

import pytest

from tests.render.pathtrace import test_pathtrace_math as cases
from tests.support.chip_probe import Probe

pytestmark = pytest.mark.chip


def test_emitter_nan_matches_reference():
    inputs = cases.nan_inputs()
    program, data, count = cases.build(cases.nan_emit, inputs)
    result, = Probe(program).run(data)
    cases.check_nan(cases.unpack(result, count), inputs)
