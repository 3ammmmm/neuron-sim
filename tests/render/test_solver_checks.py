"""Render options refuse settings that would otherwise render a wrong frame without an error."""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.render import solver
from neuron_sim.render.solver import Options

UV = np.zeros((2, 1, 7, 11, 2), np.float32)


@pytest.mark.parametrize('terms', [
    ('depth_fog', 'depth_fog'),
    (ops.Use('area_lighting', light_xpos=0), ops.Use('area_lighting', light_xpos=1)),
    ('display_transform', '_display_transform'),
])
def test_repeated_terms_are_refused(terms):
    """A later copy of a frame term would start again from the published images and drop the earlier light."""
    with pytest.raises(ValueError, match='named more than once.*one term'):
        Options(lighting=True, terms=terms)


def _trainium(nmat):
    return SimpleNamespace(_device='trn', _model=SimpleNamespace(nmat=nmat))


@pytest.mark.parametrize('bad', [2, -2, 7])
def test_materials_out_of_range_are_refused_at_attach(bad):
    """A material id outside [-1, nmat) draws its geom black on trainium; attach refuses it."""
    materials = np.zeros((2, 3), np.int32)
    materials[1, 2] = bad
    with pytest.raises(ValueError, match=r'materials holds material ids in \[-1, nmat=2\)'):
        Options(texture=UV, materials=materials).attach(_trainium(2))


def test_material_ids_in_range_pass_the_check():
    solver._check_matid(np.array([[-1, 0, 1]], np.int32), 2, 'render solver: geom_matid')
    # the dtype is checked where the values are stored, not here
    solver._check_matid(np.array([[9.]]), 2, 'render solver: geom_matid')


def test_written_material_ids_out_of_range_are_refused():
    with pytest.raises(ValueError, match=r'render solver: geom_matid holds material ids in \[-1, nmat=2\)'):
        solver._check_matid(np.array([[0, 2]], np.int32), 2, 'render solver: geom_matid')


@pytest.mark.parametrize('field', ['exposure', 'light_size'])
@pytest.mark.parametrize('bad', [None, '1.0', [1.0], True])
def test_non_numeric_gains_are_refused_by_name(field, bad):
    """A gain that is not a real number is refused with its field name, not a bare NumPy error."""
    with pytest.raises(TypeError, match=f'render Options.{field}: {field} must be a real number'):
        Options(**{field: bad})


@pytest.mark.parametrize('bad', [4, 2.5, 'near far', np.float32(3.), np.zeros((2, 2))])
def test_scalar_cascade_is_refused_by_name(bad):
    """A cascade that is neither a mapping nor a sequence of splits is refused before its length is taken."""
    with pytest.raises(TypeError, match='render Options.cascade: cascade must be a mapping or a sequence of splits'):
        Options(shadows=True, shadow_map='cascade', cascade=bad)


@pytest.mark.parametrize('gain', [0, 2, 1.5, np.float32(.5)])
def test_numeric_exposure_types_pass_the_type_check(gain):
    """Python and NumPy reals reach the range check; the exposure term check comes after it."""
    with pytest.raises(ValueError, match='exposure needs the auto_exposure or display_transform term'):
        Options(exposure=gain)
