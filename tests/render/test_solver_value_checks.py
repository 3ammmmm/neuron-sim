"""Render options refuse values that are not numbers, or that overflow the dtype of the Sim, naming the field."""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.errors import OptionsError
from neuron_sim.render.solver import Options


def _sim(dtype=np.float32, device='reference'):
    return SimpleNamespace(_device=device, _data=SimpleNamespace(dtype=dtype), _model=None)


@pytest.mark.parametrize('options, field', [
    (dict(lighting=True, terms=('display_transform',), exposure=1e39), 'exposure'),
    (dict(shadows=True, shadow_map='soft', light_size=1e39), 'light_size'),
    (dict(shadows=True, shadow_map='filter', shadow_bias=(1e39, 0., 0.)), 'shadow_bias'),
])
def test_values_that_overflow_float32_are_refused_at_attach(options, field):
    """1e39 is finite in float64 but inf in float32: the exposure would start at inf, the soft shadow vanish."""
    with pytest.raises(OptionsError, match=f'render Options.{field}: {field}=.*overflows float32'):
        Options(**options).attach(_sim())
    # the kernel passes compute in float32 on a float64 Sim too
    with pytest.raises(OptionsError, match=f'render Options.{field}: {field}=.*overflows float32'):
        Options(**options).attach(_sim(np.float64, 'sim'))


@pytest.mark.parametrize('bias', [('a', 0, 0), {'x': 1}, object()])
def test_non_numeric_shadow_bias_is_refused_by_name(bias):
    with pytest.raises(ValueError, match='render Options.shadow_bias: shadow_bias is three nonnegative numbers.*got'):
        Options(shadow_bias=bias)


@pytest.mark.parametrize('samples', ['4x', [['a', 'b']], object()])
def test_non_numeric_samples_are_refused_by_name(samples):
    with pytest.raises(ValueError, match='render Options.samples: samples is an integer or \\(S,2\\) sample positions'):
        Options(lighting=True, samples=samples)
