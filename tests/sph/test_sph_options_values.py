"""SPH Options refuse a bad variant setting at attach, naming the field and the value."""

import pytest

import neuron_sim as ns
from neuron_sim.errors import OptionsError
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_compression_loss import CONFIG, state


def attach(**options):
    data = state()
    ns.Sim(XML, data.nenv, device='reference', dtype=data.dtype).attach(ns.sph.Options(CONFIG, data, **options))


@pytest.mark.parametrize('options, message', [
    # finite in float64 but inf in float32, the dtype of the Sim: refused here, not at the first step
    (dict(advection='transport', transport_epsilon=1e39), r'transport_epsilon=1e\+39 overflows float32'),
    (dict(density='diffusive', density_diffusivity=1e39), r'density_diffusivity=1e\+39 overflows float32'),
    (dict(viscosity_model='variable', viscosity_bounds=(0., 1e39)), r'viscosity_bounds=1e\+39 overflows float32'),
    (dict(viscosity_model='variable', viscosity_bounds=(0., 1.), shear_slope=-1e39),
     r'shear_slope=-1e\+39 overflows float32'),
    # wrong type or shape: the field and the value, not a bare Python error
    (dict(pressure='dual', pressure_iterations=8), 'pressure_iterations must be a pair of two values, got 8'),
    (dict(viscosity_model='variable', viscosity_bounds=5.), 'viscosity_bounds must be a pair of two values, got 5.0'),
    (dict(viscosity_model='variable', viscosity_bounds=(1., 2., 3.)), r'viscosity_bounds must be a pair .*\(1\.0'),
    (dict(viscosity_model='variable', viscosity_bounds=(0., 1.), shear_slope='x'),
     "shear_slope must be a real number, got 'x'"),
    (dict(advection='transport', transport_epsilon=None), 'transport_epsilon must be a real number, got None'),
    (dict(density='diffusive', density_diffusivity=-1.), 'density_diffusivity must be nonnegative, got -1.0'),
    (dict(advection='transport', transport_epsilon=float('nan')), 'transport_epsilon must be finite, got nan'),
    (dict(viscosity_model='variable', viscosity_bounds=(2., 1.)), r'0 <= min <= max, got \(2\.0, 1\.0\)'),
    (dict(viscosity_model='implicit', viscosity_iterations=-1), 'viscosity_iterations must be a nonnegative '
                                                                 'integer, got -1'),
    (dict(pressure='dual', pressure_iterations=(2, 2.5)), 'pressure_iterations must be a nonnegative integer, '
                                                          'got 2.5'),
])
def test_bad_variant_settings_are_refused_by_name(options, message):
    with pytest.raises(OptionsError, match=message):
        attach(**options)
