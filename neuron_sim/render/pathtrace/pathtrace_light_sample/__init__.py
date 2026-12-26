"""Next-event light samples (point, spot, directional, sun, sphere, rectangle, box, environment), the light pdf of a
hit and the light of rays that leave the scene."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name='pathtrace_light_sample',
    summary='Sample one light per ray (point, spot, directional, sun, emissive sphere, rectangle or box, or the '
            'environment) and return the shadow ray, the arriving radiance and the solid-angle pdf of the sample.',
    reference=('light_sample', 'light_pdf', 'light_miss'),
    kernel=('build', 'build_pdf', 'build_miss', 'emit', 'emit_pdf', 'emit_miss', 'light_sample', 'light_pdf',
            'light_miss'),
    static=('BINDING', 'PDF', 'MISS_LIGHT', 'LightSample'),
    host=(),
    device_entry='light_sample',
    reference_entry='light_sample',
    entries=(('light_pdf', 'light_pdf',
              'Solid-angle pdf with which light sampling would pick a hit point on an emissive geom.'),
             ('light_miss', 'light_miss',
              'Light reaching rays that leave the scene: the environment or the background, plus the suns whose '
              'cone holds the ray, weighted by multiple importance sampling.')),
    status='reference',
    internal=True,
)
