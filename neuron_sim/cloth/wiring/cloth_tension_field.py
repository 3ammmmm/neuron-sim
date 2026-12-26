"""Tension-only woven membrane in the cloth step: ``Options(membrane='tension_field')``.

The orthotropic membrane passes its stress through ``cloth_tension_field``, which removes compression
(wrinkling), and the step takes the relaxed forces in place of the SVK membrane force. Parameters as for
``membrane='orthotropic'``, given under ``'cloth_tension_field'``.
"""

from neuron_sim.cloth.wiring import cloth_orthotropic

REQUIRED = cloth_orthotropic.REQUIRED
ACCEPTED = ()


def step(mesh, wiring, data, result, fields, row):
    cloth_orthotropic.step(mesh, wiring, data, result, fields, row, name='cloth_tension_field', tension_field=True)
