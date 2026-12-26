"""Woven membrane in the cloth step: ``Options(membrane='orthotropic')`` replaces the SVK membrane force.

Parameters ``warp``, ``weft`` and ``shear`` (``Options(parameters={'cloth_orthotropic': {...}})``) are scalars
or arrays in material face order.
"""

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue

REQUIRED = ('warp', 'weft', 'shear')
ACCEPTED = ()


def step(mesh, wiring, data, result, fields, row, *, name='cloth_orthotropic', **switches):
    count, order = data.count[row], data.face_id[row]
    values = wiring.parameters_of(name)
    membrane = ops.reference('cloth_orthotropic')(
        _glue.face_uv(mesh, wiring.uv, order), data.position[row:row + 1, :count], data.faces[row],
        *(_glue.by_id(values[key], order, mesh.nface) for key in REQUIRED), **switches)
    result.triangle_force[row] = membrane.force[0]
