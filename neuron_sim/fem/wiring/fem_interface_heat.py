"""Binds two boundary patches of the one FEM mesh to fem_interface_heat and adds both sides' changes by node."""

from neuron_sim import ops
from neuron_sim.fem.wiring import _rows


def _fractions(fraction):
    """``(fraction_a, fraction_b)`` from the term constant.

    None gives each face equal shares among its bound samples on both sides. A tuple of two values gives
    side a and side b their own fraction. Anything else (a scalar or one (pair,) array) is used for both
    sides.
    """
    if fraction is None:
        return None, None
    if isinstance(fraction, tuple) and len(fraction) == 2:
        return fraction
    return fraction, fraction


@_rows.held('position', 'temperature', writes=('temperature',))
def run(reference, tets, position, temperature, dt, points_a, face_a, points_b, face_b, capacity, resistance,
        active, device, fraction=None):
    side = ops.reference('fem_interface_heat', 'InterfaceSide')
    fraction_a, fraction_b = _fractions(fraction)
    side_a = side(reference, tets, points_a, face_a, position, temperature, capacity, fraction_a)
    side_b = side(reference, tets, points_b, face_b, position, temperature, capacity, fraction_b)
    result = ops.run('fem_interface_heat', side_a, side_b, resistance, dt[:, 0], active=active, device=device)
    return {'temperature': temperature + (result.temperature_a - temperature) + (result.temperature_b - temperature)}
