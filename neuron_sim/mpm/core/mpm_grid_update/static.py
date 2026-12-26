"""Node mass floor of the MPM grid update: the mass at or below which a node takes no force.

Host only: NumPy, no device toolchain.

Why a floor
-----------
The grid update divides by the node mass: ``v = (p + dt f) / m + dt g``. A node at the edge of a particle's
stencil gets a mass ``w m_p`` that vanishes with the particle's weight ``w``, while the stress force it gets from
that particle does not: the trilinear weight gradient stays about ``1 / h`` in size where the weight goes to zero.
Such a node is a tiny mass on a full-size spring, and its explicit update is unstable: a node of mass ``m`` driven
by one particle of reference volume ``V_p`` and P-wave modulus ``M`` feels a stiffness of at most
``k = V_p M / h**2`` and is stable only when ``dt <= 2 sqrt(m / k)``, so when ``m >= dt**2 V_p M / (4 h**2)``.
Below that its velocity grows without bound from step to step (a body whose particles sit on grid nodes reaches
about 1e19 m/s within 50 steps).

The floor
---------
:func:`floor` is four times that one-particle bound, ``(dt / h)**2 V_p M``, a margin for a node at the stencil
edge of the 2 x 2 particles of a cell layer at once. As a fraction of the particle mass ``m_p = rho V_p`` it is
``(c dt / h)**2``, the square of the particle's CFL number, with ``c = sqrt(M / rho)`` the P-wave speed: the floor
is small when the step resolves the material's waves, and it never touches a node that carries a particle's
share of mass in a stable step. ``M`` is ``lambda + 2 mu`` for a solid and the bulk modulus for a liquid, the
largest of the scene's particles. A node at or below the floor takes no force: its velocity is ``p / m + dt g``,
the mass-weighted mean velocity of its particles plus gravity, so it stays bounded and a body in free fall keeps
falling at ``g``. (Zeroing such a node's velocity instead drags every particle that reaches it by its weight: a
block whose particles sat on grid nodes fell a third as far as it should in its first 0.1 s.) Only a node of zero
mass is empty (zero velocity).

Settings
--------
``mpm_mass_floor`` (``model.stat`` or the model numeric of that name, in kg) is the floor of a model's MPM grid
update, 0 without one: then every node with mass takes its force. ``scene.build`` (``build_mpm.numerics``) declares it
from the scene's particles, timestep and grid spacing; a model made by hand may declare it too.
"""

import numpy as np

MASS_FLOOR = 'mpm_mass_floor'
MARGIN = 4.0
"""The floor over the one-particle stability bound ``dt**2 V_p M / (4 h**2)``."""


def floor(reference_volume, lame_lambda, shear_modulus, bulk_modulus, dt, spacing):
    """The node mass floor (kg) of particles with these volumes (m^3) and moduli (Pa), timestep ``dt`` (s) and
    grid spacing (m): ``(dt / h)**2 max(V_p M_p)`` with ``M_p = max(lambda + 2 mu, K)``; 0 without particles."""
    volume = np.asarray(reference_volume, dtype=np.float64)
    if not volume.size:
        return 0.0
    modulus = np.maximum(np.asarray(lame_lambda, dtype=np.float64) + 2.0 * np.asarray(shear_modulus, np.float64),
                         np.asarray(bulk_modulus, dtype=np.float64))
    bound = (float(dt) / float(spacing)) ** 2 * float(np.max(volume * modulus)) / 4.0
    return MARGIN * bound


def _numeric(model, name):
    """The single value of model numeric ``name``, or None when the model has none."""
    names = getattr(model, 'names', None)
    addresses = getattr(model, 'name_numericadr', None)
    if names is None or addresses is None:
        return None
    raw = np.asarray(names).tobytes()
    key = name.encode()
    for slot, address in enumerate(addresses):
        if raw[address:raw.index(b'\0', address)] == key:
            start, size = model.numeric_adr[slot], model.numeric_size[slot]
            values = np.asarray(model.numeric_data[start:start + size], dtype=np.float64)
            if values.size != 1:
                return values.tolist()
            return float(values[0])
    return None


def mass_floor(model):
    """The node mass floor (kg) of ``model``'s MPM grid update: ``mpm_mass_floor``, 0 without one.

    Raises ``neuron_sim.errors.SettingError`` for a value that is not one finite number of at least 0.
    """
    stat = getattr(model, 'stat', None)
    value = stat.get(MASS_FLOOR) if hasattr(stat, 'get') else None
    if value is None:
        value = _numeric(model, MASS_FLOOR)
    if value is None:
        return 0.0
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) \
            or not np.isfinite(value) or value < 0:
        from neuron_sim.errors import SettingError

        raise SettingError(f'{MASS_FLOOR} must be one finite number of at least 0 (kg), got {value!r}')
    return float(value)
