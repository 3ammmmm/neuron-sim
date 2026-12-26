"""Extra state of the sleep advance shared by its wake terms: contact inputs, constraint targets, gravity.

Every field is named ``sleep_<field>``, belongs to the sleep advance and is carried from frame to frame.
The inputs (``sleep_contact_*``, ``sleep_target_*``, ``sleep_gravity``) are written by the caller through
``sim.solver("solver").write`` and keep their values until written again; the histories are written by
the terms that own them.
"""

from neuron_sim.runtime.layout import FieldSpec

TARGET = ('id', 'body', 'position', 'velocity', 'enabled')
"""Field suffixes of ``sleep_target_*`` and ``sleep_target_history_*`` (the ConstraintTargets fields in order)."""


def _spec(name, shape, kind, zero=0):
    return FieldSpec(name, shape, kind, 'sleep_step', name, zero=zero)


def contact_fields(count):
    """``count`` contact slots between sleep bodies, and the support history of sleep_support_loss.

    ``sleep_contact_id`` (persistent contact ids), ``sleep_contact_body`` (sleep body pair), ``sleep_contact_valid``,
    ``sleep_contact_normal`` (unit world normal from body 0 to body 1), ``sleep_contact_force`` (compressive
    normal force), ``sleep_contact_impulse`` (applied impulse, point then pure torque triple in the contact
    frame, body 1 positive), ``sleep_contact_arm`` (world offsets from each COM), ``sleep_contact_frame``
    (rows: normal, two tangents); ``sleep_support_*`` is the SupportHistory of the last frame.
    """
    return (_spec('sleep_contact_id', (count,), 'int', -1),
            _spec('sleep_contact_body', (count, 2), 'int', -1),
            _spec('sleep_contact_valid', (count,), 'bool'),
            _spec('sleep_contact_normal', (count, 3), 'real'),
            _spec('sleep_contact_force', (count,), 'real'),
            _spec('sleep_contact_impulse', (count, 6), 'real'),
            _spec('sleep_contact_arm', (count, 2, 3), 'real'),
            _spec('sleep_contact_frame', (count, 3, 3), 'real'),
            _spec('sleep_support_contact_id', (count,), 'int', -1),
            _spec('sleep_support_edges', (count, 2), 'int', -1),
            _spec('sleep_support_valid', (count,), 'bool'))


def target_fields(count):
    """Constraint target slots (``sleep_target_*``, ``count`` of them) and the targets of the last call
    (``sleep_target_history_*``).

    ``id`` and ``body`` are integer (-1 when unused), ``position`` and ``velocity`` real, ``enabled`` boolean.
    """
    kinds = dict(id=('int', (count,), -1), body=('int', (count, 2), -1), position=('real', (count,), 0),
                 velocity=('real', (count,), 0), enabled=('bool', (count,), 0))
    return tuple(_spec(f'sleep_{group}_{name}', kinds[name][1], kinds[name][0], kinds[name][2])
                 for group in ('target', 'target_history') for name in TARGET)


def gravity_fields(nbody):
    """The gravity field (writable), the field of the last frame and the load of each sleep body."""
    return (_spec('sleep_gravity', (3,), 'real'), _spec('sleep_previous_gravity', (3,), 'real'),
            _spec('sleep_load', (nbody, 3), 'real'))
