"""Rigid rotation of the sections of the committed cable chains: one step of ``cable_section_quat`` and
``cable_section_omega``."""

from neuron_sim import ops
from neuron_sim.cable.wiring import _frames


def run(sim, device, quat, omega, inertia, endpoint_torque, offset, force):
    """Principal moments ``inertia`` (3,), world end couples ``endpoint_torque``, arms ``offset`` and forces
    ``force`` (broadcast to (2, 3), start and end of a section) are shared by all sections; no section held
    fixed, ``dt`` the model timestep. Returns the new orientations and world angular velocities (bound frame)
    with the angular momentum per segment (committed grid)."""
    dt = _frames.timestep(sim)
    out, _ = _frames.advance(sim, lambda group, snapshot, rows: ops.run(
        'cable_section_motion', rows['cable_section_quat'], rows['cable_section_omega'], inertia, dt,
        endpoint_torque, offset, force, device=device),
        {'cable_section_quat': quat, 'cable_section_omega': omega},
        segment=('cable_section_quat', 'cable_section_omega'),
        updates={'next_quat': 'cable_section_quat', 'next_omega': 'cable_section_omega'},
        segments=('next_angular_momentum',))
    return {'quat': out['cable_section_quat'], 'omega': out['cable_section_omega'],
            'angular_momentum': out.get('next_angular_momentum')}
