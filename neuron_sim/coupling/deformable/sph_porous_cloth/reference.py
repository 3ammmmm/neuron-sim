"""Two-sided SPH control volumes on moving porous triangles."""

import numpy as np


def sph_porous_cloth(pos, vel, mass, density, pressure, valid, node_pos, node_vel, triangles,
                     smoothing_length, porosity, impedance, dt, *, fixed=False, active=True):
    """Exchange mass and momentum in existing slots, without integrating positions.

    Particle and node vectors are (E,N,3) and (E,V,3); scalar fields broadcast
    over their first two axes. Shared triangles (F,3) point from side 0 (-)
    to 1 (+). Porosity, impedance (Pa s/m) and active broadcast to (E,F),
    dt to (E,), h is scalar. Fixed nodes may have prescribed velocity.

    Centroid Poly6 weights include particle volume. Both sides must be
    populated; coplanar particles belong to neither. For mean relative
    normal speed s, D = p- - p+ + Z*s, request Q = A*phi*D/Z (m³/s).
    The solid fraction takes A*(1-phi)*D*n, balanced equally by both sides
    before advection. Each donor scales all competing withdrawals together
    to at most its entry volume. Receivers mix incoming post-load momentum
    with retained momentum. Recompute density and pressure on the next step.

    Record fields withdrawn and deposited are unsigned kg (E,F,N), transfer
    is world momentum (E,F,3) from donor to receiver. side_impulse (E,F,2,3)
    includes both screen and transport. Node loads and reactions are in N.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (E,N,3)')
    vel, node_pos, node_vel = (np.asarray(value, dtype) for value in (vel, node_pos, node_vel))
    if (vel.shape != pos.shape or node_pos.ndim != 3 or node_pos.shape[::2] != pos.shape[::2]
            or node_vel.shape != node_pos.shape):
        raise ValueError('expected matching particle and node vectors')
    triangles = np.asarray(triangles)
    if (triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu'
            or np.any(triangles < 0) or np.any(triangles >= node_pos.shape[1])):
        raise ValueError('expected valid triangle indices (F,3)')
    radius = np.asarray(smoothing_length, dtype)
    step = np.broadcast_to(np.asarray(dt, dtype), (len(pos),))[:, None]
    if (radius.ndim or not np.isfinite(radius) or radius <= 0
            or not np.all(np.isfinite(step) & (step > 0))):
        raise ValueError('expected positive finite smoothing_length and dt')
    mass, density, pressure = (np.broadcast_to(np.asarray(value, dtype), pos.shape[:2])
                               for value in (mass, density, pressure))
    live = np.asarray(valid, bool) & (mass > 0) & (density > 0)
    live &= np.isfinite(mass) & np.isfinite(density) & np.isfinite(pressure)
    live &= np.isfinite(pos).all(axis=-1) & np.isfinite(vel).all(axis=-1)
    volume = np.divide(mass, density, out=np.zeros_like(mass), where=live)
    active = np.broadcast_to(np.asarray(active, bool), (len(pos), len(triangles)))
    points = np.where(active[..., None, None], node_pos[:, triangles], 0)
    origin, first, second = np.moveaxis(points, 2, 0)
    cross = np.cross(first - origin, second - origin)
    area = np.linalg.norm(cross, axis=-1) / 2
    enabled = active & (area > 0)
    normal = np.divide(cross, 2 * area[..., None], out=np.zeros_like(cross), where=enabled[..., None])
    face_velocity = np.where(enabled[..., None, None], node_vel[:, triangles], 0).mean(axis=2)
    offset = np.where(live[..., None], pos, 0)[:, None] - points.mean(axis=2)[:, :, None]
    distance = np.sum(offset * normal[:, :, None], axis=-1)
    kernel = np.maximum(1 - np.sum(offset * offset, axis=-1) / radius**2, 0)**3
    sample = (kernel * volume[:, None])[:, :, None] * np.stack((distance < 0, distance > 0), axis=2)
    total = sample.sum(axis=-1)
    weights = np.divide(sample, total[..., None], out=np.zeros_like(sample), where=total[..., None] > 0)
    side_pressure = np.einsum('efsn,en->efs', weights, np.where(live, pressure, 0))
    velocity = np.where(live[..., None], vel, 0)
    flow = np.einsum('efsn,eni->efsi', weights, velocity)
    relative = np.where(total[..., None] > 0, flow - face_velocity[:, :, None], 0)
    coupled = enabled & (total > 0).all(axis=-1)
    porosity = np.where(enabled, np.asarray(porosity, dtype), 0)
    impedance = np.where(enabled, np.asarray(impedance, dtype), 1)
    if not np.all((porosity >= 0) & (porosity <= 1) & (impedance > 0) & np.isfinite(impedance)):
        raise ValueError('expected porosity in [0,1] and positive finite impedance')
    jump = side_pressure[..., 0] - side_pressure[..., 1]
    speed = np.sum(relative.mean(axis=2) * normal, axis=-1)
    drive = np.where(coupled, jump + impedance * speed, 0)
    requested_flux = area * porosity * drive / impedance
    face_force = (area * (1 - porosity) * drive)[..., None] * normal
    node_force = np.zeros_like(node_pos)
    np.add.at(node_force, (slice(None), triangles), face_force[:, :, None] / 3)
    reaction = np.where(np.asarray(fixed, bool)[..., None], -node_force, 0)

    forward = requested_flux[..., None] >= 0
    minus, plus = weights[:, :, 0], weights[:, :, 1]
    donor = np.where(forward, minus, plus)
    receiver = np.where(forward, plus, minus)
    demand = (np.abs(requested_flux) * step)[..., None] * donor
    combined = demand.sum(axis=1)
    capacity = np.maximum(volume, combined)
    fraction = np.divide(demand, capacity[:, None], out=np.zeros_like(demand), where=capacity[:, None] > 0)
    limited = ((demand > 0) & (combined > volume)[:, None]).any(axis=-1)
    flux = np.copysign((fraction * volume[:, None]).sum(axis=-1) / step, requested_flux)
    available = np.where(live, mass, 0)
    withdrawn = fraction * available[:, None]
    deposited = receiver * withdrawn.sum(axis=-1, keepdims=True)
    retained = np.where(combined >= volume, 0, np.maximum(available - withdrawn.sum(axis=1), 0))
    received = deposited.sum(axis=1)
    next_mass = retained + received

    half_load = -0.5 * step[..., None] * face_force
    load = np.einsum('efn,efi->eni', minus + plus, half_load)
    loaded = velocity + np.divide(load, available[..., None], out=np.zeros_like(load), where=live[..., None])
    transfer = np.einsum('efn,eni->efi', withdrawn, loaded)
    incoming = np.einsum('efn,efi->eni', receiver, transfer)
    momentum = retained[..., None] * loaded + incoming
    next_vel = np.divide(momentum, next_mass[..., None], out=loaded.copy(), where=next_mass[..., None] > 0)
    changed = (combined > 0) | (received > 0) | (load != 0).any(axis=-1)
    signed = np.where(forward, transfer, -transfer)
    side_impulse = np.stack((half_load - signed, half_load + signed), axis=2)
    return dict(area=area, normal=normal, face_velocity=face_velocity, coupled=coupled,
                side_pressure=side_pressure, relative_velocity=relative, pressure_jump=jump,
                requested_flux=requested_flux, flux=flux, limited=limited, withdrawn=withdrawn,
                deposited=deposited, transfer=transfer, side_impulse=side_impulse, face_force=face_force,
                node_force=node_force, reaction=reaction, mass=np.where(live, next_mass, mass),
                vel=np.where(changed[..., None], next_vel, vel), valid=live & (next_mass > 0))
