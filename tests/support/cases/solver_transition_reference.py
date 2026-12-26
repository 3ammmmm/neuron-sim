"""Closed-form planar replay, independent of the assembled ports and the NumPy references."""

from types import SimpleNamespace

import numpy as np

DT = 1 / 8
SUBSTEPS = 2
ARMS = (-.5, .75, -.25)
FRAMES = (((0, 1), 1), ((1, 0), 1), ((1, -1), -1), ((0, 2), -1),
          ((-1, -1), 0), ((1, 0), 1))


def _motion(height, angle, slide, speed, spin, rate):
    xpos = np.zeros((len(speed), 3, 3))
    xpos[:, 1, 1], xpos[:, 2, 0] = height, slide
    xquat = np.zeros((len(speed), 3, 4))
    xquat[..., 0] = 1
    xquat[:, 1, 0], xquat[:, 1, 3] = np.cos(angle / 2), np.sin(angle / 2)
    cvel = np.zeros((len(speed), 3, 6))
    cvel[:, 1, 4], cvel[:, 1, 2], cvel[:, 2, 3] = speed, spin, rate
    return xpos, xquat, cvel


def replay(sequence, nenv, iterations):
    """A unit mass/inertia rotor and an independent unit-mass slide.

    The contact point is specified in world space each frame. Its initial
    horizontal lever rotates by the *relative* turn within a temporal step.
    Contact row i has normal speed v + r_i w and response 1 + r_i r_j.
    """
    scale = 1 + np.arange(nenv) / 256
    height, angle, slide = scale / 8, scale * 0, -scale / 16
    speed, spin, rate = scale * 0, scale / 8, scale * 0
    previous, old_side, old_load = {}, 0, np.zeros(nenv)
    for index, (candidates, side) in enumerate(FRAMES):
        temporal = sequence[index % len(sequence)] == 'T'
        speed = speed - scale * (1 + index / 16)
        spin = spin + scale / 16
        rate = rate - side * scale / 2
        entry = _motion(height, angle, slide, speed, spin, rate)
        arms = np.array([ARMS[key] if key >= 0 else 0 for key in candidates])
        valid = np.array(candidates) >= 0
        source = [previous[key][0] if key in previous else -1 for key in candidates]
        seed = np.zeros((nenv, 2))
        joint_seed = np.zeros_like(seed)
        joint_source = [-1, -1]
        if not temporal:
            for slot, key in enumerate(candidates):
                if key in previous:
                    seed[:, slot] = previous[key][1]
            if side and old_side == side:
                slot = int(side < 0)
                joint_source[slot] = slot
                joint_seed[:, slot] = old_load
        steps = SUBSTEPS if temporal else 1
        duration = DT / steps
        start_angle, start_height, start_slide = angle, height, slide
        closed = np.zeros_like(seed, bool)
        samples = []
        for _ in range(steps):
            turn = (angle - start_angle)[:, None]
            lever = arms * np.cos(turn)
            rise = arms * np.sin(turn)
            gap = np.where(valid, (height - start_height)[:, None] + rise - 1 / 256, 0)
            incoming = speed[:, None] + lever * spin[:, None]
            impact = valid & ~closed & (incoming < 0) & (incoming <= -gap / duration)
            closed |= impact
            bounce = np.where(impact, -incoming / 4, 0)
            target = np.where(impact, np.maximum(bounce, -gap / duration), -gap / duration) * temporal
            penetration = 1 / 64 - side * (slide - start_slide)
            active = (side != 0) & (penetration >= 0)
            bias = .75 * penetration / duration if temporal else 1 / 8
            load = np.where(active, np.clip(bias - side * rate, 0, .375 if temporal else np.inf), 0)
            rate = rate + side * load
            total = seed.copy()
            rounds = []
            for _ in range(iterations):
                for slot, key in enumerate(candidates):
                    if key < 0:
                        continue
                    other = 1 - slot
                    cross = 1 + lever[:, slot] * lever[:, other]
                    rhs = target[:, slot] - incoming[:, slot] - cross * total[:, other]
                    total[:, slot] = np.maximum(0, rhs / (1 + lever[:, slot] ** 2))
                new_speed = speed + total.sum(axis=1)
                new_spin = spin + (lever * total).sum(axis=1)
                rounds.append((total.copy(), new_speed, new_spin))
            speed, spin = new_speed, new_spin
            height, angle, slide = height + duration * speed, angle + duration * spin, slide + duration * rate
            samples.append(SimpleNamespace(
                rounds=rounds, lever=lever, rise=rise, gap=gap, target=target, bounce=bounce,
                load=load, active=active, motion=_motion(height, angle, slide, speed, spin, rate),
            ))
        yield SimpleNamespace(entry=entry, source=source, seed=seed, joint_source=joint_source,
                              joint_seed=joint_seed, samples=samples, exit=samples[-1].motion)
        previous = {} if temporal else {key: (slot, total[:, slot]) for slot, key in enumerate(candidates) if key >= 0}
        old_side, old_load = (0 if temporal else side), load
