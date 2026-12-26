# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_driver.py (MuJoCo 4.1.0).
# Changes: static candidate slots. Model-only cache; C margin/gap and mjMINMU;
#   C's ratio-scaled series mixing instead of MJX's product-form harmonic means.
"""Static contact parameters. Detection uses margin + gap, activation uses margin."""

from dataclasses import dataclass, fields

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_contact import make_contact_layout

OPERATOR = Operator(
    name="contact_params",
    summary="Static contact parameters per candidate slot: margins, friction and solver references.",
    reference=(),
    kernel=(),
    static=("MIN_MU", "ContactParams", "make_contact_params"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

MIN_MU = 1e-5


@dataclass(frozen=True)
class ContactParams:
    geom: np.ndarray
    dim: np.ndarray
    margin: np.ndarray
    gap: np.ndarray
    includemargin: np.ndarray
    friction: np.ndarray
    solref: np.ndarray
    solreffriction: np.ndarray
    solimp: np.ndarray


def _harmonic(first, second):
    low, high = min(first, second), max(first, second)
    return low / (0.5 * (1 + low / high)) if low > 0 else 0.0


def _mix_solref(first, second, solmix):
    first_ref, first_damp = first
    second_ref, second_damp = second
    if solmix == 1:
        first_std = first_ref > 0 and first_damp > 0
        second_std = second_ref > 0 and second_damp > 0
        first_direct = first_ref <= 0 and first_damp <= 0
        second_direct = second_ref <= 0 and second_damp <= 0
        if (first_std or first_direct) and (second_std or second_direct):
            first_zero = first_direct and first_ref == 0
            second_zero = second_direct and second_ref == 0
            if first_zero or second_zero:
                if first_zero and second_zero:
                    damping = _harmonic(-first_damp, -second_damp)
                else:
                    damping = -first_damp if first_zero else -second_damp
                return 0.0, -max(damping, 0.0)
            first_scale = first_ref * first_damp if first_std else 1 / np.sqrt(-first_ref)
            second_scale = second_ref * second_damp if second_std else 1 / np.sqrt(-second_ref)
            first_ratio = first_damp if first_std else 0.5 * (-first_damp) * first_scale
            second_ratio = second_damp if second_std else 0.5 * (-second_damp) * second_scale
            scale_max = max(first_scale, second_scale)
            if scale_max > 0:
                first_weight = (first_scale / scale_max) ** 2
                second_weight = (second_scale / scale_max) ** 2
                weight_sum = first_weight + second_weight
                ratio = (first_weight * first_ratio + second_weight * second_ratio) / weight_sum
                scale = scale_max * np.sqrt(0.5 * weight_sum)
                if first_std and second_std:
                    return scale / ratio, ratio
                inverse_scale = 1 / scale
                return -(inverse_scale * inverse_scale), -max(2 * inverse_scale * ratio, 0.0)
    return 0.5 * (first + second) if first_ref > 0 and second_ref > 0 else np.minimum(first, second)


def _mix_solimp(first, second, solmix):
    result = 0.5 * (first + second)
    if solmix == 1:
        result[:2] = [_harmonic(left, right) for left, right in zip(first[:2], second[:2], strict=True)]
    return result


def _build(model):
    layout = make_contact_layout(model)
    count = layout.npair
    margin, gap = np.empty(count, model.dtype), np.empty(count, model.dtype)
    friction = np.empty((count, 5), model.dtype)
    solref = np.empty((count, 2), model.dtype)
    solreffriction = np.zeros((count, 2), model.dtype)
    solimp = np.empty((count, 5), model.dtype)
    for index, ((first, second), pair) in enumerate(zip(layout.pair_geom, layout.pair_id, strict=True)):
        if pair >= 0:
            margin[index], gap[index] = model.pair_margin[pair], model.pair_gap[pair]
            friction[index] = model.pair_friction[pair]
            solref[index] = model.pair_solref[pair]
            solreffriction[index] = model.pair_solreffriction[pair]
            solimp[index] = model.pair_solimp[pair]
            continue
        margin[index] = model.geom_margin[first] + model.geom_margin[second]
        gap[index] = model.geom_gap[first] + model.geom_gap[second]
        if model.geom_priority[first] != model.geom_priority[second]:
            geom = first if model.geom_priority[first] > model.geom_priority[second] else second
            mixed_friction = model.geom_friction[geom]
            solref[index], solimp[index] = model.geom_solref[geom], model.geom_solimp[geom]
        else:
            first_friction, second_friction = model.geom_friction[[first, second]]
            if model.opt.fricmix == 1:
                mixed_friction = np.sqrt(np.maximum(first_friction, 0) * np.maximum(second_friction, 0))
            elif model.opt.fricmix == 2:
                mixed_friction = np.minimum(first_friction, second_friction)
            else:
                mixed_friction = np.maximum(first_friction, second_friction)
            solref[index] = _mix_solref(model.geom_solref[first], model.geom_solref[second], model.opt.solmix)
            solimp[index] = _mix_solimp(model.geom_solimp[first], model.geom_solimp[second], model.opt.solmix)
        friction[index] = mixed_friction[[0, 0, 1, 2, 2]]
    np.maximum(friction, MIN_MU, out=friction)
    slot_pair = np.empty(layout.ncand, np.int32)
    for entries in layout.candidates.values():
        for pair_index, start, width in entries:
            slot_pair[start:start + width] = pair_index
    values = (layout.pair_geom, layout.pair_dim, margin, gap, margin, friction, solref, solreffriction, solimp)
    result = ContactParams(*(value[slot_pair] for value in values))
    for field in fields(result):
        getattr(result, field.name).flags.writeable = False
    return result


def make_contact_params(m) -> ContactParams:
    """Cache read-only parameters per model, expanded into uncompacted candidate slots."""
    return m.cache(('contact', 'params'), lambda: _build(m))
