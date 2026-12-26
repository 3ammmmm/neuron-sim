# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver.py, src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batch axis and fixed masked iterations; batched PrimalEval and PrimalSearch.
"""Batched primal line search shared by CG and Newton."""

from dataclasses import replace
from typing import NamedTuple

import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.core.solver_common.static import cone_rows
from neuron_sim.solver.linesearch.solver_linesearch.static import TANGENT_I, TANGENT_J
from neuron_sim.primitives.support.static import mass_indices
from neuron_sim.solver.linesearch import linesearch_trial_choice as trials
from neuron_sim.solver.core.solver_common.reference import update_constraint
from neuron_sim.primitives.support.reference import mul_m


class LSPoint(NamedTuple):
    alpha: np.ndarray
    cost: np.ndarray
    deriv_0: np.ndarray
    deriv_1: np.ndarray


def _select(mask, yes, no):
    return LSPoint(*(np.where(mask, left, right) for left, right in zip(yes, no, strict=True)))


def _prepare(m, d, ctx, mv, jv):
    """Prepare fixed coefficients; only the active pieces change with alpha."""
    layout = make_constraint_layout(m)
    cones = cone_rows(m)
    jar = ctx.Jaref
    quad = np.stack((jv * jar, 0.5 * jv**2), axis=-1) * d.efc_D[..., None]
    gauss = np.stack((ctx.gauss, (ctx.search * (ctx.Ma - d.qfrc_smooth)).sum(axis=1),
                      0.5 * (ctx.search * mv).sum(axis=1)), axis=-1)
    loss_rows = slice(layout.ne, layout.ne + layout.nf)
    loss = d.efc_frictionloss[:, loss_rows]
    mass = d.efc_D[:, loss_rows]
    bound = loss / np.where(mass != 0, mass, 1e-15)
    start = jar[:, loss_rows]
    radius0 = np.abs(start)
    linear0 = radius0 >= bound
    unilateral = slice(layout.ne + layout.nf, layout.nefc_max - cones.valid.sum())
    unilateral_start = jar[:, unilateral]
    equality = np.where(d.efc_active[:, :layout.ne, None], quad[:, :layout.ne], 0).sum(axis=1)
    first0, second0 = (gauss[:, 1:] + equality).T
    if cones.slots.size:
        velocity = jv[:, cones.rows] * ctx.fri
        tangent, speed = ctx.u[..., 1:], velocity[..., 1:]
        wedge = tangent[..., TANGENT_I] * speed[..., TANGENT_J] - tangent[..., TANGENT_J] * speed[..., TANGENT_I]
        vv = (speed**2).sum(axis=-1)
        norm = np.sqrt(vv)
        parallel = (tangent * speed).sum(axis=-1) / np.where(vv > 0, norm, 1)
        perp_sq = np.where(vv > 0, (wedge**2).sum(axis=-1) / np.where(vv > 0, vv, 1), (tangent**2).sum(axis=-1))
        dest = cones.rows[cones.valid]
        mu = ctx.fri[..., 0]
        normal0 = ctx.u[..., 0]
        length0 = np.sqrt(parallel**2 + perp_sq)
        bottom0 = (normal0 < 0) & (mu * normal0 + length0 <= 0)
        middle0 = (normal0 < mu * length0) & ~bottom0
        delta0 = normal0 - mu * length0
        valid = cones.valid & d.efc_active[:, cones.rows]
        cone_first, cone_second = np.moveaxis(np.where(valid[..., None], quad[:, cones.rows], 0).sum(axis=2), -1, 0)
        cone_offset = np.where(valid, 0.5 * d.efc_D[:, cones.rows] * jar[:, cones.rows]**2, 0).sum(axis=2)

    coefficients = (jar, jv, quad, gauss, start, bound, loss, mass, radius0, linear0, unilateral_start, first0, second0,
                    d.efc_active, d.efc_D)
    if cones.slots.size:
        cone_coefficients = (velocity, normal0, parallel, norm, perp_sq, vv, mu, middle0, bottom0, delta0, length0,
                             cone_first, cone_second, cone_offset, ctx.dm)

    def evaluate(alpha, env=slice(None)):
        (jar, jv, quad, gauss, start, bound, loss, mass, radius0, linear0, unilateral_start, first0, second0,
         enabled, diagonal) = (value[env] for value in coefficients)
        step = alpha[:, None]
        residual = jar + step * jv
        active = residual < 0
        active[:, :layout.ne + layout.nf] = True
        value = residual[:, loss_rows]
        sign = np.sign(value)
        linear = (np.abs(value) >= bound) & enabled[:, loss_rows]
        active[:, loss_rows] &= ~linear
        weight = np.where(linear, loss, 0)
        move = step * jv[:, loss_rows]
        radius = np.abs(value)
        radial_move = np.where(sign == np.sign(start), sign * move, radius - radius0)
        loss_cost = loss * radial_move
        inner_gap = np.where(linear != linear0, bound - np.minimum(radius0, radius), 0)
        bend = 0.5 * mass * inner_gap * inner_gap
        loss_cost += np.where(linear, -bend, bend)
        loss_cost = np.where(~linear & ~linear0, 0.5 * mass * move * (start + value), loss_cost)
        cost = np.where(enabled[:, loss_rows], loss_cost, 0).sum(axis=1)
        end = residual[:, unilateral]
        move = step * jv[:, unilateral]
        row_delta = np.where(unilateral_start < 0,
                             np.where(end < 0, move * (unilateral_start + end), -unilateral_start**2),
                             np.minimum(end, 0)**2)
        cost += np.where(enabled[:, unilateral], 0.5 * diagonal[:, unilateral] * row_delta, 0).sum(axis=1)
        slope = (weight * sign * jv[:, loss_rows]).sum(axis=1)
        cone_slope = curvature = np.zeros_like(alpha)
        if cones.slots.size:
            (velocity, normal0, parallel, norm, perp_sq, vv, mu, middle0, bottom0, delta0, length0,
             cone_first, cone_second, cone_offset, cone_mass) = (value[env] for value in cone_coefficients)
            normal = normal0 + step * velocity[..., 0]
            along = parallel + step * norm
            tsq = along**2 + perp_sq
            length = np.sqrt(tsq)
            bottom = ((tsq == 0) & (normal < 0)) | ((tsq > 0) & (mu * normal + length <= 0))
            active[:, dest] = np.broadcast_to(bottom[..., None], velocity.shape)[:, cones.valid]
            middle = (tsq > 0) & (normal < mu * length) & (mu * normal + length > 0) & enabled[:, cones.rows[:, 0]]
            safe_length = np.where(middle, length, 1)
            delta = np.where(middle, normal - mu * length, 0)
            delta1 = velocity[..., 0] - mu * along * norm / safe_length
            det = perp_sq / np.where(middle, tsq, 1) * vv
            dm = np.where(middle, cone_mass, 0)
            both_middle = middle & middle0
            length_change = step * norm * (2 * parallel + step * norm) / np.where(both_middle, length + length0, 1)
            change = step * velocity[..., 0] - mu * length_change
            mid_cost = np.where(middle0, change * (2 * delta0 + change), delta**2)
            dq = step * (cone_first + step * cone_second)
            cone_cost = np.where(bottom, dq + np.where(bottom0, 0, cone_offset), -np.where(bottom0, cone_offset, 0))
            cone_cost = np.where(bottom & middle0, dq + 0.5 * cone_mass * (mu * normal0 + length0)**2, cone_cost)
            cone_cost = np.where(middle & bottom0, dq - 0.5 * cone_mass * (mu * normal + length)**2, cone_cost)
            cone_cost += 0.5 * cone_mass * np.where(middle & ~bottom0, mid_cost,
                                                    np.where(~middle & ~bottom & middle0, -delta0**2, 0))
            cost += np.where(enabled[:, cones.rows[:, 0]], cone_cost, 0).sum(axis=1)
            curvature = (dm * (delta1**2 - mu * (normal / safe_length - mu) * det)).sum(axis=1)
            cone_slope = (dm * delta * delta1).sum(axis=1)
        total = gauss[:, 1:] + np.where((active & enabled)[..., None], quad, 0).sum(axis=1)
        first, second = total.T
        first = first + slope
        deriv = first + 2 * alpha * second + cone_slope
        return LSPoint(alpha, cost + (alpha**2 * second0 + alpha * first0), deriv,
                       curvature + 2 * second + (second == 0).astype(alpha.dtype) * 1e-15)

    return evaluate, gauss


def _probe(evaluate, alpha, active, previous):
    if active.all():
        return evaluate(alpha)
    if not active.any():
        return previous
    point = LSPoint(*(field.copy() for field in previous))
    for field, values in zip(point, evaluate(alpha[active], active), strict=True):
        field[active] = values
    return point


def _newton(point):
    return point.alpha - point.deriv_0 / point.deriv_1


def _better(left, right):
    tie = (left.cost == right.cost) & (np.abs(left.deriv_0) <= np.abs(right.deriv_0))
    return _select((left.cost < right.cost) | tie, left, right)


def _opposite(first, second):
    return ((first.deriv_0 < 0) & (second.deriv_0 > 0)) | ((first.deriv_0 > 0) & (second.deriv_0 < 0))


def _bracket(evaluate, first, second, active, remaining, gtol, best):
    """Spend the remaining evaluations on ordered, opposite-slope brackets."""
    left_first = first.alpha < second.alpha
    lo, hi = _select(left_first, first, second), _select(left_first, second, first)
    best = _select(active, _better(lo, hi), best)
    tried_l, tried_r = ~left_first, left_first
    weight_l = weight_r = np.ones_like(lo.alpha)
    tier = streak = np.zeros_like(remaining)
    while np.any(active & (remaining > 0)):
        width = hi.alpha - lo.alpha
        mid = 0.5 * (lo.alpha + hi.alpha)
        active = active & (remaining > 0) & (lo.alpha < mid) & (mid < hi.alpha)
        if not active.any():
            break
        slope_l = weight_l * lo.deriv_0
        denom = weight_r * hi.deriv_0 - slope_l
        secant = lo.alpha + np.clip(-slope_l / np.where(denom > 1e-15, denom, 1), 0.1, 0.9) * width
        source, alpha = trials.trial_choice(lo.alpha, hi.alpha, _newton(lo), _newton(hi), secant, mid,
                                            lo.deriv_0, hi.deriv_0, tried_l, tried_r, tier, denom)
        point = _probe(evaluate, alpha, active, lo)
        remaining = remaining - active
        from_left, from_right = source == trials.NEWTON_LEFT, source == trials.NEWTON_RIGHT
        used_mid = source == trials.MIDPOINT
        tried_l = tried_l | from_left
        tried_r = tried_r | from_right
        slope = point.deriv_0
        monotone = (lo.deriv_0 < slope) & (slope < hi.deriv_0)
        stop = (np.abs(slope) < gtol) | (slope == 0) | (~monotone & (used_mid | (alpha == mid)))
        best = _select(active & stop, point, best)
        active &= ~stop
        commit = active & monotone
        left, right = commit & (slope < 0), commit & (slope >= 0)
        prev_slope = np.where(from_left, -lo.deriv_0, hi.deriv_0)
        lo, hi = _select(left, point, lo), _select(right, point, hi)
        best = _select(commit, _better(lo, hi), best)
        tried_l, tried_r = tried_l & ~left, tried_r & ~right
        weight_l = np.where(left, 1, np.where(right & (weight_l > 1e-15), 0.5 * weight_l, weight_l))
        weight_r = np.where(right, 1, np.where(left & (weight_r > 1e-15), 0.5 * weight_r, weight_r))
        reset = used_mid | (hi.alpha - lo.alpha <= 0.5 * width)
        streak = np.where(reset, 0, streak + (from_left | from_right))
        fast = (from_left & right) | (from_right & left) | (np.abs(slope) <= 0.5 * prev_slope)
        next_newton = np.where(fast & (streak < 3), trials.TIER_NEWTON, trials.TIER_SECANT)
        tier = np.where(reset, trials.TIER_NEWTON, np.where(from_left | from_right, next_newton, trials.TIER_MIDPOINT))
        tier = np.where(monotone, tier, trials.TIER_MIDPOINT)
    return best


def linesearch_result(m, d, ctx):
    """Return the refreshed context, accepted alpha and cost change (both zero on rejection)."""
    mv = mul_m(m, d, ctx.search)
    jv = np.einsum('erv,ev->er', d.efc_J, ctx.search)
    evaluate, _ = _prepare(m, d, ctx, mv, jv)
    norm = np.linalg.norm(ctx.search, axis=1)
    active = norm >= 1e-15
    zero = np.zeros_like(ctx.cost)
    initial = _probe(evaluate, zero, active, LSPoint(zero, zero, zero, np.ones_like(zero)))
    trace = np.maximum(d.M[:, mass_indices(m)[2]].sum(axis=1), 1e-15)
    gtol = trace * norm * m.opt.tolerance * m.opt.ls_tolerance
    first = _probe(evaluate, _newton(initial), active, initial)
    second = initial
    done = ~active | ((np.abs(first.deriv_0) < gtol) & ((first.cost < 0) | (first.alpha == 0)))
    direction = np.where(first.deriv_0 < 0, 1, -1).astype(zero.dtype)
    bracketed = _opposite(initial, first)
    remaining = np.where(active, m.opt.ls_iterations - 2, 0)
    nstep = np.zeros_like(remaining)
    while np.any(~done & (remaining > 0)):
        alpha = _newton(first)
        interior = (np.minimum(0, first.alpha) < alpha) & (alpha < np.maximum(0, first.alpha))
        active = ~done & (remaining > 0) & (first.deriv_0 * direction <= -gtol)
        active &= ~bracketed | (interior & (nstep < 2))
        if not active.any():
            break
        second = _select(active, first, second)
        first = _probe(evaluate, alpha, active, first)
        remaining -= active
        nstep += active
        done |= active & (np.abs(first.deriv_0) < gtol) & (first.cost < 0)

    same_side = first.deriv_0 * direction < 0
    second = _select(bracketed & same_side, initial, second)
    unbracketed_exit = ~done & ~bracketed & same_side & (remaining <= 0)
    done |= unbracketed_exit
    opposite = _opposite(first, second)
    best = _select(done, first, _better(first, second))
    best = _bracket(evaluate, first, second, ~done & opposite, remaining, gtol, best)
    adopted = _select((best.cost < 0) | unbracketed_exit, best, initial)
    alpha = adopted.alpha
    step = alpha[:, None]
    refreshed = update_constraint(m, d, replace(ctx, qacc=ctx.qacc + step * ctx.search, Ma=ctx.Ma + step * mv,
                                                Jaref=ctx.Jaref + step * jv))
    return refreshed, alpha, adopted.cost


def linesearch(m, d, ctx):
    """Search along ctx.search and return the refreshed constraint context."""
    return linesearch_result(m, d, ctx)[0]
