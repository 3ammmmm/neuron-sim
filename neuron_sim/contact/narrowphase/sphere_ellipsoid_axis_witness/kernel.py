# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: axis support points; per-lane masked axis selection.
"""Surface witnesses for an exterior sphere center on an overlapping principal axis."""

from neuron_sim.primitives.vector_math.kernel import emit_mat_t_vec, emit_scale_add


def emit(cx, radius, size, sphere_pos, ellipsoid_pos, ellipsoid_mat):
    """Borrow resident [P,G,N,1/3/3/3/9] tiles; return owned sphere and ellipsoid xyz tiles."""
    delta = cx.binary('sub', sphere_pos, ellipsoid_pos)
    local = emit_mat_t_vec(cx, ellipsoid_mat, delta)
    cx.release(delta)
    magnitude = cx.binary('abs', local)
    use_y = cx.binary('greater', magnitude.cols(1), magnitude.cols(0))
    best_xy = cx.select(use_y, magnitude.cols(1), magnitude.cols(0))
    use_z = cx.binary('greater', magnitude.cols(2), best_xy)
    cx.release(best_xy)
    cx.release(magnitude)

    def pick(triple):
        winner = cx.select(use_y, triple.cols(1), triple.cols(0))
        cx.issue('copy_if', winner, triple.cols(2), use_z)
        return winner

    projection = pick(local)
    cx.release(local)
    positive = cx.binary('ge', projection, 0.)
    cx.release(projection)
    twice = cx.binary('scale', positive, 2.)
    cx.release(positive)
    sign = cx.binary('offset', twice, -1.)
    cx.release(twice)
    semiaxis = pick(size)
    direction = cx.temp(*sphere_pos.shape)
    for row in range(3):
        component = pick(ellipsoid_mat.cols(3 * row, 3))
        cx.issue('mul', direction.cols(row), sign, component)
        cx.release(component)
    for scratch in (use_y, use_z, sign):
        cx.release(scratch)

    inward_radius = cx.binary('neg', radius)
    sphere = emit_scale_add(cx, sphere_pos, inward_radius, direction)
    cx.release(inward_radius)
    ellipsoid = emit_scale_add(cx, ellipsoid_pos, semiaxis, direction)
    cx.release(semiaxis)
    cx.release(direction)
    return sphere, ellipsoid
