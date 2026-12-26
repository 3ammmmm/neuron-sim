"""The segment table: ONE place that says what every segment of the step is, in MuJoCo's terms.

For each segment the table gives
  * `before`  -- the MuJoCo C calls that bring an MjData to the state just before the segment,
  * `calls`   -- the MuJoCo C calls that produce the expected outputs,
  * `reads`   -- the fields the segment may use (they arrive from MuJoCo),
  * `writes`  -- the fields that are compared,
  * how fields that the fixed-shape form stores differently from MjData are converted or matched.

How one test case runs (runner.py):
  1. MuJoCo steps a model under random controls to a random state; `mj_forward`, `mj_rnePostConstraint`
     and `mj_subtreeVel` make every field valid.  This is the reference state T (float64).
  2. expected = `calls` applied to a copy of T, read out in the exchange form (below).
  3. input    = a copy of T in which the segment's own outputs are overwritten with junk, so returning the
     input unchanged cannot pass.  `put_data` turns nenv such inputs into the engine's Data.
  4. the engine runs the segment (MuJoCo is unusable while it runs), `get_data` returns the exchange form,
     the compared fields are checked element by element against expected.

Exchange form = what the engine loader's `get_data(m, d)` returns: a dict of NumPy arrays, MuJoCo's
field names, one leading environment axis.
  dense fields      shape (nenv,) + MuJoCo's shape.  3x3 matrices may be (..., 9) or (..., 3, 3).
  M                 (nenv, nv, nv)  full symmetric matrix                   [MjData: sparse, mj_fullM]
  ten_J             (nenv, ntendon, nv)                                     [MjData: sparse]
  actuator_moment   (nenv, nu, nv)                                          [MjData: sparse]
  tendon path       ten_wrapadr, ten_wrapnum (nenv, ntendon) int, wrap_obj (nenv, nwrap, 2) int, wrap_xpos
                    (nenv, nwrap, 6) -- or (nenv, 2 nwrap) / (nenv, 2 nwrap, 3).  Only the points C wrote are
                    compared (each tendon's [adr, adr + num)); see PATH_FIELDS.
  contacts          contact_dist (nenv, ncon_max), contact_pos (.., 3), contact_frame (.., 9),
                    contact_geom (.., 2) int, contact_includemargin, contact_friction (.., 5),
                    contact_solref (.., 2), contact_solreffriction (.., 2), contact_solimp (.., 5),
                    contact_dim int.  A slot is ACTIVE when dist < includemargin (MuJoCo's own rule for a
                    contact that gets constraint rows).  Slot order and inactive slots are ignored:
                    contacts are matched as a set, per geom pair.
  constraint rows   efc_type, efc_id (nenv, nefc_max) int, efc_active (nenv, nefc_max) bool,
                    efc_J (nenv, nefc_max, nv), efc_pos, efc_margin, efc_frictionloss, efc_D, efc_aref,
                    efc_force (nenv, nefc_max).  Rows are matched by (efc_type, efc_id, k) where k counts
                    rows of the same (type, id) in order; for contact rows efc_id is the engine's contact
                    SLOT, which is mapped to MuJoCo's contact through the contact matching.
                    Row order and inactive rows are ignored.
  broadphase        broadphase_geom (nenv, npair, 2) int: the geom pairs kept, empty slots -1.
  sensors           sensordata (nenv, nsensordata); only the slots of the sensor types listed for the
                    segment are compared (RANGEFINDER and TOUCH are not compared anywhere yet).
  dtype             real fields must have exactly the dtype of the run (float64 or float32).

Things that are one comparison under two names, or one name for two engine segments:
  factor_m, solve_m      one comparison; the engine runs factor_m then solve_m.
  sensor_pos/vel/acc     the stage; the engine runs <stage>_scalar then <stage>_frame.
  forward_smooth, step_smooth   forward / step with mjDSBL_CONSTRAINT added to the model's options.
  narrowphase_<a>_convex        the pairs <a>_box and <a>_mesh together.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np

from tests.support.mujoco_reference import mjref
from tests.support.mujoco_reference.mjref import mj

# --------------------------------------------------------------------------------------------------
# solver operating points and the reference solver
# --------------------------------------------------------------------------------------------------

SOLVER_CG, SOLVER_NEWTON = 1, 2
INT_EULER, INT_RK4, INT_IMPLICITFAST = 0, 1, 3
OPERATING_POINTS = {
    "validation": {"tolerance": 1e-8, "iterations": 100},
    "training": {"tolerance": 0.0, "iterations": 8},
}
# MuJoCo by default splits the constraint problem into islands and solves each one with its own line search,
# its own iteration count and its own stopping test (engine_forward.c fwdConstraint,
# flg_island = !mjDSBL_ISLAND).  The engine solves each environment as one problem.  So wherever the solver
# runs -- solve_cg, solve_newton, and the composite segments forward, step, integrate_rk4 -- both sides get
# mjDSBL_ISLAND: the same problem, the same algorithm, the same budget.  At validation this matters as much as
# at training: on the constraints model the whole problem needs more than 100 CG iterations where every island
# alone stops after 2 to 15.
NO_ISLANDS = {"disableflags": "+ISLAND"}
SOLVER_POINTS = {name: {**opts, **NO_ISLANDS} for name, opts in OPERATING_POINTS.items()}
# The solver's reference answer: MuJoCo's Newton converged far below any operating point.
REFERENCE_SOLVER = {"solver": SOLVER_NEWTON, "tolerance": 1e-12, "iterations": 200, "ls_iterations": 50,
                    "ls_tolerance": 1e-6, "noslip_iterations": 0}
MAX_FREE_STEPS = 20

# Solver rules at float32 and kernel.
# 1. Iteration count is free.  solver_niter is never compared.  A float32 solver may stop at another iteration
#    than C -- its line search finds no float32 decrease, or C's own stopping test fires on float32 numbers -- and is
#    assessed by its outcome: qacc (validation, environments MuJoCo converges), efc_force / qfrc_constraint of its own
#    qacc, solver_cost; solver_grad is compared at float64 only (it is rounding times constraint stiffness).  Each
#    case is widened by 8x (kernel: 4x) what MuJoCo's OWN solver loop run in float32 gets on that case
#    (solver32.py; runner.ALLOW "solve32"), in four summation orders (SOLVE32_ORDERS: C's, dofs reversed, two
#    random) and four of a compiled kernel (SOLVE32_SUMS: trees, lane accumulators, Cholesky), so a correct port
#    that freezes where cost differences fall below float32 resolution passes, and a solver
#    that stops early or steps wrongly does not.  Composite segments (forward, step, integrate_rk4) keep their rules.
# 2. Line-search step (a kernel piece; no segment of its own, tests call metrics.check_line_search): assessed in
#    float64 on the engine's own inputs (qacc at the start of the search, the search direction) with C's line cost
#    (PrimalEval's shifted cost(alpha) - cost(0)):
#      ls_step         shortfall of the step: max(c(alpha_E) - c(alpha_C), 0) / (c(0) - c_min + floor), alpha_C
#                      = C's own float64 line search on the same inputs (same tolerance and ls_iterations), c_min the
#                      minimum along the line; floor = eps(dtype) x (|cost(qacc)| + max(|alpha_C|, |alpha_min|) x
#                      grain), grain = sum|s*Mq| + sum|s*qfrc_smooth| + sum|Jv*D*Jaref|: what the dtype can resolve
#      ls_improvement  the reported cost change against the true one at the engine's own step:
#                      |imp_E - (c(0) - c(alpha_E))| / (|c(0) - c(alpha_E)| + floor)
#    Any step that does at least as well as C's own search passes ls_step (a longer search budget is not an error);
#    the wrong sign, or a curvature guard that fires on ordinary lines, does not.  Tolerances under the four solver
#    keys (tolerances_extra.json), widened per search by 8x (kernel 4x) what C's own float32 search gets on the same
#    inputs.
# 3. The update after an accepted step (qacc, Ma, Jaref): assessed at the engine's OWN step against float64
#    arithmetic, scaled by the operands (metrics.check_line_update), never against another engine that accepted its
#    own step -- two steps a unit in the last place apart move qacc by eps x |qacc0| where qacc0 and alpha search cancel.
# 4. float64, budget-bound solves (training: tolerance 0): widened by 8x MuJoCo's own loop in float64 in
#    the same four orders (runner.ALLOW "solve64"): every line search runs to float64's precision floor, and a
#    last-place difference picks another active set a few iterations on.
SOLVE32_SEGMENTS = ("solve_cg", "solve_newton")
SOLVE32_ORDERS = (False, True, 1001, 1002)
# Rule 1's float32 widening also runs C's loop in the summation orders of a compiled kernel: pairwise trees and
# vector-lane accumulators, which a dof permutation never produces, and dense solves by Cholesky instead of LAPACK
# (solver32._permute, _reduce): a tree, 8 lanes, 16 lanes with the dofs reversed, a tree with Cholesky.  Only the
# whole float32 solve (runner.ALLOW "solve32", metrics.solve_errors / check_solve at float32 and kernel); solve64
# and the per-round checks (line search, CG / Newton direction) keep SOLVE32_ORDERS.
SOLVE32_SUMS = ("tree", "lane8", "lane16+rev", "tree+chol")
SOLVE32_FLOAT32 = SOLVE32_ORDERS + SOLVE32_SUMS
LINE_SEARCH_FIELDS = ("ls_step", "ls_improvement")
# The line search's cost change with Ma and Jaref carried from round to round (metrics.line_search_errors).  C's
# loop never recomputes Ma = M qacc, Jaref = J qacc - aref: it advances both by alpha M search, alpha J search, so
# after k rounds they are k roundings off, and the slope term of the line cost
# (alpha search.(Ma - qfrc_smooth) + sum alpha Jv D Jaref) moves with them.  ls_improvement takes off, before its
# relative test, LS_CARRY_Q x eps(level) x max(|alpha_C|, |alpha_min|) x (sum|s| (|M||qacc|) + sum|s qfrc_smooth| +
# sum|Jv| D (|J||qacc| + |aref|)), the slope term's grain with every operand at its own size (not cancelled).
# Measured with MuJoCo's own float64 loop, C's order and the dofs reversed, on the solver cases (2067 solves,
# 34481 searches): ls_improvement needed at most 2.38 x that grain beyond the table (constraints model, CG
# validation, round 92), so LS_CARRY_Q = 8 x 2.38, rounded up.  ls_step takes the same allowance.
LS_CARRY_Q = 20.0

# The tendon's spatial path.  mj_tendon writes, every call, where each tendon's path runs: ten_wrapadr /
# ten_wrapnum (per tendon: first point and number of points), wrap_obj (per point: -1 site, -2 pulley, >= 0 the
# wrapping geom's id, written for both tangent points) and wrap_xpos (the point; zero for a pulley).  The tendon
# segment compares them (exchange form: MjData's shapes with the environment axis, (nenv, ntendon),
# (nenv, nwrap, 2), (nenv, nwrap, 6); (nenv, 2 nwrap) and (nenv, 2 nwrap, 3) are accepted too).
#   * Only the points C wrote are compared: [ten_wrapadr[i], ten_wrapadr[i] + ten_wrapnum[i]) of every tendon, by
#     C's own adr / num.  The rest of wrap_obj / wrap_xpos is memory C did not touch this call: not compared at all.
#   * Integer fields exactly; wrap_xpos within its measured tolerance (tolerances.json, segments.tendon.*.wrap_xpos).
#   * The four are scrubbed in the input (junk that no valid path has), so a path kept from an earlier pose fails.
#   * declared_only: they are compared only when the BINDING.writes of the engine's tendon static role names them
#     (each one that it names).  Tendon code that returns ten_length and ten_J only is compared on those.
PATH_FIELDS = ("ten_wrapadr", "ten_wrapnum", "wrap_obj", "wrap_xpos")
PATH_POINT_FIELDS = ("wrap_obj", "wrap_xpos")
# Tangent points next to a near-surface point: float32 and kernel, wrap_xpos only, float64 never.  Each tangent
# point C wrote may be off by TANGENT_Q x metrics.tangent_allow (a length from C's own data:
# sqrt(|s| + eps32 d L) - sqrt(|s|), s = d^2 - r^2 of the free point next to it, plus a sphere's plane tilt) on
# top of the table; the kernel against its NumPy reference 2 x that.
# Measured with a float32 replay of C's spool and wrap_circle code (bit for bit C in float64): largest multiple
# an honest float32 run needs, 6.17 over 75,000 tangent points; TANGENT_Q = 10.
TANGENT_Q = 10.0


# geom-pair families ---------------------------------------------------------------------------------
_PRIM = ("plane", "hfield", "sphere", "capsule", "ellipsoid", "cylinder", "box", "mesh")
_CONVEX = ("box", "mesh")


def _pairs(a, b):
    ta = _CONVEX if a == "convex" else (a,)
    tb = _CONVEX if b == "convex" else (b,)
    return {tuple(sorted((x, y), key=_PRIM.index)) for x in ta for y in tb}


def family_pairs(family):
    """'plane_sphere' -> {('plane','sphere')};  'plane_convex' -> plane with box and with mesh;
    'convex_convex' -> box-mesh and mesh-mesh;  'all' -> None.

    Box against box is not in 'convex_convex': the engine, like MJX, has a separate collision function and a
    separate segment for it (narrowphase_box_box), so a model with only boxes has no pair of this family."""
    if family == "all":
        return None
    parts = family.split("_")
    if len(parts) != 2 or any(p not in _PRIM + ("convex",) for p in parts):
        raise mjref.MissingPiece(
            f"Unknown collision-pair family {family!r}. Form: narrowphase_<shape>_<shape>, with shape one of "
            f"{', '.join(_PRIM)} or convex (= box and mesh)."
        )
    return _pairs(*parts) - ({("box", "box")} if family == "convex_convex" else set())


# Pairs for which MuJoCo's own contact count depends on its particular clipping routine (up to 8 points for
# box-box, multi-point for mesh pairs).  A fixed-slot engine keeps the deepest few.  For these pairs the
# contact SET is compared as a manifold: same deepest penetration, same normals, every engine point inside
# MuJoCo's contact patch.  All other pairs are compared point by point.
MANIFOLD_PAIRS = _pairs("convex", "convex") | {("plane", "mesh"), ("capsule", "mesh"), ("cylinder", "mesh"),
                                               ("ellipsoid", "mesh"), ("hfield", "mesh"), ("hfield", "box")}

# Pairs MuJoCo 4.1.0 sends through its own GJK / EPA (mjc_Convex; mjc_ConvexHField for a heightfield, one prism at a
# time) when nativeccd is on -- the default.  gjk32.py replays exactly these.  On this path, float32 and
# kernel get the outlier budget (up to GJK_BUDGET environments of a case, one per GJK_BUDGET_PER, may exceed the
# contact_dist / contact_pos / contact_frame tolerance when the contact sets match): rounding near one of
# GJK / EPA's branch decisions takes the other branch, same depth, another normal and point.
GJK_PAIRS = frozenset({("sphere", "ellipsoid"), ("sphere", "mesh"), ("capsule", "ellipsoid"), ("capsule", "cylinder"),
                       ("capsule", "mesh"), ("ellipsoid", "ellipsoid"), ("ellipsoid", "cylinder"), ("ellipsoid", "box"),
                       ("ellipsoid", "mesh"), ("cylinder", "cylinder"), ("cylinder", "box"), ("cylinder", "mesh"),
                       ("box", "mesh"), ("mesh", "mesh")}
                      | {("hfield", t) for t in ("sphere", "capsule", "ellipsoid", "cylinder", "box", "mesh")})
# The face patch rule (metrics.face_patch): the manifold pairs whose C contacts are a face clipped against a face
# and cut to four by hull4 (MAXCONTACTS 4 on the GJK / EPA path).  Measured on these two.  Capsule / ellipsoid
# against a mesh keep at most 2 / 1 points, a heightfield prism 1: no hull4 there.  cylinder_mesh runs the same
# clip but has no segment and was not measured.
FACE_PATCH_PAIRS = frozenset({("box", "mesh"), ("mesh", "mesh")})
# The heightfield tie rule (metrics.hfield_tie_patch): a heightfield prism keeps ONE contact, EPA's witness on the
# face of the Minkowski difference it ends on.  Where the prism's top and the solid's face touch face to face (a box
# or mesh resting on a flat cell) every point of the overlap is a witness at the same depth, and which one EPA
# returns turns on comparisons of nearly equal numbers: for a resting tetrahedron, C's own points jump 0.3 when the
# input is tilted 1e-7 rad (stable at 1e-9).  float32 and kernel compare each engine point of these pairs with C's
# whole tie set: per C prism contact, the overlap of the prism's support face (vertices within TIE_Q x eps32 x L of
# the deepest along C's normal) and the solid's, at C's depth (L as in shallow_frame).
HFIELD_TIE_PAIRS = frozenset({("hfield", "box"), ("hfield", "mesh")})
TIE_Q = 100.0
GJK_BUDGET = 2           # environments per case ...
GJK_BUDGET_PER = 32      # ... and at most one per 32 environments of the case (none below 32)
GJK_BUDGET_LEVELS = ("float32", "kernel")


def gjk_path(mjm, types):
    """Does a contact between geoms of these two types go through MuJoCo's GJK / EPA in this model?  (nativeccd on;
    with it off the same pairs go through libccd's MPR, which has its own key, 'narrowphase_<pair>@mpr'.)"""
    import mujoco

    if int(mjm.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD):
        return False
    return tuple(types) in GJK_PAIRS or tuple(types)[::-1] in GJK_PAIRS


# The detection-boundary rule, float32 and kernel only.
# MuJoCo keeps a contact when a number crosses a threshold: the distance against the margin (every collision
# function), or on the libccd path the multiCCD step's "farther than DISTINCT_REL x min(rbound) from every contact
# already found" (mjc_isDistinctContact).  Near the threshold an honest float32 engine keeps a different number
# of contacts than C, so a contact one side has and the other lacks is excused (aligned out of the comparison,
# reported) when its own number is within the band of its threshold:
#   margin    |dist - includemargin| <= min(BOUNDARY_K[path] x eps32 x L,  BOUNDARY_CAP x (|includemargin| + floor))
#             dist = C's for a contact only C has, the engine's own for one only the engine has; L = |contact pos|
#             (largest coordinate) + 2 x the larger bounding radius; floor = contact_dist floor of
#             narrowphase_<pair>.  BOUNDARY_K = 8 x the largest flip boundary32.py measured on that path
#             (float32 replays of C); a pair with no replay of its own takes the largest K (so the cap).
#             The cap: on the GJK / EPA path of CURVED_GJK_PAIRS never below BOUNDARY_CAP_Q x eps32 x L.
#             Otherwise half of a 1% distance error -- a 1% error moves contacts up to 1% of |includemargin| across
#             the threshold, and those beyond the half are not excused.
#   distinct  libccd multiCCD path only (multiccd_path): the contact lies within (1 + DISTINCT_BAND) x tol of
#             another contact of the same pair on its own side, tol = DISTINCT_REL x min(rbound).  Measured
#             largest 8.66; the cap 9 keeps it within 1% of the smaller geom's size, so a contact 1% of the
#             geom away from every other one is never excused.
# Kernel against its NumPy reference (both sides float32): K and DISTINCT_BAND x BOUNDARY_REF32, still under the caps.
BOUNDARY_LEVELS = ("float32", "kernel")
BOUNDARY_CAP = 0.005
BOUNDARY_K = {"analytic": 5.11, "gjk": 2060.0, "mpr": 1120.0}
# The six GJK / EPA pairs of two curved geoms: the two rules below hold only on them (measured on every one; with a
# plane, box, mesh or heightfield face in the pair the normal is that face's and flips are smaller).
CURVED_GJK_PAIRS = frozenset({("capsule", "ellipsoid"), ("capsule", "cylinder"), ("cylinder", "cylinder"),
                              ("ellipsoid", "cylinder"), ("ellipsoid", "ellipsoid"), ("sphere", "ellipsoid")})
# The cap's lower bound: on CURVED_GJK_PAIRS the cap is max(BOUNDARY_CAP x (|includemargin| + floor),
# BOUNDARY_CAP_Q x eps32 x L), still under K x eps32 x L.  Measured (boundary32.py's staging, includemargin 0,
# 1e-4, 1e-3, 3e-3, 0.01, 0.03, seeds 10, 11, 4000 poses a pair each): honest flips reach 532 x eps32 x L, up to
# 0.04 x (|includemargin| + floor); at includemargin 0 the cap alone is 0.005 x floor (about 5e-6) and cut 18 of 4274.
# Taken 600.  Checked (seeds 3-8 and 12, not used to set it): 3687 flips, all under 600, the old cap cut 20.  In
# the shipped cases the 272 contacts of these pairs are all at least 1421 x eps32 x L deep, so a dropped one still
# fails.  (On box / mesh pairs the same staging shows flips up to 1286, but the convex cases hold contacts
# that shallow, where a dropped contact must still fail: no lower bound there.)
BOUNDARY_CAP_Q = 600.0
BOUNDARY_ANALYTIC_MEASURED = frozenset({("plane", "sphere"), ("plane", "box"), ("plane", "cylinder"),
                                        ("sphere", "sphere")})
DISTINCT_REL = 1e-3
DISTINCT_BAND = 9.0
DISTINCT_CAP = 9.0
BOUNDARY_REF32 = 2.0

# The shallow-contact frame rule, float32 and kernel, GJK / EPA path only (gjk_path).  GJK / EPA take the contact
# normal from the penetration (or separation) vector, whose length is |dist|; float32 rounds that vector by about
# eps32 x L, so for a contact this shallow the float32 normal is rounding noise: a perfect float32 replay of C
# (gjk32.py, inputs rounded to float32) misses C's frame by O(1) when |dist| < 10 eps32 L (36-91% of contacts), in
# 1 to 9% at 30-50 eps32 L, and at the GJK tail level (<= 1% per contact, what the outlier budget covers) from
# 500 eps32 L up in every one of six curved pairs, two seeds, 6000 poses each.
# Only the six GJK / EPA pairs of two curved geoms (SHALLOW_FRAME_PAIRS, every one measured): with a plane, box,
# mesh or heightfield face the normal is the face's and stays exact at zero depth, so those pairs keep their frame.
# Rule: a contact both sides have whose C distance satisfies |dist| <= SHALLOW_FRAME_Q x eps32 x L (L as in the
# boundary band: |pos| + 2 x the larger bounding radius) is matched and its dist and pos compared as usual, its
# contact_frame is not (reported as `shallow` on contact_frame).  Kernel against its NumPy reference:
# x BOUNDARY_REF32.  In the shipped cases (all narrowphase segments, every model, seed 0, 8 environments) no contact
# of these pairs is that shallow, so their frames are all still compared.
SHALLOW_FRAME_Q = 500.0
SHALLOW_FRAME_PAIRS = CURVED_GJK_PAIRS

# The tangent-seed rule (metrics.seed_frame), float32 and kernel, every pair.
# mju_makeFrame builds the tangents from the normal n with the seed axis y when -FRAME_SEED_Y < n_y < FRAME_SEED_Y,
# else z: a jump in C's own construction.  When the engine's normal and the reference's (C's; the NumPy reference's
# for a kernel) fall on the two sides of that test, an honest float32 normal within tolerance builds the other,
# equally valid frame: on an ellipsoid pair, C n_y 0.49998, the float32 replay of C (gjk32.py) 0.500014, the
# tangent rows 0.97 apart.  Rule: then the tangent rows are compared with the frame mju_makeFrame builds from the
# REFERENCE's normal with the ENGINE's seed (the better of the two complete frames, never rows mixed); the normal
# row is compared as always, and nothing changes when both normals take the same seed.
FRAME_SEED_Y = 0.5

# The float64 detection band (metrics.boundary_reason at level "float64").
# Whether C keeps a contact is a comparison with a threshold, and on the GJK / EPA path C also gives up when its
# polytope is degenerate (mjEPA_P2_NONCONVEX, mjEPA_P3_ORIGIN_ON_FACE: touching to rounding).  Measured with C
# itself against C with its inputs moved by 1 or 2 ulps (the backward error of any float64 implementation of the
# same algorithm), poses staged at the margin: flips up to 4.29 eps64 x L on the analytic path, 1.62e5 eps64 x L on
# GJK / EPA (ellipsoid_box; about 2e-10: GJK stops at ccd_tolerance, so the depth near zero carries that error),
# none on libccd's MPR (seeds 61, 62, 6000 poses a pair; check seed 63: analytic 4.14, GJK 1.7e5).  K = 8 x the
# largest; MPR and analytic pairs without a measurement take the GJK number.  Only for pairs compared point by point:
# on the patch pairs (MANIFOLD_PAIRS) C's own ulp flips reach 0.18 (multicontact's branch), which is not rounding
# and is not excused in float64.  float64 excuses nothing else.
BOUNDARY64_K = {"analytic": 35.0, "gjk": 1.3e6, "mpr": 1.3e6}
BOUNDARY64_ANALYTIC_MEASURED = BOUNDARY_ANALYTIC_MEASURED

# The normal-cancellation frame rule (metrics.cancel_frame), float32 and kernel, libccd path (nativeccd off) only:
# mjc_fixNormal combines the two geoms' own normals as normalize(n1 - n2); when they are nearly the same vector the
# direction is the residual r = |n1 - n2| of a cancellation (a sphere on an ellipsoid's short axis: r = 2.5e-8 in
# C).  Measured with the libccd replay of boundary32.py (float64 equal to C, ellipsoid solvers included): an honest
# float32 frame is over tolerance in every contact with r < 10 eps32, 71 of 77 at 10-100, 17 of 53 at 100-1e3, 2 of
# 44 at 1e3-1e4, none above; the largest over-tolerance r 3204 eps32 (seeds 71, 72); check seed 73: 5673.
# Q = 8 x 3204.  A contact whose C residual r <= FIXNORMAL_Q x eps32 is matched, dist and pos compared,
# contact_frame not.  Kernel against its NumPy reference: x BOUNDARY_REF32.
FIXNORMAL_Q = 25600.0

# The radial-normal frame rule (metrics.radial_frame), float32 and kernel, libccd path (nativeccd off), a capsule
# or cylinder in the pair, the float64 replay equal to C.  mjc_fixNormal rebuilds a capsule's own normal from the
# contact point minus its nearest segment point and a cylinder's (side branch) from the point's offset from the
# axis; rho = that vector's length (metrics.radial_rho).  On a deep, near-coaxial contact the point lies near the
# axis and MPR's point is ill-conditioned (a flat cap's support is a whole disk): C rho 1.2e-4 / 2.2e-4; C itself,
# its float64 input moved 1-4 ulps, turns its normal < 1e-5 degree, moved 1e-9 relative 7.6 degrees, 3e-8 (float32
# rounding) 90.  So contact_frame is compared with C's own fixNormal AT THE ENGINE'S POINT (or C's frame, whichever
# is nearer; whole frames), and where that point's rho is at most RADIAL_Q x eps32 x L (L as in shallow_frame) the
# capsule's / cylinder's normal may turn freely across its axis (cancellations there, r <= FIXNORMAL_Q x eps32, and
# a capsule past its segment end: not compared).
# Measured with boundary32's libccd replay (float64 equal to C; five capsule / cylinder pairs, half the poses on
# the axis, half of those near-coaxial; seeds 81, 82, 60000 poses, 70872 contacts): against fixNormal at the
# float32 replay's own point, over tolerance 133 of 623 at rho < 3 eps32 L, then 3.23 and 11.99, then 15 of 62422
# above 100 (the libccd float32 tail, sporadic); against C itself 4510 of 24642 contacts in the near-coaxial poses.
# Kernel against its NumPy reference: x BOUNDARY_REF32 (reference records carry no fixNormal inputs).
# The rule also covers a sphere's own normal (the point minus its centre: any direction when that is short, so with
# the other geom's normal n2 the fixNormal normal may be anything with n . n2 < 0; a sphere's centre inside the
# other geom on a deep near-concentric contact): sphere centre 3.7e-7 from the ellipsoid's, C's point 1.3e-7 from
# the sphere's centre; C itself, input moved 1e-8 absolute, turns its normal 1.1 degrees, 3e-8 3.0, 6e-8 8.3
# (1-2 ulps: < 1e-6 degree).  With sphere_ellipsoid added to the measurement (half its poses near-concentric,
# centres 10^U(-9,-0.5) x the radius apart; seeds 81, 82, 72000 poses) the small-rho cluster ends at 13.84
# (sphere_ellipsoid; capsule / cylinder still 11.99), so RADIAL_Q = 8 x 14 = 112.
RADIAL_Q = 112.0

# The float32 replay as a second reference (metrics.replay32_contacts), float32 and kernel: where there is a replay
# of C's own collision code that is equal to C bit for bit in float64 (gjk32.py: MuJoCo's GJK / EPA and
# multicontact; boundary32.py: libccd's MPR with fixNormal and multiCCD), the same replay run in float32 on the
# engine's (rounded) input is an honest float32 run of C's algorithm.  An engine's contacts of one geom pair in one
# environment pass when they match C by the class rules or, as a whole, match that replay by the same rules (never
# fields of one against the other).  Used only when the float64 replay reproduces C's contacts of that pair bit
# for bit.
REPLAY_LEVELS = ("float32", "kernel")

# The rows' distance where it inherits rounding from upstream (metrics.efc_pos_allow, metrics.check_efc_pos),
# float32 and kernel, efc_pos and efc_pos_imp, single-feature tests:
#  * a contact row's efc_pos IS its contact's dist (mj_instantiateContact): a path that detects and assembles in one
#    go carries the contact's dist error into every row of that contact, and dist is already covered by the pair's
#    contact_dist rule (floor ~1e-4 against the assembly row's 1.6e-4 floor but a 1e-3 tolerance against 1.9e-6:
#    on box_box, a 2.1e-9 dist error is 4.4e-6 of the row and 4.4e-6 of the contact's own scale).  The row gets
#    the pair's contact_dist allowance, tol x (|dist| + floor), on top of the table.
#  * a ball joint's limit row is range - angle, the angle from a normalisation and an atan2: C's own float32 angle
#    is off by up to 2.1 eps32 (1 + angle) (absolute: |q| = 1 sets the scale, not the angle), honest variants (an
#    atan2 of |v| and |w| through an approximate reciprocal square root, 4 atan(|v| / (1 + |w|))) up to 5.27
#    (200000 quaternions, seeds 1, 2; half of them at angles 1e-6 to 3).  Where the limit is just violated the
#    distance cancels and keeps all of it (1.8e-7 on a distance of 7.2e-4).  BALL_POS_Q = 8 x 5.27 -> 43:
#    the row gets BALL_POS_Q x eps32 x (1 + angle) absolute on top of the table.  Kernel against its NumPy
#    reference: x 2.
BALL_POS_Q = 43.0


def _sorted_pair(types):
    return tuple(sorted(types, key=_PRIM.index))


def collision_path(mjm, types):
    """'gjk' (MuJoCo's GJK / EPA, nativeccd on), 'mpr' (libccd, nativeccd off) or 'analytic' (its own function)."""
    import mujoco

    if _sorted_pair(types) in GJK_PAIRS:
        off = int(mjm.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
        return "mpr" if off else "gjk"
    return "analytic"


def multiccd_path(mjm, types):
    """Does C run the multiCCD perturbation step (mjc_SubConvex: one contact per pass -- nativeccd off -- multiccd
    on, no sphere / ellipsoid, no heightfield) for this pair, so a contact's existence also depends on
    mjc_isDistinctContact?"""
    import mujoco

    if collision_path(mjm, types) != "mpr":
        return False
    if int(mjm.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_MULTICCD):
        return False
    return not ({"sphere", "ellipsoid", "hfield"} & set(types))


def boundary_cap_q(mjm, types):
    """BOUNDARY_CAP_Q on the GJK / EPA path of CURVED_GJK_PAIRS, else 0."""
    if _sorted_pair(types) not in CURVED_GJK_PAIRS or collision_path(mjm, types) != "gjk":
        return 0.0
    return BOUNDARY_CAP_Q


def boundary_k(mjm, types):
    """BOUNDARY_K for this pair: its path's measured number, or the largest one when the pair has no replay."""
    path = collision_path(mjm, types)
    if path == "analytic" and _sorted_pair(types) not in BOUNDARY_ANALYTIC_MEASURED:
        return max(BOUNDARY_K.values())
    return BOUNDARY_K[path]


# constraint-row families ----------------------------------------------------------------------------
ROW_FAMILIES = {
    "equality": {"types": (0,)},
    "equality_connect": {"types": (0,), "eq": (0,)},
    "equality_weld": {"types": (0,), "eq": (1,)},
    "equality_joint": {"types": (0,), "eq": (2,)},
    "equality_tendon": {"types": (0,), "eq": (3,)},
    "friction": {"types": (1, 2)},
    "friction_dof": {"types": (1,)},
    "friction_tendon": {"types": (2,)},
    "limit": {"types": (3, 4)},
    "limit_joint": {"types": (3,)},
    "limit_tendon": {"types": (4,)},
    "contact": {"types": (5, 6, 7)},
    "contact_frictionless": {"types": (5,)},
    "contact_pyramidal": {"types": (6,)},
    "contact_elliptic": {"types": (7,)},
}


@dataclasses.dataclass(frozen=True)
class Segment:
    """One segment of the step in MuJoCo's terms: how its inputs are reached, computed, scrubbed and compared."""

    name: str
    title: str                       # one line
    before: str                      # MuJoCo calls that reach the state just before the segment
    calls: str                       # MuJoCo calls that produce the expected outputs
    reads: tuple = ()                # exchange fields the segment may use
    writes: tuple = ()               # dense exchange fields that are compared
    compute: Callable = None         # (mjm, d, ctx) -> None | dict of extra exchange outputs; runs `calls`
    scrub: tuple = ()                # MjData fields overwritten with junk in the input
    scrub_fn: Callable = None        # (mjm, d) extra scrubbing
    contact: str = None              # None | 'all' | pair family: contact-set comparison
    contact_params: bool = False     # also compare friction/solref/solimp/dim/includemargin per contact
    rows: str = None                 # None | 'all' | row family: constraint-row comparison
    row_fields: tuple = ()           # efc fields compared per matched row
    applies: Callable = lambda mjm: True
    opt: dict = dataclasses.field(default_factory=dict)       # option overrides, engine and reference
    ref_opt: dict = dataclasses.field(default_factory=dict)   # extra overrides for the reference only
    variants: dict = dataclasses.field(default_factory=dict)  # name -> option overrides (operating points)
    chain: tuple = ()                # engine segments run in order (default: just this one)
    index: Callable = None           # (mjm) -> {field: index array}: compare a subset of a field
    extra_inputs: Callable = None    # (mjm, d_list, rng) -> {field: (nenv, ...)} inputs that are not MjData
    composite: str = None            # None | 'forward' | 'step'
    declared_only: tuple = ()        # fields of `writes` compared only when the engine's BINDING.writes names them
    state_only: bool = False         # input carries the state only; every derived field is zero
    special: str = None              # None | 'solver' | 'factor' | 'broadphase' | 'ray' | 'raster'
    note: str = ""                   # how differently-stored fields are converted or matched

    def engine_chain(self):
        return self.chain or (self.name,)


# --------------------------------------------------------------------------------------------------
# compute functions: the MuJoCo calls, applied in place to an MjData that is in the "before" state
# --------------------------------------------------------------------------------------------------


def _call(*names):
    def run(mjm, d, ctx):
        for n in names:
            getattr(mj, n)(mjm, d)

    return run


def _rne(mjm, d, ctx):
    mj.mj_rne(mjm, d, 0, d.qfrc_bias)


def _velocity(mjm, d, ctx):
    d.ten_velocity[:] = mjref.dense(mjm, d, "ten_J") @ d.qvel
    d.actuator_velocity[:] = mjref.dense(mjm, d, "actuator_moment") @ d.qvel


def _factor_solve(mjm, d, ctx):
    mj.mj_factorM(mjm, d)
    x = np.zeros((1, mjm.nv))
    mj.mj_solveM(mjm, d, x, np.ascontiguousarray(d.qfrc_smooth.reshape(1, -1)))
    d.qacc_smooth[:] = x[0]


def _constraint(mjm, d, ctx):
    mj.mj_makeConstraint(mjm, d)
    mj.mj_projectConstraint(mjm, d)
    mj.mj_referenceConstraint(mjm, d)


def _rk4(mjm, d, ctx):
    mj.mj_RungeKutta(mjm, d, 4)


def _forward(mjm, d, ctx):
    mjref.finish_forward(mjm, d)


def _step(mjm, d, ctx):
    for _ in range(int(ctx.get("nstep", 1))):
        mj.mj_step(mjm, d)


def _broadphase(mjm, d, ctx):
    mj.mj_collision(mjm, d)
    return {"broadphase_geom": np.array(d.contact.geom).astype(np.int64).reshape(-1, 2)}


def _ray(mjm, d, ctx):
    pnt, vec = np.asarray(ctx["ray_pnt"], dtype=np.float64), np.asarray(ctx["ray_vec"], dtype=np.float64)
    dist = np.zeros(len(pnt))
    geomid = np.zeros(len(pnt), dtype=np.int64)
    gid = np.zeros(1, dtype=np.int32)
    for i in range(len(pnt)):
        dist[i] = mj.mj_ray(mjm, d, pnt[i], vec[i], None, 1, -1, gid)
        geomid[i] = gid[0]
    return {"ray_dist": dist, "ray_geomid": geomid}


RASTER_HW = (24, 32)  # rows, columns: small on purpose; build_case writes it into mjm.cam_resolution


def camera_rays(mjm, d, cam, hw=RASTER_HW):
    """Rays through pixel centres.  Camera looks along -Z of its frame, +X right, +Y up; row 0 is the top."""
    h, w = hw
    t = np.tan(np.deg2rad(float(mjm.cam_fovy[cam])) / 2.0)
    ys = (1.0 - 2.0 * (np.arange(h) + 0.5) / h) * t
    xs = (2.0 * (np.arange(w) + 0.5) / w - 1.0) * t * (w / h)
    local = np.stack(np.broadcast_arrays(xs[None, :], ys[:, None], -np.ones((h, w))), axis=-1)
    rot = np.array(d.cam_xmat[cam]).reshape(3, 3)
    world = local @ rot.T
    norm = np.linalg.norm(local, axis=-1)
    return np.array(d.cam_xpos[cam]), world / norm[..., None], 1.0 / norm


def _raster(mjm, d, ctx):
    """Depth and geom id per pixel by casting one ray through each pixel centre.

    raster_stable marks the pixels that are compared: the answer must not change when the ray is moved by a
    quarter of a pixel or its origin by 1e-4 of the model extent (silhouette edges, and cameras that sit
    exactly on a surface, have no well-defined answer)."""
    h, w = RASTER_HW
    depth = np.full((mjm.ncam, h, w), -1.0)
    geomid = np.full((mjm.ncam, h, w), -1, dtype=np.int64)
    stable = np.ones((mjm.ncam, h, w), dtype=bool)
    gid = np.zeros(1, dtype=np.int32)
    eps = 1e-4 * float(mjm.stat.extent)
    for c in range(mjm.ncam):
        pnt, dirs, cosz = camera_rays(mjm, d, c)
        quarter = 0.25 * np.linalg.norm(dirs[0, 1] - dirs[0, 0]) if w > 1 else 0.0
        rot = np.array(d.cam_xmat[c]).reshape(3, 3)
        for r in range(h):
            for k in range(w):
                v = dirs[r, k]
                t = mj.mj_ray(mjm, d, pnt, v, None, 1, -1, gid)
                g0 = int(gid[0])
                if g0 >= 0:
                    depth[c, r, k] = t * cosz[r, k]
                    geomid[c, r, k] = g0
                for dp, dv in ((eps * v, 0.0), (-eps * v, 0.0), (0.0, quarter * (rot[:, 0] + rot[:, 1])),
                               (0.0, -quarter * (rot[:, 0] + rot[:, 1]))):
                    v2 = v + dv
                    t2 = mj.mj_ray(mjm, d, pnt + dp, v2 / np.linalg.norm(v2), None, 1, -1, gid)
                    if int(gid[0]) != g0 or (g0 >= 0 and abs(t2 - t) > 1e-2 * max(abs(t), eps) + 2 * eps):
                        stable[c, r, k] = False
                        break
    return {"raster_depth": depth, "raster_geomid": geomid, "raster_stable": stable}


# Sensor families.  A family is one engine segment; the stage-level names (sensor_pos, sensor_vel, sensor_acc)
# are the chain of the two families of that stage.  sensor_contact (CONTACT) is a family of the acceleration stage
# outside that chain: it is its own engine segment, and no shipped model has a contact sensor yet, so it applies to
# no model today.  RANGEFINDER and TOUCH (and every type not listed) are not compared.
SENSOR_FAMILIES = {
    "sensor_pos_scalar": (1, ("JOINTPOS", "TENDONPOS", "ACTUATORPOS", "BALLQUAT", "CLOCK", "SUBTREECOM")),
    "sensor_pos_frame": (1, ("MAGNETOMETER", "CAMPROJECTION", "FRAMEPOS", "FRAMEXAXIS", "FRAMEYAXIS", "FRAMEZAXIS",
                             "FRAMEQUAT")),
    "sensor_vel_scalar": (2, ("JOINTVEL", "TENDONVEL", "ACTUATORVEL", "BALLANGVEL", "SUBTREELINVEL",
                              "SUBTREEANGMOM")),
    "sensor_vel_frame": (2, ("VELOCIMETER", "GYRO", "FRAMELINVEL", "FRAMEANGVEL")),
    "sensor_acc_scalar": (3, ("ACTUATORFRC", "JOINTACTFRC", "TENDONACTFRC")),
    "sensor_acc_frame": (3, ("ACCELEROMETER", "FORCE", "TORQUE", "FRAMELINACC", "FRAMEANGACC")),
    "sensor_contact": (3, ("CONTACT",)),
}
SENSOR_STAGES = {"sensor_pos": ("sensor_pos_scalar", "sensor_pos_frame"),
                 "sensor_vel": ("sensor_vel_scalar", "sensor_vel_frame"),
                 "sensor_acc": ("sensor_acc_scalar", "sensor_acc_frame")}


def _sensor_types(name):
    fams = SENSOR_STAGES.get(name, (name,))
    return tuple(t for f in fams for t in SENSOR_FAMILIES[f][1])


def _sensor_scrub(name):
    def fn(mjm, d):
        idx = mjref.sensor_index(mjm, types=_sensor_types(name))
        if len(idx):
            d.sensordata[idx] = mjref.garbage(idx, len(name))

    return fn


def _sensor_idx(name):
    return lambda mjm: {"sensordata": mjref.sensor_index(mjm, types=_sensor_types(name))}


def _carded_sensors(mjm):
    """sensordata slots of every sensor type that has a family (used by the composite forward segments)."""
    types = tuple(t for _, ts in SENSOR_FAMILIES.values() for t in ts)
    return {"sensordata": mjref.sensor_index(mjm, types=types)}


def _sensor_segment(name, title):
    stage = SENSOR_FAMILIES[SENSOR_STAGES.get(name, (name,))[0]][0]
    call = {1: "mj_sensorPos", 2: "mj_sensorVel", 3: "mj_sensorAcc"}[stage]
    types = _sensor_types(name)
    return Segment(
        name, title, "mj_forward, mj_rnePostConstraint, mj_subtreeVel", call,
        reads=("(every field computed before this stage)",),
        writes=("sensordata",), compute=_call(call), scrub_fn=_sensor_scrub(name), index=_sensor_idx(name),
        applies=lambda mjm, types=types: len(mjref.sensor_index(mjm, types=types)) > 0,
        chain=SENSOR_STAGES.get(name, ()),
        note="Only the sensordata slots of sensors of these types are compared: " + ", ".join(types) + ". "
             + ("The engine has no stage-level module; the comparison runs " + " -> ".join(SENSOR_STAGES[name])
                + " in order. " if name in SENSOR_STAGES else "")
             + "RANGEFINDER, TOUCH and every type not listed are not compared.",
    )


def _tendon_bias_input(mjm, d):
    """qfrc_bias as mj_rne leaves it (before the tendon-armature term is added)."""
    out = np.zeros(mjm.nv)
    mj.mj_rne(mjm, d, 0, out)
    d.qfrc_bias[:] = out


def _inverse(mjm, d, ctx):
    mj.mj_inverse(mjm, d)


def _ray_inputs(mjm, d_list, rng, nray=48):
    """Rays that hit or miss robustly (a ray whose answer flips under a 1e-4 nudge is not used)."""
    out_p, out_v = [], []
    gid = np.zeros(1, dtype=np.int32)
    lo, hi = mjm.stat.center - 1.5 * mjm.stat.extent, mjm.stat.center + 1.5 * mjm.stat.extent
    for d in d_list:
        ps, vs = [], []
        while len(ps) < nray:
            p = rng.uniform(lo, hi)
            p[2] = abs(p[2]) + 0.05
            target = mjm.stat.center + 0.6 * mjm.stat.extent * rng.uniform(-1, 1, 3)
            v = target - p
            v /= np.linalg.norm(v)
            ref = mj.mj_ray(mjm, d, p, v, None, 1, -1, gid)
            g0, stable = int(gid[0]), True
            for _ in range(4):
                p2 = p + 1e-4 * rng.standard_normal(3)
                v2 = v + 1e-4 * rng.standard_normal(3)
                t2 = mj.mj_ray(mjm, d, p2, v2 / np.linalg.norm(v2), None, 1, -1, gid)
                stable &= int(gid[0]) == g0 and abs(t2 - ref) < 1e-2 * max(1.0, abs(ref))
            if stable:
                ps.append(p)
                vs.append(v)
        out_p.append(ps)
        out_v.append(vs)
    return {"ray_pnt": np.array(out_p), "ray_vec": np.array(out_v)}


# --------------------------------------------------------------------------------------------------
# the table
# --------------------------------------------------------------------------------------------------

_KIN_W = ("xpos", "xquat", "xmat", "xipos", "ximat", "xanchor", "xaxis", "geom_xpos", "geom_xmat", "site_xpos",
          "site_xmat")
_STATE_W = ("qpos", "qvel", "act", "time")
_CONTACT_R = ("contact_dist", "contact_pos", "contact_frame", "contact_geom", "contact_includemargin",
              "contact_friction", "contact_solref", "contact_solreffriction", "contact_solimp", "contact_dim")
_EFC_SCRUB = ("efc_J", "efc_pos", "efc_margin", "efc_frictionloss", "efc_D", "efc_R", "efc_aref", "efc_vel",
              "efc_force")
_has_collide = mjref._has_colliders
_FWD_BEFORE = "mj_forward"
SEGMENTS_FORWARD_READS = ("qpos", "qvel", "act", "ctrl", "qfrc_applied", "xfrc_applied", "mocap_pos", "mocap_quat",
                          "time", "qacc_warmstart", "eq_active")


def _integrator(name, title, calls, compute, integrator):
    return Segment(
        name=name, title=title, before=_FWD_BEFORE, calls=calls,
        reads=("qpos", "qvel", "qacc", "act", "act_dot", "time", "M", "qfrc_smooth", "efc_*"),
        writes=_STATE_W + ("qacc_warmstart",), compute=compute, opt={"integrator": integrator},
        note="The integrator is chosen by the model options: mjm.opt.integrator is set to this segment's value "
             "before put_model. The input is the complete data after mj_forward; qpos / qvel / act / time are "
             "both inputs and outputs.",
    )


def _solver(name, title, solver):
    return Segment(
        name=name, title=title, before="mj_forward (everything up to mj_fwdAcceleration comes from MuJoCo)",
        calls="mj_fwdConstraint; the reference answer is Newton converged to 1e-12",
        reads=("M", "qfrc_smooth", "qacc_smooth", "qacc_warmstart", "contact_*", "efc_*"),
        writes=("qacc", "qfrc_constraint"), compute=_call("mj_fwdConstraint"),
        scrub=("qacc", "qfrc_constraint", "efc_force"), rows="all", row_fields=("force",),
        applies=lambda mjm: mjm.nv > 0, opt={"solver": solver}, ref_opt=REFERENCE_SOLVER,
        variants=SOLVER_POINTS, special="solver",
        note="Both operating points are compared: validation (tolerance 1e-8, at most 100 iterations) and training "
             "(a fixed 8 iterations, tolerance 0). mjm.opt.solver / tolerance / iterations are set before "
             "put_model, and at both operating points mjDSBL_ISLAND is added to opt.disableflags (on both sides): "
             "MuJoCo by default solves each constraint island separately, the engine solves each environment as "
             "one problem. Besides comparing qfrc_constraint and efc_force with the converged Newton, MuJoCo's "
             "cost function gives, in float64, the cost of the engine's answer (solver_cost) and its scaled "
             "gradient norm (solver_grad). "
             "Environments that MuJoCo without islands converges within 100 iterations at validation: qacc is "
             "compared element by element with the converged Newton, and cost and gradient must not be worse "
             "than those of MuJoCo's same solver with the same settings. "
             "Every training environment, and the validation environments MuJoCo itself does not converge in 100 "
             "iterations, are assessed by budget: solver_cost compares the decrease of the cost -- "
             "from the start (the cheaper of the warm start and qacc_smooth) to the cost MuJoCo without islands "
             "reaches in the same number of iterations; the part the engine falls short, divided by the cost "
             "difference between the start and the converged solution; "
             "solver_grad is compared with MuJoCo without islands in float64 (float32 compares the cost only); "
             "qacc is not compared element by element.",
    )


def _build():
    S = {}

    def add(seg):
        S[seg.name] = seg

    add(Segment(
        "kinematics", "Forward kinematics: poses", "(state) qpos, mocap_*", "mj_kinematics",
        reads=("qpos", "mocap_pos", "mocap_quat"), writes=_KIN_W, compute=_call("mj_kinematics"),
        scrub=_KIN_W, applies=lambda mjm: mjm.nbody > 1,
        note="xmat and the other 3x3 matrices are flattened row by row into 9 numbers; (..., 3, 3) is accepted too.",
    ))
    add(Segment(
        "com_pos", "Centres of mass, spatial inertias, motion subspaces", "mj_kinematics", "mj_comPos",
        reads=("xpos", "xipos", "ximat", "xanchor", "xaxis"), writes=("subtree_com", "cinert", "cdof"),
        compute=_call("mj_comPos"), scrub=("subtree_com", "cinert", "cdof"), applies=lambda mjm: mjm.nv > 0,
    ))
    add(Segment(
        "camlight", "Camera and light poses", "mj_kinematics, mj_comPos", "mj_camlight",
        reads=("xpos", "xmat", "subtree_com"), writes=("cam_xpos", "cam_xmat", "light_xpos", "light_xdir"),
        compute=_call("mj_camlight"), scrub=("cam_xpos", "cam_xmat", "light_xpos", "light_xdir"),
        applies=lambda mjm: mjm.ncam + mjm.nlight > 0,
    ))
    add(Segment(
        "tendon", "Tendon lengths, Jacobian and the spatial path of this call", "mj_kinematics, mj_comPos",
        "mj_tendon",
        reads=("qpos", "site_xpos", "geom_xpos", "geom_xmat"), writes=("ten_length", "ten_J") + PATH_FIELDS,
        compute=_call("mj_tendon"), scrub=("ten_length", "ten_J") + PATH_FIELDS, applies=lambda mjm: mjm.ntendon > 0,
        declared_only=PATH_FIELDS,
        note="ten_J is sparse in MjData; it is expanded to (ntendon, nv) with mju_sparse2dense before the comparison. "
             "The four path fields ten_wrapadr, ten_wrapnum, wrap_obj, wrap_xpos (rewritten by every mj_tendon "
             "call) are compared only when the BINDING.writes of the engine's tendon static role declares them, "
             "each one that it declares. Shapes: (nenv, ntendon) for the two integer fields, "
             "(nenv, nwrap, 2) integer, (nenv, nwrap, 6); (nenv, 2*nwrap) and (nenv, 2*nwrap, 3) are accepted "
             "for the last two. "
             "wrap_obj / wrap_xpos are compared only at the points C wrote: "
             "[ten_wrapadr[i], ten_wrapadr[i] + ten_wrapnum[i]) of tendon i; "
             "the rest is memory C did not write and is not compared (NaN included). wrap_obj: -1 site, -2 pulley "
             "(wrap_xpos of that point is 0), "
             ">= 0 the id of the wrapping geom (written for both tangent points). Integer fields must be identical. "
             "At float32 / kernel every tangent point gets TANGENT_Q x metrics.tangent_allow on top of the table "
             "(a tangent point next to a point close to the wrapping surface is a cancellation). "
             "On a kernel device only the path fields listed in the KERNEL_WRITES of the tendon static role "
             "(when it has one) are compared.",
    ))
    add(Segment(
        "crb", "Composite rigid-body inertias and the mass matrix", "mj_kinematics, mj_comPos, mj_tendon",
        "mj_makeM (mj_crb plus the tendon-armature term)",
        reads=("cinert", "cdof", "ten_J"), writes=("crb", "M"), compute=_call("mj_makeM"), scrub=("crb", "M"),
        applies=lambda mjm: mjm.nv > 0,
        note="M is a sparse lower triangle in MjData; it is expanded to the symmetric (nv, nv) matrix with "
             "mj_fullM before the comparison.",
    ))
    fac = dict(
        before="mj_makeM; qfrc_smooth takes its value from mj_forward", calls="mj_factorM, mj_solveM(qfrc_smooth)",
        reads=("M", "qfrc_smooth"), writes=("qacc_smooth",), compute=_factor_solve,
        scrub=("qLD", "qLDiagInv", "qacc_smooth"), applies=lambda mjm: mjm.nv > 0,
        chain=("factor_m", "solve_m"), special="factor",
        note="How the factor is stored is the engine's own business (MuJoCo: L'DL; MJX when dense: Cholesky), so "
             "qLD is not compared directly. "
             "The engine runs factor_m and then solve_m to solve M x = qfrc_smooth; x (qacc_smooth) is compared, "
             "and the backward error solve_m_residual = |M x - b| / (|M| |x| + |b|) is computed in float64. "
             "factor_m and solve_m are two names of the same comparison.",
    )
    add(Segment("factor_m", "Mass-matrix factorisation", **fac))
    add(Segment("solve_m", "Solve M x = b with the factor", **fac))
    add(Segment(
        "velocity", "Tendon and actuator velocities (see the note)", "mj_fwdPosition",
        "the first two lines of mj_fwdVelocity: ten_velocity = ten_J qvel, actuator_velocity = actuator_moment qvel",
        reads=("qvel", "ten_J", "actuator_moment"), writes=("ten_velocity", "actuator_velocity"),
        compute=_velocity, scrub=("ten_velocity", "actuator_velocity"),
        applies=lambda mjm: mjm.ntendon + mjm.nu > 0 and mjm.nv > 0,
        note="The step's segment list does not say which segment computes these two quantities, so they are a "
             "segment of their own here.",
    ))
    add(Segment(
        "com_vel", "Spatial velocities of the bodies", "mj_fwdPosition", "mj_comVel",
        reads=("qvel", "cdof", "xpos", "subtree_com"), writes=("cvel", "cdof_dot"), compute=_call("mj_comVel"),
        scrub=("cvel", "cdof_dot"), applies=lambda mjm: mjm.nv > 0,
    ))
    add(Segment(
        "subtree_vel", "Subtree linear velocities and angular momenta", "mj_fwdPosition, mj_comVel", "mj_subtreeVel",
        reads=("cvel", "xipos", "ximat", "subtree_com"), writes=("subtree_linvel", "subtree_angmom"),
        compute=_call("mj_subtreeVel"), scrub=("subtree_linvel", "subtree_angmom"), applies=lambda mjm: mjm.nv > 0,
    ))
    add(Segment(
        "rne", "Bias forces (Coriolis, centrifugal, gravity)", "mj_fwdPosition, mj_comVel", "mj_rne(flg_acc=0)",
        reads=("qvel", "cinert", "cdof", "cdof_dot", "cvel"), writes=("qfrc_bias",), compute=_rne,
        scrub=("qfrc_bias",), applies=lambda mjm: mjm.nv > 0,
        note="Only the result of mj_rne itself is compared. On a model with tendon armature MuJoCo later adds one "
             "more term to qfrc_bias (mj_tendonBias); that term is compared only in the composite segment forward.",
    ))
    add(Segment(
        "passive", "Passive forces: springs, dampers, gravity compensation, fluid", "mj_fwdPosition, mj_comVel",
        "mj_passive",
        reads=("qpos", "qvel", "ten_length", "ten_velocity", "ten_J", "xipos", "ximat", "cvel", "subtree_com"),
        writes=("qfrc_spring", "qfrc_damper", "qfrc_gravcomp", "qfrc_fluid", "qfrc_passive"),
        compute=_call("mj_passive"),
        scrub=("qfrc_spring", "qfrc_damper", "qfrc_gravcomp", "qfrc_fluid", "qfrc_passive"),
        applies=lambda mjm: mjm.nv > 0,
    ))
    add(Segment(
        "tendon_bias", "The term tendon armature adds to the bias forces",
        "mj_fwdPosition, mj_comVel; qfrc_bias takes the result of mj_rne",
        "mj_fwdVelocity (qfrc_bias when it returns)",
        reads=("qfrc_bias", "qvel", "ten_J", "cvel", "cdof", "cdof_dot", "site_xpos", "subtree_com"),
        writes=("qfrc_bias",), compute=_call("mj_fwdVelocity"), scrub_fn=_tendon_bias_input,
        applies=lambda mjm: mjm.ntendon > 0 and bool((mjm.tendon_armature > 0).any()),
        note="qfrc_bias in the input is the result of mj_rne(flg_acc=0); the output is qfrc_bias when "
             "mj_fwdVelocity returns. "
             "Applies only to models with tendon armature (> 0): armature.xml of the tendon model set.",
    ))
    add(Segment(
        "passive_gravcomp", "Gravity compensation among the passive forces", "mj_fwdPosition, mj_comVel",
        "mj_passive (only qfrc_gravcomp is compared)",
        reads=("qpos", "xipos", "subtree_com", "cdof"), writes=("qfrc_gravcomp",), compute=_call("mj_passive"),
        scrub=("qfrc_gravcomp",), applies=lambda mjm: mjm.nv > 0 and bool((mjm.body_gravcomp > 0).any()),
        note="The same comparison as passive, restricted to qfrc_gravcomp. Applies only to models with gravcomp: "
             "pendula.",
    ))
    add(Segment(
        "transmission", "Actuator lengths and moment arms", "mj_fwdPosition (up to mj_projectConstraint)",
        "mj_transmission",
        reads=("qpos", "ten_length", "ten_J", "site_xpos", "site_xmat", "xpos", "xquat"),
        writes=("actuator_length", "actuator_moment"), compute=_call("mj_transmission"),
        scrub=("actuator_length", "actuator_moment"), applies=lambda mjm: mjm.nu > 0,
        note="actuator_moment is sparse in MjData; it is expanded to (nu, nv) before the comparison.",
    ))
    add(Segment(
        "actuation", "Actuator forces and activation derivatives", "mj_fwdPosition, mj_fwdVelocity",
        "mj_fwdActuation",
        reads=("ctrl", "act", "actuator_length", "actuator_velocity", "actuator_moment", "qfrc_gravcomp"),
        writes=("act_dot", "actuator_force", "qfrc_actuator"), compute=_call("mj_fwdActuation"),
        scrub=("act_dot", "actuator_force", "qfrc_actuator"), applies=lambda mjm: mjm.nu > 0,
    ))
    add(Segment(
        "acceleration", "Unconstrained acceleration", "mj_fwdPosition, mj_fwdVelocity, mj_fwdActuation",
        "mj_fwdAcceleration",
        reads=("qfrc_passive", "qfrc_bias", "qfrc_applied", "qfrc_actuator", "xfrc_applied", "xipos", "M"),
        writes=("qfrc_smooth", "qacc_smooth"), compute=_call("mj_fwdAcceleration"),
        scrub=("qfrc_smooth", "qacc_smooth"), applies=lambda mjm: mjm.nv > 0,
    ))
    add(Segment(
        "broadphase", "Broad phase: which geom pairs go to the narrow phase", "mj_kinematics",
        "mj_collision (only which geom pairs it kept)",
        reads=("geom_xpos", "geom_xmat"), compute=_broadphase, scrub=("contact",), applies=_has_collide,
        special="broadphase",
        note="MuJoCo has no such field. The engine returns broadphase_geom (nenv, npair, 2): the geom pairs kept, "
             "empty slots -1. "
             "The check is that nothing is missed: the geom pair of every MuJoCo contact must be in it; extra "
             "pairs are fine, one missing pair fails.",
    ))
    add(Segment(
        "contact_assemble", "Contact assembly: every colliding pair packed into fixed slots", "mj_kinematics",
        "mj_collision",
        reads=("geom_xpos", "geom_xmat"), compute=_call("mj_collision"), scrub=("contact", "contact_params"),
        contact="all", contact_params=True, applies=_has_collide,
        note="Contacts are compared as a set: grouped by (geom1, geom2), paired by position inside a group; slot "
             "order and empty slots are ignored. "
             "A contact whose dist is within the tolerance of includemargin may be present on either side or on "
             "both. "
             "box-box and pairs with a mesh are compared as a contact patch (deepest penetration, normal, the "
             "engine's points inside MuJoCo's patch), not point by point.",
    ))
    add(Segment(
        "constraint_assemble", "Constraint assembly: every constraint row", "mj_fwdPosition up to mj_collision; qvel",
        "mj_makeConstraint, mj_projectConstraint, mj_referenceConstraint",
        reads=_CONTACT_R + ("qpos", "qvel", "eq_active", "ten_length", "ten_J", "xpos", "xmat", "M", "cdof",
                            "subtree_com"),
        compute=_constraint, scrub=_EFC_SCRUB, rows="all",
        row_fields=("J", "pos", "margin", "frictionloss", "D", "aref"),
        applies=lambda mjm: mjm.nv > 0,
        note="Rows are paired by (efc_type, efc_id, index of the row inside its constraint), not by position. "
             "efc_id of a contact row is the engine's contact slot; "
             "the contact matching translates it to MuJoCo's contact number. A limit or contact row whose efc_pos "
             "is within the tolerance of efc_margin may be present on either side or on both.",
    ))
    add(_solver("solve_cg", "Constraint solve: conjugate gradient", SOLVER_CG))
    add(_solver("solve_newton", "Constraint solve: Newton", SOLVER_NEWTON))
    add(Segment(
        "rne_postconstraint", "Body accelerations and forces after the constraint solve", "mj_forward",
        "mj_rnePostConstraint",
        # reads were measured by perturbing each mjData field on every shipped model: qvel
        # (cdof_dot.qvel in cacc), xpos/xquat/xmat (equality weld/connect forces), the tendon force path
        # (ten_J, ten_length, ten_velocity, wrap_xpos, site_xpos, actuator_force)
        reads=("qacc", "qvel", "xfrc_applied", "cinert", "cvel", "cdof", "cdof_dot", "contact_*", "efc_*", "efc_force",
               "subtree_com", "xipos", "xpos", "xquat", "xmat", "site_xpos", "wrap_xpos", "ten_J", "ten_length",
               "ten_velocity", "ten_wrapadr", "ten_wrapnum", "wrap_obj", "actuator_force"),
        writes=("cacc", "cfrc_int", "cfrc_ext"), compute=_call("mj_rnePostConstraint"),
        scrub=("cacc", "cfrc_int", "cfrc_ext"), applies=lambda mjm: mjm.nv > 0,
    ))
    add(_integrator("integrate_euler", "Integration: semi-implicit Euler", "mj_Euler", _call("mj_Euler"), INT_EULER))
    add(_integrator("integrate_implicit", "Integration: implicitfast", "mj_implicit (integrator = implicitfast)",
                    _call("mj_implicit"), INT_IMPLICITFAST))
    add(dataclasses.replace(
        _integrator("integrate_rk4", "Integration: fourth-order Runge-Kutta", "mj_RungeKutta(N=4)", _rk4, INT_RK4),
        opt={"integrator": INT_RK4, **SOLVER_POINTS["validation"]}, ref_opt=REFERENCE_SOLVER,
        writes=_STATE_W,
    ))
    add(_sensor_segment("sensor_pos", "Sensors: position stage (the two families in order)"))
    add(_sensor_segment("sensor_vel", "Sensors: velocity stage (the two families in order)"))
    add(_sensor_segment("sensor_acc", "Sensors: acceleration stage (the two families in order)"))
    add(_sensor_segment("sensor_pos_scalar", "Sensors: position stage, scalar family"))
    add(_sensor_segment("sensor_pos_frame", "Sensors: position stage, frame family"))
    add(_sensor_segment("sensor_vel_scalar", "Sensors: velocity stage, scalar family"))
    add(_sensor_segment("sensor_vel_frame", "Sensors: velocity stage, frame family"))
    add(_sensor_segment("sensor_acc_scalar", "Sensors: acceleration stage, scalar family"))
    add(_sensor_segment("sensor_acc_frame", "Sensors: acceleration stage, frame family"))
    add(_sensor_segment("sensor_contact",
                        "Sensors: acceleration stage, contact-sensor family (no shipped model has a contact sensor yet)"))
    add(Segment(
        "ray", "Ray intersection", "mj_kinematics", "mj_ray (once per ray)",
        reads=("geom_xpos", "geom_xmat", "ray_pnt", "ray_vec"), writes=("ray_dist", "ray_geomid"), compute=_ray,
        applies=lambda mjm: mjm.ngeom > 0, extra_inputs=_ray_inputs, special="ray",
        note="The inputs ray_pnt, ray_vec (nenv, nray, 3) are not MjData fields: they are written into Data with "
             "dataclasses.replace, so Data must have these two fields. "
             "Outputs: ray_dist (nenv, nray) (-1 for a miss) and ray_geomid (-1 for a miss). "
             "flg_static=1, no body excluded, no groups. Only rays with a stable answer are used (moving them by "
             "1e-4 does not change the geom).",
    ))
    add(Segment(
        "raster", "Camera image: depth and geom id", "mj_kinematics, mj_camlight",
        "one mj_ray through each pixel centre (the reference answer is the geometric definition, not an OpenGL "
        "rendering)",
        reads=("geom_xpos", "geom_xmat", "cam_xpos", "cam_xmat"), writes=("raster_depth", "raster_geomid"),
        compute=_raster, applies=lambda mjm: mjm.ncam > 0 and mjm.ngeom > 0, special="raster",
        note=f"Resolution {RASTER_HW[0]}x{RASTER_HW[1]} (rows x columns), written into mjm.cam_resolution. "
             "raster_depth (nenv, ncam, H, W) is the depth along the camera's -Z, -1 for a miss; raster_geomid is "
             "the geom id, -1 for a miss. "
             "Pixels whose reference id differs from a neighbour's (silhouette edges) are not compared. Colour is "
             "not compared.",
    ))
    fwd_w = _KIN_W + ("subtree_com", "cinert", "cdof", "M", "cvel", "cdof_dot", "qfrc_bias", "qfrc_passive",
                      "qfrc_actuator", "qfrc_smooth", "qacc_smooth", "qacc", "qfrc_constraint", "act_dot",
                      "sensordata")
    add(Segment(
        "forward", "Composite: the whole forward pass",
        "(state) qpos, qvel, act, ctrl, qfrc_applied, xfrc_applied, mocap_*, time",
        "mj_forward, mj_rnePostConstraint, mj_subtreeVel; the solver's reference answer is the converged Newton",
        reads=("qpos", "qvel", "act", "ctrl", "qfrc_applied", "xfrc_applied", "mocap_pos", "mocap_quat", "time",
               "qacc_warmstart", "eq_active"),
        writes=fwd_w, compute=_forward, contact="all", rows="all", row_fields=("J", "pos", "D", "aref", "force"),
        applies=lambda mjm: mjm.nv > 0, opt=SOLVER_POINTS["validation"], ref_opt=REFERENCE_SOLVER,
        composite="forward", state_only=True, index=_carded_sensors,
        note="Runs through run_plan(m, d, device=..., nstep=0): derived quantities only, no integration. The input "
             "carries the state only; every derived field is zero. "
             "The solver is the one the model selects, at the validation operating point, with islands off on both "
             "sides (mjDSBL_ISLAND). "
             "sensordata is compared only for the sensor types that have a family (those the sensor families "
             "list); RANGEFINDER and TOUCH are not compared.",
    ))
    add(Segment(
        "step", "Composite: one whole step (with --steps N, N free-running steps, N <= 20)", "(state) as forward",
        "mj_step x N; the solver's reference answer is the converged Newton",
        reads=("qpos", "qvel", "act", "ctrl", "qfrc_applied", "xfrc_applied", "mocap_pos", "mocap_quat", "time",
               "qacc_warmstart", "eq_active"),
        writes=_STATE_W, compute=_step, applies=lambda mjm: mjm.nv > 0, opt=SOLVER_POINTS["validation"],
        ref_opt=REFERENCE_SOLVER, composite="step", state_only=True,
        note="Runs through run_plan(m, d, device=..., nstep=N). N = 1 is a single step from MuJoCo's state; N > 1 "
             "runs free, MuJoCo's state is not fed back in between. "
             "ctrl and the applied forces stay constant over the N steps. Solver operating point as in forward: "
             "validation, islands off on both sides (mjDSBL_ISLAND).",
    ))
    add(Segment(
        "inverse", "Inverse dynamics", "mj_forward", "mj_inverse",
        reads=("qpos", "qvel", "qacc", "act", "ctrl", "(every field after mj_forward)"), writes=("qfrc_inverse",),
        compute=_inverse, scrub=("qfrc_inverse",), applies=lambda mjm: mjm.nv > 0,
        note="The input is the complete data after mj_forward (qacc is what MuJoCo solved with the model's own "
             "solver options); qfrc_inverse after mj_inverse is compared.",
    ))
    smooth = {"disableflags": "+CONSTRAINT"}
    fwd_s = tuple(f for f in fwd_w if f != "qfrc_constraint")
    add(Segment(
        "forward_smooth", "Composite: forward without constraints", "(state) as forward",
        "mj_forward, mj_rnePostConstraint, mj_subtreeVel, "
        "with mjDSBL_CONSTRAINT added to the model options",
        reads=SEGMENTS_FORWARD_READS, writes=fwd_s, compute=_forward, applies=lambda mjm: mjm.nv > 0, opt=smooth,
        composite="forward", state_only=True, index=_carded_sensors,
        note="Like forward it runs through run_plan(nstep=0), but mjDSBL_CONSTRAINT is added to "
             "mjm.opt.disableflags before put_model "
             "(for the engine and for the reference): no contacts, no constraint rows, no solver, "
             "qacc = qacc_smooth.",
    ))
    add(Segment(
        "step_smooth", "Composite: one whole step without constraints (with --steps N, N free-running steps)",
        "(state) as forward",
        "mj_step x N, with mjDSBL_CONSTRAINT added to the model options",
        reads=SEGMENTS_FORWARD_READS, writes=_STATE_W, compute=_step, applies=lambda mjm: mjm.nv > 0, opt=smooth,
        composite="step", state_only=True,
        note="Like step it runs through run_plan(nstep=N), with mjDSBL_CONSTRAINT added to the model options (on "
             "both sides).",
    ))
    return S


SEGMENTS = _build()
CANONICAL = tuple(SEGMENTS)  # the fixed-name segments; narrowphase_* and constraint_* are made on demand


def get(name):
    """Segment by name.  `narrowphase_<a>_<b>` and `constraint_<family>` are generated."""
    if name in SEGMENTS:
        return SEGMENTS[name]
    if name.startswith("narrowphase_"):
        fam = name[len("narrowphase_"):]
        pairs = family_pairs(fam)
        bad = [p for p in (pairs or ()) if p in UNSUPPORTED_PAIRS or p[::-1] in UNSUPPORTED_PAIRS]
        if pairs is not None and len(bad) == len(pairs):
            raise mjref.MissingPiece(f"There is no segment {name}: MJX has no collision function for this pair of "
                                     "shapes and the engine does not implement it either. "
                                     f"Available pairs: {', '.join(ELEMENTARY_PAIRS + PAIR_FAMILIES)}")

        def applies(mjm, pairs=pairs):
            if not _has_collide(mjm):
                return False
            types = {mjref.GEOM[int(t)] for t in mjm.geom_type}
            return any(a in types and b in types for a, b in pairs)

        return Segment(
            name, f"Narrow phase: {fam.replace('_', ' against ')}", "mj_kinematics",
            "mj_collision (only the contacts of this family of geom pairs)", reads=("geom_xpos", "geom_xmat"),
            compute=_call("mj_collision"), scrub=("contact",), contact=fam, applies=applies,
            note="Only the contacts of this family of geom pairs are compared, in the same way as contact_assemble. "
                 "A segment whose BINDING.writes holds candidate slots only (cand_dist, cand_pos, cand_frame, no "
                 "contact_*): the comparison decodes them with the compaction rule "
                 "(slot s is a contact when cand_dist < includemargin; geom pair and condim are those of the slot "
                 "in the engine's contact_params table; "
                 "no cap, pair_hit is not used) and then compares with MuJoCo; a kernel is compared with its NumPy "
                 "reference slot by slot on the three candidate fields (runner.decode_candidates). "
                 "In an environment whose random state has no contact of this family, one free body is given a "
                 "random orientation and moved until the pair overlaps by 0.1 to 3 mm "
                 "(only qpos of that body's free joint changes; everything else is derived by MuJoCo as usual).",
        )
    if name.startswith("constraint_"):
        fam = name[len("constraint_"):]
        if fam not in ROW_FAMILIES:
            raise mjref.MissingPiece(f"Unknown constraint-row family {fam!r}. Available: {', '.join(ROW_FAMILIES)}")
        return Segment(
            name, f"Constraint rows: {fam}", "mj_fwdPosition up to mj_collision",
            "mj_makeConstraint (only the rows of this family)",
            reads=_CONTACT_R + ("qpos", "eq_active", "ten_length", "ten_J", "xpos", "xmat", "cdof", "subtree_com"),
            compute=_constraint, scrub=_EFC_SCRUB, rows=fam, row_fields=("J", "pos", "margin", "frictionloss"),
            applies=lambda mjm: mjm.nv > 0,
            note="Only the rows of this family are compared; pairing as in constraint_assemble.",
        )
    raise mjref.MissingPiece(
        f"There is no segment called {name!r}. Fixed segments: {', '.join(CANONICAL)}; "
        "also narrowphase_<shape>_<shape> and constraint_<row family>."
    )


# Tolerance-only variant, no cases of its own: MuJoCo's legacy collision path, which a model takes when it
# disables nativeccd (mjDSBL_NATIVECCD) -- libccd's MPR instead of GJK / EPA.  'narrowphase_<pair>@mpr' holds only
# what differs there (contact_dist on the curved iterative pairs); every other field falls back to the
# plain key (metrics.Tolerances).  A test on such a model asks for it: tolerance_key(seg, mjm=model),
# or the key spelt out.
MPR = "mpr"


def legacy_ccd(name, mjm):
    """True when MuJoCo collides this narrow-phase segment by libccd's MPR: the model disables nativeccd."""
    import mujoco

    return name.startswith("narrowphase_") and bool(int(mjm.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD))


def tolerance_key(seg, variant=None, steps=None, mjm=None):
    """Key of a segment in the tolerance table: its name, plus '@<variant>' or '@mpr' (legacy collision path)."""
    key = seg.name
    if variant:
        key += "@" + variant
    elif mjm is not None and legacy_ccd(seg.name, mjm):
        key += "@" + MPR
    return key


# Pairs MJX (and so the engine) has a collision function for.  Other pairs are not segments.
ELEMENTARY_PAIRS = (
    "plane_sphere", "plane_capsule", "plane_ellipsoid", "plane_cylinder", "plane_box", "plane_mesh",
    "hfield_sphere", "hfield_capsule", "hfield_box", "hfield_mesh",
    "sphere_sphere", "sphere_capsule", "sphere_ellipsoid", "sphere_cylinder", "sphere_box", "sphere_mesh",
    "capsule_capsule", "capsule_ellipsoid", "capsule_cylinder", "capsule_box", "capsule_mesh",
    "ellipsoid_ellipsoid", "ellipsoid_cylinder", "cylinder_cylinder", "box_box", "box_mesh", "mesh_mesh",
)
PAIR_FAMILIES = ("plane_convex", "hfield_convex", "sphere_convex", "capsule_convex", "convex_convex")
UNSUPPORTED_PAIRS = frozenset({("ellipsoid", "box"), ("ellipsoid", "mesh"), ("cylinder", "box"), ("cylinder", "mesh"),
                               ("plane", "plane"), ("plane", "hfield"), ("hfield", "hfield"),
                               ("hfield", "ellipsoid"), ("hfield", "cylinder")})


def all_public_names():
    """Every segment name a test may use (fixed ones, the pair segments and families, the row families)."""
    names = list(CANONICAL)
    names += [f"narrowphase_{p}" for p in ELEMENTARY_PAIRS + PAIR_FAMILIES]
    names += [f"constraint_{f}" for f in ROW_FAMILIES]
    return names


# The per-contact 6-D contact force decoded from the solver's rows (metrics.check_contact_force).
# mj_contactForce adds and subtracts row forces: the normal is the sum of the 2(dim - 1) pyramid rows minus
# adhesion, tangent k is (r[2k-2] - r[2k-1]) mu[k-1]; elliptic and frictionless cones copy the rows.
# Two large rows cancel in a tangent, so each component's error is scaled by S, the sum of the magnitudes it adds
# (metrics.contact_force_terms), and must be <= CFORCE_Q[level] x eps of the level.  Measured with honest decoders
# (rows, friction, adhesion rounded first; C's order, reversed, pairwise, wide accumulation, r0 mu - r1 mu, rows
# dithered by one rounding) on every contact of the solver cases, both cones.
# Q = 8 x the largest error seen, rounded up.  kernel = float32 (against C it is one more float32 decoder).
CFORCE_Q = {"float64": 16.0, "float32": 16.0, "kernel": 16.0}
# Heightfield pairs and the detection-boundary rule: BOUNDARY_K["gjk"] came from boundary32.py's GJK sweep, which
# has no heightfield pair.  The six heightfield pairs were measured separately (C's order, origin subtracted first,
# in the heightfield's frame, inputs moved by one rounding; seeds 91, 92, 6000 poses a pair): 12801 flips, the
# farthest 53.8 eps32 L (hfield_box; hfield_capsule 0.93), all excused by the rule as it stands, so no new
# constant.  Local validity bits (one record per prism before filtering): metrics.boundary_bit.
