"""Comparison of the engine with MuJoCo 4.1.0: reference states, segment table, field checks and tolerances.

Modules written with this package: ``mjref`` (MuJoCo side and the call guard), ``segments`` (what each segment
of the step is in MuJoCo's terms), ``runner`` (build a case, run it, compare it), ``adapters`` (the engine and
MuJoCo behind one interface), ``props`` (conservation and consistency properties) and ``compare`` (command
line). The other modules of this folder hold the scaled errors, the contact and row matching, the tolerance
table, the kernel-against-reference comparison and the float32 replays of MuJoCo's solver and convex collision.

Importing ``mjref`` (directly or through any other module here) wraps MuJoCo's functions with a guard; see
``mjref.install_guard``. The tolerance tables in ``tests/assets`` were measured against MuJoCo 4.1.0.
"""
