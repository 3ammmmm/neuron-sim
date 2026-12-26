"""Shared Cholesky regularization scalar; the column schedule is simply range(n).

Reference: MuJoCo 4.1.0 engine_solver.c, FactorizeHessian. No topology or
model-specific index tables are needed for dense, fixed-size factorization.
"""

MIN_DIAGONAL = 1e-15
