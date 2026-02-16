#from scipy.optimize import linprog

# def tighten_bounds_by_feasibility(A, b, lb, ub, tol=1e-9, verbose=True, method="highs"):
#     """
#     Tighten per-variable bounds by solving LPs:
#       x_i_min = min x_i  s.t. A x <= b, lb <= x <= ub
#       x_i_max = max x_i  s.t. A x <= b, lb <= x <= ub

#     This is safe: it does not remove any feasible points (it computes implied bounds).

#     Parameters
#     ----------
#     A : array_like, shape (m, n)
#         Inequality constraint matrix.
#     b : array_like, shape (m,)
#         RHS vector.
#     lb, ub : array_like (length n) or scalar
#         Current bounds. Scalars apply to all variables.
#     tol : float
#         Tolerance for cleanup / "fixed" detection.
#     verbose : bool
#         Print diagnostics.
#     method : str
#         linprog method (default "highs").

#     Returns
#     -------
#     lb_new, ub_new : np.ndarray shape (n,)
#         Tightened bounds.
#     mins, maxs : np.ndarray shape (n,)
#         LP-implied minima/maxima for each variable.
#     spans : np.ndarray shape (n,)
#         ub_new - lb_new
#     feasible : bool
#         False if original domain is infeasible (then mins/maxs/spans are None).
#     """
#     A = np.asarray(A, dtype=float)
#     b = np.asarray(b, dtype=float)

#     if A.ndim != 2:
#         raise ValueError("A must be a 2D array with shape (m, n)")
#     m, n = A.shape

#     if b.ndim != 1 or b.shape[0] != m:
#         raise ValueError(f"b must be a 1D array of length m={m}")

#     def _to_array(x, name):
#         arr = np.asarray(x, dtype=float)
#         if arr.shape == ():  # scalar
#             return np.full(n, float(arr))
#         arr = arr.reshape(-1)
#         if arr.size != n:
#             raise ValueError(f"{name} must be scalar or length n={n}")
#         return arr

#     lb = _to_array(lb, "lb")
#     ub = _to_array(ub, "ub")

#     if np.any(lb > ub):
#         return lb, ub, None, None, None, False

#     # bounds list for linprog: replace +/-inf with None
#     bounds = []
#     for i in range(n):
#         lo = None if np.isneginf(lb[i]) else float(lb[i])
#         hi = None if np.isposinf(ub[i]) else float(ub[i])
#         bounds.append((lo, hi))

#     # quick feasibility check first (objective 0)
#     r0 = linprog(np.zeros(n), A_ub=A, b_ub=b, bounds=bounds, method=method)
#     if not r0.success:
#         if verbose:
#             print("Domain infeasible:", r0.message)
#         return lb, ub, None, None, None, False

#     mins = np.full(n, np.nan)
#     maxs = np.full(n, np.nan)

#     for i in range(n):
#         c = np.zeros(n, dtype=float)
#         c[i] = 1.0

#         rmin = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method=method)
#         if not rmin.success:
#             raise ValueError(f"min bound LP failed for x[{i}]: {rmin.message}")
#         mins[i] = rmin.x[i]

#         rmax = linprog(-c, A_ub=A, b_ub=b, bounds=bounds, method=method)
#         if not rmax.success:
#             raise ValueError(f"max bound LP failed for x[{i}]: {rmax.message}")
#         maxs[i] = rmax.x[i]

#     # tighten (safe)
#     lb_new = np.maximum(lb, mins)
#     ub_new = np.minimum(ub, maxs)

#     # numerical cleanup
#     lb_new[np.abs(lb_new) < tol] = 0.0
#     ub_new[np.abs(ub_new) < tol] = 0.0

#     spans = ub_new - lb_new

#     if verbose:
#         fixed = np.where(spans <= tol)[0].tolist()
#         # print("Fixed-by-feasibility vars (span <= tol):", fixed)

#     return lb_new, ub_new, mins, maxs, spans, True