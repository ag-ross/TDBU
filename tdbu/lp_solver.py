"""Dense two-phase revised simplex (pure numpy)."""
import numpy as np


class LPResult:
    def __init__(self, x, surplus, obj, y, basis, n_struct, n_iter):
        self.x = x                    # structural solution
        self.surplus = surplus        # surplus of >= rows (>= 0)
        self.obj = obj
        self.y = y                    # duals (rows ordered as input: ge then eq)
        self.basis = basis            # column indices into [A | -I_ge]
        self.n_struct = n_struct
        self.n_iter = n_iter


def solve_lp(c, A_ge, b_ge, A_eq, b_eq, tol=1e-9, max_iter=20000):
    m1, n = A_ge.shape
    m2 = A_eq.shape[0]
    m = m1 + m2
    # equality form: [A_ge | -I; A_eq | 0] [x; s] = [b_ge; b_eq],  x,s >= 0
    A = np.zeros((m, n + m1))
    A[:m1, :n] = A_ge
    A[m1:, :n] = A_eq
    A[:m1, n:] = -np.eye(m1)
    b = np.concatenate([b_ge, b_eq]).astype(float)
    cost = np.concatenate([np.asarray(c, dtype=float), np.zeros(m1)])

    # make b >= 0
    neg = b < 0
    A[neg, :] *= -1.0
    b[neg] *= -1.0

    ntot = n + m1
    # phase 1: artificial basis
    basis = list(range(ntot, ntot + m))
    A1 = np.hstack([A, np.eye(m)])
    c1 = np.concatenate([np.zeros(ntot), np.ones(m)])
    basis, n_it1, status = _simplex_core(A1, b, c1, basis, tol, max_iter)
    if status != 0:
        raise RuntimeError("phase-1 simplex failed")
    Binv = np.linalg.inv(A1[:, basis])
    xb = Binv @ b
    if float(c1[basis] @ xb) > 1e-6:
        raise RuntimeError("LP infeasible")
    # drive remaining artificials out; replacement must not already be basic
    for k in range(m):
        if basis[k] >= ntot:
            row = Binv[k, :] @ A1[:, :ntot]
            in_basis = set(basis)
            order = np.argsort(-np.abs(row))
            for j in order:
                j = int(j)
                if j not in in_basis and abs(row[j]) > 1e-9:
                    basis[k] = j
                    Binv = np.linalg.inv(A1[:, basis])
                    break

    if any(j >= ntot for j in basis):
        # refuse rather than contaminate the duals (which feed the cut values) with a big-M cost
        raise RuntimeError("redundant constraint rows: artificial variable "
                           "stuck in the basis")

    # phase 2 (artificials barred from entering via +inf-like cost screen)
    c2 = np.concatenate([cost, np.full(m, np.inf)])
    basis, n_it2, status = _simplex_core(A1, b, c2, basis, tol, max_iter,
                                         allowed=ntot)
    if status == 1:
        raise RuntimeError("LP unbounded")
    if status != 0:
        raise RuntimeError("phase-2 simplex failed")

    Binv = np.linalg.inv(A1[:, basis])
    xb = Binv @ b
    full = np.zeros(ntot + m)
    for k, j in enumerate(basis):
        full[j] = xb[k]
    x = full[:n]
    surplus = full[n:n + m1]
    obj = float(cost @ full[:ntot])
    cb = np.array([cost[j] if j < ntot else 0.0 for j in basis])
    y = cb @ Binv
    # undo row negations in duals
    y = np.where(neg, -y, y)
    basis_out = [j for j in basis if j < ntot]
    return LPResult(x, surplus, obj, y, basis_out, n, n_it1 + n_it2)


def _simplex_core(A, b, c, basis, tol, max_iter, allowed=None):
    """Revised primal simplex; status 0 optimal, 1 unbounded, 2 iteration limit."""
    m, ntot = A.shape
    ncand = ntot if allowed is None else allowed
    basis = list(basis)
    Binv = np.linalg.inv(A[:, basis])
    cb = np.array([c[j] if np.isfinite(c[j]) else 0.0 for j in basis])
    n_iter = 0
    # Dantzig rule until this threshold, then Bland's rule (provably terminates) takes over
    bland_after = 5000
    while n_iter < max_iter:
        n_iter += 1
        xb = Binv @ b
        y = cb @ Binv
        rc = c[:ncand] - y @ A[:, :ncand]
        rc[[j for j in basis if j < ncand]] = 0.0
        if n_iter < bland_after:
            j = int(np.argmin(rc))
            if rc[j] >= -tol:
                return basis, n_iter, 0
        else:                                   # Bland's rule (anti-cycling)
            cand = np.nonzero(rc < -tol)[0]
            if cand.size == 0:
                return basis, n_iter, 0
            j = int(cand[0])
        d = Binv @ A[:, j]
        pos = d > tol
        if not np.any(pos):
            return basis, n_iter, 1
        ratios = np.full(m, np.inf)
        ratios[pos] = xb[pos] / d[pos]
        rmin = ratios.min()
        # tie-break: lowest basis index leaves (helps against cycling)
        ties = np.nonzero(ratios <= rmin + 1e-12)[0]
        k = int(ties[np.argmin([basis[t] for t in ties])])
        # rank-1 update of Binv (product form, O(m^2))
        basis[k] = j
        cb[k] = c[j]
        rk = Binv[k, :] / d[k]
        Binv -= np.outer(d, rk)
        Binv[k, :] = rk
        if n_iter % 100 == 0:                   # periodic refactorisation
            Binv = np.linalg.inv(A[:, basis])
    return basis, n_iter, 2
