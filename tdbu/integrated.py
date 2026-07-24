"""Integrated single-system baseline: stacked Newton on (z, io) (Böhringer-Rutherford style)."""
import numpy as np
from .robust import LinkedEquilibrium, integrated_kkt_residual
from .parametric import basis_validity_interval

GAS, ELE = 0, 1
XD_GAS_IDX, XD_ELE_IDX = 5, 6


def stacked_jacobian(cge, z, io, gp, S):
    """Analytic 23x23 Jacobian of the stacked system at (z, io); cge.io must already hold io."""
    J = np.zeros((23, 23))
    J[:22, :22] = cge._jacobian(z)
    XD, PD = z[5:9], z[1:5]
    J[13 + GAS, 22] = -XD[ELE]                # s (EQMARKETC GAS)
    J[18 + ELE, 22] = PD[GAS] * XD[ELE]       # s (EQPROFIT ELE)
    J[22, XD_GAS_IDX] = -gp / S               # -g'(D) dD/dz
    J[22, XD_ELE_IDX] = -gp / S
    J[22, 22] = 1.0
    return J


class _BasisOracle:
    """g_B(D) and g_B'(D) from the current optimal LP basis; sign test."""

    def __init__(self, lp):
        self.lp = lp
        self.n_lp = 0
        self._sol = None
        self.coef = None        # (a1, b1, a2, b2)

    def refresh(self, d):
        """True LP solve at d (counted), storing basis and rational coeffs."""
        sol = self.lp.solve(d)
        self.n_lp += 1
        self._sol = sol
        u = sol["invB"] @ self.lp.rhs(0.0)
        v = sol["invB"] @ self.lp.rhs_slope()
        pos = {j: sol["ne"] + k for k, j in enumerate(sol["basic_struct"])}

        def coef(j):
            return ((float(u[pos[j]]), float(v[pos[j]]))
                    if j in pos else (0.0, 0.0))

        a1, b1 = coef(self.lp.act_idx[(2020, "GASPOWER")])
        a2, b2 = coef(self.lp.act_idx[(2020, "ELE-DEM")])
        self.coef = (a1, b1, a2, b2)

    def valid(self, d):
        """Paper's sign test: is the stored basis optimal at d?"""
        s = self._sol
        _, ok, _, _ = self.lp.predict(s["invB"], s["ne"],
                                      s["basic_struct"], d)
        return bool(ok)

    def g(self, d):
        a1, b1, a2, b2 = self.coef
        return (a1 + b1 * d) / (a2 + b2 * d)

    def g_prime(self, d):
        a1, b1, a2, b2 = self.coef
        den = a2 + b2 * d
        return (b1 * den - (a1 + b1 * d) * b2) / den ** 2


def solve_integrated(k_shock, l_shock, demand_gain=1.0, io0=None,
                     tol=1e-10, maxit=200):
    """Stacked Newton on (z, io) from a fresh benchmark start."""
    model = LinkedEquilibrium(k_shock, l_shock, demand_gain)
    cge, lp = model.cge, model.lp
    XDZ = cge.XDZ
    S = XDZ[GAS] + XDZ[ELE]

    z = cge._z.copy()
    io = cge.io0[GAS, ELE] if io0 is None else float(io0)
    oracle = _BasisOracle(lp)

    def d_of(zz):
        return (zz[XD_GAS_IDX] + zz[XD_ELE_IDX] - S) / S

    def stacked_residual(zz, io_v):
        cge.io[GAS, ELE] = io_v
        r = np.empty(23)
        r[:22] = cge.residuals(zz)
        r[22] = io_v - oracle.g(d_of(zz))
        return r

    oracle.refresh(d_of(z))
    f = stacked_residual(z, io)
    n_newton = 0
    converged = False
    for _ in range(maxit):
        nf = np.linalg.norm(f, np.inf)
        d = d_of(z)
        if not oracle.valid(d):
            # basis invalid at the current D: re-solve the LP (counted)
            oracle.refresh(d)
            f = stacked_residual(z, io)
            nf = np.linalg.norm(f, np.inf)
        if nf < tol:
            converged = True
            break
        # full analytic Jacobian of the stacked system
        cge.io[GAS, ELE] = io
        Jfull = stacked_jacobian(cge, z, io, oracle.g_prime(d), S)
        try:
            dw = np.linalg.solve(Jfull, -f)
        except np.linalg.LinAlgError:
            dw = np.linalg.lstsq(Jfull, -f, rcond=None)[0]
        n_newton += 1
        # damped step (cge.py style): interior CGE point and a residual decrease
        lam = 1.0
        for _ls in range(40):
            z_try = z + lam * dw[:22]
            io_try = io + lam * dw[22]
            if np.all(z_try > 0):
                f_try = stacked_residual(z_try, io_try)
                if np.linalg.norm(f_try, np.inf) < nf:
                    z, io, f = z_try, io_try, f_try
                    break
            lam *= 0.5
        else:
            raise RuntimeError("integrated Newton line search failed")
    else:
        raise RuntimeError("integrated Newton did not converge")

    # certification: one prediction-free CGE + LP evaluation (counted)
    kkt = integrated_kkt_residual(model, io)
    last = model.last
    # Newton-Kantorovich certificate on the stacked system at (z, io), reusing the active basis
    d_lo, d_hi, _, _ = basis_validity_interval(lp, oracle._sol)
    cge.io[GAS, ELE] = io
    from .certificate import certify
    cert = certify(cge, oracle, z, io, S, d_lo, d_hi)
    return dict(K=k_shock, L=l_shock, converged=converged,
                io_ge=float(io), D_mult=d_of(z), OBJZ=last["OBJZ"],
                nk=cert,
                residual=float(np.linalg.norm(f, np.inf)),
                kkt_violation=kkt, n_newton=n_newton,
                lp_solves=oracle.n_lp,
                cert_cge=model.n_cge, cert_lp=model.alp.n_solves)


def solve_grid_integrated(shocks=None, demand_gain=1.0):
    """All 49 (K, L) cases, each started fresh from the benchmark; returns (results, totals)."""
    if shocks is None:
        vals = [1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3]
        shocks = [(k, l) for k in vals for l in vals]
    results = []
    tot = dict(lp_solves=0, n_newton=0, cert_cge=0, cert_lp=0)
    for k, l in shocks:
        r = solve_integrated(k, l, demand_gain=demand_gain)
        results.append(r)
        for key in tot:
            tot[key] += r[key]
    return results, tot
