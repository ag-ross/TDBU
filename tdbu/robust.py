"""Convergence-guaranteed scalar solution of the linked TD-BU equilibrium (Brent, optional safeguarded Newton)."""
import numpy as np
from .cge import CGE
from .times_lp import TimesLP

GAS, ELE = 0, 1
XD_GAS_IDX, XD_ELE_IDX = 5, 6           # positions in the CGE unknown vector


class _AcceleratedLP:
    """TIMES LP wrapper with basis-reuse acceleration (exactness preserved)."""

    def __init__(self, lp):
        self.lp = lp
        self.bases = []
        self.n_solves = 0
        self.n_predicted = 0

    def solve(self, d_mult, allow_prediction=True):
        lp = self.lp
        if allow_prediction and self.bases:
            order = np.argsort([-lp.cut_value(c["lam"], d_mult)
                                for c in self.bases])
            # try only the top 3 bases by dual objective (accelerator deviation from PvBT; exactness-preserving)
            for k in order[:3]:
                c = self.bases[int(k)]
                sens, valid, obj_p, x_pred = lp.predict(
                    c["invB"], c["ne"], c["basic_struct"], d_mult)
                if valid:
                    self.n_predicted += 1
                    return dict(x=x_pred, obj=obj_p, predicted=True,
                                invB=c["invB"], ne=c["ne"],
                                basic_struct=c["basic_struct"],
                                act=lambda t, p: x_pred[lp.act_idx[(t, p)]])
        sol = lp.solve(d_mult)
        self.n_solves += 1
        self.bases.append(dict(invB=sol["invB"], ne=sol["ne"],
                               basic_struct=sol["basic_struct"],
                               lam=sol["y"]))
        # cap the store at 25 bases (FIFO); accelerator-only, deviates from PvBT which stores every basis
        if len(self.bases) > 25:
            self.bases.pop(0)
        sol["predicted"] = False
        return sol


class LinkedEquilibrium:
    """h(io) = g(f(io)) - io for one (K, L) case, with analytic h'."""

    def __init__(self, k_shock, l_shock, demand_gain=1.0):
        self.cge = CGE()
        self.cge.KS = k_shock * self.cge.KSZ
        self.cge.LS = l_shock * self.cge.LSZ
        self.lp = TimesLP(demand_gain=demand_gain)
        self.alp = _AcceleratedLP(self.lp)
        self.n_cge = 0
        self.last = {}

    def f(self, io_ge):
        self.cge.io[GAS, ELE] = io_ge
        sol = self.cge.solve()
        self.n_cge += 1
        XD, XDZ = sol["XD"], self.cge.XDZ
        d = (XD[GAS] + XD[ELE] - XDZ[GAS] - XDZ[ELE]) / (XDZ[GAS] + XDZ[ELE])
        return d, sol

    def f_prime(self, sol):
        """df/dio by the implicit function theorem: dz/dio = -J^{-1} s."""
        XD, PD = sol["XD"], sol["PD"]
        s = np.zeros(22)
        # io_ge in EQMARKETC(GAS): -io_ge*XD_ELE  (row 13 + GAS)
        s[13 + GAS] = -XD[ELE]
        # io_ge in EQPROFIT(ELE): +PD_GAS*io_ge*XD_ELE  (row 18 + ELE)
        s[18 + ELE] = PD[GAS] * XD[ELE]
        dz_dio = np.linalg.solve(self.cge.J_solution, -s)
        XDZ = self.cge.XDZ
        return (dz_dio[XD_GAS_IDX] + dz_dio[XD_ELE_IDX]) / (XDZ[GAS] + XDZ[ELE])

    def g(self, d_mult, allow_prediction=True):
        s = self.alp.solve(d_mult, allow_prediction)
        io = s["act"](2020, "GASPOWER") / s["act"](2020, "ELE-DEM")
        return io, s

    def g_prime(self, lp_sol):
        """dg/dD from the optimal-basis inverse: dx_B/dD = B^-1 (db/dD)."""
        lp = self.lp
        dxB = lp_sol["invB"] @ lp.rhs_slope()
        ne, bs = lp_sol["ne"], lp_sol["basic_struct"]
        pos = {j: ne + k for k, j in enumerate(bs)}
        x = lp_sol["x"]

        def val_and_der(t, p):
            j = lp.act_idx[(t, p)]
            return x[j], (dxB[pos[j]] if j in pos else 0.0)

        a_gp, d_gp = val_and_der(2020, "GASPOWER")
        a_ed, d_ed = val_and_der(2020, "ELE-DEM")
        return (d_gp * a_ed - a_gp * d_ed) / a_ed ** 2

    def h(self, io_ge, allow_prediction=True, want_derivative=False):
        d, cge_sol = self.f(io_ge)
        io_next, lp_sol = self.g(d, allow_prediction)
        self.last = dict(D_mult=d, OBJZ=lp_sol["obj"], cge_sol=cge_sol,
                         lp_sol=lp_sol, io_next=io_next,
                         y0ge=io_next * cge_sol["XD"][ELE])
        val = io_next - io_ge
        if not want_derivative:
            return val
        return val, self.g_prime(lp_sol) * self.f_prime(cge_sol) - 1.0


def _bracket(model, io0, h0=None, grow=1.8, max_expand=40,
             io_min=1e-4, io_max=10.0):
    """Expand around io0 until h changes sign; returns (a, ha, b, hb)."""
    ha = model.h(io0) if h0 is None else h0
    if ha == 0.0:
        return io0, ha, io0, ha
    a = b = io0
    hb = ha
    s = max(2.0 * abs(ha), 1e-3)
    direction = 1.0 if ha > 0 else -1.0    # h>0: equilibrium io larger
    for _ in range(max_expand):
        cand = np.clip(b + direction * s, io_min, io_max)
        hc = model.h(cand)
        if np.sign(hc) != np.sign(ha):
            return (b, hb, cand, hc) if b < cand else (cand, hc, b, hb)
        b, hb = cand, hc
        s *= grow
        if cand in (io_min, io_max):
            # try the other side of io0
            direction *= -1.0
            b, hb = io0, ha
            s = max(2.0 * abs(ha), 1e-3)
    raise RuntimeError("could not bracket the equilibrium (no sign change "
                       "of h found in (io_min, io_max))")


def _brent(model, a, ha, b, hb, tol, max_iter=100):
    """Classic Brent; returns its best iterate uncertified when max_iter is hit."""
    c, hc = a, ha
    d = e = b - a
    for _ in range(max_iter):
        if abs(hc) < abs(hb):
            a, b, c = b, c, b
            ha, hb, hc = hb, hc, hb
        tol1 = 2.0 * np.finfo(float).eps * abs(b) + 0.5 * tol
        xm = 0.5 * (c - b)
        if abs(xm) <= tol1 or hb == 0.0:
            return b
        if abs(e) >= tol1 and abs(ha) > abs(hb):
            s = hb / ha
            if a == c:
                p, q = 2.0 * xm * s, 1.0 - s
            else:
                q, r = ha / hc, hb / hc
                p = s * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0:
                q = -q
            p = abs(p)
            if 2.0 * p < min(3.0 * xm * q - abs(tol1 * q), abs(e * q)):
                e, d = d, p / q
            else:
                d, e = xm, xm
        else:
            d, e = xm, xm
        a, ha = b, hb
        b += d if abs(d) > tol1 else np.copysign(tol1, xm)
        hb = model.h(b)
        if (hb > 0) == (hc > 0):
            c, hc = a, ha
            d = e = b - a
    return b


def _newton(model, a, ha, b, hb, tol, max_iter=60):
    """Newton with analytic h', safeguarded to the bracket [a, b] by bisection."""
    io = 0.5 * (a + b)
    for _ in range(max_iter):
        hv, hp = model.h(io, want_derivative=True)
        if abs(hv) < tol:
            return io
        if np.sign(hv) == np.sign(ha):
            a, ha = io, hv
        else:
            b, hb = io, hv
        cand = io - hv / hp if (np.isfinite(hp) and hp != 0.0) else None
        lo, hi = min(a, b), max(a, b)
        if cand is None or not (lo < cand < hi):
            cand = 0.5 * (a + b)
        io = cand
    return io


def solve_equilibrium_robust(k_shock, l_shock, method="brent", tol=1e-11,
                             demand_gain=1.0, io0=None, verbose=False):
    """Solve one linked TD-BU equilibrium with a convergence guarantee."""
    model = LinkedEquilibrium(k_shock, l_shock, demand_gain)
    io_start = model.cge.io0[GAS, ELE] if io0 is None else float(io0)

    h0 = model.h(io_start)
    if abs(h0) >= tol:
        a, ha, b, hb = _bracket(model, io_start, h0)
        if verbose:
            print(f"  bracket: [{a:.6f}, {b:.6f}]  h=({ha:+.2e},{hb:+.2e})")
        if method == "newton":
            io_star = _newton(model, a, ha, b, hb, tol)
        else:
            io_star = _brent(model, a, ha, b, hb, tol)
    else:
        io_star = io_start

    # certification: one clean prediction-free CGE+LP evaluation, counted; the check below is arithmetic
    res_exact = model.h(io_star, allow_prediction=False)
    kkt = integrated_kkt_residual(model, io_star,
                                  cge_sol=model.last["cge_sol"],
                                  lp_sol=model.last["lp_sol"])
    last = model.last
    from .certificate import certify_lp_sol
    S = model.cge.XDZ[GAS] + model.cge.XDZ[ELE]
    model.cge.io[GAS, ELE] = io_star
    cert = certify_lp_sol(model.cge, model.lp, last["lp_sol"],
                          model.cge._z, io_star, S)
    return dict(K=k_shock, L=l_shock,
                converged=abs(res_exact) < 1e-7,
                io_ge=float(io_star), D_mult=last["D_mult"],
                OBJZ=last["OBJZ"], y0ge=last["y0ge"],
                XD=last["cge_sol"]["XD"].copy(), nk=cert,
                residual=abs(float(res_exact)), kkt_violation=kkt,
                cge_solves=model.n_cge, lp_solves=model.alp.n_solves,
                lp_predicted=model.alp.n_predicted)


def find_all_equilibria(k_shock, l_shock, demand_gain=1.0, io_lo=1e-4,
                        io_hi=1.5, n_scan=60, tol=1e-11):
    """Enumerate all linked equilibria in [io_lo, io_hi] by grid scan (cross-check)."""
    model = LinkedEquilibrium(k_shock, l_shock, demand_gain)
    grid = np.linspace(io_lo, io_hi, n_scan)
    hs = []
    for io in grid:
        try:
            hs.append(model.h(float(io)))
        except RuntimeError as err:
            # only the infeasible/corner scan points; real failures propagate
            if str(err) not in ("LP infeasible", "CGE solution not interior"):
                raise
            hs.append(np.nan)
    out = []
    for i in range(n_scan - 1):
        if np.isnan(hs[i]) or np.isnan(hs[i + 1]):
            continue
        if hs[i] == 0.0 or np.sign(hs[i]) != np.sign(hs[i + 1]):
            io_star = _brent(model, grid[i], hs[i], grid[i + 1], hs[i + 1],
                             tol)
            res = abs(model.h(io_star, allow_prediction=False))
            kkt = integrated_kkt_residual(model, io_star,
                                          cge_sol=model.last["cge_sol"],
                                          lp_sol=model.last["lp_sol"])
            from .certificate import certify_lp_sol
            S = model.cge.XDZ[GAS] + model.cge.XDZ[ELE]
            model.cge.io[GAS, ELE] = io_star
            cert = certify_lp_sol(model.cge, model.lp, model.last["lp_sol"],
                                  model.cge._z, io_star, S)
            _, hp = model.h(io_star, want_derivative=True)
            slope = hp + 1.0
            last = model.last
            out.append(dict(io_ge=float(io_star), D_mult=last["D_mult"],
                            OBJZ=last["OBJZ"], residual=float(res),
                            map_slope=float(slope),
                            stable=bool(abs(slope) < 1.0),
                            kkt_violation=kkt, nk=cert))
    return out


def lp_kkt_residual(lp, x, y, b):
    """Max KKT violation (primal, dual, complementarity) of the LP at (x, y, b)."""
    ineq = [r for r in lp.ineq_rows if r != 0]
    Ax = lp.A @ x
    prim_ineq = np.minimum(Ax[ineq] - b[ineq], 0.0)
    prim_eq = Ax[lp.eq_rows] - b[lp.eq_rows]
    rc = lp.c - lp.A[1:, :].T @ y[1:]
    dual = np.minimum(rc, 0.0)
    dual_sign = np.minimum(y[ineq], 0.0)
    compl_x = x * rc
    compl_r = y[ineq] * (Ax[ineq] - b[ineq])
    return max(float(np.abs(v).max()) for v in
               (prim_ineq, prim_eq, dual, dual_sign, compl_x, compl_r)
               if v.size)


def integrated_kkt_residual(model, io_ge, cge_sol=None, lp_sol=None):
    """Max violation of the integrated equilibrium system (single-MCP form) at io_ge."""
    cge, lp = model.cge, model.lp
    if (cge_sol is None or lp_sol is None or lp_sol.get("predicted", False)
            or "y" not in lp_sol):
        model.h(io_ge, allow_prediction=False)
        cge_sol, lp_sol = model.last["cge_sol"], model.last["lp_sol"]
    viol = [float(np.linalg.norm(cge.residuals(cge._z), np.inf)),
            abs(cge_sol["walras"])]
    x, y, b = lp_sol["x"], lp_sol["y"], lp_sol["b"]
    viol.append(lp_kkt_residual(lp, x, y, b))
    # linking equations: demand link (b == b(D(io)) for the CGE-implied D) and technology link
    XD, XDZ = cge_sol["XD"], cge.XDZ
    d_cge = (XD[0] + XD[1] - XDZ[0] - XDZ[1]) / (XDZ[0] + XDZ[1])
    viol.append(float(np.abs(b - lp.rhs(d_cge)).max()))
    viol.append(abs(io_ge - lp_sol["act"](2020, "GASPOWER")
                    / lp_sol["act"](2020, "ELE-DEM")))
    return float(max(viol))
