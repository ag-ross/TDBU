"""Exact closed-form enumeration of all linked equilibria via parametric LP."""
import numpy as np
from .robust import (LinkedEquilibrium, _bracket, _brent,
                     integrated_kkt_residual, lp_kkt_residual)
from .certificate import certify_piece

GAS, ELE = 0, 1


def basis_validity_interval(lp, sol):
    """Interval [lo, hi] of D on which the basis stays optimal, with affine coefficients (u, v)."""
    u = sol["invB"] @ lp.rhs(0.0)
    v = sol["invB"] @ lp.rhs_slope()
    ne = sol["ne"]
    lo, hi = -np.inf, np.inf
    for i in range(lp.m):
        ui, vi = u[i], v[i]
        if i < ne:        # slack: ui + D*vi <= 0, negate to >= 0 form
            ui, vi = -ui, -vi
        if vi > 1e-12:
            lo = max(lo, -ui / vi)
        elif vi < -1e-12:
            hi = min(hi, -ui / vi)
        elif ui < -1e-9:
            return None, None, u, v          # never valid (numerical noise)
    return lo, hi, u, v


def enumerate_pieces(lp, d_lo, d_hi, max_pieces=200):
    """Optimal-basis pieces of the LP on [d_lo, d_hi]; returns (pieces, n_lp_solves)."""
    pieces = []
    n_solves = 0
    d = d_lo
    eps = 1e-9
    gaps = []
    j_gp = lp.act_idx[(2020, "GASPOWER")]
    j_ed = lp.act_idx[(2020, "ELE-DEM")]
    while d < d_hi:
        if len(pieces) >= max_pieces:
            raise RuntimeError(f"piece enumeration hit max_pieces="
                               f"{max_pieces} before covering [{d_lo}, "
                               f"{d_hi}]; coverage would be silently "
                               "truncated")
        sol = lp.solve(d + eps)
        n_solves += 1
        lo, hi, u, v = basis_validity_interval(lp, sol)
        if lo is None or hi <= d + eps:
            # degenerate point: step 1e-8 past it; the gap is probed by direct LP below
            gaps.append(d + 5 * eps)
            d += 10 * eps
            continue
        pos = {j: sol["ne"] + k for k, j in enumerate(sol["basic_struct"])}

        def coef(j):
            return (u[pos[j]], v[pos[j]]) if j in pos else (0.0, 0.0)

        a1, b1 = coef(j_gp)
        a2, b2 = coef(j_ed)
        lam = sol["y"]
        pieces.append(dict(lo=max(lo, d_lo), hi=min(hi, d_hi),
                           a1=a1, b1=b1, a2=a2, b2=b2,
                           obj0=float(lam @ lp.rhs(0.0)),
                           obj1=float(lam @ lp.rhs_slope()),
                           # basis data: rebuild primal and KKT certificate anywhere on the piece, no LP solve
                           lam=lam, invB=sol["invB"], ne=sol["ne"],
                           basic_struct=sol["basic_struct"]))
        d = hi
    # probe every stepped-over gap by direct LP; a hidden deviant piece raises
    for dg in gaps:
        sol = lp.solve(dg)
        n_solves += 1
        truth = sol["x"][j_gp] / sol["x"][j_ed]
        near = min(pieces, key=lambda p: min(abs(dg - p["lo"]),
                                             abs(dg - p["hi"])))
        if abs(_io_of(near, dg) - truth) > 1e-9:
            raise RuntimeError(f"degenerate gap at D={dg}: direct LP "
                               "disagrees with the adjacent pieces; a "
                               "hidden piece exists and lexicographic "
                               "pivoting is required")
    return pieces, n_solves


def _piece_at(pieces, d):
    for p in pieces:
        if p["lo"] - 1e-12 <= d <= p["hi"] + 1e-12:
            return p
    # tolerate only a stepped-over degenerate gap; genuine coverage holes are reported below
    near = min(pieces, key=lambda p: min(abs(d - p["lo"]), abs(d - p["hi"])))
    if min(abs(d - near["lo"]), abs(d - near["hi"])) < 1e-7:
        return near
    raise RuntimeError(f"piece coverage gap at D={d}")


def _io_of(p, d):
    """BU response io'(D) on piece p (rational)."""
    num = p["a1"] + p["b1"] * d
    den = p["a2"] + p["b2"] * d
    if den == 0.0:
        return 0.0 if num == 0.0 else np.inf
    return num / den


def _dio_dd(p, d):
    den = p["a2"] + p["b2"] * d
    return (p["b1"] * den - (p["a1"] + p["b1"] * d) * p["b2"]) / den ** 2


def complete_enumeration(k_shock, l_shock, demand_gain=1.0,
                         io_lo=1e-4, io_hi=1.5, n_sample=160, tol=1e-12,
                         shared=None, coldstart_check=0):
    """Exhaustively find all linked equilibria with io in [io_lo, io_hi]; returns (equilibria, report)."""
    model = LinkedEquilibrium(k_shock, l_shock, demand_gain)
    S = model.cge.XDZ[GAS] + model.cge.XDZ[ELE]

    # smooth TD response on a grid (CGE solves only, ~0.5 ms each)
    ios = np.linspace(io_lo, io_hi, n_sample)
    ds = np.empty(n_sample)
    fps = np.empty(n_sample)
    for i, io in enumerate(ios):
        d, sol = model.f(float(io))
        ds[i] = d
        fps[i] = model.f_prime(sol)
    monotone_f = bool(np.all(fps > 0) or np.all(fps < 0))

    # optional cold-start cross-check of the tracked CGE branch
    coldstart_max_dev = None
    cold_cge = 0
    if coldstart_check > 0:
        coldstart_max_dev = 0.0
        idx = np.linspace(0, n_sample - 1, coldstart_check).astype(int)
        for i in idx:
            fresh = LinkedEquilibrium(k_shock, l_shock, demand_gain)
            d_cold, _ = fresh.f(float(ios[i]))
            cold_cge += fresh.n_cge
            coldstart_max_dev = max(coldstart_max_dev, abs(d_cold - ds[i]))

    # exact LP pieces covering the visited demand range
    if shared is None:
        pad = 0.02 * (ds.max() - ds.min() + 1.0)
        pieces, n_piece_solves = enumerate_pieces(model.lp, ds.min() - pad,
                                                  ds.max() + pad)
        piece_at = lambda d: _piece_at(pieces, d)
    else:
        n0 = shared.n_lp_solves
        for dq in (float(ds.min()), float(ds.max())):
            shared.piece_at(dq)            # ensure coverage (counted)
        pieces = [p for p in shared.pieces
                  if p["hi"] >= ds.min() - 1e-12
                  and p["lo"] <= ds.max() + 1e-12]
        n_piece_solves = None              # delta taken at report time
        piece_at = shared.piece_at

    # H(io) and H'(io), LP-free within pieces
    def H(io):
        d, sol = model.f(float(io))
        p = piece_at(d)
        return _io_of(p, d) - io

    def Hp(io, inward=0.0):
        d, sol = model.f(float(io))
        p = piece_at(d + inward)
        return _dio_dd(p, d) * model.f_prime(sol) - 1.0

    class _M:                                  # adapter for _brent
        @staticmethod
        def h(io, **kw):
            return H(io)

    hs = np.array([H(float(io)) for io in ios])

    roots, jumps = [], []

    def _near_breakpoint(d, tol_bp=1e-6):
        plist = shared.pieces if shared is not None else pieces
        return any(abs(d - p["lo"]) < tol_bp or abs(d - p["hi"]) < tol_bp
                   for p in plist)

    def polish(a, ha, b, hb):
        """Classify a polished candidate: certified root, breakpoint jump, or inconsistency (raises)."""
        io_star = _brent(_M, a, ha, b, hb, tol)
        res = abs(model.h(io_star, allow_prediction=False))   # prediction-free
        if res < 1e-7:
            slope = Hp(io_star) + 1.0
            kkt = integrated_kkt_residual(model, io_star,
                                          cge_sol=model.last["cge_sol"],
                                          lp_sol=model.last["lp_sol"])
            d_star = model.last["D_mult"]
            model.cge.io[GAS, ELE] = io_star
            cert = certify_piece(model.cge, piece_at(d_star),
                                 model.cge._z, io_star, S)
            roots.append(dict(
                io_ge=float(io_star), D_mult=d_star,
                OBJZ=model.last["OBJZ"], residual=float(res),
                map_slope=float(slope), stable=bool(abs(slope) < 1.0),
                kkt_violation=kkt, nk=cert))
            return
        # no true root: the discriminator is whether the closed-form zero sits at a breakpoint
        h_cf = H(io_star)                      # closed-form residual
        d_star, _ = model.f(io_star)
        if abs(h_cf) < 1e-7:
            if _near_breakpoint(d_star):       # discontinuous crossing
                jumps.append(dict(io_ge=float(io_star), D_mult=float(d_star),
                                  residual=float(res)))
            else:
                # closed form crosses zero in a piece interior but the LP has none: falsifies Section 4.4 exactness
                raise RuntimeError(
                    f"piece store inconsistent with the true LP at "
                    f"io={io_star} (D={d_star}): closed-form h = {h_cf:.2e} "
                    f"but prediction-free residual {res:.2e}, away from any "
                    "piece breakpoint")
        else:
            # Brent reached neither a true nor a closed-form root
            raise RuntimeError(
                f"root polishing did not converge at io={io_star}: "
                f"closed-form h = {h_cf:.2e}, prediction-free residual "
                f"{res:.2e}")

    def scan_cell(a, ha, b, hb, depth=0):
        """Sign change -> polish; same sign -> derivative-guided recursive split."""
        if b - a < 1e-13:
            return
        if np.sign(ha) != np.sign(hb):
            polish(a, ha, b, hb)
            return
        # interior extremum (paired roots); slope from the cell's own piece, not a cut's neighbour
        s_f = np.sign(fps[0]) if monotone_f else 0.0
        pa, pb = Hp(a, 1e-9 * s_f), Hp(b, -1e-9 * s_f)
        if np.sign(pa) == np.sign(pb):
            return
        io_e = _brent(type("_D", (), {"h": staticmethod(
            lambda io, **kw: Hp(io))}), a, pa, b, pb, 1e-10)
        he = H(io_e)
        if he == 0.0 or np.sign(he) != np.sign(ha):
            polish(a, ha, io_e, he)
            polish(io_e, he, b, hb)
        elif depth < 4:
            scan_cell(a, ha, io_e, he, depth + 1)
            scan_cell(io_e, he, b, hb, depth + 1)

    # align the scan with the pieces: insert a scan point at each breakpoint preimage (skipped if f non-monotone)
    pts = [(float(io), float(h)) for io, h in zip(ios, hs)]
    n_cuts = None
    if monotone_f:
        n_cuts = 0
        bset = sorted({round(p["lo"], 14) for p in pieces} |
                      {round(p["hi"], 14) for p in pieces})
        extra = []
        for i in range(n_sample - 1):
            d_a, d_b = float(ds[i]), float(ds[i + 1])
            lo_d, hi_d = (d_a, d_b) if d_a <= d_b else (d_b, d_a)
            for dB in bset:
                if lo_d + 1e-12 < dB < hi_d - 1e-12:
                    class _F:                  # adapter: f(io) - dB
                        @staticmethod
                        def h(io, _dB=dB, **kw):
                            return model.f(float(io))[0] - _dB
                    io_B = _brent(_F, float(ios[i]), d_a - dB,
                                  float(ios[i + 1]), d_b - dB, 1e-11)
                    extra.append((float(io_B), float(H(io_B))))
                    n_cuts += 1
        pts = sorted(pts + extra)

    for i in range(len(pts) - 1):
        (a, ha), (b, hb) = pts[i], pts[i + 1]
        if ha == 0.0:
            # exact root at the grid point: register it, then re-scan from just inside (offset shrunk by H'(a) sign)
            polish(a, ha, a, ha)
            s0 = np.sign(Hp(a))
            if s0 != 0.0:
                delta = (b - a) * 1e-3
                h_in = H(a + delta)
                for _ in range(60):
                    if (h_in != 0.0 and np.sign(h_in) == s0) \
                            or delta < 1e-15 * max(1.0, abs(b)):
                        break
                    delta *= 0.25
                    h_in = H(a + delta)
                if h_in != 0.0 and np.sign(h_in) == s0:
                    scan_cell(a + delta, h_in, b, hb)
            continue
        scan_cell(a, ha, b, hb)

    # explicit jump check at every exact breakpoint
    if shared is not None:
        # scanning may have extended the shared store's coverage
        pieces = [p for p in shared.pieces
                  if p["hi"] >= ds.min() - 1e-12
                  and p["lo"] <= ds.max() + 1e-12]
    d_break = sorted({round(p["lo"], 14) for p in pieces} |
                     {round(p["hi"], 14) for p in pieces})
    for dB in d_break[1:-1]:
        left = _piece_at(pieces, dB - 1e-9)
        right = _piece_at(pieces, dB + 1e-9)
        if left is None or right is None or left is right:
            continue
        gl, gr = _io_of(left, dB), _io_of(right, dB)
        if abs(gl - gr) > 1e-8:
            jumps.append(dict(D_break=float(dB), io_left=float(gl),
                              io_right=float(gr)))

    roots.sort(key=lambda r: r["io_ge"])
    dedup = []
    for r in roots:
        if not dedup or abs(r["io_ge"] - dedup[-1]["io_ge"]) > 1e-7:
            dedup.append(r)
    if n_piece_solves is None:
        n_piece_solves = shared.n_lp_solves - n0
    report = dict(n_pieces=len(pieces), pieces=pieces, monotone_f=monotone_f,
                  d_range=(float(ds.min()), float(ds.max())),
                  jumps=jumps, cge_solves=model.n_cge + cold_cge,
                  lp_solves=model.alp.n_solves + n_piece_solves,
                  breakpoint_cuts=n_cuts,
                  coldstart_max_dev=coldstart_max_dev)
    return dedup, report


def corner_birth_gain(k_shock, l_shock, d_window=(-0.25, 0.0)):
    """Closed-form critical demand-link amplification kappa*; returns (kappa, d0, Dstar, n_cge, n_lp)."""
    from .robust import LinkedEquilibrium
    model = LinkedEquilibrium(k_shock, l_shock)      # gain-1 LP for pieces
    d0, _ = model.f(0.0)
    if d0 >= 0.0:
        raise RuntimeError("corner-birth formula assumes f(0) < 0 "
                           f"(got {d0}); the mechanism differs")
    pieces, n_lp = enumerate_pieces(model.lp, d_window[0], d_window[1])
    gas = [p for p in pieces if p["b1"] != 0.0 or p["a1"] != 0.0]
    zero = [p for p in pieces if p["b1"] == 0.0 and p["a1"] == 0.0]
    if not gas or not zero:
        raise RuntimeError("piece window does not straddle the gas/no-gas "
                           "boundary; widen d_window")
    p = min(gas, key=lambda q: q["lo"])
    Dstar = -p["a1"] / p["b1"]
    if abs(Dstar - p["lo"]) > 1e-9:
        raise RuntimeError("gas piece does not vanish at its own lower "
                           "breakpoint; the corner mechanism does not apply")
    kappa = Dstar / d0
    # certify the transition on both sides, prediction-free
    for g, expect_zero in ((kappa * 0.999, False), (kappa * 1.001, True)):
        m = LinkedEquilibrium(k_shock, l_shock, demand_gain=g)
        h0 = m.h(0.0, allow_prediction=False)
        if expect_zero != (abs(h0) < 1e-12):
            raise RuntimeError(f"corner-birth certificate failed at "
                               f"gain={g}: h(0)={h0}")
    return kappa, d0, Dstar, model.n_cge + 2, n_lp + 2


def corner_clearance_gain(k_shock, l_shock, io_floor, d_window=(-0.25, 0.0)):
    """Gain at which the corner-born repelling threshold reaches io_floor; the value a scan floored there reports for kappa*."""
    from .robust import LinkedEquilibrium
    model = LinkedEquilibrium(k_shock, l_shock)
    phi, _ = model.f(io_floor)
    if phi >= 0.0:
        raise RuntimeError("corner-clearance formula assumes f(io_floor) < 0 "
                           f"(got {phi}); the mechanism differs")
    pieces, _ = enumerate_pieces(model.lp, d_window[0], d_window[1])
    gas = [p for p in pieces if p["b1"] != 0.0 or p["a1"] != 0.0]
    if not gas:
        raise RuntimeError("piece window contains no gas piece; widen d_window")
    p = min(gas, key=lambda q: q["lo"])
    if abs(-p["a1"] / p["b1"] - p["lo"]) > 1e-9:
        raise RuntimeError("lowest gas piece does not vanish at its own lower "
                           "breakpoint; the corner-birth mechanism does not apply")
    # io'(kappa*phi) = io_floor on the gas piece is linear-fractional, hence linear in kappa
    denom = phi * (p["b1"] - io_floor * p["b2"])
    if denom == 0.0:
        raise RuntimeError("degenerate corner-clearance solve (zero denominator)")
    kappa = (io_floor * p["a2"] - p["a1"]) / denom
    if not (p["lo"] - 1e-12 <= kappa * phi <= p["hi"] + 1e-12):
        raise RuntimeError(f"clearance demand kappa*f(io_floor)={kappa * phi} "
                           "left the gas piece; io_floor too large for a "
                           "single-piece solve")
    # prediction-free certificate: h(io_floor) = 0 at this gain
    h0 = LinkedEquilibrium(k_shock, l_shock, demand_gain=kappa).h(
        io_floor, allow_prediction=False)
    if abs(h0) > 1e-9:
        raise RuntimeError(f"corner-clearance certificate failed: "
                           f"h(io_floor)={h0} at gain={kappa}")
    return kappa


def critical_demand_gain(k_shock, l_shock, gain_lo=1.0, gain_hi_start=2.0,
                         width=0.01, io_hi=1.5):
    """Bracket kappa* by bisection on the certified equilibrium count; returns (lo, hi, n_enumerations)."""
    from .robust import LinkedEquilibrium

    def n_eq(gain, n_sample=160):
        eqs, _ = complete_enumeration(k_shock, l_shock, demand_gain=gain,
                                      io_lo=0.0, io_hi=io_hi,
                                      n_sample=n_sample)
        return len(eqs)

    n_calls = 1
    if n_eq(gain_lo) != 1:           # the lower end must itself be verified
        raise RuntimeError(f"no unique equilibrium at gain_lo={gain_lo}; "
                           "the bracket assumption fails before it starts")
    lo = gain_lo
    hi = gain_hi_start
    while True:                      # geometric expansion to find the onset
        n_calls += 1
        if n_eq(hi) > 1:
            break
        lo = hi
        hi *= 2.0
        if hi > 64.0:
            raise RuntimeError("no multiplicity found up to gain 64")
    while hi - lo > width:           # bisection on the certified count
        mid = 0.5 * (lo + hi)
        n_calls += 1
        if n_eq(mid) > 1:
            hi = mid
        else:
            lo = mid
    return lo, hi, n_calls


class SharedPieces:
    """Exact LP pieces shared across shock cases; coverage extended on demand (counted)."""

    def __init__(self, lp, d_lo, d_hi):
        self.lp = lp
        self.pieces, self.n_lp_solves = enumerate_pieces(lp, d_lo, d_hi)
        self.d_lo, self.d_hi = d_lo, d_hi

    def piece_at(self, d):
        for p in self.pieces:
            if p["lo"] - 1e-12 <= d <= p["hi"] + 1e-12:
                return p
        # extend coverage on demand (each extension counted)
        if d < self.d_lo:
            new, n = enumerate_pieces(self.lp, d - 0.01, self.d_lo)
            self.d_lo = d - 0.01
        elif d > self.d_hi:
            new, n = enumerate_pieces(self.lp, self.d_hi, d + 0.01)
            self.d_hi = d + 0.01
        else:
            return _piece_at(self.pieces, d)   # hairline degenerate gap only
        self.pieces += new
        self.n_lp_solves += n
        return self.piece_at(d)

    def certificate(self, model, io_star, d_star, cge_sol):
        """Integrated-system residual at (io_star, d_star) from the covering piece's stored basis; no solve."""
        lp = self.lp
        p = self.piece_at(d_star)
        _, valid, obj_p, x = lp.predict(p["invB"], p["ne"],
                                        p["basic_struct"], d_star)
        if not valid:
            raise RuntimeError("stored basis invalid at certificate point")
        b = lp.rhs(d_star)
        viol = [float(np.linalg.norm(model.cge.residuals(model.cge._z),
                                     np.inf)),
                abs(cge_sol["walras"]),
                lp_kkt_residual(lp, x, p["lam"], b)]
        XD, XDZ = cge_sol["XD"], model.cge.XDZ
        d_cge = (XD[GAS] + XD[ELE] - XDZ[GAS] - XDZ[ELE]) / (XDZ[GAS]
                                                             + XDZ[ELE])
        viol.append(abs(d_cge - d_star))
        io_bu = x[lp.act_idx[(2020, "GASPOWER")]] \
            / x[lp.act_idx[(2020, "ELE-DEM")]]
        viol.append(abs(io_star - io_bu))
        return float(max(viol)), float(obj_p)


def solve_grid_parametric(shocks=None, demand_gain=1.0, d_lo=-0.15,
                          d_hi=0.65, tol=1e-11):
    """Solve every (K, L) case with one shared piece enumeration; returns (results, totals)."""
    if shocks is None:
        vals = [1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3]
        shocks = [(k, l) for k in vals for l in vals]
    probe = LinkedEquilibrium(shocks[0][0], shocks[0][1], demand_gain)
    shared = SharedPieces(probe.lp, d_lo, d_hi)
    results = []
    tot_cge = 0
    for k, l in shocks:
        model = LinkedEquilibrium(k, l, demand_gain)
        state = {}

        class _M:
            @staticmethod
            def h(io, **kw):
                d, sol = model.f(float(io))
                state["d"], state["cge_sol"] = d, sol
                return _io_of(shared.piece_at(d), d) - io

        io0 = model.cge.io0[GAS, ELE]
        h0 = _M.h(io0)
        if abs(h0) >= tol:
            a, ha, b, hb = _bracket(_M, io0, h0)
            io_star = _brent(_M, a, ha, b, hb, tol)
        else:
            io_star = io0
        res = abs(_M.h(io_star))
        kkt, objz = shared.certificate(model, io_star, state["d"],
                                       state["cge_sol"])
        S = model.cge.XDZ[GAS] + model.cge.XDZ[ELE]
        cert = certify_piece(model.cge, shared.piece_at(state["d"]),
                             model.cge._z, io_star, S)
        results.append(dict(K=k, L=l, converged=res < 1e-7,
                            io_ge=float(io_star), D_mult=state["d"],
                            OBJZ=objz, residual=float(res),
                            kkt_violation=kkt, cge_solves=model.n_cge,
                            nk=cert))
        tot_cge += model.n_cge
    totals = dict(cge_solves=tot_cge, lp_solves=shared.n_lp_solves,
                  n_pieces=len(shared.pieces))
    return results, totals
