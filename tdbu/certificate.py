"""Newton-Kantorovich existence-and-uniqueness certificate for a returned equilibrium."""
import numpy as np

GAS, ELE = 0, 1
_U = 2.0 ** -53                                  # unit roundoff (double)
_R_FLOOR = 1e-9                                  # smallest trial box radius
_R_MAX = 1.0                                     # largest admissible box radius


def _ces_box_bounds(cge, PK0, XD0, R):
    """Certified bounds on |u_K'|, |u_K''|, |u_L'|, |u_L''| and |XD_i| over PK in [PK0-R, PK0+R]."""
    s, g, aF, PL = cge.sigmaF, cge.gammaF, cge.aF, cge.PL
    lo = max(PK0 - R, 1e-6)
    hi = PK0 + R

    def pw(p):                                       # PK^p over [lo,hi], p const
        a, b = lo ** p, hi ** p
        return np.minimum(a, b), np.maximum(a, b)

    def mul(A, B):
        p = (A[0] * B[0], A[0] * B[1], A[1] * B[0], A[1] * B[1])
        return np.minimum.reduce(p), np.maximum.reduce(p)

    def div(A, B):
        return mul(A, (1.0 / B[1], 1.0 / B[0]))

    def scl(A, c):
        ac, bc = c * A[0], c * A[1]
        return np.minimum(ac, bc), np.maximum(ac, bc)

    def amax(A):
        return np.maximum(np.abs(A[0]), np.abs(A[1]))

    const = (1 - g) ** s * PL ** (1 - s)
    Phi = scl(pw(1 - s), g ** s)
    Phi = (Phi[0] + const, Phi[1] + const)
    dPhi = scl(pw(-s), (1 - s) * g ** s)
    dPhi2 = scl(pw(-s - 1), -(s * (1 - s)) * g ** s)
    ratio = div(dPhi, Phi)
    dratio = (div(dPhi2, Phi)[0] - mul(ratio, ratio)[1],
              div(dPhi2, Phi)[1] - mul(ratio, ratio)[0])
    invPK = div((np.ones_like(g), np.ones_like(g)), (lo * np.ones_like(g),
                                                     hi * np.ones_like(g)))
    LnK = (scl(invPK, -s)[0] + scl(ratio, s / (1 - s))[0],
           scl(invPK, -s)[1] + scl(ratio, s / (1 - s))[1])
    LnL = scl(ratio, s / (1 - s))
    LnKp = (scl(pw(-2.0), s)[0] + scl(dratio, s / (1 - s))[0],
            scl(pw(-2.0), s)[1] + scl(dratio, s / (1 - s))[1])
    LnLp = scl(dratio, s / (1 - s))
    Phi_e = (np.minimum(Phi[0] ** (s / (1 - s)), Phi[1] ** (s / (1 - s))),
             np.maximum(Phi[0] ** (s / (1 - s)), Phi[1] ** (s / (1 - s))))
    uK = scl(mul(scl(pw(-s), g ** s), Phi_e), 1.0 / aF)
    uL = scl(Phi_e, ((1 - g) / PL) ** s / aF)
    LnK2 = (mul(LnK, LnK)[0] + LnKp[0], mul(LnK, LnK)[1] + LnKp[1])
    LnL2 = (mul(LnL, LnL)[0] + LnLp[0], mul(LnL, LnL)[1] + LnLp[1])
    upK = amax(mul(uK, LnK))
    uppK = amax(mul(uK, LnK2))
    upL = amax(mul(uL, LnL))
    uppL = amax(mul(uL, LnL2))
    return upK, uppK, upL, uppL, np.abs(XD0) + R


def _g_second_bound(coef, D0, R, S):
    """Upper bound on |g_B''(D)| over the box; infinite if the box straddles the pole."""
    a1, b1, a2, b2 = coef
    num = abs(2 * b2 * (a1 * b2 - a2 * b1))
    dlo, dhi = D0 - 2 * R / S, D0 + 2 * R / S
    dmin = min(abs(a2 + b2 * dlo), abs(a2 + b2 * dhi))
    if b2 != 0.0 and dlo <= -a2 / b2 <= dhi:
        return np.inf
    return np.inf if dmin == 0.0 else num / dmin ** 3


def _lipschitz(cge, coef, z, io, R, S):
    """Row-max Lipschitz bound L(R) with ||J(w)-J(w')||_inf <= L*||w-w'||_inf."""
    PK0, PD0, XD0 = z[0], z[1:5], z[5:9]
    upK, uppK, upL, uppL, XDmax = _ces_box_bounds(cge, PK0, XD0, R)
    io0 = cge.io0
    row = np.zeros(23)
    row[0:4] = 2.0                                        # EQC: PD_i*C_i
    for i in range(4):
        row[4 + i] = XDmax[i] * uppK[i] + 2.0 * upK[i]    # EQK: PK, XD_i cols
        row[8 + i] = XDmax[i] * uppL[i] + 2.0 * upL[i]    # EQL
    row[13] = 2.0                                         # EQMARKETC(GAS): io*XD_ELE
    for i in range(4):
        col_xd = sum(abs(io0[j, i] - (1.0 if j == i else 0.0))
                     for j in range(4) if (j, i) != (GAS, ELE))
        row[18 + i] = 2.0 + 2.0 * col_xd                 # EQPROFIT: PK*K, PD*XD
        if i == ELE:                                     # io*PD_GAS*XD_ELE
            row[18 + i] += 2.0 * ((abs(io) + R) + (abs(XD0[ELE]) + R)
                                  + (abs(PD0[GAS]) + R))
    D0 = (z[5] + z[6] - S) / S
    row[22] = 4.0 * _g_second_bound(coef, D0, R, S) / S ** 2
    return float(row.max())


def _verified_beta(J):
    """Verified-inverse data (beta, C, rho, gamma); beta bounds ||J^-1||_inf, None if rho >= 1."""
    n = J.shape[0]
    C = np.linalg.inv(J)
    gamma = n * _U / (1.0 - n * _U)
    Rb = np.abs(np.eye(n) - C @ J) + gamma * (np.abs(C) @ np.abs(J))
    rho = float(np.linalg.norm(Rb, np.inf)) * (1.0 + 3.0 * n * _U)
    if rho >= 1.0:
        return None, C, rho, gamma
    beta = float(np.linalg.norm(C, np.inf)) * (1.0 + 3.0 * n * _U) / (1.0 - rho)
    return beta, C, rho, gamma


def _verified_eta(f, C, rho, beta, gamma):
    """Verified upper bound on ||J^-1 f||_inf, the first Newton-step length."""
    Cf = C @ f
    fn = float(np.linalg.norm(f, np.inf))
    return (float(np.linalg.norm(Cf, np.inf))
            + gamma * float(np.linalg.norm(np.abs(C) @ np.abs(f), np.inf))
            + rho * beta * fn)


def _void(reason, d_lo=np.nan, d_hi=np.nan, **kw):
    """A void certificate with the full key set, so callers never KeyError."""
    base = dict(holds=False, nk_pass=False, basis_inside=False, reason=reason,
                eta=np.nan, beta=np.nan, L=np.nan, h=np.nan, r_minus=np.nan,
                r_plus=np.nan, R=np.nan, D0=np.nan, d_lo=d_lo, d_hi=d_hi,
                cond=np.nan)
    base.update(kw)
    return base


class _PieceLink:
    """Adapter exposing an LP piece as the (coef, g, g_prime) link certify
    needs, so parametric/enumerated roots reuse the same machinery."""

    def __init__(self, piece):
        self.coef = (piece["a1"], piece["b1"], piece["a2"], piece["b2"])

    def g(self, d):
        a1, b1, a2, b2 = self.coef
        return (a1 + b1 * d) / (a2 + b2 * d)

    def g_prime(self, d):
        a1, b1, a2, b2 = self.coef
        den = a2 + b2 * d
        return (b1 * den - (a1 + b1 * d) * b2) / den ** 2


def certify_piece(cge, piece, z, io, S):
    """Certificate at a parametric root, with the link and validity interval
    taken from its covering LP piece."""
    return certify(cge, _PieceLink(piece), z, io, S, piece["lo"], piece["hi"])


def certify_lp_sol(cge, lp, lp_sol, z, io, S):
    """Certificate at a robust-solver root, with the linear-fractional link and
    validity interval reconstructed from a clean (non-predicted) LP basis."""
    from .parametric import basis_validity_interval
    u = lp_sol["invB"] @ lp.rhs(0.0)
    v = lp_sol["invB"] @ lp.rhs_slope()
    pos = {j: lp_sol["ne"] + k
           for k, j in enumerate(lp_sol["basic_struct"])}

    def coef(name):
        j = lp.act_idx[(2020, name)]
        return (float(u[pos[j]]), float(v[pos[j]])) if j in pos else (0.0, 0.0)

    a1, b1 = coef("GASPOWER")
    a2, b2 = coef("ELE-DEM")
    piece = dict(a1=a1, b1=b1, a2=a2, b2=b2)
    d_lo, d_hi, _, _ = basis_validity_interval(lp, lp_sol)
    return certify(cge, _PieceLink(piece), z, io, S, d_lo, d_hi)


def certify(cge, oracle, z, io, S, d_lo, d_hi, max_iter=200):
    """Newton-Kantorovich certificate at w0 = (z, io) on the current basis."""
    from .integrated import stacked_jacobian
    if d_lo is None or d_hi is None:
        return _void("basis validity interval undefined")
    D0 = (z[5] + z[6] - S) / S
    coef = oracle.coef
    cge.io[GAS, ELE] = io
    try:
        gp, g0 = oracle.g_prime(D0), oracle.g(D0)
    except ZeroDivisionError:
        return _void("linkage denominator zero", d_lo, d_hi)
    if not (np.isfinite(gp) and np.isfinite(g0)):
        return _void("linkage denominator zero", d_lo, d_hi)
    J = stacked_jacobian(cge, z, io, gp, S)
    f = np.empty(23)
    f[:22] = cge.residuals(z)
    f[22] = io - g0
    try:
        beta, C, rho, gamma = _verified_beta(J)
    except np.linalg.LinAlgError:
        return _void("verified-inverse bound failed", d_lo, d_hi)
    if beta is None:
        return _void("verified-inverse bound failed", d_lo, d_hi)
    eta = _verified_eta(f, C, rho, beta, gamma)

    # smallest box radius whose uniqueness ball fits inside it (r_plus <= R); grows via the r_plus fixed point
    R = max(2.0 * eta, _R_FLOOR)
    for _ in range(max_iter):
        if z[0] - R <= 1e-6:
            return _void("box leaves positive-PK domain", d_lo, d_hi,
                         eta=eta, beta=beta)
        L = _lipschitz(cge, coef, z, io, R, S)
        h = beta * L * eta
        if 2.0 * h > 1.0:
            return _void("Kantorovich test fails", d_lo, d_hi,
                         eta=eta, beta=beta, L=L, h=h)
        disc = np.sqrt(1.0 - 2.0 * h)
        r_plus = (1.0 + disc) / (beta * L)
        r_minus = (1.0 - disc) / (beta * L)
        if r_plus <= R:
            break
        R = r_plus
        if R > _R_MAX:
            return _void("no consistent box radius", d_lo, d_hi,
                         eta=eta, beta=beta)
    else:
        return _void("box iteration did not converge", d_lo, d_hi,
                     eta=eta, beta=beta)

    basis_inside = bool(d_lo < D0 - 2.0 * R / S
                        and D0 + 2.0 * R / S < d_hi)
    return dict(holds=basis_inside, nk_pass=True, basis_inside=basis_inside,
                eta=eta, beta=beta, L=L, h=h, r_minus=r_minus, r_plus=r_plus,
                R=R, D0=D0, d_lo=d_lo, d_hi=d_hi,
                cond=float(beta * np.linalg.norm(J, np.inf)))
