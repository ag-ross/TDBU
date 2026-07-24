"""4-sector CGE top-down model, square Newton system (CGE-4sec_mcp_orient.gms)."""
import numpy as np

SECTORS = ["GAS", "ELE", "MAN", "NON"]
NS = 4


class CGE:
    def __init__(self):
        # SAM: IOZ(row=commodity, col=using sector)
        self.IOZ = np.array([
            # GAS  ELE  MAN  NON
            [0.0,  4.0, 2.0,  3.0],   # GAS
            [1.0,  1.0, 7.0,  8.0],   # ELE
            [1.0,  3.0, 6.0, 26.0],   # MAN
            [5.0, 10.0, 10.0, 30.0],  # NON
        ])
        self.KZ = np.array([2.0, 3.0, 8.0, 27.0])
        self.LZ = np.array([1.0, 1.0, 5.0, 53.0])
        self.CZ = np.array([1.0, 5.0, 2.0, 92.0])
        self.sigmaF = np.array([0.9, 0.8, 0.9, 1.2])
        self.elasRA = np.array([0.7, 0.8, 0.9, 1.2])
        self.PDZ = np.ones(NS)
        self.PKZ = 1.0
        self.PLZ = 1.0
        self.frisch = -1.2

        self.KSZ = self.KZ.sum()
        self.LSZ = self.LZ.sum()
        self.XDZ = self.IOZ.sum(axis=0) + self.KZ + self.LZ  # column sums
        self.RAZ = self.PKZ * self.KSZ + self.PLZ * self.LSZ
        self.io0 = self.IOZ / self.XDZ[None, :]              # io(sec, secc)

        alpha = self.elasRA * self.PDZ * self.CZ / self.RAZ
        alpha = alpha / alpha.sum()
        self.alphaH = alpha
        self.muH = self.CZ + alpha * self.RAZ / (self.PDZ * self.frisch)
        self.UZ = np.prod((self.CZ - self.muH) ** alpha)

        s = self.sigmaF
        self.gammaF = 1.0 / (1.0 + (self.PLZ / self.PKZ) *
                             (self.KZ / self.LZ) ** (-1.0 / s))
        g = self.gammaF
        self.aF = self.XDZ / (g * self.KZ ** ((s - 1) / s) +
                              (1 - g) * self.LZ ** ((s - 1) / s)) ** (s / (s - 1))

        self.io = self.io0.copy()      # only io[GAS, ELE] is updated by linking
        self.KS = self.KSZ
        self.LS = self.LSZ
        self.PL = self.PLZ            # numeraire, fixed
        # warm start: perturbed benchmark
        self._z = self._pack(self.PKZ * 0.97, self.PDZ * 0.96, self.XDZ * 1.03,
                             self.KZ * 0.94, self.LZ * 1.08, self.CZ * 1.04,
                             self.RAZ * 1.03)
        self.solution = None

    def rescale_factor_elasticities(self, scale):
        """Recalibrate with the CES substitution elasticities scaled."""
        s = np.clip(self.sigmaF * scale, 0.05, None)
        s = np.where(np.abs(s - 1.0) < 1e-9, 1.0 + 1e-6, s)
        self.sigmaF = s
        g = 1.0 / (1.0 + (self.PLZ / self.PKZ) *
                   (self.KZ / self.LZ) ** (-1.0 / s))
        self.gammaF = g
        self.aF = self.XDZ / (g * self.KZ ** ((s - 1) / s) +
                              (1 - g) * self.LZ ** ((s - 1) / s)) ** (s / (s - 1))

    # unknown vector z (22): [PK, PD(4), XD(4), K(4), L(4), C(4), RA]
    @staticmethod
    def _pack(PK, PD, XD, K, L, C, RA):
        return np.concatenate(([PK], PD, XD, K, L, C, [RA]))

    @staticmethod
    def _unpack(z):
        PK = z[0]
        PD = z[1:5]
        XD = z[5:9]
        K = z[9:13]
        L = z[13:17]
        C = z[17:21]
        RA = z[21]
        return PK, PD, XD, K, L, C, RA

    def residuals(self, z):
        PK, PD, XD, K, L, C, RA = self._unpack(z)
        PL = self.PL
        s, g, aF = self.sigmaF, self.gammaF, self.aF
        al, mu = self.alphaH, self.muH
        io = self.io

        r = np.empty(22)
        # EQC: PD*C = PD*muH + alpha*(RA - sum muH*PD)
        r[0:4] = PD * C - (PD * mu + al * (RA - np.dot(mu, PD)))
        # CES unit factor demands
        bracket = (g ** s * PK ** (1 - s) + (1 - g) ** s * PL ** (1 - s))
        # EQK
        r[4:8] = K - (XD / aF) * (g / PK) ** s * bracket ** (s / (1 - s))
        # EQL
        r[8:12] = L - (XD / aF) * ((1 - g) / PL) ** s * bracket ** (s / (1 - s))
        # EQMARKETK: KS = sum K
        r[12] = self.KS - K.sum()
        # EQMARKETC: XD = C + io @ XD
        r[13:17] = XD - (C + io @ XD)
        # EQINCOME
        r[17] = RA - (PK * self.KS + PL * self.LS)
        # EQPROFIT (zero profit): PK*K + PL*L + sum_j io[j,i]*XD_i*PD_j = PD_i*XD_i
        r[18:22] = PK * K + PL * L + (io.T @ PD) * XD - PD * XD
        return r

    def _jacobian_fd(self, z, f0=None, eps=1e-7):
        """Finite-difference Jacobian (kept for testing the analytic one)."""
        n = z.size
        if f0 is None:
            f0 = self.residuals(z)
        J = np.empty((n, n))
        for j in range(n):
            h = eps * max(1.0, abs(z[j]))
            zp = z.copy()
            zp[j] += h
            J[:, j] = (self.residuals(zp) - f0) / h
        return J

    def _jacobian(self, z, f0=None):
        """Analytic Jacobian of residuals().

        Unknown layout: [PK, PD(4), XD(4), K(4), L(4), C(4), RA].
        """
        PK, PD, XD, K, L, C, RA = self._unpack(z)
        PL = self.PL
        s, g, aF = self.sigmaF, self.gammaF, self.aF
        al, mu = self.alphaH, self.muH
        io = self.io
        J = np.zeros((22, 22))
        iPK, iPD, iXD = 0, slice(1, 5), slice(5, 9)
        iK, iL, iC, iRA = slice(9, 13), slice(13, 17), slice(17, 21), 21

        # CES factor demands and their derivatives
        Phi = g ** s * PK ** (1 - s) + (1 - g) ** s * PL ** (1 - s)
        Tk = (XD / aF) * (g / PK) ** s * Phi ** (s / (1 - s))   # K demand
        Tl = (XD / aF) * ((1 - g) / PL) ** s * Phi ** (s / (1 - s))
        dPhi_dPK = (1 - s) * g ** s * PK ** (-s)
        dlnTk_dPK = -s / PK + (s / (1 - s)) * dPhi_dPK / Phi
        dlnTl_dPK = (s / (1 - s)) * dPhi_dPK / Phi

        # EQC rows 0:4
        J[0:4, iPD] = np.diag(C - mu) + np.outer(al, mu)
        J[0:4, iC] = np.diag(PD)
        J[0:4, iRA] = -al
        # EQK rows 4:8
        J[4:8, iK] = np.eye(4)
        J[4:8, iXD] = np.diag(-Tk / XD)
        J[4:8, iPK] = -Tk * dlnTk_dPK
        # EQL rows 8:12
        J[8:12, iL] = np.eye(4)
        J[8:12, iXD] = np.diag(-Tl / XD)
        J[8:12, iPK] = -Tl * dlnTl_dPK
        # EQMARKETK row 12
        J[12, iK] = -1.0
        # EQMARKETC rows 13:17
        J[13:17, iXD] = np.eye(4) - io
        J[13:17, iC] = -np.eye(4)
        # EQINCOME row 17
        J[17, iRA] = 1.0
        J[17, iPK] = -self.KS
        # EQPROFIT rows 18:22
        J[18:22, iPK] = K
        J[18:22, iK] = np.eye(4) * PK
        J[18:22, iL] = np.eye(4) * PL
        J[18:22, iPD] = (io.T * XD[:, None]) - np.diag(XD)
        J[18:22, iXD] = np.diag(io.T @ PD - PD)
        return J

    def solve(self, tol=1e-11, maxit=100):
        """Damped Newton from the warm start. Returns a solution dict."""
        z = self._z.copy()
        f = self.residuals(z)
        for _ in range(maxit):
            nf = np.linalg.norm(f, np.inf)
            if nf < tol:
                break
            J = self._jacobian(z, f)
            try:
                dz = np.linalg.solve(J, -f)
            except np.linalg.LinAlgError:
                dz = np.linalg.lstsq(J, -f, rcond=None)[0]
            lam = 1.0
            for _ls in range(40):
                z_try = z + lam * dz
                if np.all(z_try[:21] > 0) and z_try[21] > 0:
                    f_try = self.residuals(z_try)
                    if np.linalg.norm(f_try, np.inf) < nf:
                        z, f = z_try, f_try
                        break
                lam *= 0.5
            else:
                raise RuntimeError("CGE Newton line search failed")
        else:
            raise RuntimeError("CGE Newton did not converge")
        if np.any(z <= 0):
            raise RuntimeError("CGE solution not interior")
        self._z = z.copy()          # warm start for the next solve
        self.J_solution = self._jacobian(z)   # for implicit-function deriv.
        PK, PD, XD, K, L, C, RA = self._unpack(z)
        walras = L.sum() - self.LS  # labour market check (Walras' law)
        U = np.prod((C - self.muH) ** self.alphaH)
        self.solution = dict(PK=PK, PL=self.PL, PD=PD, XD=XD, K=K, L=L, C=C,
                             RA=RA, U=U, walras=walras)
        return self.solution
