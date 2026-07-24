"""Simplified TIMES bottom-up LP (TIMES_simple_LP_Aug.GMS) with basis extraction."""
import numpy as np
from .lp_solver import solve_lp

YEARS = list(range(2009, 2021))          # set t
NT = len(YEARS)
PROCS = ["EL-HYDRO", "GASPROD", "GASPOWER", "NGASBURN", "ELHEATER",
         "ELE-DEM", "HEAT-DEM"]
P_PROD = ["EL-HYDRO", "GASPOWER", "NGASBURN", "ELHEATER"]
COMS_BAL = ["NATGAS", "ELC", "LTH", "EL-DEMAND", "HEAT-DEMAND"]  # HYDROR excluded


def _ncap_cost(v, p):
    if p == "EL-HYDRO":
        return 22200.0 if 2016 <= v <= 2020 else 12200.0
    return {"GASPOWER": 3200.0, "NGASBURN": 46.3, "ELHEATER": 2100.0}[p]


def _ncap_fom(v, p):
    if p == "EL-HYDRO":
        return 2300.0 if v == 2020 else 205.23
    return {"GASPOWER": 96.0, "NGASBURN": 3.8, "ELHEATER": 2.0}[p]


def _salv(v, p):
    life = 50 if p == "EL-HYDRO" else 25
    return (v + life - 2021) / life


def _ncap_bnd(v):
    # EL-HYDRO only
    if v == 2009:
        return 2.0
    if v in (2013, 2014):
        return 0.01
    if 2015 <= v <= 2020:
        return 0.001
    return 0.1


AVCA = {"EL-HYDRO": 0.95 * 8.76, "GASPOWER": 1.0 * 8.76,
        "NGASBURN": 1.0, "ELHEATER": 1.0}      # NCAP_AF * PRC_CAPACT


def com_proj(d_mult):
    """COM_PROJ(t, com) for com in (EL-DEMAND, HEAT-DEMAND) given D_mult."""
    el10, ht10 = 22.0, 10.0 / 0.7
    el = {t: el10 * (1.0 + d_mult * (t - 2010) / 10.0) for t in YEARS}
    ht = {t: ht10 * (1.0 + d_mult * (t - 2010) / 10.0) for t in YEARS}
    el[2009] = 22.0 + 2.2 * (2009 - 2010) / 1000.0
    ht[2009] = (10.0 + 1.0 * (2009 - 2010) / 1000.0) / 0.7
    return el, ht


class TimesLP:
    def __init__(self, demand_gain=1.0):
        # 1.0 = original model; >1 amplifies the response to D_mult
        self.demand_gain = demand_gain
        # Column layout: ACT(t,p) | NCAP(v,p_prod) | COMPRD(t)
        self.act_idx = {}
        cols = []
        for t in YEARS:
            for p in PROCS:
                self.act_idx[(t, p)] = len(cols)
                cols.append(("ACT", t, p))
        self.ncap_idx = {}
        for v in YEARS:
            for p in P_PROD:
                self.ncap_idx[(v, p)] = len(cols)
                cols.append(("NCAP", v, p))
        self.comprd_idx = {}
        for t in YEARS:
            self.comprd_idx[t] = len(cols)
            cols.append(("COMPRD", t))
        self.cols = cols
        self.n = len(cols)                       # 144 structural columns

        # Row layout: obj | capact | combal | comprd | upperb
        rows = [("OBJ",)]
        self.capact_idx = {}
        for t in YEARS:
            for p in P_PROD:
                self.capact_idx[(t, p)] = len(rows)
                rows.append(("CAPACT", t, p))
        self.combal_idx = {}
        for t in YEARS:
            for c in COMS_BAL:
                self.combal_idx[(t, c)] = len(rows)
                rows.append(("COMBAL", t, c))
        self.comprd_row_idx = {}
        for t in YEARS:
            self.comprd_row_idx[t] = len(rows)
            rows.append(("COMPRD", t))
        self.upperb_idx = {}
        for v in YEARS:
            self.upperb_idx[v] = len(rows)
            rows.append(("UPPERB", v))
        self.rows = rows
        self.m = len(rows)                        # 133
        self.eq_rows = sorted(self.comprd_row_idx.values())      # no slack
        self.ineq_rows = [i for i in range(self.m) if i not in self.eq_rows]
        # slack columns after structurals, one per ineq row (incl. objective row, slack = -OBJZ, always basic)
        self.slack_col = {r: self.n + k for k, r in enumerate(self.ineq_rows)}
        self.ncols_tab = self.n + len(self.ineq_rows)

        self._build_matrix()

    def _build_matrix(self):
        c = np.zeros(self.n)
        for t in YEARS:
            c[self.act_idx[(t, "EL-HYDRO")]] = 4.37            # ACT_COST
        for v in YEARS:
            for p in P_PROD:
                cost = _ncap_cost(v, p)
                c[self.ncap_idx[(v, p)]] = (cost * (1.0 - _salv(v, p))
                                            + _ncap_fom(v, p) * (2021 - v))
        for t in YEARS:
            c[self.comprd_idx[t]] = 153.0 if t == 2010 else 130.0
        self.c = c

        A = np.zeros((self.m, self.n))
        A[0, :] = c                                            # objective row
        for t in YEARS:
            for p in P_PROD:
                r = self.capact_idx[(t, p)]
                A[r, self.act_idx[(t, p)]] = -1.0
                for v in YEARS:
                    if v <= t:
                        A[r, self.ncap_idx[(v, p)]] = AVCA[p]
        for t in YEARS:
            r = self.combal_idx[(t, "NATGAS")]
            A[r, self.act_idx[(t, "GASPROD")]] = 1.0
            A[r, self.act_idx[(t, "GASPOWER")]] = -1.0 / 0.4
            A[r, self.act_idx[(t, "NGASBURN")]] = -1.0 / 0.95
            r = self.combal_idx[(t, "ELC")]
            A[r, self.act_idx[(t, "EL-HYDRO")]] = 1.0
            A[r, self.act_idx[(t, "GASPOWER")]] = 1.0
            A[r, self.act_idx[(t, "ELHEATER")]] = -1.0
            A[r, self.act_idx[(t, "ELE-DEM")]] = -1.0
            r = self.combal_idx[(t, "LTH")]
            A[r, self.act_idx[(t, "NGASBURN")]] = 1.0
            A[r, self.act_idx[(t, "ELHEATER")]] = 1.0
            A[r, self.act_idx[(t, "HEAT-DEM")]] = -1.0
            r = self.combal_idx[(t, "EL-DEMAND")]
            A[r, self.act_idx[(t, "ELE-DEM")]] = 1.0
            r = self.combal_idx[(t, "HEAT-DEMAND")]
            A[r, self.act_idx[(t, "HEAT-DEM")]] = 1.0
        for t in YEARS:
            r = self.comprd_row_idx[t]
            A[r, self.act_idx[(t, "GASPROD")]] = -1.0
            A[r, self.comprd_idx[t]] = 1.0
        for v in YEARS:
            A[self.upperb_idx[v], self.ncap_idx[(v, "EL-HYDRO")]] = -1.0
        self.A = A

        # tableau with slack columns (+1 on the diagonal of ineq rows)
        T = np.zeros((self.m, self.ncols_tab))
        T[:, :self.n] = A
        for r, j in self.slack_col.items():
            T[r, j] = 1.0
        self.T = T

    def rhs(self, d_mult):
        """RHS vector b(i1) as in the GAMS code (function of D_mult)."""
        b = np.zeros(self.m)
        el, ht = com_proj(self.demand_gain * d_mult)
        for t in YEARS:
            b[self.combal_idx[(t, "EL-DEMAND")]] = el[t]
            b[self.combal_idx[(t, "HEAT-DEMAND")]] = ht[t]
        for v in YEARS:
            b[self.upperb_idx[v]] = -_ncap_bnd(v)
        # capact rows: -AF*CAPACT*NCAP_PASTI = 0 (no past capacity)
        return b

    def solve(self, d_mult):
        """Solve the LP at demand multiplier d_mult (dict mirrors OutBasis.gms)."""
        b = self.rhs(d_mult)
        # constraint rows only (the objective row is handled via c)
        ineq = [r for r in self.ineq_rows if r != 0]
        A_ge = self.A[ineq, :]                  # row.x >= b
        b_ge = b[ineq]
        A_eq = self.A[self.eq_rows, :]
        b_eq = b[self.eq_rows]
        res = solve_lp(self.c, A_ge, b_ge, A_eq, b_eq)
        x = res.x
        obj = res.obj
        # duals in our row layout (res.y ordered: ge rows then eq rows)
        y = np.zeros(self.m)
        y[ineq] = res.y[:len(ineq)]
        y[self.eq_rows] = res.y[len(ineq):]

        # map simplex basis to GAMS tableau: slacks first (objective leading), then structurals by column (GAMS `q` order)
        basis_struct = sorted(j for j in res.basis if j < self.n)
        basis_slack_rows = sorted(ineq[j - self.n] for j in res.basis
                                  if j >= self.n)
        basis = ([self.slack_col[0]]
                 + [self.slack_col[r] for r in basis_slack_rows]
                 + basis_struct)
        if len(basis) != self.m:
            raise RuntimeError("basis size mismatch (degenerate repair "
                               f"needed): {len(basis)} != {self.m}")
        B = self.T[:, basis]
        invB = np.linalg.inv(B)
        ne = 1 + len(basis_slack_rows)                   # basic slacks
        return dict(x=x, obj=obj, y=y, b=b, basis=basis, invB=invB, ne=ne,
                    basic_struct=basis_struct,
                    act=lambda t, p: x[self.act_idx[(t, p)]])

    def predict(self, invB, ne, basic_struct, d_mult):
        """Predict the BU solution at d_mult from a stored basis.

        Returns (sens, valid, obj_p, x_pred); sens = B^-1 b, slacks 0..ne-1, structurals ne..
        """
        b = self.rhs(d_mult)
        sens = invB @ b
        valid = (np.all(sens[:ne] <= 1e-12) and np.all(sens[ne:] >= -1e-12))
        obj_p = -sens[0]
        x_pred = np.zeros(self.n)
        for k, j in enumerate(basic_struct):
            if ne + k < self.m:
                x_pred[j] = sens[ne + k]
        return sens, valid, obj_p, x_pred

    def cut_value(self, y, d_mult):
        """Dual objective lambda' b(d_mult): value of the cut in the master (EQCUTS)."""
        return float(y @ self.rhs(d_mult))

    def rhs_slope(self):
        """d b / d D_mult (constant vector: b is affine in D_mult)."""
        db = np.zeros(self.m)
        gain = self.demand_gain
        for t in YEARS:
            if t == 2009:
                continue
            db[self.combal_idx[(t, "EL-DEMAND")]] = \
                22.0 * gain * (t - 2010) / 10.0
            db[self.combal_idx[(t, "HEAT-DEMAND")]] = \
                (10.0 / 0.7) * gain * (t - 2010) / 10.0
        return db
