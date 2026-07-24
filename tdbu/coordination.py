"""Basis-prediction coordination algorithm and naive iteration (BendersLink.gms)."""
import numpy as np
from .cge import CGE
from .times_lp import TimesLP

GAS, ELE = 0, 1
CHECK_TOL = 1e-4           # converged if max |dev| < 1e-4 (dev in percent)
MAX_OUTER, MAX_INNER = 50, 100


def _dev(new, prev):
    new = np.asarray(new, dtype=float)
    prev = np.asarray(prev, dtype=float)
    return float(np.max(np.abs(100.0 * ((new + 0.001) / (prev + 0.001) - 1.0))))


class LinkedModel:
    def __init__(self, demand_gain=1.0):
        self.cge = CGE()
        self.lp = TimesLP(demand_gain=demand_gain)
        self.D_mult = 1e-3
        self.OBJZ = None
        self.y0ge = self.cge.io0[GAS, ELE] * self.cge.XDZ[ELE]
        self.cuts = []                     # list of dicts: lam, invB, ne, bs
        self.n_cge = 0
        self.n_lp = 0

    def _solve_cge(self):
        self.n_cge += 1
        return self.cge.solve()

    def _solve_lp(self, d_mult):
        self.n_lp += 1
        return self.lp.solve(d_mult)

    def _d_mult_from_xd(self, XD):
        XDZ = self.cge.XDZ
        return (XD[GAS] + XD[ELE] - XDZ[GAS] - XDZ[ELE]) / (XDZ[GAS] + XDZ[ELE])

    def _update_io_from_act(self, act):
        """io('GAS','ELE') <- ACT(2020,GASPOWER)/ACT(2020,ELE-DEM)."""
        self.cge.io[GAS, ELE] = act(2020, "GASPOWER") / act(2020, "ELE-DEM")

    # run0: calibration, no linking
    def calibrate(self):
        sol = self._solve_cge()
        lp_sol = self._solve_lp(self.D_mult)
        self.OBJZ = lp_sol["obj"]
        self.y0ge = self.cge.io[GAS, ELE] * sol["XD"][ELE]
        return sol, lp_sol

    def run_shock(self, k_shock, l_shock, use_coordination=True):
        cge, lp = self.cge, self.lp
        cge.KS = k_shock * cge.KSZ
        cge.LS = l_shock * cge.LSZ

        # reference TD solution + BU solve (solve_display_LPMCP_init, run CGE1)
        sol = self._solve_cge()
        lp_sol = self._solve_lp(self.D_mult)
        self.OBJZ = lp_sol["obj"]
        self.y0ge = cge.io[GAS, ELE] * sol["XD"][ELE]

        self.cuts = []
        converged = False
        n_outer = n_inner = 0
        asave_out, bsave_out, csave_out = self.D_mult, self.OBJZ, self.y0ge

        for _outer in range(MAX_OUTER):
            n_outer += 1
            prev = (asave_out, bsave_out, csave_out)

            # [2] link TD -> BU
            self.D_mult = self._d_mult_from_xd(sol["XD"])
            # [3] solve BU exactly, [4] store cut
            lp_sol = self._solve_lp(self.D_mult)
            self.OBJZ = lp_sol["obj"]
            self.cuts.append(dict(lam=lp_sol["y"], invB=lp_sol["invB"],
                                  ne=lp_sol["ne"],
                                  bs=lp_sol["basic_struct"]))
            # [4b] link BU -> TD and refresh y0ge (solve_display_LP.gms)
            self._update_io_from_act(lp_sol["act"])
            self.y0ge = cge.io[GAS, ELE] * sol["XD"][ELE]

            # [5] outer convergence check
            new = (self.D_mult, self.OBJZ, self.y0ge)
            converged = _dev(new, prev) < CHECK_TOL
            end_outer = converged
            end_inner = converged
            asave, bsave, csave = new

            # [7] inner loop
            while not end_inner and n_inner < MAX_INNER:
                n_inner += 1
                prev1 = (asave, bsave, csave)
                asave_out, bsave_out, csave_out = self.D_mult, self.OBJZ, self.y0ge

                # 2) solve TD (master), cut selection = argmax dual objective
                sol = self._solve_cge()
                # y0ge with pre-update io (solve_display_MCP.gms)
                self.y0ge = cge.io[GAS, ELE] * sol["XD"][ELE]

                # 3) update demand from new TD solution
                self.D_mult = self._d_mult_from_xd(sol["XD"])

                # cut selection (eta in the master MCP)
                gvals = [lp.cut_value(c["lam"], self.D_mult) for c in self.cuts]
                sel = int(np.argmax(gvals))
                cut = self.cuts[sel]

                # 4) predict BU solution with the selected basis, mapped via the latest basis's basic variables (as GAMS does)
                latest_bs = self.cuts[-1]["bs"]
                sens, valid, obj_p, x_pred = lp.predict(
                    cut["invB"], cut["ne"], latest_bs, self.D_mult)

                # 5) BU -> TD links from the predicted solution
                act_p = lambda t, p, xp=x_pred: xp[lp.act_idx[(t, p)]]
                self._update_io_from_act(act_p)
                self.y0ge = cge.io[GAS, ELE] * sol["XD"][ELE]

                new1 = (self.D_mult, obj_p, self.y0ge)
                asave, bsave, csave = new1

                # 6) convergence + prediction checks
                converged = _dev(new1, prev1) < CHECK_TOL
                end_inner = (not valid) or converged or (not use_coordination)
                end_outer = valid and converged
                self.OBJZ = obj_p

            # exit only on end_outer; inner convergence with an invalid prediction triggers one confirming BU solve
            if end_outer:
                break

        return dict(K=k_shock, L=l_shock, converged=converged,
                    outer=n_outer, inner=n_inner,
                    D_mult=self.D_mult, OBJZ=self.OBJZ, y0ge=self.y0ge,
                    XD=sol["XD"].copy(), io_ge=cge.io[GAS, ELE])


def run_shock_grid(use_coordination=True, shocks=None, verbose=False,
                   with_totals=False):
    """Replicate the BendersLink shock loop: 7x7 grid, stateful across cases."""
    if shocks is None:
        vals = [1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3]
        shocks = [(k, l) for k in vals for l in vals]
    model = LinkedModel()
    model.calibrate()
    results = []
    for k, l in shocks:
        r = model.run_shock(k, l, use_coordination=use_coordination)
        results.append(r)
        if verbose:
            print(f"K={k:<5} L={l:<5} conv={int(r['converged'])} "
                  f"outer={r['outer']:>2} inner={r['inner']:>3} "
                  f"D_mult={r['D_mult']:9.4f} OBJZ={r['OBJZ']:12.4f}")
    if with_totals:
        return results, dict(cge_solves=model.n_cge, lp_solves=model.n_lp)
    return results
