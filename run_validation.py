#!/usr/bin/env python3
"""Validation of the Python port against the GAMS reference results."""
import json
import math
import os
import sys
import time

import numpy as np

from tdbu.cge import CGE, SECTORS
from tdbu.times_lp import TimesLP
from tdbu.coordination import run_shock_grid, LinkedModel
from tdbu.robust import (solve_equilibrium_robust, find_all_equilibria,
                         LinkedEquilibrium, integrated_kkt_residual)
from tdbu.parametric import (complete_enumeration, enumerate_pieces, _io_of,
                             solve_grid_parametric, critical_demand_gain,
                             corner_birth_gain, corner_clearance_gain,
                             SharedPieces)
from tdbu.integrated import solve_integrated, solve_grid_integrated

HERE = os.path.dirname(os.path.abspath(__file__))
REF = json.load(open(os.path.join(HERE, "gams_reference.json")))
NAIVE_TABLE1 = [27, 24, 21, 18, 16, 15, 13, 25, 22, 18, 16, 15, 14, 13,
                24, 19, 17, 15, 14, 13, 12, 22, 17, 16, 14, 13, 12, 12,
                20, 16, 15, 14, 13, 12, 11, 18, 15, 14, 13, 12, 12, 11,
                18, 14, 13, 12, 12, 11, 11]

D_TOL = 5e-5        # last printed GAMS digit (4 decimals)
OBJ_RTOL = 5e-7     # above the worst cases (2.3e-7 port, 3.6e-7 exact roots), below the GAMS stopping accuracy


def hr(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def unit_tests():
    hr("1. Unit tests")
    cge = CGE()
    s = cge.solve()
    assert np.allclose(s["XD"], cge.XDZ, atol=1e-8), "CGE benchmark XD"
    assert np.allclose(s["PD"], 1.0, atol=1e-8) and abs(s["PK"] - 1) < 1e-8
    assert abs(s["walras"]) < 1e-9
    print("CGE reproduces SAM benchmark (PD=PK=1, XD=XDZ, walras=0)   OK")
    lp = TimesLP()
    sol = lp.solve(1e-3)
    assert abs(sol["obj"] - 52237.0901) < 5e-4, sol["obj"]
    print(f"TIMES LP initial objective {sol['obj']:.4f} == 52237.0901  OK")
    sens, valid, obj_p, x_pred = lp.predict(sol["invB"], sol["ne"],
                                            sol["basic_struct"], 1e-3)
    assert valid and abs(obj_p - sol["obj"]) < 1e-7
    assert np.abs(x_pred - sol["x"]).max() < 1e-9
    print("Basis prediction reproduces the LP solution                OK")


def validate_coordination():
    hr("2. Coordination algorithm (faithful port) vs GAMS BendersLink.lst")
    t0 = time.time()
    res = run_shock_grid(use_coordination=True)
    dt = time.time() - t0
    head = (f"{'K':>5} {'L':>5} | {'BU py':>5} {'BU gms':>6} | "
            f"{'TD py':>5} {'TD gms':>6} | {'D_mult py':>10} {'gms':>8} | "
            f"{'OBJZ py':>12} {'OBJZ gms':>12}")
    print(head)
    n_val_bad = n_iter_diff = 0
    worst_obj = 0.0
    for r, g in zip(res, REF):
        rel = abs(r["OBJZ"] - g["OBJZ"]) / g["OBJZ"]
        worst_obj = max(worst_obj, rel)
        ok = (abs(r["D_mult"] - g["D_mult"]) < D_TOL
              and rel < OBJ_RTOL
              and r["converged"])
        same_iter = (r["outer"] == g["outer"] and r["inner"] == g["inner"])
        n_val_bad += not ok
        n_iter_diff += not same_iter
        note = "" if ok else "  <-- VALUE MISMATCH"
        note += "" if same_iter else "  (iter count differs)"
        print(f"{r['K']:>5} {r['L']:>5} | {r['outer']:>5} {int(g['outer']):>6} | "
              f"{r['inner']:>5} {int(g['inner']):>6} | {r['D_mult']:10.4f} "
              f"{g['D_mult']:8.4f} | {r['OBJZ']:12.4f} {g['OBJZ']:12.4f}{note}")
    print(f"\n49 cases in {dt:.1f}s, value mismatches: {n_val_bad}, "
          f"iteration-count differences: {n_iter_diff} "
          "(degenerate-basis tie-breaks; see README)")
    # paper's worst case: 2.3e-7 relative
    print(f"worst relative OBJZ deviation vs GAMS (faithful port): "
          f"{worst_obj:.2e}")
    assert worst_obj < 2.5e-7, \
        f"faithful-port worst OBJZ deviation {worst_obj:.2e} >= 2.5e-7"
    # paper's headline: iteration counts match 47/49 (2 degenerate tie-breaks)
    assert 49 - n_iter_diff == 47, \
        f"iteration-count matches {49 - n_iter_diff}/49 != 47/49"
    return n_val_bad


def validate_naive():
    hr("3. Naive iteration vs Table 1 of the paper (column 'Naive')")
    res = run_shock_grid(use_coordination=False)
    py = [r["outer"] for r in res]
    diffs = [(i, a, b) for i, (a, b) in enumerate(zip(py, NAIVE_TABLE1))
             if a != b]
    print("BU solves per case (python):", py)
    print("BU solves per case (paper) :", NAIVE_TABLE1)
    print(f"matches: {49 - len(diffs)}/49, all converged: "
          f"{all(r['converged'] for r in res)}")
    if diffs:
        print("differing cases (index, py, paper):", diffs)
    # mismatch or non-convergence fails, bar the two degenerate-basis tie-breaks (indices 14, 42); headline 47/49
    documented = {14, 42}
    unexplained = [d for d in diffs if d[0] not in documented]
    if unexplained or len(diffs) != 2:
        print(f"UNEXPECTED naive mismatches: {unexplained or diffs}")
        return 1
    return 0 if all(r["converged"] for r in res) else 1


def validate_robust():
    hr("4. Robust scalar solver (brent / newton): certified, all 49 cases")
    n_bad = 0
    for meth in ("brent", "newton"):
        t0 = time.time()
        worst_res = worst_kkt = worst_obj = 0.0
        bad = 0
        tot_cge = tot_lp = tot_pred = 0
        nks = []
        for g in REF:
            r = solve_equilibrium_robust(g["K"], g["L"], method=meth)
            rel = abs(r["OBJZ"] - g["OBJZ"]) / g["OBJZ"]
            worst_obj = max(worst_obj, rel)
            ok = (abs(r["D_mult"] - g["D_mult"]) < D_TOL
                  and rel < OBJ_RTOL
                  and r["converged"])
            bad += not ok
            worst_res = max(worst_res, r["residual"])
            worst_kkt = max(worst_kkt, r["kkt_violation"])
            tot_cge += r["cge_solves"]
            tot_lp += r["lp_solves"]
            tot_pred += r["lp_predicted"]
            nks.append(r["nk"])
        print(f"[{meth:>6}] {time.time()-t0:.1f}s, mismatches vs GAMS: {bad}"
              f" | worst residual {worst_res:.1e}, worst KKT {worst_kkt:.1e}"
              f" | per case: {tot_cge/49:.1f} CGE, {tot_lp/49:.1f} true LP "
              f"({tot_pred} prediction-served)")
        # exact roots vs GAMS iterates: 3.6e-7
        print(f"         worst relative OBJZ deviation vs GAMS: "
              f"{worst_obj:.2e}")
        worst_h = max(c["h"] for c in nks)
        worst_rm = max(c["r_minus"] for c in nks)
        worst_rp = min(c["r_plus"] for c in nks)
        worst_cond = max(c["cond"] for c in nks)
        print(f"         NK certificate: worst h = beta*L*eta = {worst_h:.2e} "
              f"(test 2h <= 1), worst r_- {worst_rm:.2e}, smallest r_+ "
              f"{worst_rp:.2e}, cond_inf(J) <= {worst_cond:.1e}")
        assert all(c["nk_pass"] for c in nks), \
            f"NK existence test fails for the {meth} solver"
        assert all(c["basis_inside"] for c in nks), \
            f"an NK ball leaves its basis validity interval ({meth} solver)"
        assert worst_obj < 4e-7, \
            f"exact-root worst OBJZ deviation {worst_obj:.2e} >= 4e-7"
        assert worst_res < 5e-12, \
            f"worst fixed-point residual {worst_res:.2e} >= 5e-12"
        assert worst_kkt < 1e-10, \
            f"worst integrated KKT violation {worst_kkt:.2e} >= 1e-10"
        n_bad += bad
    return n_bad


_INTEGRATED_CACHE = {}


def integrated_grid():
    """49-case integrated-baseline run, cached for the section-5 work table
    and section 9."""
    if "res" not in _INTEGRATED_CACHE:
        res, tot = solve_grid_integrated()
        _INTEGRATED_CACHE["res"], _INTEGRATED_CACHE["tot"] = res, tot
    return _INTEGRATED_CACHE["res"], _INTEGRATED_CACHE["tot"]


def efficiency_comparison():
    hr("5. Work comparison (49-case grid totals: full model solves)")
    # totals counted at the solver call sites
    _, tot_c = run_shock_grid(use_coordination=True, with_totals=True)
    _, tot_n = run_shock_grid(use_coordination=False, with_totals=True)
    rows = [("naive alternation (prior work baseline)",
             tot_n["cge_solves"], tot_n["lp_solves"], "no"),
            ("coordination algorithm (paper, faithful port)",
             tot_c["cge_solves"], tot_c["lp_solves"], "no")]
    for meth in ("brent", "newton"):
        cge = lp = 0
        for g in REF:
            r = solve_equilibrium_robust(g["K"], g["L"], method=meth)
            cge += r["cge_solves"]
            lp += r["lp_solves"]
        rows.append((f"robust scalar root finder ({meth})", cge, lp, "yes"))
    res_p, tot_p = solve_grid_parametric()
    p_bad = sum(not (r["converged"]
                     and abs(r["D_mult"] - g["D_mult"]) < D_TOL
                     and abs(r["OBJZ"] - g["OBJZ"]) / g["OBJZ"] < OBJ_RTOL)
                for r, g in zip(res_p, REF))
    worst_res = max(r["residual"] for r in res_p)
    worst_kkt = max(r["kkt_violation"] for r in res_p)
    worst_h = max(r["nk"]["h"] for r in res_p)
    worst_rm = max(r["nk"]["r_minus"] for r in res_p)
    worst_rp = min(r["nk"]["r_plus"] for r in res_p)
    rows.append(("parametric scalar (shared pieces)",
                 tot_p["cge_solves"], tot_p["lp_solves"], "yes"))
    print(f"{'method':<48}{'CGE solves':>12}{'true LP solves':>16}"
          f"{'certified':>11}")
    for name, cge, lp, cert in rows:
        print(f"{name:<48}{cge:>12}{lp:>16}{cert:>11}")
    # integrated Newton (section 9): TD work unit is a stacked-Newton iteration, not a full CGE solve
    _, tot_i = integrated_grid()
    print(f"{'integrated Newton (Böhringer–Rutherford style)':<48}"
          f"{str(tot_i['n_newton']) + ' it*':>12}"
          f"{tot_i['lp_solves']:>16}{'yes':>11}")
    print(f"  *) {tot_i['n_newton']} stacked-Newton iterations (each ~ one "
          "CGE Newton iteration, not a full CGE\n     solve) "
          f"+ certification: {tot_i['cert_cge']} CGE solves and "
          f"{tot_i['cert_lp']} LP solves (same per-case\n     certificate "
          "as the other certified rows)")
    # solve counts are not bitwise reproducible (LP degeneracy shifts a few solves); checked to a tolerance
    COUNT_TOL = 6
    expect = {"naive": (818, 818), "coordination": (818, 133),
              "brent": (367, 144), "newton": (347, 167),
              "parametric": (366, 15)}
    got = {"naive": rows[0][1:3], "coordination": rows[1][1:3],
           "brent": rows[2][1:3], "newton": rows[3][1:3],
           "parametric": rows[4][1:3]}
    for k, v in expect.items():
        g = tuple(got[k])
        dev = max(abs(g[0] - v[0]), abs(g[1] - v[1]))
        assert dev <= COUNT_TOL, \
            (f"work total for {k} moved by {dev} solves: {g} vs "
             f"representative {v} (tolerance {COUNT_TOL}); a deviation this "
             "large is not benign degeneracy noise, investigate")
        if g != v:
            print(f"  note: {k} work total {g} differs from the representative "
                  f"{v} by <= {COUNT_TOL} solves (benign LP-degeneracy "
                  "tie-break; scientific results unaffected)")
    print(f"\nparametric vs GAMS reference: mismatches {p_bad}, "
          f"worst residual {worst_res:.1e}, worst KKT {worst_kkt:.1e}, "
          f"{tot_p['n_pieces']} pieces")
    worst_cond = max(r["nk"]["cond"] for r in res_p)
    print(f"parametric NK certificate: worst h = beta*L*eta = {worst_h:.2e} "
          f"(test 2h <= 1), worst r_- {worst_rm:.2e}, smallest r_+ "
          f"{worst_rp:.2e}, cond_inf(J) <= {worst_cond:.1e}")
    assert all(r["nk"]["nk_pass"] for r in res_p), \
        "NK existence test fails for the parametric grid"
    assert all(r["nk"]["basis_inside"] for r in res_p), \
        "an NK ball leaves its basis validity interval (parametric grid)"
    print("\n(All totals counted at the solver call sites, calibration and "
          "per-case init\nsolves included as they occur.  The parametric row "
          "exploits the fact that the\nshocks enter the CGE only: the LP's "
          "optimal-basis pieces are enumerated once\nand reused across all "
          "49 cases, so BU evaluations inside the root finder are\n"
          "closed-form.  Certificates are arithmetic on stored solutions, "
          "not extra solves.)")
    return p_bad


def stress_test():
    hr("6. Stress test: amplified demand response (demand_gain = 20)")
    print("Fixed-point map slope at the benchmark io (gain=1 vs 20),")
    print("K=1.1, L=1.1 in both cases:")
    for gain in (1.0, 20.0):
        m = LinkedEquilibrium(1.1, 1.1, demand_gain=gain)
        _, hp = m.h(m.cge.io0[0, 1], want_derivative=True)
        print(f"  gain={gain:>4}: slope = {hp+1:+.3f} "
              f"({'|slope|<1: locally contracting' if abs(hp+1) < 1 else '|slope|>1: locally expanding'})")

    print("\nAll equilibria found by scanning h(io) (K=1.1, L=1.1, gain=20):")
    eqs = find_all_equilibria(1.1, 1.1, demand_gain=20.0)
    for e in eqs:
        c = e["nk"]
        print(f"  io*={e['io_ge']:.6f}  D_mult={e['D_mult']:+.5f}  "
              f"OBJZ={e['OBJZ']:11.2f}  slope={e['map_slope']:+8.3f}  "
              f"{'ATTRACTING' if e['stable'] else 'REPELLING '}  "
              f"res={e['residual']:.1e}  kkt={e['kkt_violation']:.1e}  "
              f"NK: h={c['h']:.1e} r_-={c['r_minus']:.1e} r_+={c['r_plus']:.1e}")
    assert all(e["nk"]["holds"] for e in eqs), \
        "an interior stressed equilibrium is not NK-certified"
    # corner io=0: certified by prediction-free h(0), not NK
    m0 = LinkedEquilibrium(1.1, 1.1, demand_gain=20.0)
    h0, hp0 = m0.h(0.0, allow_prediction=False, want_derivative=True)
    kkt0 = integrated_kkt_residual(m0, 0.0, cge_sol=m0.last["cge_sol"],
                                   lp_sol=m0.last["lp_sol"])
    corner_ok = abs(h0) < 1e-10 and abs(hp0 + 1.0) < 1.0
    print(f"  io*=0.000000  (corner: hydro covers demand)   "
          f"slope={hp0+1:+8.3f}  ATTRACTING  "
          f"res={abs(h0):.1e}  kkt={kkt0:.1e}")

    print("\nWhere the prior-work alternation ends up, by starting point:")
    for io_start in (0.02, 0.0286, 0.1818):
        m = LinkedEquilibrium(1.1, 1.1, demand_gain=20.0)
        io = io_start
        for i in range(60):
            io_n = m.h(io) + io
            if abs(io_n - io) < 1e-10:
                break
            io = io_n
        print(f"  start io={io_start:<7} -> settles at io={io:.6f} "
              f"({i+1} rounds)")
    print("\n=> the alternation is silently path-dependent and can never "
          "find the\n   repelling (threshold) equilibrium; the root finder "
          "enumerates all of them\n   with certificates.")
    n_unstable = sum(not e["stable"] for e in eqs)
    # paper's headline stress-case equilibria
    rep = [e for e in eqs if abs(e["io_ge"] - 0.02742) < 1e-4]
    att = [e for e in eqs if abs(e["io_ge"] - 0.93294) < 1e-4]
    assert rep and 13.0 < rep[0]["map_slope"] < 13.5, \
        "repelling equilibrium near 0.02742 with slope in (13.0, 13.5) missing"
    assert att and att[0]["stable"], \
        "stable equilibrium near 0.93294 missing"
    assert corner_ok, "corner equilibrium at io=0 not certified"
    # gas-intensive equilibrium's KKT residual ~1.3e-10, hence bound 5e-10
    worst_stress_kkt = max([e["kkt_violation"] for e in eqs] + [kkt0])
    assert worst_stress_kkt < 5e-10, \
        f"stress-case integrated KKT {worst_stress_kkt:.2e} >= 5e-10"
    return 0 if (len(eqs) >= 2 and n_unstable >= 1 and corner_ok) else 1


def parametric_completeness():
    hr("7. Parametric completeness: exact pieces, exhaustive enumeration")
    # piecewise BU response vs direct LP solves
    m = LinkedEquilibrium(1.0, 1.0)
    pieces, _ = enumerate_pieces(m.lp, -0.15, 0.6)
    rng = np.random.default_rng(0)
    err = err_obj = 0.0
    for _ in range(20):
        d = float(rng.uniform(-0.14, 0.59))
        s = m.lp.solve(d)
        p = [q for q in pieces if q["lo"] - 1e-12 <= d <= q["hi"] + 1e-12][0]
        err = max(err, abs(_io_of(p, d)
                           - s["act"](2020, "GASPOWER")
                           / s["act"](2020, "ELE-DEM")))
        err_obj = max(err_obj, abs(p["obj0"] + p["obj1"] * d - s["obj"]))
    print(f"{len(pieces)} exact LP pieces on D in [-0.15, 0.6]; "
          f"max |piecewise - direct LP| = {err:.1e} (activity ratio), "
          f"{err_obj:.1e} (objective, absolute)")

    bad = 1 if (err > 1e-9 or err_obj > 1e-9) else 0
    print("\nComplete enumeration on io in [0, 1.5] "
          "(detail cases, per-case pieces):")
    for K, L, gain in ((1.0, 1.0, 1.0), (1.1, 1.1, 1.0), (1.3, 1.3, 1.0),
                       (1.1, 1.1, 20.0)):
        eqs, rep = complete_enumeration(K, L, demand_gain=gain, io_lo=0.0)
        assert rep["monotone_f"], f"f not monotone on the grid at K={K}, L={L}"
        njump = len([j for j in rep["jumps"] if "D_break" in j])
        print(f"  K={K} L={L} gain={gain:>4}: {len(eqs)} equilibri"
              f"{'um' if len(eqs) == 1 else 'a'}, {rep['n_pieces']} pieces, "
              f"{njump} response jumps, f monotone: {rep['monotone_f']}, "
              f"cond_inf(J) <= "
              f"{max((e['nk']['cond'] for e in eqs), default=float('nan')):.1e}")
        for e in eqs:
            c = e["nk"]
            note = "" if c["holds"] else "  NK void (boundary basis breakpoint)"
            print(f"     io*={e['io_ge']:.6f}  D_mult={e['D_mult']:+.5f}  "
                  f"slope={e['map_slope']:+8.3f}  "
                  f"{'ATTRACTING' if e['stable'] else 'REPELLING '}  "
                  f"res={e['residual']:.1e}  kkt={e['kkt_violation']:.1e}  "
                  f"NK: h={c['h']:.1e} r_-={c['r_minus']:.1e} r_+={c['r_plus']:.1e}"
                  f"{note}")
        # test holds at every root; ball inside interval bar the io=0 corner
        assert all(e["nk"]["nk_pass"] for e in eqs), \
            f"NK test fails at an enumerated root (K={K} L={L} gain={gain})"
        assert all(e["nk"]["basis_inside"] for e in eqs
                   if e["io_ge"] > 1e-6), \
            f"an interior enumerated root's NK ball leaves its basis interval"
        if gain == 1.0 and len(eqs) != 1:
            bad += 1
        # gain 20: scan from io=0 must return all three equilibria, corner included
        if gain == 20.0 and len(eqs) != 3:
            bad += 1
        if gain == 20.0:
            c0 = CGE()
            c0.KS, c0.LS = K * c0.KSZ, L * c0.LSZ
            c0.io[0, 1] = 0.0
            s0 = c0.solve()
            z0 = CGE._pack(s0["PK"], s0["PD"], s0["XD"], s0["K"], s0["L"],
                           s0["C"], s0["RA"])
            names = (["PK"] + [f"PD_{s}" for s in SECTORS]
                     + [f"XD_{s}" for s in SECTORS]
                     + [f"K_{s}" for s in SECTORS]
                     + [f"L_{s}" for s in SECTORS]
                     + [f"C_{s}" for s in SECTORS] + ["RA"])
            print(f"     corner CGE interiority (io=0): "
                  f"XD_GAS={s0['XD'][0]:.4f} (benchmark {c0.XDZ[0]:.1f}), "
                  f"smallest unknown {names[int(np.argmin(z0))]}="
                  f"{z0.min():.4f}")
            assert s0["XD"][0] > 6.5 and z0.min() > 0.6, \
                "corner interiority values moved"

    # uniqueness sweep, 49 published cases (gain=1), one shared piece store; each cross-checks the warm CGE branch
    print("\nUniqueness sweep, all 49 published cases (gain=1, shared "
          "pieces, cold-start branch check):")
    probe = LinkedEquilibrium(1.0, 1.0)
    shared = SharedPieces(probe.lp, -0.15, 0.65)
    n_unique = 0
    worst_cold = 0.0
    tot_cge = tot_lp = tot_cuts = 0
    for g in REF:
        eqs, rep = complete_enumeration(g["K"], g["L"], shared=shared,
                                        io_lo=0.0, coldstart_check=4)
        assert rep["monotone_f"], \
            f"f not monotone on the grid at K={g['K']}, L={g['L']}"
        n_unique += (len(eqs) == 1)
        worst_cold = max(worst_cold, rep["coldstart_max_dev"])
        tot_cge += rep["cge_solves"]
        tot_lp += rep["lp_solves"]
        tot_cuts += rep["breakpoint_cuts"]
    print(f"  cases with exactly one equilibrium in [0, 1.5]: "
          f"{n_unique}/49")
    print(f"  worst cold-start deviation of the tracked CGE branch: "
          f"{worst_cold:.1e}")
    print(f"  sweep work: {tot_cge} CGE solves, {tot_lp} true LP solves "
          f"({len(shared.pieces)} shared pieces, {tot_cuts} "
          f"breakpoint-aligned scan cuts)")
    assert n_unique == 49, f"uniqueness sweep: {n_unique}/49 unique"
    assert worst_cold < 1e-9, \
        f"cold-start branch deviation {worst_cold:.2e} >= 1e-9"
    bad += (n_unique != 49)

    print("\n=> gain=1: each of the 49 published cases has exactly one "
          "equilibrium in the\n   range under the exact piece decomposition "
          "and the breakpoint-aligned,\n   derivative-guided scan (every "
          "scanned cell lies within one piece; the\n   remaining failure "
          "mode is a root pair closer than the refinement grid\n   inside "
          "one smooth cell); gain=20: all three equilibria found by the one "
          "scan,\n   corner included; continuity checked, not assumed.")
    return bad


def distance_to_multiplicity():
    hr("8. Distance to multiplicity: critical gain, contraction margins")
    # (a) closed-form critical amplification kappa* = D*/f(0) at the piece breakpoint D* = -a1/b1 (K=1.1, L=1.1)
    kappa, d0, Dstar, n_cge_k, n_lp_k = corner_birth_gain(1.1, 1.1)
    print(f"closed-form kappa* = D*/f(0) = {Dstar:.10f} / {d0:.10f} "
          f"= {kappa:.6f}")
    print(f"  (work: {n_cge_k} CGE + {n_lp_k} LP solves, certificate "
          "included: h(0) > 0 just below, h(0) = 0 just above)")
    # (b) cross-check: bisection on the certified equilibrium count over io in [0, 1.5], scan from io=0
    lo, hi, n_enum = critical_demand_gain(1.1, 1.1)
    # outward rounding: the displayed interval must contain the bracket
    lo_d = math.floor(lo * 100) / 100
    hi_d = math.ceil(hi * 100) / 100
    print(f"bisection cross-check: kappa* in ({lo_d:.2f}, {hi_d:.2f}]  "
          f"(certified bracket ({lo:.4f}, {hi:.4f}], {n_enum} enumerations)")
    assert lo < kappa <= hi, \
        f"closed-form kappa*={kappa:.6f} outside bracket ({lo:.4f}, {hi:.4f}]"
    # paper's headline value
    assert abs(kappa - 5.569041) < 1e-4, \
        f"kappa* = {kappa:.6f} != 5.569041 (paper value)"
    assert hi - lo <= 0.01, f"bracket width {hi-lo:.4f} > 0.01"
    assert lo_d <= lo < hi <= hi_d, "displayed interval does not contain bracket"
    print("  => at kappa* the corner becomes an equilibrium and the "
          "repelling threshold\n     detaches into the interior (boundary "
          "crossing, not an interior fold).\n     Above kappa* the corner "
          "exists for every gain (monotone crossing); below,\n     "
          "uniqueness is certified at the probed gains.  kappa=20 (sec. 6) "
          "lies beyond it.")

    # (b') floored scan reports the gain where the threshold clears the floor, overstating kappa*
    print("floored-scan overstatement (analytic, referenced to closed-form "
          "kappa*):")
    over = {}
    for floor in (1e-3, 1e-4, 1e-5):
        kf = corner_clearance_gain(1.1, 1.1, floor)
        over[floor] = kf - kappa
        print(f"  floor {floor:<6.0e}: kappa_floored = {kf:.6f}  "
              f"overstatement = {kf - kappa:+.6f}")
    floors = sorted(over, reverse=True)
    assert all(over[f] > 0.0 for f in floors), \
        "floored scan should overstate kappa*"
    assert all(over[floors[i]] > over[floors[i + 1]]
               for i in range(len(floors) - 1)), \
        "overstatement should shrink monotonically as the floor shrinks"
    assert 0.0105 < over[1e-4] < 0.0130, \
        f"overstatement at floor 1e-4 = {over[1e-4]:.4f} outside expected band"

    # (b'') corner route across the grid: kappa* where f(0) < 0, the count just above it classifying the birth
    print("corner birth across the 49 cases (shared breakpoint; counts at "
          "0.999 and 1.001 kappa* from io=0):")
    births = []
    for g in REF:
        d0, _ = LinkedEquilibrium(g["K"], g["L"]).f(0.0)
        if d0 >= 0.0:
            continue
        kap, _, _, _, _ = corner_birth_gain(g["K"], g["L"])
        below, _ = complete_enumeration(g["K"], g["L"],
                                        demand_gain=0.999 * kap, io_lo=0.0)
        above, _ = complete_enumeration(g["K"], g["L"],
                                        demand_gain=1.001 * kap, io_lo=0.0)
        assert len(below) == 1 and len(above) in (1, 3), \
            f"counts {len(below)}, {len(above)} about kappa* at " \
            f"K={g['K']}, L={g['L']}"
        if len(above) == 1:
            assert below[0]["stable"], \
                f"absorbed incumbent not attracting at K={g['K']}, L={g['L']}"
        births.append(dict(K=g["K"], L=g["L"], kappa=kap,
                           onset=(len(above) == 3)))
        print(f"  K={g['K']:<5} L={g['L']:<5} f(0)={d0:+.5f}  "
              f"kappa*={kap:8.4f}  n(1.001 kappa*)={len(above)}  "
              f"incumbent at 0.999 kappa*: io={below[0]['io_ge']:.5f}")
    onset = [b for b in births if b["onset"]]
    absorb = sorted((b for b in births if not b["onset"]),
                    key=lambda b: b["kappa"])
    kmin_onset = min(b["kappa"] for b in onset)
    print(f"  kappa* defined at {len(births)}/49 cases (f(0) < 0), in "
          f"[{min(b['kappa'] for b in births):.4f}, "
          f"{max(b['kappa'] for b in births):.4f}]")
    print(f"  corner birth is the onset of multiplicity at {len(onset)}, "
          f"absorbs the incumbent at {len(absorb)}; smallest onset kappa* "
          f"= {kmin_onset:.4f}")
    assert len(births) == 19, \
        f"corner route fires at {len(births)}/49, paper says 19"
    assert len(onset) == 16 and all(b["kappa"] < kmin_onset for b in absorb), \
        f"onset/absorption split {len(onset)}/{len(absorb)}, paper says 16/3"
    assert abs(kmin_onset - 1.6900) < 1e-3 \
        and abs(min(b["kappa"] for b in births) - 1.1500) < 1e-3 \
        and abs(max(b["kappa"] for b in births) - 25.92) < 1e-2, \
        "corner-birth gains moved from the paper values"
    # fold gain after absorption, by the count bisection
    for b in absorb:
        lo, hi, n = critical_demand_gain(b["K"], b["L"])
        b["loss"] = 0.5 * (lo + hi)
        n_hi = len(complete_enumeration(b["K"], b["L"], demand_gain=hi,
                                        io_lo=0.0)[0])
        print(f"  K={b['K']:<5} L={b['L']:<5} kappa*={b['kappa']:.4f}: "
              f"uniqueness lost in ({lo:.4f}, {hi:.4f}]  ({n} enumerations; "
              f"{n_hi} equilibria at the upper end)")
        assert hi - lo <= 0.01 and lo > kmin_onset and n_hi == 3, \
            f"absorption case K={b['K']}, L={b['L']}: fold bracket " \
            f"({lo:.4f}, {hi:.4f}], {n_hi} equilibria at the upper end"
    assert [round(b["loss"], 1) for b in absorb] == [3.5, 2.8, 2.5], \
        f"fold gains {[b['loss'] for b in absorb]} != paper (3.5, 2.8, 2.5)"
    # grid probe just below the smallest onset gain
    probe = 0.999 * kmin_onset
    n_multi = sum(len(complete_enumeration(g["K"], g["L"], demand_gain=probe,
                                           io_lo=0.0)[0]) != 1 for g in REF)
    print(f"  cases with more than one equilibrium at gain {probe:.4f}: "
          f"{n_multi}/49")
    assert n_multi == 0, \
        f"{n_multi} cases lose uniqueness below gain {kmin_onset:.4f}"

    # (b) contraction margin |phi'| at the 49 published equilibria
    slopes = []
    for g in REF:
        r = solve_equilibrium_robust(g["K"], g["L"], method="brent")
        m = LinkedEquilibrium(g["K"], g["L"])
        _, hp = m.h(r["io_ge"], want_derivative=True)
        slopes.append(abs(hp + 1.0))
    print(f"contraction margin |phi'| at the 49 published equilibria: "
          f"[{min(slopes):.3f}, {max(slopes):.3f}]")

    # (c) feedback-strength sensitivity to the CES elasticities (sigmaF is the free recalibration knob)
    print("max |phi'| over io in (0,1] at gain=1 under recalibrated sigmaF:")
    worst_by_scale = {}
    for scale in (1.0, 1.5, 2.0, 3.0):
        m = LinkedEquilibrium(1.1, 1.1, 1.0)
        m.cge.rescale_factor_elasticities(scale)
        worst = 0.0
        for io in np.linspace(0.01, 1.0, 25):
            try:
                _, hp = m.h(float(io), want_derivative=True)
                worst = max(worst, abs(hp + 1.0))
            except RuntimeError:
                pass
        worst_by_scale[scale] = worst
        print(f"  sigmaF x{scale:<4}: {worst:.3f}")
    print("  => the feedback strength is set by the demand-projection link"
          " and the LP piece\n     slopes, not by factor substitution;"
          " the margin to multiplicity is a property\n     of the linkage"
          " specification.")
    ok = (1.0 <= lo < hi < 64.0 and hi - lo <= 0.01
          and 0.0 < min(slopes) and max(slopes) < 1.0
          and max(worst_by_scale.values())
          - min(worst_by_scale.values()) < 0.05)
    return 0 if ok else 1


def integrated_baseline():
    hr("9. Integrated baseline: single-system Newton (Böhringer–Rutherford"
       " style)")
    res, tot = integrated_grid()
    worst_kkt = max(r["kkt_violation"] for r in res)
    bad = sum(not (r["converged"]
                   and abs(r["D_mult"] - g["D_mult"]) < D_TOL
                   and abs(r["OBJZ"] - g["OBJZ"]) / g["OBJZ"] < OBJ_RTOL)
              for r, g in zip(res, REF))
    print(f"49-case grid, each case from a fresh benchmark start:")
    print(f"  true LP solves:            {tot['lp_solves']}")
    print(f"  stacked-Newton iterations: {tot['n_newton']}")
    print("    Note: one stacked-Newton iteration costs roughly one CGE "
          "Newton iteration\n    (one factorisation of a 23x23 Jacobian), "
          "not a full CGE solve. Do not\n    compare this number to the "
          "CGE-solve columns of section 5 one-to-one.")
    print(f"  certification work:        {tot['cert_cge']} CGE solves + "
          f"{tot['cert_lp']} LP solves")
    print(f"  mismatches vs GAMS: {bad} | worst integrated KKT "
          f"{worst_kkt:.1e}")
    assert worst_kkt < 1e-10, \
        f"integrated baseline worst KKT {worst_kkt:.2e} >= 1e-10"

    # NK worst case over the 49 grid (largest r_-, smallest r_+)
    nks = [r["nk"] for r in res]
    worst_h = max(c["h"] for c in nks)
    worst_rm = max(c["r_minus"] for c in nks)
    worst_rp = min(c["r_plus"] for c in nks)
    worst_cond = max(c["cond"] for c in nks)
    print(f"  NK certificate (49 grid): worst h = beta*L*eta = "
          f"{worst_h:.2e} (test 2h <= 1), worst r_- {worst_rm:.2e}, "
          f"smallest r_+ {worst_rp:.2e}, cond_inf(J) <= {worst_cond:.1e}")
    assert all(c["nk_pass"] for c in nks), "NK test fails on the integrated grid"
    assert all(c["basis_inside"] for c in nks), \
        "an NK ball leaves its basis validity interval on the integrated grid"

    print("\nkappa=20 stress case (K=1.1, L=1.1): where does the integrated "
          "Newton converge?")
    starts = [("benchmark io0", None), ("io0=0.02", 0.02),
              ("io0=0.0274", 0.0274)]
    targets = []
    corner_nk = None
    for name, io0 in starts:
        try:
            r = solve_integrated(1.1, 1.1, demand_gain=20.0, io0=io0)
            targets.append(r["io_ge"])
            corner_nk = r["nk"]
            print(f"  start {name:<14} -> io*={r['io_ge']:.6f}  "
                  f"kkt={r['kkt_violation']:.1e}  "
                  f"({r['n_newton']} Newton its, {r['lp_solves']} LP solves)")
        except RuntimeError as e:
            targets.append(None)
            print(f"  start {name:<14} -> FAILED: {e}")
    # corner io=0: NK passes but the ball crosses the basis breakpoint, so the fixed-basis certificate is void
    print(f"  corner NK: 2*beta*L*eta = {2 * corner_nk['h']:.2e} <= 1 (pass), "
          f"ball inside basis interval: {corner_nk['basis_inside']} "
          "(boundary equilibrium at a breakpoint: fixed-basis certificate void)")
    assert corner_nk["nk_pass"] and not corner_nk["basis_inside"], \
        "corner NK expectation changed (Kantorovich pass, ball not inside)"
    n_found = len({round(t, 6) for t in targets if t is not None})
    print(f"\n=> across the three starts the integrated Newton reaches "
          f"{n_found} of the three\n   equilibria known to exist at kappa=20"
          ", one basin per start, no indication\n   that the others exist."
          "  Complete enumeration (sections 6-7) remains necessary.")
    # every start, including io0=0.0274 next to the repelling equilibrium, lands on the hydro-only corner
    assert all(t is not None for t in targets), \
        "integrated Newton failed from one of the three stress-case starts"
    assert all(abs(t) < 1e-6 for t in targets), \
        f"stress-case starts no longer all reach the corner: {targets}"
    return bad


class _Tee:
    """Duplicate every write to the console and a log file, so one run leaves
    a complete transcript on disk."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()


def regenerate_figures():
    """Regenerate the figures from the same live computation; skipped if matplotlib is absent."""
    hr("Figures")
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("matplotlib not installed; figures not regenerated "
              "(the numerical results above are matplotlib-free).")
        return
    sys.path.insert(0, os.path.join(HERE, "figures"))
    import make_figures as mf
    mf.fig_flow()
    mf.fig_map()
    mf.fig_pieces()
    mf.fig_work_and_paths()
    with open(os.path.join(HERE, "figures", "numbers.txt"), "w") as f:
        f.write("\n".join(mf.lines) + "\n")


def _run_all():
    """Run all nine sections in order, return the total defect count."""
    unit_tests()
    bad = validate_coordination()
    bad += validate_naive()
    bad += validate_robust()
    bad += efficiency_comparison()
    bad += stress_test()
    bad += parametric_completeness()
    bad += distance_to_multiplicity()
    bad += integrated_baseline()
    if bad == 0:
        regenerate_figures()
    hr("RESULT")
    if bad == 0:
        print("ALL CHECKS PASSED. Python port is aligned with the GAMS "
              "reference, the robust\nsolver certifies convergence, and every "
              "returned interior equilibrium carries\na Newton-Kantorovich "
              "existence-and-uniqueness certificate (the io=0 corner is\na "
              "boundary equilibrium at a basis breakpoint, certified instead "
              "by the\nclosed-form corner-birth argument).")
    else:
        print(f"{bad} check(s) FAILED")
    return bad


if __name__ == "__main__":
    # silence numpy warnings from transient near-singular basis inversions (rejected by the sign tests); entry point only
    import warnings
    warnings.filterwarnings("ignore", message=".*encountered in matmul",
                            category=RuntimeWarning)

    LOG_PATH = os.path.join(HERE, "validation.log")
    _orig_out, _orig_err = sys.stdout, sys.stderr
    _t0 = time.time()
    with open(LOG_PATH, "w") as _logf:
        sys.stdout = _Tee(_orig_out, _logf)
        sys.stderr = _Tee(_orig_err, _logf)
        try:
            print(f"run_validation.py started "
                  f"{time.strftime('%Y-%m-%d %H:%M:%S')}")
            bad = _run_all()
            print(f"\n[run completed in {time.time() - _t0:.1f}s; "
                  f"exit code {0 if bad == 0 else 1}]")
        except BaseException as exc:
            import traceback
            print("\n[run ABORTED by an exception]")
            traceback.print_exc()
            sys.stdout, sys.stderr = _orig_out, _orig_err
            raise
        finally:
            sys.stdout, sys.stderr = _orig_out, _orig_err
    print(f"(transcript written to {LOG_PATH})")
    sys.exit(0 if bad == 0 else 1)
