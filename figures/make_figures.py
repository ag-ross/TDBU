#!/usr/bin/env python3
"""Generate figures and numerical results for paper/main.tex."""
import os
import sys
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))   # workings/figures/
PYDIR = os.path.dirname(HERE)                        # workings/
sys.path.insert(0, PYDIR)  # tdbu package
sys.path.insert(0, HERE)   # vendored figure_style.py
FIG = os.path.join(HERE, "..", "..", "paper", "figures")
os.makedirs(FIG, exist_ok=True)

from tdbu.robust import LinkedEquilibrium, solve_equilibrium_robust  # noqa: E402
from tdbu.parametric import (complete_enumeration, enumerate_pieces,  # noqa: E402
                             _io_of, solve_grid_parametric)
from tdbu.coordination import run_shock_grid  # noqa: E402
from tdbu.integrated import solve_grid_integrated  # noqa: E402

from figure_style import (  # noqa: E402
    apply_rcparams, style_ax, panel_label, set_layout, set_canvas,
    LINE_WIDTH_DATA, SPINE_LINEWIDTH, MARKER_SIZE, MARKER_SIZE_INSET,
    MARKER_EDGEWIDTH, LINE_ALPHA, DPI_PNG, FONT_SIZE_BODY, FONT_SIZE_TICK,
    MAR_L, MAR_R, GAP_W,
)

apply_rcparams()

# true-to-size, not shrunk by graphicx scaling
TEXTWIDTH_IN = 449.55322 / 72.27   # ~6.22 in

# Single-panel width matching one panel of the two-up fig_map.
_FIGMAP_PANEL_AXW = (TEXTWIDTH_IN - MAR_L - MAR_R - GAP_W) / 2
SINGLE_PANEL_W = _FIGMAP_PANEL_AXW + MAR_L + MAR_R

# colour encodes equilibrium type; marker shape encodes stability
ATTRACT, REPEL, CORNER = "#2166AC", "#D95F02", "0.30"  # blue, orange, dark-grey
COL = dict(
    curve="black",   # response curves phi(.), g(D)
    attract=ATTRACT, # attracting equilibrium
    repel=REPEL,     # repelling equilibrium
    corner=CORNER,   # corner equilibrium
    verify="black",  # verification markers
    ref="0.50",      # 45-degree identity line
    brk="0.80",      # piece breakpoints (faint)
    cge="0.62",      # TD (CGE) bars
    lp="0.85",       # BU (LP) bars
)
REF_LW = SPINE_LINEWIDTH  # reference lines match spine weight

# Panel (b) trajectories coloured by destination equilibrium.
TRAJ_COLOURS    = [CORNER, ATTRACT, ATTRACT]  # dark-grey, blue, blue
TRAJ_LINESTYLES = ["-", "--", "-"]
TRAJ_MARKERS    = ["s", "o", None]    

lines = []


def log(s):
    print(s)
    lines.append(s)


def _marker_kw(color, filled=False, size=None):
    """Open/filled marker kwargs; pass size=MARKER_SIZE_INSET for inset axes."""
    ms = size if size is not None else MARKER_SIZE
    return dict(markersize=ms, markeredgewidth=MARKER_EDGEWIDTH,
                markerfacecolor=(color if filled else "none"),
                markeredgecolor=color, alpha=LINE_ALPHA)


FLOW_BOX_H = 0.27     # two text lines at FONT_SIZE_BODY with padding
FLOW_GREY = "0.92"
FLOW_HEAD = "0.80"
FLOW_INK = (0, 0, 0, LINE_ALPHA)
FLOW_ARROW = dict(arrowstyle="-|>,head_length=0.5,head_width=0.25",
                  lw=LINE_WIDTH_DATA, edgecolor=FLOW_INK, facecolor=FLOW_HEAD,
                  mutation_scale=10, shrinkA=0, shrinkB=0)


def _flow_box(ax, xc, yc, w, h, text, shape="rect"):
    if shape == "diamond":
        patch = Polygon([(xc - w / 2, yc), (xc, yc + h / 2),
                         (xc + w / 2, yc), (xc, yc - h / 2)], closed=True)
    else:
        style = ("round,pad=0,rounding_size=0.08" if shape == "round"
                 else "square,pad=0")
        patch = FancyBboxPatch((xc - w / 2, yc - h / 2), w, h, boxstyle=style)
    patch.set(facecolor="white", edgecolor=FLOW_INK, linewidth=LINE_WIDTH_DATA)
    ax.add_patch(patch)
    ax.text(xc, yc, text, ha="center", va="center",
            fontsize=FONT_SIZE_BODY, linespacing=1.15)


def _flow_arrow(ax, p, q, label=None, dx=0.04, dy=0.0):
    ax.annotate("", xy=q, xytext=p, arrowprops=FLOW_ARROW)
    if label:
        ax.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2 + dy, label,
                fontsize=FONT_SIZE_TICK, ha="left" if dx else "center",
                va="bottom" if dy else "center")


def fig_flow():
    W = SINGLE_PANEL_W
    m = MAR_R             # ink to the canvas edge, as the data figures' axes
    gap, bh = 0.10, FLOW_BOX_H
    lane = (W - 2 * m - gap) / 2
    bw = lane - 0.08
    xl = m + lane / 2
    xr = xl + lane + gap
    off = 0.40            # down and return arrows flank the column headings
    tb, dh, g = 0.16, 0.50, 0.13
    ph = tb + bh + 0.14   # title band above the two boxes
    sh = 2 * bh + 0.08    # the two outcome terminals stacked beside the diamond
    rows = [("panel", ph), ("cols", 0.24), ("row1", bh), (None, g),
            ("row2", bh), (None, g), ("cert", bh), (None, g), ("dec", sh)]
    y, top, bot = 0.05, {}, {}
    for name, h in rows:
        if name:
            top[name], bot[name] = y, y + h
        y += h
    H = y + 0.05

    def yc(name):
        return H - (top[name] + bot[name]) / 2

    fig = plt.figure()
    ax = set_canvas(fig, W, H)
    ax.add_patch(FancyBboxPatch((m, H - bot["panel"]), W - 2 * m, ph,
                                boxstyle="square,pad=0", facecolor=FLOW_GREY,
                                edgecolor="black", linewidth=SPINE_LINEWIDTH))
    ax.text(W / 2, H - top["panel"] - tb / 2, "one round of the accelerated alternation (PvBT)",
            fontsize=FONT_SIZE_BODY, ha="center", va="center")
    yp = yc("panel") - tb / 2
    _flow_box(ax, xl, yp, bw, bh, "solve the CGE at $\\iota$\n$D = f(\\iota)$")
    _flow_box(ax, xr, yp, bw, bh, "predict, else solve LP\n$\\iota' = g(D)$")
    _flow_arrow(ax, (xl + bw / 2, yp), (xr - bw / 2, yp))
    for x, head in ((xl, "scalar solver"), (xr, "enumeration")):
        ax.text(x, yc("cols"), head, fontsize=FONT_SIZE_BODY,
                ha="center", va="center")
        _flow_arrow(ax, (x - off, H - bot["panel"]), (x - off, H - top["row1"]))
    _flow_arrow(ax, (xr + off, H - top["row1"]), (xr + off, H - bot["panel"]))
    _flow_box(ax, xl, yc("row1"), bw, bh, "bracket a sign change\nof $h$ from $\\iota_0$")
    _flow_box(ax, xr, yc("row1"), bw, bh,
              "interval per basis,\nclosed-form pieces of $g$")
    _flow_box(ax, xl, yc("row2"), bw, bh, "Brent, or safeguarded\nNewton with exact $h'$")
    _flow_box(ax, xr, yc("row2"), bw, bh, "scan piece by piece,\npolish sign changes")
    _flow_box(ax, W / 2, yc("cert"), W - 2 * m - 0.16, bh,
              "certify: prediction-free residual $\\Psi$,\n"
              "Newton-Kantorovich bounds $\\beta$, $\\eta$, $L$")
    _flow_box(ax, xl, yc("dec"), bw, dh,
              "$2\\beta L\\eta \\leq 1$ and ball\nin the interval?", shape="diamond")
    tw = 1.1
    y_yes, y_no = yc("dec") + (sh - bh) / 2, yc("dec") - (sh - bh) / 2
    _flow_box(ax, xr, y_yes, tw, bh,
              "certificate ($r_-$, $r_+$),\nstability from $|\\varphi'|$", shape="round")
    _flow_box(ax, xr, y_no, tw, bh, "explicit failure\nreport", shape="round")
    for x in (xl, xr):
        _flow_arrow(ax, (x, H - bot["row1"]), (x, H - top["row2"]))
        _flow_arrow(ax, (x, H - bot["row2"]), (x, H - top["cert"]))
    _flow_arrow(ax, (xl, H - bot["cert"]), (xl, H - top["dec"] - (sh - dh) / 2))
    xv, xj = xl + bw / 2, xl + bw / 2 + 0.14
    for y_t, lab in ((y_yes, "yes"), (y_no, "no")):
        ax.plot([xv, xj, xj], [yc("dec"), yc("dec"), y_t], color=FLOW_INK,
                lw=LINE_WIDTH_DATA, solid_joinstyle="miter")
        _flow_arrow(ax, (xj, y_t), (xr - tw / 2, y_t), lab, dx=0.0, dy=0.03)
    fig.savefig(os.path.join(FIG, "fig_flow.pdf"))
    fig.savefig(os.path.join(FIG, "fig_flow.png"), dpi=DPI_PNG)
    plt.close(fig)
    log("fig_flow.pdf written")


def fig_map():
    fig, axes = plt.subplots(1, 2)
    for ax, letter, gain, io_hi in ((axes[0], "a", 1.0, 0.6),
                                    (axes[1], "b", 20.0, 1.3)):
        m = LinkedEquilibrium(1.1, 1.1, demand_gain=gain)
        ios = np.linspace(0.005, io_hi, 200)
        phi = np.array([m.h(float(io)) + io for io in ios])
        ax.plot(ios, phi, color=COL["curve"], lw=LINE_WIDTH_DATA,
                alpha=LINE_ALPHA, label=r"$\varphi(\iota)=g(f(\iota))$")
        ax.plot([0, io_hi], [0, io_hi], color=COL["ref"], lw=REF_LW, ls="--",
                label=r"$45^\circ$")
        eqs, _ = complete_enumeration(1.1, 1.1, demand_gain=gain,
                                      io_hi=max(io_hi, 1.0))
        for e in eqs:
            if e["io_ge"] <= io_hi:
                stable = e["stable"]
                c = COL["attract"] if stable else COL["repel"]
                ax.plot(e["io_ge"], e["io_ge"], "o" if stable else "s",
                        **_marker_kw(c, filled=stable))
                off = (5, -9) if e["stable"] else (12, 4)
                ax.annotate(f"slope {e['map_slope']:+.2f}",
                            (e["io_ge"], e["io_ge"]),
                            textcoords="offset points", xytext=off,
                            fontsize=FONT_SIZE_TICK, color=c)
        if gain == 20.0:
            ax.plot(0, 0, "o", **_marker_kw(COL["corner"], filled=True))
            axi = ax.inset_axes([0.62, 0.10, 0.35, 0.38])
            zi = np.linspace(0.001, 0.06, 80)
            zphi = np.array([m.h(float(io)) + io for io in zi])
            axi.plot(zi, zphi, color=COL["curve"], lw=LINE_WIDTH_DATA,
                     alpha=LINE_ALPHA)
            axi.plot([0, 0.06], [0, 0.06], color=COL["ref"], lw=REF_LW,
                     ls="--")
            for e in eqs:
                if e["io_ge"] < 0.06:
                    axi.plot(e["io_ge"], e["io_ge"], "s",
                             **_marker_kw(COL["repel"], size=MARKER_SIZE_INSET))
            axi.plot(0, 0, "o", **_marker_kw(COL["corner"], filled=True,
                                             size=MARKER_SIZE_INSET))
            axi.set_xlim(-0.003, 0.05)
            axi.set_ylim(-0.008, 0.06)
            axi.set_title("near origin", fontsize=FONT_SIZE_TICK)
            style_ax(axi, grid=False)
            axi.tick_params(labelsize=FONT_SIZE_TICK)
        ax.set_xlabel(r"$\iota$ (io$_{\mathrm{GAS,ELE}}$)")
        ax.set_xlim(0, io_hi)
        ax.set_ylim(0, max(phi.max() * 1.05, io_hi))
        style_ax(ax)
        panel_label(ax, letter)
    axes[0].set_ylabel(r"$\varphi(\iota)$")
    axes[0].legend(loc="upper left", frameon=False)
    set_layout(fig, 1, 2, TEXTWIDTH_IN)
    fig.savefig(os.path.join(FIG, "fig_map.pdf"))
    fig.savefig(os.path.join(FIG, "fig_map.png"), dpi=DPI_PNG,
                bbox_inches="tight")
    plt.close(fig)
    log("fig_map.pdf written")


def fig_pieces():
    m = LinkedEquilibrium(1.0, 1.0)
    pieces, _ = enumerate_pieces(m.lp, -0.15, 0.6)
    fig, ax = plt.subplots()
    for p in pieces:
        ds = np.linspace(p["lo"], p["hi"], 12)
        ax.plot(ds, [_io_of(p, d) for d in ds], color=ATTRACT,
                lw=LINE_WIDTH_DATA, alpha=LINE_ALPHA)
        ax.axvline(p["hi"], color=COL["brk"], lw=REF_LW, zorder=0)
    rng = np.random.default_rng(1)
    dd = rng.uniform(-0.14, 0.59, 18)
    vals = []
    for d in dd:
        s = m.lp.solve(float(d))
        vals.append(s["act"](2020, "GASPOWER") / s["act"](2020, "ELE-DEM"))
    ax.plot(dd, vals, "o", **_marker_kw(COL["verify"]),
            label="direct LP solves")
    ax.plot([], [], color=ATTRACT, lw=LINE_WIDTH_DATA,
            alpha=LINE_ALPHA, label="closed-form pieces (interval validity)")
    ax.set_xlabel(r"demand multiplier $D$")
    ax.set_ylabel(r"$g(D)$")
    ax.legend(frameon=False, loc="upper left")
    style_ax(ax)
    set_layout(fig, 1, 1, SINGLE_PANEL_W)
    fig.savefig(os.path.join(FIG, "fig_pieces.pdf"))
    fig.savefig(os.path.join(FIG, "fig_pieces.png"), dpi=DPI_PNG,
                bbox_inches="tight")
    plt.close(fig)
    log(f"fig_pieces.pdf written ({len(pieces)} pieces)")


def fig_work_and_paths():
    ref = json.load(open(os.path.join(PYDIR, "gams_reference.json")))
    # Calibration and per-case init solves are counted once each as they occur.
    _, tot_c = run_shock_grid(use_coordination=True, with_totals=True)
    _, tot_n = run_shock_grid(use_coordination=False, with_totals=True)
    work = {
        "naive": (tot_n["cge_solves"], tot_n["lp_solves"]),
        "coordination": (tot_c["cge_solves"], tot_c["lp_solves"]),
    }
    for meth, lab in (("brent", "Brent"), ("newton", "Newton")):
        cge = lp = 0
        for g in ref:
            r = solve_equilibrium_robust(g["K"], g["L"], method=meth)
            cge += r["cge_solves"]
            lp += r["lp_solves"]
        work[lab] = (cge, lp)
    _, tot_p = solve_grid_parametric()
    work["parametric"] = (tot_p["cge_solves"], tot_p["lp_solves"])

    fig, (ax1, ax2) = plt.subplots(1, 2,
                                   gridspec_kw={"width_ratios": [1, 1]})
    labels = list(work)
    display_labels = {
        "naive": "Naive",
        "coordination": "Coordination\n(PvBT)",
        "Brent": "CBE\n(Brent)",
        "Newton": "CBE\n(Newton)",
        "parametric": "CBE\n(parametric\nroot finder)",
    }
    xs = np.arange(len(labels))
    w = 0.18              # bar width
    pair_gap = 0.13       # gap between the two bars of one entry
    off = w / 2 + pair_gap / 2
    ax1.barh(xs - off, [work[k][0] for k in labels], w,
             label="TD (CGE) solves",
             color=COL["lp"], linewidth=0)
    ax1.barh(xs + off, [work[k][1] for k in labels], w,
             label="BU (LP) solves", color=ATTRACT, alpha=LINE_ALPHA, linewidth=0)
    for i, k in enumerate(labels):
        ax1.text(work[k][0] + 12, xs[i] - off, str(work[k][0]),
                 va="center", fontsize=FONT_SIZE_TICK)
        ax1.text(work[k][1] + 12, xs[i] + off, str(work[k][1]),
                 va="center", fontsize=FONT_SIZE_TICK)
    ax1.set_yticks(xs)
    ax1.set_yticklabels([display_labels.get(k, k) for k in labels])
    ax1.set_xlabel("full-model solves, 49-case grid")
    ax1.legend(frameon=False, loc="upper right")
    style_ax(ax1)
    ax1.set_xlim(0, 945)
    panel_label(ax1, "a")
    # integrated baseline omitted from chart (stacked-Newton, not a full CGE solve); counts go in the caption
    res_i, tot_i = solve_grid_integrated()
    worst_kkt_i = max(r["kkt_violation"] for r in res_i)

    # Alternation trajectories at gain 20; one marker set on the dashed run.
    for si, io0 in enumerate((0.02, 0.0286, 0.1818)):
        c = TRAJ_COLOURS[si]
        m = LinkedEquilibrium(1.1, 1.1, demand_gain=20.0)
        traj = [io0]
        io = io0
        for _ in range(14):
            io = m.h(io) + io
            traj.append(io)
            if len(traj) > 2 and abs(traj[-1] - traj[-2]) < 1e-12:
                break
        plot_kw = dict(color=c, ls=TRAJ_LINESTYLES[si], lw=LINE_WIDTH_DATA,
                       alpha=LINE_ALPHA, label=rf"$\iota_0={io0:g}$")
        if TRAJ_MARKERS[si] is not None:
            plot_kw.update(marker=TRAJ_MARKERS[si], markerfacecolor="none",
                           markeredgecolor=c, markersize=MARKER_SIZE,
                           markeredgewidth=MARKER_EDGEWIDTH)
        ax2.plot(range(len(traj)), traj, **plot_kw)
    for y, t, lc, tx in ((0.027421, "repelling", COL["repel"],  17.0),
                         (0.932936, "attracting", COL["attract"], 17.0),
                         (0.0,      "corner",     COL["corner"],  12.5)):
        ax2.hlines(y, -1, 20, color=lc, lw=REF_LW, ls=":")
        ax2.annotate(t, (tx, y), fontsize=FONT_SIZE_TICK,
                     color=lc, va="center",
                     bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    ax2.set_xlabel("alternation round")
    ax2.set_ylabel(r"$\iota_k$")
    ax2.set_xlim(-1, 20)
    ax2.set_xticks([0, 5, 10, 15, 20])
    ax2.legend(frameon=False, loc="center right")
    style_ax(ax2)
    panel_label(ax2, "b")
    set_layout(fig, 1, 2, TEXTWIDTH_IN)
    fig.savefig(os.path.join(FIG, "fig_work_paths.pdf"))
    fig.savefig(os.path.join(FIG, "fig_work_paths.png"), dpi=DPI_PNG,
                bbox_inches="tight")
    plt.close(fig)
    log("fig_work_paths.pdf written")
    for k, v in work.items():
        log(f"  work {k.replace(chr(10), ' ')}: CGE={v[0]} LP={v[1]}")
    log(f"  work integrated Newton: LP={tot_i['lp_solves']} "
        f"stacked-Newton iterations={tot_i['n_newton']} "
        "(~ one CGE Newton iteration each, NOT full CGE solves) "
        f"certification={tot_i['cert_cge']} CGE + {tot_i['cert_lp']} LP "
        f"solves; worst integrated KKT={worst_kkt_i:.1e}")


if __name__ == "__main__":
    fig_flow()
    fig_map()
    fig_pieces()
    fig_work_and_paths()
    with open(os.path.join(FIG, "numbers.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
