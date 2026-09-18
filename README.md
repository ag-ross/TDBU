# Replication package

Replicated contents of `Convergence, certified solutions, and equilibrium enumeration for scalar-linked top-down and bottom-up energy–economy models.`

Python port of the GAMS code accompanying Pisciella, van Beesten, Tomasgard (2023), Energy, 284, 129320, with the safeguarded scalar solver and the parametric (shared-pieces) solver developed in 'Convergence, certified solutions, and equilibrium enumeration for scalar-linked top-down and bottom-up energy–economy models'

## Requirements

Python 3.10+ and numpy. matplotlib is needed only for the figures. No GAMS and no commercial solvers: the LP is solved by a built-in dense revised simplex (`tdbu/lp_solver.py`), the CGE by damped Newton on the interior square system.

## Run

```bash
python3 run_validation.py        # a few minutes; exit code 0 on success
```
A successful run ends with `ALL CHECKS PASSED`.

```bash
python3 figures/make_figures.py  # regenerates ../paper/figures/*.pdf|png
```

## Files

| file | contents |
|---|---|
| `tdbu/cge.py` | 4-sector CGE (top-down), analytic Jacobian, elasticity recalibration |
| `tdbu/times_lp.py` | simplified TIMES LP, tableau/basis machinery, Theorem-1 prediction |
| `tdbu/lp_solver.py` | dense two-phase revised simplex returning the optimal basis |
| `tdbu/coordination.py` | port of the coordination algorithm and the naive iteration |
| `tdbu/robust.py` | safeguarded scalar solver, certificates, equilibrium enumeration |
| `tdbu/parametric.py` | exact basis-validity intervals, complete enumeration, shared-pieces grid solver, critical-gain bracketing |
| `run_validation.py` | the full check suite |
| `figures/make_figures.py` | regenerates `fig_flow`, `fig_map`, `fig_pieces` and `fig_work_paths` into `../paper/figures/` |
| `figures/figure_style.py` | shared matplotlib style constants and helpers |
| `gams_reference.json` | 49 reference equilibria extracted from `BendersLink.lst` |

## Notes for exact replication

The shock grid is stateful across cases and the inner-loop prediction maps basic-variable positions with the latest LP basis, both following the GAMS code. Value agreement is enforced at D_mult within 5e-5 (the last GAMS-printed digit) and OBJZ within 5e-7 relative.

### Cite as:

Bobka, S., Gershenzon, J., Vögele, S., Linßen, J., Ross, A.G., (2026). Convergence, certified solutions, and equilibrium enumeration for scalar-linked top-down and bottom-up energy-economy models, Energy Conversion and Management: X, 102317, ISSN 2590-1745, [10.1016/j.ecmx.2026.102317](https://doi.org/10.1016/j.ecmx.2026.102317), [sciencedirect.com](https://www.sciencedirect.com/science/article/pii/S2590174526008007)

## Licence

Details are provided in the LICENSE file.
