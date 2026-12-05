# Illiquid Bond Valuation with Calibrated Uncertainty (Problem 2)

Prices bonds that rarely trade and returns a point price plus a price interval
with a measured coverage guarantee. Intervals are wider for illiquid bonds and
widen automatically when the market regime shifts.

## Run (one command, ~2 minutes (plus the first Docker build))

    make run

Builds the Docker image, runs every experiment on seeded synthetic data and writes
`reports/report.html`, `reports/results.json` and two PNG plots.
Without make:

    docker build -t yubi-p2 .
    docker run --rm -v "$(pwd)/reports:/app/reports" yubi-p2

(PowerShell: use `${PWD}` instead of `$(pwd)`.) No Docker: `pip install -r requirements.txt && python -m src.main`.

## Tests (~2 min)

    make test

## Method

1. Point model: gradient boosting on log-spread, trained on bonds that traded. A ridge model is the baseline.
2. Error-scale model: a second booster predicts residual size from out-of-fold residuals.
3. Conformal calibration: normalised scores with the finite-sample correction
   ceil((n+1)(1-alpha)), computed per liquidity bucket (Mondrian) on a disjoint calibration set.
4. No-comparables guard: unseen sectors or out-of-range features get the widest quantile, inflated by 1.25.
5. Spread-to-price map is strictly decreasing, so spread intervals map to price intervals with identical coverage.
6. Regime shift: Adaptive Conformal Inference adjusts alpha online.

## Headline results (seed 0, 20,000 synthetic bonds)

| Check | Result |
|---|---|
| Coverage at 80 / 90 / 95% targets | 78.7% / 89.0% / 94.4% |
| Worst liquidity bucket at 90% | ours 87.5%, plain conformal 76.3%, naive Gaussian 73.5% |
| 10 seeds at 90% | 90.2% +/- 2.0% |
| Stress ramp, last quarter | static 3.9%, ACI 89.8% (ACI intervals are about 4x wider) |
| Point error vs latent price | GBM 0.552, ridge 0.637 price points |

## Layout

    src/    bond_math, data_gen, features, model, conformal, metrics, pipeline, report, main
    tests/  152 tests: invariants, edge cases, adversarial inputs, determinism, leakage

## Known limitations

- Labels exist only for bonds that traded, which biases calibration slightly for never-traded bonds. Weighted conformal is the next step.
- Conformal guarantees assume exchangeability; a regime shift breaks it, which is why ACI is included.
- Single-bond latency is dominated by scikit-learn call overhead; batch prediction is the fast path.